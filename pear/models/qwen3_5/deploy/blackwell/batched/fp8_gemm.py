from collections.abc import Iterable
from types import MappingProxyType

import torch
from vllm import envs
from vllm.model_executor.kernels.linear.scaled_mm.flashinfer import FlashInferFP8ScaledMMLinearKernel
from vllm.model_executor.layers.fusion.quant_activation import as_quantized_activation
from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8StaticTensorSym


class Fp8Gemm:
    """An immutable table of exact-shape backend preferences for graph-ready FP8 projection plans."""

    DEFAULT_BACKEND = "cublaslt"  # cuBLASLt's scaled product, the first fallback of every shape
    NATIVE_BACKEND = "tcgen05"  # the extension's kernel, with programmatic dependent launch support
    CUTLASS_BACKEND = "cutlass"  # vLLM's preloaded CUTLASS tensorwise FP8 dispatcher
    FALLBACK_BACKENDS = (DEFAULT_BACKEND, NATIVE_BACKEND)  # the backend order after a shape's own preferences
    NATIVE_CAPABILITY = (10, 3)  # the architecture the native kernel targets
    NATIVE_K_ALIGNMENT = 128  # the native kernel's reduction tile width
    NATIVE_MAX_ROWS = 65535 * 128  # CUDA's grid y limit times the largest native row tile
    CUBLAS_ALIGNMENT = 16  # cuBLASLt's FP8 channel alignment
    POINTER_ALIGNMENT = 16  # the operands' base alignment for every backend

    def __init__(
        self, device: torch.device | str | int, rows: Iterable[tuple[int, int, int, str | Iterable[str]]]
    ) -> None:
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("FP8 plans require a CUDA device")

        device_index = torch.cuda.current_device() if device.index is None else device.index
        self.device = torch.device("cuda", device_index)
        self.capability = torch.cuda.get_device_capability(self.device)
        choices = {}

        for m, n, k, backends in rows:
            if m < 0 or n <= 0 or k <= 0:
                raise ValueError("FP8 table dimensions require M >= 0, N > 0 and K > 0")

            candidates = (backends,) if isinstance(backends, str) else tuple(backends)
            if not candidates or any(
                backend not in (self.DEFAULT_BACKEND, self.NATIVE_BACKEND, self.CUTLASS_BACKEND)
                for backend in candidates
            ):
                raise ValueError(f"Unknown or empty FP8 backend preference: {backends}")
            if len(set(candidates)) != len(candidates):
                raise ValueError(f"Duplicate FP8 backend preference: {backends}")

            shape = (m, n, k)
            if shape in choices:
                raise ValueError(f"Duplicate FP8 table shape: {shape}")

            choices[shape] = candidates + self.FALLBACK_BACKENDS

        self.choices = MappingProxyType(choices)

    def select_backend(self, shape: tuple[int, int, int]) -> str:
        """Select the first of a table shape's preferences and fallbacks that the device and its alignment serve."""
        has_library_alignment = shape[1] % self.CUBLAS_ALIGNMENT == 0 and shape[2] % self.CUBLAS_ALIGNMENT == 0

        for backend in self.choices[shape]:
            if (
                backend == self.NATIVE_BACKEND
                and self.capability == self.NATIVE_CAPABILITY
                and shape[0] <= self.NATIVE_MAX_ROWS
                and shape[2] % self.NATIVE_K_ALIGNMENT == 0
                and hasattr(torch.ops.pear_deploy_blackwell_tp1, "fp8_mm")
            ):
                return backend
            if backend == self.DEFAULT_BACKEND and has_library_alignment:
                return backend
            if backend == self.CUTLASS_BACKEND and has_library_alignment:
                major, minor = self.capability
                if (
                    hasattr(torch.ops._C, "cutlass_scaled_mm")
                    and hasattr(torch.ops._C, "cutlass_scaled_mm_supports_fp8")
                    and torch.ops._C.cutlass_scaled_mm_supports_fp8(major * 10 + minor)
                ):
                    self.register_fakes()
                    return backend

        raise ValueError("FP8 shape has no available aligned backend")

    @classmethod
    def register_fakes(cls) -> None:
        """Register the preloaded CUTLASS output mutation for FakeTensor tracing when it has no Meta kernel."""
        operation = "_C::cutlass_scaled_mm"
        if not torch._C._dispatch_has_kernel_for_dispatch_key(operation, "Meta"):
            torch.library.register_fake(operation)(cls._cutlass_fake)

    @classmethod
    def validate(
        cls,
        x: torch.Tensor,
        weight: torch.Tensor,
        x_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        device: torch.device,
    ) -> None:
        """Check the tensorwise E4M3 projection contract using tensor metadata only."""
        if x.device != device or weight.device != device or x_scale.device != device or weight_scale.device != device:
            raise ValueError("FP8 operands and scales must share the plan's CUDA device")
        if x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1]:
            raise ValueError("FP8 operands must have shapes [M, K] and [N, K]")
        if weight.shape[0] == 0 or x.shape[1] == 0:
            raise ValueError("FP8 channel dimensions must be positive")
        if x.dtype != torch.float8_e4m3fn or weight.dtype != torch.float8_e4m3fn:
            raise ValueError("FP8 operands must use E4M3FN")
        if not x.is_contiguous() or not weight.is_contiguous():
            raise ValueError("FP8 operands must be contiguous row-major matrices")
        if x.data_ptr() % cls.POINTER_ALIGNMENT or weight.data_ptr() % cls.POINTER_ALIGNMENT:
            raise ValueError("FP8 operand bases must be aligned")

        for scale in (x_scale, weight_scale):
            if scale.dtype != torch.float32 or scale.numel() != 1:
                raise ValueError("FP8 dequantization scales must each contain one FP32 value")

    @staticmethod
    def _cutlass_fake(out, a, b, a_scales, b_scales, bias=None) -> None:
        """Preserve the destination alias of CUTLASS's output-only dispatcher."""
        return None


class Fp8GemmPlan:
    """An FP8 projection's backend for a fixed device and shape, with runtime dequantization scales."""

    def __init__(self, device: torch.device, shape: tuple[int, int, int], backend: str) -> None:
        self.device = device
        self.shape = shape
        self.backend = backend
        self.operation = self._cublaslt
        if backend == Fp8Gemm.NATIVE_BACKEND:
            self.operation = torch.ops.pear_deploy_blackwell_tp1.fp8_mm.default
        elif backend == Fp8Gemm.CUTLASS_BACKEND:
            self.cutlass_operation = torch.ops._C.cutlass_scaled_mm.default
            self.operation = self._cutlass

    def run(
        self, x: torch.Tensor, weight: torch.Tensor, x_scale: torch.Tensor, weight_scale: torch.Tensor
    ) -> torch.Tensor:
        """Project E4M3 rows to BF16 on the current stream with device-resident dequantization scales."""
        Fp8Gemm.validate(x, weight, x_scale, weight_scale, self.device)
        if (x.shape[0], weight.shape[0], x.shape[1]) != self.shape:
            raise ValueError("FP8 operands do not match the prepared shape")
        if self.shape[0] == 0:
            return torch.empty((0, self.shape[1]), device=self.device, dtype=torch.bfloat16)

        with torch.cuda.device(self.device):
            return self.operation(x, weight, x_scale, weight_scale)

    def _cutlass(
        self, x: torch.Tensor, weight: torch.Tensor, x_scale: torch.Tensor, weight_scale: torch.Tensor
    ) -> torch.Tensor:
        """Write tensorwise CUTLASS FP8 products directly into a new BF16 destination."""
        out = torch.empty((x.shape[0], weight.shape[0]), device=x.device, dtype=torch.bfloat16)
        self.cutlass_operation(out, x, weight.t(), x_scale, weight_scale, None)

        return out

    @staticmethod
    def _cublaslt(
        x: torch.Tensor, weight: torch.Tensor, x_scale: torch.Tensor, weight_scale: torch.Tensor
    ) -> torch.Tensor:
        """Use cuBLASLt's FP32 accumulation with tensorwise dequantization and one BF16 output rounding."""
        return torch._scaled_mm(x, weight.t(), x_scale, weight_scale, None, None, torch.bfloat16, False)


class Fp8LinearKernel:
    """A post-load ModelOpt kernel adapter routing exact prequantized shapes through the prepared FP8 table."""

    # activation rows of a step at which the native backend pre-builds plans for the attention and GDN input projections
    INPUT_ROWS = (1, 4, 8, 16, 32, 48, 64, 96, 128, 256, 384, 512, 768, 1024, 2048, 3328, 4096, 8192, 8512, 16384)
    # weight shape (N, K) of each projection the native backend serves, and the activation rows pre-built in plans;
    # (5120, 6144) (out_proj / o_proj) stops at 512 so vLLM's warmup still autotunes FlashInfer for plain-BF16 prefill
    INPUT_SHAPES = ((14336, 5120), (16384, 5120))
    NATIVE_ROWS = {
        (14336, 5120): INPUT_ROWS,
        (16384, 5120): INPUT_ROWS,
        (5120, 6144): (1, 4, 8, 16, 32, 48, 64, 96, 128, 256, 384, 512),
    }
    # row buckets where cuBLASLt's FP8 kernel beats native fp8_mm inside PDL-chained CUDA graphs on GB300
    CUBLASLT_ROWS = {
        (14336, 5120): frozenset({384, 512, 768, 1024, 2048, 3328, 4096, 8192}),
        (16384, 5120): frozenset({512, 768, 1024, 2048, 3328, 4096, 8192}),
        (5120, 6144): frozenset({256, 512}),
    }
    # past the widest piecewise prefill CUDA graph bucket: unbucketed chunked prefills run the native tcgen05 kernel
    # instead of falling back to FlashInfer's untuned CUTLASS runner
    PREFILL_NATIVE_MIN_ROWS = 3328

    def __init__(self, gemm: Fp8Gemm, kernel) -> None:
        if kernel.input_quant_key() != kFp8StaticTensorSym:
            raise ValueError("FP8 linear adapters require static tensorwise E4M3 activations")
        if kernel.config.weight_quant_key != kFp8StaticTensorSym:
            raise ValueError("FP8 linear adapters require tensorwise E4M3 weights")
        if kernel.config.out_dtype not in (None, torch.bfloat16):
            raise ValueError("FP8 linear adapters require BF16 output")

        with torch.cuda.device(gemm.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Install FP8 linear adapters before CUDA graph capture")

            self.plans = MappingProxyType(
                {shape: Fp8GemmPlan(gemm.device, shape, gemm.select_backend(shape)) for shape in gemm.choices}
            )

        self.device = gemm.device
        self.prefill_backend = (
            Fp8Gemm.NATIVE_BACKEND
            if gemm.capability == Fp8Gemm.NATIVE_CAPABILITY and hasattr(torch.ops.pear_deploy_blackwell_tp1, "fp8_mm")
            else None
        )
        self.kernel = kernel
        self.config = kernel.config
        self.layer_param_names = kernel.layer_param_names

    @classmethod
    def bind_layer(cls, layer) -> None:
        """Bind the native row buckets of NATIVE_ROWS after ModelOpt has selected and packed its serving kernel."""
        method = layer.quant_method
        kernel = getattr(method, "kernel", None)
        if envs.VLLM_BATCH_INVARIANT or type(kernel) is not FlashInferFP8ScaledMMLinearKernel:
            return
        if kernel.input_quant_key() != kFp8StaticTensorSym or kernel.config.weight_quant_key != kFp8StaticTensorSym:
            return
        if kernel.config.out_dtype not in (None, torch.bfloat16):
            return

        n, k = kernel.config.weight_shape
        rows = cls.NATIVE_ROWS.get((n, k))
        cublas_rows = cls.CUBLASLT_ROWS.get((n, k), ())
        if rows and layer.weight.device.type == "cuda":
            gemm = Fp8Gemm(
                layer.weight.device,
                ((m, n, k, Fp8Gemm.DEFAULT_BACKEND if m in cublas_rows else Fp8Gemm.NATIVE_BACKEND) for m in rows),
            )
            method.kernel = cls(gemm, kernel)

    def input_quant_key(self):
        """Preserve the existing kernel's advertised fused activation contract."""
        return self.kernel.input_quant_key()

    def process_weights_after_loading(self, layer) -> None:
        """Delegate weight postprocessing without retaining a stale weight or scale tensor."""
        self.kernel.process_weights_after_loading(layer)

    def apply_weights(self, layer, x, bias=None) -> torch.Tensor:
        """Consume exact BF16-origin FP8 packets with live scales or preserve the existing kernel's full call."""
        if bias is not None:
            return self.kernel.apply_weights(layer, x, bias)

        activation = as_quantized_activation(x, self.kernel.input_quant_key())
        if activation is None or activation.orig_dtype != torch.bfloat16 or len(activation.orig_shape) != 2:
            return self.kernel.apply_weights(layer, x, bias)

        activation_shape = activation.data.shape
        if activation_shape != activation.orig_shape and activation_shape != tuple(activation.orig_shape):
            return self.kernel.apply_weights(layer, x, bias)

        weight = getattr(layer, self.layer_param_names[0])
        weight_shape = weight.shape
        if len(weight_shape) != 2 or weight_shape[1] != self.config.weight_shape[0]:
            return self.kernel.apply_weights(layer, x, bias)

        shape = (activation_shape[0], weight_shape[1], weight_shape[0])
        plan = self.plans.get(shape)
        if plan is None and not (
            self.prefill_backend is not None
            and self.PREFILL_NATIVE_MIN_ROWS < shape[0] <= Fp8Gemm.NATIVE_MAX_ROWS
            and (shape[1], shape[2]) in self.INPUT_SHAPES
            and shape[2] % Fp8Gemm.NATIVE_K_ALIGNMENT == 0
        ):
            return self.kernel.apply_weights(layer, x, bias)

        weight = weight.t()
        if not weight.is_contiguous():
            return self.kernel.apply_weights(layer, x, bias)

        weight_scale = getattr(layer, self.layer_param_names[1])
        if activation.scale.numel() != 1 or weight_scale.numel() != 1:
            return self.kernel.apply_weights(layer, x, bias)

        if plan is None:
            if torch.compiler.is_compiling():
                return torch.ops.pear_deploy_blackwell_tp1.fp8_mm.default(
                    x=activation.data, w=weight, x_scale=activation.scale, w_scale=weight_scale
                )
            return Fp8GemmPlan(self.device, shape, self.prefill_backend).run(
                activation.data, weight, activation.scale, weight_scale
            )
        if torch.compiler.is_compiling() and plan.backend == Fp8Gemm.NATIVE_BACKEND:
            return plan.operation(x=activation.data, w=weight, x_scale=activation.scale, w_scale=weight_scale)
        return plan.run(activation.data, weight, activation.scale, weight_scale)
