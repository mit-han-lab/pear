from __future__ import annotations

from typing import Any

import torch

from pear.models.qwen4_moe.deploy.common.step import Qwen4LayerBinder


class Qwen4ExpertScales:
    """The checkpoint's global weight scales of the SM120 / SM121 experts, kept at load before vLLM's NVFP4 MoE folds
    its own in place: the megakernel's experts phase, which reads vLLM's experts where they are, multiplies them by the
    input scales itself."""

    is_installed = False

    @classmethod
    def install(cls) -> None:
        """Wrap ModelOpt's NVFP4 MoE weight processing: keep the checkpoint's global scales vLLM's experts fold in
        place."""
        if cls.is_installed:
            return

        from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4FusedMoE

        vllm_process = ModelOptNvFp4FusedMoE.process_weights_after_loading

        def process_weights_after_loading(self: Any, layer: torch.nn.Module) -> None:
            # w13's single global scale (gate's; vLLM checks it equals up's), w2's
            scales = (layer.w13_weight_scale_2[:, 0].contiguous().clone(), layer.w2_weight_scale_2.clone())
            setattr(layer, Qwen4LayerBinder.SCALES_ATTRIBUTE, scales)
            vllm_process(self, layer)

        ModelOptNvFp4FusedMoE.process_weights_after_loading = process_weights_after_loading
        cls.is_installed = True
