import dataclasses

import torch
from vllm.distributed import get_pp_group
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_planning import can_share_block_table, get_kv_cache_groups
from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig

from pear.models.qwen3_5.deploy.blackwell.batched.attention import Tp1FlashInferImpl, Tp1VerifyAttention
from pear.models.qwen3_5.deploy.blackwell.batched.dflash import Tp1TokenEmbedding
from pear.models.qwen3_5.deploy.blackwell.batched.dflash_speculator import AnchorBuffers, DraftConcurrencyGate
from pear.models.qwen3_5.deploy.blackwell.batched.fp8_gemm import Fp8LinearKernel
from pear.models.qwen3_5.deploy.blackwell.batched.gemm import Tp1GemmTableLinearMethod
from pear.models.qwen3_5.deploy.blackwell.batched.model_state import Tp1GreedyModelState
from pear.models.qwen3_5.deploy.blackwell.batched.norm_quant import (
    Tp1CutlassNormKernel,
    Tp1FinalNorm,
    Tp1GDNAttention,
    Tp1Nvfp4Head,
    Tp1Qwen3_5Attention,
    Tp1Qwen3_5DecoderLayer,
    Tp1Qwen3_5MLP,
)
from pear.models.qwen3_5.rollout.gdn import GDNProjection
from pear.models.qwen3_5.rollout.model import (
    Qwen3_5RolloutForCausalLM,
    Qwen3_5RolloutForConditionalGeneration,
    Qwen3_5RolloutModel,
)


class Tp1Qwen3_5Model(Qwen3_5RolloutModel):
    """The deploy Qwen3.5 language model on one GPU, its drafter's anchors written in place into one buffer."""

    decoder_layer_cls = Tp1Qwen3_5DecoderLayer
    embedding_cls = Tp1TokenEmbedding

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if get_pp_group().is_last_rank:
            self.norm = Tp1FinalNorm(self.config.hidden_size, eps=self.config.rms_norm_eps)
        self.max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens  # the anchor buffer's rows
        self.anchors: AnchorBuffers | None = None  # made as the drafter names its anchor layers

        # the fused verifier's workspace of the widest drafting batch's rows, in which a verify request reduces the same
        # page ranges whatever requests share its batch
        workspace_shape = None
        if (
            vllm_config.speculative_config is not None
            # the verifier reads a bf16 KV cache, vLLM's auto under the model's bf16
            and vllm_config.cache_config.cache_dtype in ("auto", "bfloat16")
            and not vllm_config.parallel_config.enable_dbo
        ):
            requests = vllm_config.scheduler_config.max_num_seqs
            gate = DraftConcurrencyGate.of_config(vllm_config.speculative_config, requests)
            rows = min(requests, gate.max_draft_concurrency) * Tp1FlashInferImpl.VERIFY_ROWS
            workspace_shape = (min(rows, self.max_num_batched_tokens), self.config.num_attention_heads)
        Tp1VerifyAttention.create(
            torch.device("cuda", torch.cuda.current_device()),
            self.config.num_key_value_heads,
            vllm_config.model_config.max_model_len,
            workspace_shape,
        )

    def _set_aux_hidden_state_layers(self, layers) -> None:
        super()._set_aux_hidden_state_layers(layers)
        weight = self.embed_tokens.weight
        self.anchors = AnchorBuffers(
            self.aux_hidden_state_layers,
            self.max_num_batched_tokens,
            self.config.hidden_size,
            weight.dtype,
            weight.device,
        )

        # the anchors a decoder layer's input norm writes, bound once so that a compiled subgraph and an eager caller
        # agree on who fills each view
        self.norm_anchors = {}
        if weight.is_cuda:
            columns = self.anchors.columns()
            self.norm_anchors = {
                index: columns[slot] for index, slot in self.anchors.slots.items() if 0 < index < len(self.layers)
            }
            for index, layer in enumerate(self.layers):
                layer.input_anchor = self.norm_anchors.get(index)

    def _maybe_add_hidden_state(self, aux_hidden_states, layer_idx, hidden_states, residual):
        if layer_idx in self.aux_hidden_state_layers:
            # the next layer's input norm fills the view before the drafter reads the target's outputs
            if layer_idx in self.norm_anchors:
                aux_hidden_states.append(self.norm_anchors[layer_idx][: hidden_states.shape[-2]])
            else:
                aux_hidden_states.append(self.anchors.store(layer_idx, hidden_states, residual))

        return aux_hidden_states


class Tp1Qwen3_5ForCausalLM(Qwen3_5RolloutForCausalLM):
    """The batched deploy Qwen3.5 causal LM on one GPU."""

    model_cls = Tp1Qwen3_5Model

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        Tp1Nvfp4Head.bind(self)

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.model._set_aux_hidden_state_layers(layers)


class PoolPageGroups:
    """vLLM's KV cache groups split again at the group size that costs a request the fewest pages of the shared pool,
    in no more groups than a split at the smallest bucket's size."""

    @classmethod
    def of(cls, vllm_config, layer_configs: dict[str, KVCacheLayerConfig]) -> list[KVCacheGroup]:
        """The groups of the layers' KV cache configs: vLLM's own where its pages have several sizes."""
        groups = get_kv_cache_groups(vllm_config, layer_configs)
        specs = {name: spec for group in groups for name, spec in group.kv_cache_specs.items()}
        if len({spec.page_size_bytes for spec in specs.values()}) > 1:
            return groups  # pages of several sizes: vLLM's packed layout, not its grouping by one page size

        # vLLM's buckets of the layers that share a block table, in the model's order (vLLM splits them round-robin),
        # each layer with the spec vLLM gave it a page of the one size in
        buckets: list[dict[str, KVCacheLayerConfig]] = []
        for name, layer_config in layer_configs.items():
            layer = {name: dataclasses.replace(layer_config, spec=specs[name])}
            bucket = next((bucket for bucket in buckets if can_share_block_table(bucket | layer)), None)
            if bucket is None:
                buckets.append(layer)
            else:
                bucket.update(layer)

        if not buckets:
            return groups

        # a group costs a block table and a step's metadata: no more of them than when the smallest bucket sizes every
        # group, a windowed drafter's too, which vLLM leaves out of its own sizing and pads to the target's group
        bucket_sizes = [len(bucket) for bucket in buckets]
        max_groups = sum(cdiv(size, min(bucket_sizes)) for size in bucket_sizes)
        layouts = [cls.split(buckets, size) for size in range(1, max(bucket_sizes) + 1)]
        layouts = [layout for layout in layouts if len(layout) <= max_groups]

        return min(layouts, key=lambda layout: (cls.pages_per_request(vllm_config, layout), len(layout)))

    @staticmethod
    def split(buckets: list[dict[str, KVCacheLayerConfig]], group_size: int) -> list[KVCacheGroup]:
        """Each bucket's layers in groups of at most group_size, round-robin as vLLM splits them."""
        groups = []
        for bucket in buckets:
            names = list(bucket)
            num_groups = cdiv(len(names), group_size)
            groups += [
                KVCacheGroup.from_layers({name: bucket[name] for name in names[index::num_groups]})
                for index in range(num_groups)
            ]

        return groups

    @staticmethod
    def pages_per_request(vllm_config, groups: list[KVCacheGroup]) -> int:
        """The pool pages a request of the model's length takes: a pool block holds a page per layer slot of the
        widest group, and each group takes the blocks of its manager's peak use."""
        slots = max(len(group.layer_names) for group in groups)

        return slots * sum(group.max_allocated_blocks_per_request(vllm_config) for group in groups)


class Tp1Qwen3_5ForConditionalGeneration(Qwen3_5RolloutForConditionalGeneration):
    """The Qwen3.5 vision-language model of a datacenter Blackwell replica on one GPU: vLLM's vision tower, the GEMM
    table, the fused samplers and the Gated DeltaNet's replay of verify steps."""

    causal_lm_cls = Tp1Qwen3_5ForCausalLM
    linear_method_cls = Tp1GemmTableLinearMethod
    model_state_cls = Tp1GreedyModelState

    @classmethod
    def get_kv_cache_groups(cls, vllm_config, layer_configs: dict[str, KVCacheLayerConfig]) -> list[KVCacheGroup]:
        # vLLM's SupportsKVCacheGrouping: its own grouping sizes every group by the target's fewest layers of one kind
        # and pads the drafter's group, a window of pages a request, to that size
        return PoolPageGroups.of(vllm_config, layer_configs)

    def process_weights_after_loading(self) -> None:
        # after every load: the GDN layers' projections still views of their merged weights
        GDNProjection.check(self)

        # each projection's kernel, by the format of the weights it loaded
        for module in self.modules():
            if isinstance(module, Tp1Qwen3_5MLP):
                Tp1CutlassNormKernel.bind(module.gate_up_proj)
                Tp1CutlassNormKernel.bind(module.down_proj)
            elif isinstance(module, Tp1Qwen3_5Attention):
                Fp8LinearKernel.bind_layer(module.qkv_proj)
                Fp8LinearKernel.bind_layer(module.o_proj)
            elif isinstance(module, Tp1GDNAttention):
                Fp8LinearKernel.bind_layer(module.in_proj_qkvz)
                Fp8LinearKernel.bind_layer(module.out_proj)
