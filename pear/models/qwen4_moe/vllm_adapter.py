from __future__ import annotations

from itertools import islice
from math import lcm
from pathlib import Path
from typing import Any

import torch


class Qwen4MoeVllmAdapter:
    """Registers Qwen4MoeForConditionalGeneration on top of vLLM's Qwen4Exp implementation with DFlash2 capture."""

    ARCHITECTURE = "Qwen4MoeForConditionalGeneration"  # the HF architecture of a Qwen4 MoE checkpoint
    # the checkpoint's model types: the model's, its text config's and its vision config's
    MODEL_TYPE, TEXT_MODEL_TYPE, VISION_MODEL_TYPE = "qwen4_moe", "qwen4_moe_text", "qwen4_moe_vision"
    VLLM_MODEL = "vllm.models.qwen4_exp:Qwen4ExpForConditionalGeneration"  # vLLM's model class that serves it
    PLE_LAYERS_FIELD = "ple_layer_ids"  # the config field of the layers with an N-gram (PLE) embedding
    TOKENIZER_COMPAT = "tokenizer-compat"  # a checkpoint's directory of its fast tokenizer and its chat template
    TOKENIZER_FILE, CHAT_TEMPLATE_FILE = "tokenizer.json", "chat_template.jinja"
    DFLASH_METHOD = "dflash"  # the speculative method of a DFlash2 draft
    MTP_METHOD = "mtp"  # the speculative method vLLM's Qwen4Exp config check takes a DFlash2 config as
    ALLOWED_SPEC_METHODS = frozenset({MTP_METHOD, "ngram", "ngram_gpu", DFLASH_METHOD})
    # the attention backend of a DFlash2 draft that names none (deploy.yaml names it too): its kernel blocks are any
    # multiple of 16 tokens, so the draft's sliding-window KV group pages at the target's block size
    DRAFT_ATTENTION_BACKEND = "TRITON_ATTN"
    DEFAULT_BLOCK_SIZE = 16  # vLLM's KV cache block size when the config names none
    BLOCK_SIZE_MULTIPLE = 64  # the KV cache block holds a multiple of this many tokens, and whole raw key rings
    QSA_KERNEL_BLOCK_MULTIPLE = 48  # the QSA attention backend takes kernel blocks of any multiple of this many tokens
    is_installed = False

    @classmethod
    def install(cls) -> None:
        """Register Qwen4 MoE config, model, Engram PLE, and DFlash2 auxiliary hidden-state capture in vLLM."""
        if cls.is_installed:
            return

        cls.register_configs()
        cls.register_model_and_engram()
        cls.register_chat_template_and_warmup()
        cls.install_dflash_capture()
        cls.is_installed = True

    @classmethod
    def register_configs(cls) -> None:
        """Map the checkpoint's model types to Transformers' Qwen4ExpConfig classes in vLLM's config parser."""
        import transformers
        from transformers import Qwen4ExpConfig, Qwen4ExpTextConfig, Qwen4ExpVisionConfig
        from vllm.config import ModelConfig
        from vllm.transformers_utils import config as vllm_config_parser

        transformers.CONFIG_MAPPING.register(cls.MODEL_TYPE, Qwen4ExpConfig, exist_ok=True)
        transformers.CONFIG_MAPPING.register(cls.TEXT_MODEL_TYPE, Qwen4ExpTextConfig, exist_ok=True)
        transformers.CONFIG_MAPPING.register(cls.VISION_MODEL_TYPE, Qwen4ExpVisionConfig, exist_ok=True)
        vllm_config_parser._ARCHITECTURE_TO_MODEL_TYPE[cls.ARCHITECTURE] = cls.MODEL_TYPE
        vllm_post_init = ModelConfig.__post_init__

        def post_init(self: Any, *args: Any, **kwargs: Any) -> None:
            cls.use_compat_tokenizer(self)
            vllm_post_init(self, *args, **kwargs)

        ModelConfig.__post_init__ = post_init

    @classmethod
    def register_model_and_engram(cls) -> None:
        """Register Qwen4MoeForConditionalGeneration in ModelRegistry, Engram PLE, and ModelsConfigMap."""
        from vllm.config import engram as vllm_engram
        from vllm.model_executor.models import ModelRegistry
        from vllm.model_executor.models import config as models_config
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        ModelRegistry.register_model(cls.ARCHITECTURE, cls.VLLM_MODEL)
        vllm_engram._NGRAM_LAYER_FIELDS[cls.ARCHITECTURE] = cls.PLE_LAYERS_FIELD
        vllm_model_config = models_config.Qwen4ExpForConditionalGenerationConfig

        class Qwen4MoeForConditionalGenerationConfig(vllm_model_config):
            """vLLM's Qwen4Exp config checks for a Qwen4 MoE checkpoint: its fast tokenizer, a DFlash2 draft, and KV
            cache blocks of whole raw key rings."""

            @staticmethod
            def verify_and_update_model_config(model_config: Any) -> None:
                vllm_model_config.verify_and_update_model_config(model_config)
                cls.use_compat_tokenizer(model_config)

            @staticmethod
            def verify_and_update_config(vllm_config: Any) -> None:
                Qwen4MoeForConditionalGenerationConfig.verify_and_update_model_config(vllm_config.model_config)

                # vLLM's own check, which knows no DFlash2 draft: it takes the config as an MTP one
                spec_config = vllm_config.speculative_config
                spec_method = spec_config.method if spec_config is not None else None
                if spec_method == cls.DFLASH_METHOD:
                    spec_config.method = cls.MTP_METHOD
                try:
                    vllm_model_config.verify_and_update_config(vllm_config)
                finally:
                    if spec_config is not None and spec_method is not None:
                        spec_config.method = spec_method
                if spec_config is not None and spec_config.method not in cls.ALLOWED_SPEC_METHODS:
                    raise NotImplementedError(f"Unsupported speculative method {spec_config.method}")

                if (
                    spec_config is not None
                    and spec_config.method == cls.DFLASH_METHOD
                    and spec_config.attention_backend is None
                ):
                    spec_config.attention_backend = AttentionBackendEnum[cls.DRAFT_ATTENTION_BACKEND]

                # the KV cache block: whole raw key rings (a compressed key's tokens and the drafts, in whole keys)
                text_config = vllm_config.model_config.hf_text_config
                compress_ratio = int(getattr(text_config, "indexer_compress_ratio", 0) or 0)
                if compress_ratio > 0:
                    num_drafts = int(spec_config.num_speculative_tokens or 0) if spec_config is not None else 0
                    ring_tokens = compress_ratio + num_drafts
                    ring_capacity = ((ring_tokens + compress_ratio - 1) // compress_ratio) * compress_ratio
                    block_size = int(vllm_config.cache_config.block_size or cls.DEFAULT_BLOCK_SIZE)
                    vllm_config.cache_config.block_size = lcm(block_size, cls.BLOCK_SIZE_MULTIPLE, ring_capacity)

        models_config.MODELS_CONFIG_MAP[cls.ARCHITECTURE] = Qwen4MoeForConditionalGenerationConfig

    @classmethod
    def register_chat_template_and_warmup(cls) -> None:
        """Register the checkpoint's chat template as vLLM's fallback, the QSA backend's kernel block sizes and the GDN
        Triton kernels' warmup."""
        from vllm.model_executor.warmup import qwen_triton_warmup
        from vllm.models.qwen4_exp.nvidia import model as _qwen4_model  # noqa: F401 - load package before qsa
        from vllm.models.qwen4_exp.nvidia import qsa as qwen4_qsa
        from vllm.transformers_utils.chat_templates import registry as chat_registry

        multiple_of = qwen4_qsa.MultipleOf
        qwen4_qsa.Qwen4ExpQSABackend.get_supported_kernel_block_sizes = staticmethod(
            lambda kv_cache_spec=None: [multiple_of(cls.QSA_KERNEL_BLOCK_MULTIPLE)]
        )

        def resolve_chat_template(tokenizer_name_or_path: str) -> Path | None:
            local_template = Path(tokenizer_name_or_path) / cls.TOKENIZER_COMPAT / cls.CHAT_TEMPLATE_FILE
            if local_template.is_file():
                return local_template

            try:
                from huggingface_hub import hf_hub_download

                template = hf_hub_download(tokenizer_name_or_path, f"{cls.TOKENIZER_COMPAT}/{cls.CHAT_TEMPLATE_FILE}")
            except Exception:
                return None

            return Path(template)

        model_types = (cls.MODEL_TYPE, cls.TEXT_MODEL_TYPE)
        for model_type in model_types:
            chat_registry._MODEL_TYPE_TO_CHAT_TEMPLATE_FALLBACK[model_type] = resolve_chat_template
        qwen_triton_warmup._QWEN_MODEL_TYPES = qwen_triton_warmup._QWEN_MODEL_TYPES | frozenset(model_types)

    @classmethod
    def install_dflash_capture(cls) -> None:
        """Capture the DFlash2 draft's taps in vLLM's Qwen4Exp forward: the attention block's input of each target
        layer the draft names."""
        import vllm.envs as envs
        from vllm.distributed import get_pp_group
        from vllm.forward_context import get_forward_context, is_forward_context_available
        from vllm.models.qwen4_exp.nvidia import model as qwen4_model
        from vllm.sequence import IntermediateTensors

        sp_all_gather = qwen4_model.sp_all_gather
        sp_padding_mask = qwen4_model.sp_padding_mask
        sp_reduce_scatter = qwen4_model.sp_reduce_scatter
        sp_shard = qwen4_model.sp_shard
        qsa_layer_types = qwen4_model._QSA_LAYER_TYPES

        exp_layer_cls = qwen4_model.Qwen4ExpDecoderLayer
        exp_model_cls = qwen4_model.Qwen4ExpModel
        exp_causal_cls = qwen4_model.Qwen4ExpForCausalLM
        exp_vl_cls = qwen4_model.Qwen4ExpForConditionalGeneration

        vllm_init = exp_model_cls.__init__

        def init_with_aux(self: Any, *args: Any, **kwargs: Any) -> None:
            vllm_init(self, *args, **kwargs)
            self.aux_hidden_state_layers: tuple[int, ...] = ()

        # vLLM's Qwen4ExpDecoderLayer.forward, with the attention block's input appended to aux_sink
        def layer_forward_with_aux(
            self: Any,
            hidden_states: torch.Tensor,
            prev_block_output: torch.Tensor | None,
            prev_injection: torch.Tensor | None,
            positions: torch.Tensor,
            *,
            input_ids: torch.Tensor | None,
            query_start_loc: torch.Tensor | None,
            ngram_context: torch.Tensor | None,
            aux_sink: list[torch.Tensor] | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            if prev_block_output is None:
                assert prev_injection is None

            attn_hc = self.attn_hyper_connection
            if self.ple is not None:
                if prev_block_output is not None:
                    hidden_states = attn_hc.combine(hidden_states, prev_block_output, prev_injection)
                    prev_block_output = prev_injection = None
                if input_ids is None or query_start_loc is None or ngram_context is None:
                    raise RuntimeError("PLE inputs were not prepared")
                hidden_states = self.ple(hidden_states, input_ids, query_start_loc, ngram_context)

            if prev_block_output is not None:
                hidden_states, block_input, injection = attn_hc.combine_and_mix(
                    hidden_states, prev_block_output, prev_injection
                )
            else:
                hidden_states, block_input, injection = attn_hc.mix(hidden_states)
            if aux_sink is not None:
                aux_sink.append(block_input)

            if self.use_hc_sequence_parallel:
                block_input = sp_all_gather(block_input)[: positions.shape[-1]]
            if self.layer_type == "linear_attention":
                attn_out = self.linear_attn(hidden_states=block_input)
            elif self.layer_type in qsa_layer_types:
                attn_out = self.self_attn(hidden_states=block_input, positions=positions)
            else:
                raise ValueError(f"Invalid layer_type {self.layer_type}")

            mlp_hc = self.mlp_hyper_connection
            if self.use_hc_sequence_parallel:
                attn_out = sp_reduce_scatter(attn_out)
            hidden_states, block_input, injection = mlp_hc.combine_and_mix(hidden_states, attn_out, injection)

            if self.use_sequence_parallel:
                mlp_out = self.mlp(block_input, already_sequence_parallel=True)
            else:
                if self.use_hc_sequence_parallel:
                    block_input = sp_all_gather(block_input)[: positions.shape[-1]]
                mlp_out = self.mlp(block_input)
                if self.use_hc_sequence_parallel:
                    is_final_all_reduce_skipped = self.mlp.experts.moe_config.skip_final_all_reduce
                    mlp_out = sp_reduce_scatter(mlp_out) if is_final_all_reduce_skipped else sp_shard(mlp_out)

            return hidden_states, mlp_out, injection

        # vLLM's Qwen4ExpModel.forward, returning the layers' captured inputs beside the hidden states
        def forward_with_aux(
            self: Any,
            input_ids: torch.Tensor | None,
            positions: torch.Tensor,
            intermediate_tensors: IntermediateTensors | None = None,
            inputs_embeds: torch.Tensor | None = None,
            query_start_loc: torch.Tensor | None = None,
            ngram_context: torch.Tensor | None = None,
            deepstack_input_embeds: IntermediateTensors | None = None,
        ) -> Any:
            if get_pp_group().is_first_rank:
                if inputs_embeds is not None:
                    hidden_states = inputs_embeds
                else:
                    if input_ids is None:
                        raise ValueError("input_ids or inputs_embeds is required")
                    hidden_states = self.embed_input_ids(input_ids)
                if self.use_hc_sequence_parallel:
                    if self.use_sequence_parallel and envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
                        forward_context = get_forward_context()
                        forward_context.is_padding = sp_padding_mask(forward_context.is_padding, hidden_states)
                    hidden_states = sp_shard(hidden_states)
                hidden_states = torch.cat([hidden_states] * self.config.hc_count, dim=-1)
            else:
                if intermediate_tensors is None:
                    raise ValueError("pipeline stage requires intermediate tensors")
                hidden_states = intermediate_tensors["hidden_states"]

            full_num_tokens = positions.shape[-1]
            block_output = None
            injection = None
            last_layer = None
            aux_hidden_states: list[torch.Tensor] = []
            aux_layers = self.aux_hidden_state_layers

            if self.start_layer < self.end_layer:
                self._start_layer_ple_prefetch(self.layers[self.start_layer], input_ids, query_start_loc, ngram_context)
            for layer_idx, layer in islice(enumerate(self.layers), self.start_layer, self.end_layer):
                last_layer = layer
                if layer_idx + 1 < self.end_layer:
                    self._start_layer_ple_prefetch(
                        self.layers[layer_idx + 1], input_ids, query_start_loc, ngram_context
                    )
                hidden_states, block_output, injection = layer(
                    hidden_states=hidden_states,
                    prev_block_output=block_output,
                    prev_injection=injection,
                    positions=positions,
                    input_ids=input_ids,
                    query_start_loc=query_start_loc,
                    ngram_context=ngram_context,
                    aux_sink=aux_hidden_states if layer_idx in aux_layers else None,
                )
                if deepstack_input_embeds is not None and layer_idx < len(deepstack_input_embeds):
                    deepstack_embed = deepstack_input_embeds[f"deepstack_input_embeds_{layer_idx}"]
                    if self.use_hc_sequence_parallel:
                        deepstack_embed = sp_shard(deepstack_embed)
                    deepstack_embed = (
                        deepstack_embed.unsqueeze(-2)
                        .expand(*deepstack_embed.shape[:-1], self.config.hc_count, self.config.hidden_size)
                        .flatten(-2)
                    )
                    hidden_states = layer.mlp_hyper_connection.combine(hidden_states, block_output, injection)
                    block_output = None
                    injection = None
                    hidden_states = hidden_states + deepstack_embed

            if not get_pp_group().is_last_rank:
                if last_layer is not None and block_output is not None:
                    hidden_states = last_layer.mlp_hyper_connection.combine(hidden_states, block_output, injection)

                return IntermediateTensors({"hidden_states": hidden_states})

            final_mixer = self.hyper_connection_mixer
            assert final_mixer is not None
            multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(hidden_states, block_output, injection)
            if self.use_hc_sequence_parallel:
                if self._mtp_hidden_buffer is not None:
                    hidden_size = self.config.hidden_size
                    packed_hidden_states = torch.cat([sample_hidden_states, multi_hidden], dim=-1)
                    packed_hidden_states = sp_all_gather(packed_hidden_states)[:full_num_tokens]
                    sample_hidden_states, multi_hidden = packed_hidden_states.split(
                        [hidden_size, self.config.hc_count * hidden_size], dim=-1
                    )
                    sample_hidden_states = sample_hidden_states.contiguous()
                else:
                    sample_hidden_states = sp_all_gather(sample_hidden_states)[:full_num_tokens]
            if self._mtp_hidden_buffer is not None:
                num_tokens = multi_hidden.shape[0]
                self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)
            if aux_hidden_states:
                return sample_hidden_states, aux_hidden_states

            return sample_hidden_states

        def set_causal_aux_layers(self: Any, layers: tuple[int, ...]) -> None:
            self.model.aux_hidden_state_layers = layers

        def set_vl_aux_layers(self: Any, layers: tuple[int, ...]) -> None:
            self.language_model.set_aux_hidden_state_layers(layers)

        exp_layer_cls.forward = layer_forward_with_aux
        exp_model_cls.__init__ = init_with_aux
        exp_model_cls.forward = forward_with_aux
        exp_causal_cls.set_aux_hidden_state_layers = set_causal_aux_layers
        exp_vl_cls.set_aux_hidden_state_layers = set_vl_aux_layers

    @classmethod
    def use_compat_tokenizer(cls, model_config: Any) -> None:
        """Point a model config that tokenizes with its checkpoint at the checkpoint's fast tokenizer, if it has one."""
        if model_config.tokenizer != model_config.model or not isinstance(model_config.model, str):
            return

        compat_dir = Path(model_config.model) / cls.TOKENIZER_COMPAT
        if (compat_dir / cls.TOKENIZER_FILE).is_file():
            model_config.tokenizer = str(compat_dir)
