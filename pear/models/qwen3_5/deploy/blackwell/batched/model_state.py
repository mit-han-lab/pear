from pear.models.qwen3_5.deploy.blackwell.batched.gdn import Tp1ReplayState
from pear.models.qwen3_5.deploy.blackwell.batched.sampler import Tp1GreedyRejectionSampler, Tp1Sampler
from pear.models.qwen3_5.rollout.blackwell.gdn.replay import ReplayState
from pear.models.qwen3_5.rollout.blackwell.model_state import BlackwellRolloutModelState


class Tp1GreedyModelState(BlackwellRolloutModelState):
    """BlackwellRolloutModelState of a TP=1 deploy replica: uses pear_deploy_blackwell_tp1 samplers and replaySSM."""

    sampler_cls = Tp1Sampler
    rejection_sampler_cls = Tp1GreedyRejectionSampler

    def initialize_kv_cache(self, kv_cache_config, block_tables) -> None:
        super(BlackwellRolloutModelState, self).initialize_kv_cache(kv_cache_config, block_tables)
        num_speculative_tokens = self.vllm_config.num_speculative_tokens
        if num_speculative_tokens == 0:
            return
        if not self.prefix_caching:
            raise NotImplementedError("the Gated DeltaNet verify steps under replaySSM need prefix caching")

        forward_context = self.vllm_config.compilation_config.static_forward_context
        groups = [
            [forward_context[name] for name in kv_cache_config.kv_cache_groups[group_id].layer_names]
            for group_id in self._mamba_ctx.mamba_group_ids
        ]
        self.replay_state = ReplayState.instance = Tp1ReplayState(
            groups, self.max_num_reqs, 1 + num_speculative_tokens, self._mamba_ctx.block_size, self.device
        )

    def add_request(self, req_index, new_req_data) -> None:
        super(BlackwellRolloutModelState, self).add_request(req_index, new_req_data)
        if self.replay_state is not None:
            self.replay_state.replay[req_index].fill_(0)
