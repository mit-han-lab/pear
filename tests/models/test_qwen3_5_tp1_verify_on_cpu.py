from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import flashinfer.decode as flashinfer_decode
import numpy as np
import pytest
import torch
from vllm.v1.attention.backends import flashinfer as vllm_flashinfer
from vllm.v1.attention.backends.flashinfer import FlashInferDecodeKernel, FlashInferTrtllmAPIDecode
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

from pear.models.qwen3_5.deploy.blackwell.batched import attention as tp1_attention
from pear.models.qwen3_5.deploy.blackwell.batched.attention import (
    Tp1DecodeSplit,
    Tp1FlashInferImpl,
    Tp1VerifyAttention,
)
from pear.models.qwen3_5.deploy.blackwell.batched.model_state import Tp1GreedyModelState
from pear.models.qwen3_5.deploy.blackwell.batched.sampler import Tp1GreedyRejectionSampler, Tp1VerifyStatus
from pear.models.qwen3_5.rollout.blackwell.attention import VerifyAttention
from pear.models.qwen3_5.rollout.nonfinite_logits import NonfiniteLogits

DEVICE_SMS = 148  # the SMs FlashInfer counts on the device outside a decode launch
TRTLLM_GEN = FlashInferDecodeKernel.TRTLLM_GEN.value  # the decode backend the split budgets
DECODE_SMS = Tp1DecodeSplit.DECODE_SMS  # a single-token request's grid where a batch may leave SMs idle
DRAFTING_SMS = Tp1DecodeSplit.DRAFTING_DECODE_SMS  # and where every single-token batch fills the device
VERIFY_SMS = Tp1DecodeSplit.VERIFY_SMS  # a verify request's grid
BLOCK = Tp1DecodeSplit.MAX_QUERY_TOKENS  # a verify request's query tokens
STATUS_STEP = 7  # the step whose output takes the statuses
STATUSES = [0, 1, 0, 2, 4, 5]  # a request's: clean, NaN or +inf logits, no finite logit, metadata, two at once
UNLISTED_FAILURES = 3  # failed requests past the ones an error lists
CAPACITY = 64  # requests a replica runs at once
WORKSPACE = torch.empty(Tp1DecodeSplit.WORKSPACE_BYTES, device="meta", dtype=torch.uint8)  # FlashInfer's scratch
HEADS = 6  # query heads of the target's one KV head
KV_HEADS = 4  # the target's KV heads
LAYER_KV_HEADS = 12  # KV heads of a layer other than the target's
PAGE = 64  # tokens of a cache page
MAX_MODEL_LEN = 260096  # a session's context, which fills every CTA of a request's grid


class Recorder:
    """A stand-in for a kernel or a shipped method: its calls recorded under a name, a fixed result returned."""

    def __init__(self, calls: list, name: str, result=None):
        self.calls, self.name, self.result = calls, name, result

    def __call__(self, *operands):
        self.calls.append((self.name, operands))

        return self.result


class VerifyStep:
    """A verify step of two requests as vLLM's V2 runner hands it to the TP=1 model state's rejection sampler: three
    logits rows a request, greedy sampling, and the verify operators replaced by recorders of their operands."""

    WIDTH = 3  # a request's logits rows: its last token's and its two drafts'
    VOCAB = 64  # the rows' width
    SLOTS = (1, 0)  # the requests' state slots

    def __init__(self, monkeypatch, dtype: torch.dtype = torch.float32):
        num_reqs, rows = len(self.SLOTS), len(self.SLOTS) * self.WIDTH
        self.req_ids = ["request-0", "request-1"]
        self.idx_mapping_np, self.idx_mapping = np.array(self.SLOTS), torch.tensor(self.SLOTS)
        self.logits = torch.zeros(rows, self.VOCAB, dtype=dtype)
        self.input_ids = torch.zeros(rows, dtype=torch.int32)
        self.positions, self.logits_indices = torch.arange(rows), torch.arange(rows)
        self.cu_num_logits = torch.arange(0, rows + 1, self.WIDTH, dtype=torch.int32)
        self.seq_lens = torch.full((num_reqs,), self.WIDTH, dtype=torch.int32)
        self.has_structured_output_reqs, self.draft_logits = False, None
        self.num_logprobs, self.num_logprob_token_ids = -1, 0  # vLLM's NO_LOGPROBS, and no requested token ids

        # vLLM's sampler as the runner builds it for requests that neither process nor log their logits
        sampler = object.__new__(Sampler)
        sampler.logprobs_mode, sampler.trace_replay_state = "processed_logprobs", None
        sampler.compute_nans = sampler.use_fp64_gumbel = sampler.return_sampling_mask = False
        sampler.needs_logits_processing = np.zeros(num_reqs, dtype=bool)
        sampler.may_mask_logits = np.zeros(num_reqs, dtype=bool)
        sampler.req_states = SimpleNamespace(prefill_len=SimpleNamespace(gpu=torch.zeros(num_reqs, dtype=torch.int32)))
        sampler.sampling_states = SimpleNamespace(
            temperature=SimpleNamespace(np=np.zeros(num_reqs, dtype=np.float32), gpu=torch.zeros(num_reqs)),
            seeds=SimpleNamespace(gpu=torch.arange(num_reqs)),
            max_num_logprobs=lambda slots: self.num_logprobs,
        )
        sampler.logprob_token_ids_state = SimpleNamespace(max_num_token_ids=lambda slots: self.num_logprob_token_ids)
        # vLLM's speculative config of greedy drafts verified by its lossless rule
        spec = SimpleNamespace(num_speculative_tokens=self.WIDTH - 1, enable_adaptive_verification=False)
        spec.rejection_sample_method, spec.draft_sample_method = "standard", "greedy"
        spec.fly_entropy_threshold = spec.fly_entropy_top_k = 0
        state = object.__new__(Tp1GreedyModelState)
        state.vllm_config, state.device = SimpleNamespace(speculative_config=spec), torch.device("cpu")
        self.sampler, self.verifier = state.custom_sampler(sampler)

        self.calls = []
        counts, rejected, status = (torch.zeros(num_reqs, dtype=torch.int32) for _ in range(3))
        self.outputs = (torch.zeros(num_reqs, self.WIDTH, dtype=torch.int64), counts, rejected, status)
        for name in ("verify_tp1_greedy", "verify_tp1_sample"):
            operator = Recorder(self.calls, name, self.outputs)
            monkeypatch.setattr(torch.ops.pear_deploy_blackwell_tp1, name, operator, raising=False)
        NonfiniteLogits.take()  # statuses an earlier test left queued


class HostStatuses:
    """The verify operators' statuses of a step's requests, as the step's output holds them on the host."""

    @staticmethod
    def report(statuses: list[int], req_ids: list[str]) -> Tp1VerifyStatus:
        """The statuses' report, queued as the rejection sampler queues it and copied to the host."""
        NonfiniteLogits.take()  # statuses an earlier test left queued
        counts = torch.tensor(statuses, dtype=torch.int32)
        Tp1VerifyStatus.report(Tp1GreedyRejectionSampler.STATUS_KERNEL, counts, req_ids)
        (report,) = NonfiniteLogits.take()
        report.copy_to_host()

        return report


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("temperature", [0.0, 0.6])
def test_a_step_takes_the_greedy_or_the_sampling_operator_and_queues_its_request_status(
    monkeypatch, dtype, temperature
):
    step = VerifyStep(monkeypatch, dtype)
    states = step.sampler.sampling_states
    states.temperature.np[-1] = temperature

    output = step.verifier(step.logits, step)

    # every request greedy: the argmax operator; one at a temperature: every request's temperature and seed too,
    # after the step's tensors in the operators' schema order
    assert type(step.verifier) is Tp1GreedyRejectionSampler
    ((name, operands),) = step.calls
    want_operands = (step.logits, step.input_ids, step.positions, step.logits_indices, step.cu_num_logits)
    want_operands += (step.idx_mapping, step.seq_lens, step.sampler.req_states.prefill_len.gpu)
    want_operands += (states.temperature.gpu, states.seeds.gpu) if temperature else ()
    assert name == ("verify_tp1_sample" if temperature else "verify_tp1_greedy")
    assert [id(operand) for operand in operands[:-1]] == [id(operand) for operand in want_operands]
    assert operands[-1] == step.WIDTH
    sampled, counts, rejected, status = step.outputs
    assert output.sampled_token_ids is sampled and output.logprobs_tensors is None and output.num_nans is None
    assert output.num_sampled is counts and output.num_rejected is rejected
    (report,) = NonfiniteLogits.take()
    assert type(report) is Tp1VerifyStatus and report.counts is status and report.req_ids == step.req_ids
    assert report.kernel == Tp1GreedyRejectionSampler.STATUS_KERNEL


@pytest.mark.parametrize(
    "owner, attribute, value",
    [
        ("sampler", "may_mask_logits", np.ones(len(VerifyStep.SLOTS), dtype=bool)),  # a logits processor
        ("sampler", "compute_nans", True),
        ("step", "has_structured_output_reqs", True),
        ("step", "num_logprobs", 0),
        ("step", "num_logprob_token_ids", 1),
        ("step", "draft_logits", object()),
        ("step", "logits", torch.zeros(2 * VerifyStep.WIDTH, VerifyStep.VOCAB, dtype=torch.float16)),
        ("step", "logits", torch.zeros(2 * VerifyStep.WIDTH, 2 * VerifyStep.VOCAB)[:, ::2]),  # strided rows
        ("verifier", "synthetic_conditional_rates", torch.ones(1)),
        ("verifier", "is_served", False),
        ("verifier", "num_speculative_steps", Tp1GreedyRejectionSampler.MAX_WIDTH),  # a row more than the width
    ],
)
def test_a_step_the_operators_do_not_serve_stays_on_the_shipped_sampler(monkeypatch, owner, attribute, value):
    step = VerifyStep(monkeypatch)
    setattr({"step": step, "sampler": step.sampler, "verifier": step.verifier}[owner], attribute, value)
    shipped_output = object()
    shipped_sampler = Recorder(step.calls, "shipped", shipped_output)
    monkeypatch.setattr(RejectionSampler, "__call__", lambda sampler, *args: shipped_sampler(*args))

    assert step.verifier(step.logits, step, step.draft_logits) is shipped_output
    assert step.calls == [("shipped", (step.logits, step, step.draft_logits))]


def test_a_step_raises_on_its_failed_requests_with_each_one_s_status():
    req_ids = [f"request-{index}" for index in range(len(STATUSES))]
    report = HostStatuses.report(STATUSES, req_ids)

    with pytest.raises(RuntimeError) as error:
        report.raise_if_any(STATUS_STEP)
    failures = [(request, status) for request, status in zip(req_ids, STATUSES) if status]
    assert str(error.value) == (
        f"step {STATUS_STEP} TP1 verify request status {failures} (1 nonfinite, 2 empty, 4 metadata)"
    )

    # a clean step passes
    report.host_counts.zero_()
    report.raise_if_any(STATUS_STEP)


def test_a_step_s_error_counts_the_failed_requests_it_does_not_list():
    num_listed = Tp1VerifyStatus.LISTED_ROWS
    req_ids = [f"request-{index}" for index in range(1 + num_listed + UNLISTED_FAILURES)]
    report = HostStatuses.report([0, *[1] * (num_listed + UNLISTED_FAILURES)], req_ids)

    with pytest.raises(RuntimeError) as error:
        report.raise_if_any(STATUS_STEP)

    # the first failed requests by name, then how many more failed
    listed = [(request, 1) for request in req_ids[1 : 1 + num_listed]]
    assert str(error.value) == (
        f"step {STATUS_STEP} TP1 verify request status {listed}; and {UNLISTED_FAILURES} more "
        "(1 nonfinite, 2 empty, 4 metadata)"
    )


@pytest.mark.parametrize("decode_sms", [DRAFTING_SMS, DECODE_SMS])
def test_a_batch_invariant_request_keeps_its_share_in_any_batch(monkeypatch, decode_sms):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    split = Tp1DecodeSplit(lambda: None, lambda device: DEVICE_SMS, CAPACITY, decode_sms)

    for requests in (1, CAPACITY):
        assert split.sm_count(requests, 1, WORKSPACE, None) == requests * decode_sms
        assert split.sm_count(requests, BLOCK, WORKSPACE, None) == requests * VERIFY_SMS
    # a workspace or a query block past the budget leaves vLLM's one CTA a request
    assert split.sm_count(CAPACITY, BLOCK, WORKSPACE[1:], None) == CAPACITY
    assert split.sm_count(CAPACITY, BLOCK + 1, WORKSPACE, None) == CAPACITY
    # three semaphores a request of the capacity cap the share of the smallest batch too
    counter = torch.empty(3 * CAPACITY, device="meta", dtype=torch.int32)
    assert [split.sm_count(requests, 1, WORKSPACE, counter) for requests in (1, CAPACITY)] == [3, 192]


def test_a_served_small_batch_spreads_over_the_device_within_flashinfers_semaphores(monkeypatch):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    split = Tp1DecodeSplit(lambda: None, lambda device: DEVICE_SMS, CAPACITY, DECODE_SMS)

    assert [split.sm_count(1, query_len, WORKSPACE, None) for query_len in (1, BLOCK)] == [DEVICE_SMS] * 2
    assert split.sm_count(3, BLOCK, WORKSPACE, None) == 3 * (DEVICE_SMS // 3)
    full_batch = [split.sm_count(CAPACITY, query_len, WORKSPACE, None) for query_len in (1, BLOCK)]
    assert full_batch == [CAPACITY * DECODE_SMS, CAPACITY * VERIFY_SMS]
    # forty semaphores, fewer than the device's SMs, bound the grid of every batch
    counter = torch.empty(40, device="meta", dtype=torch.int32)
    assert [split.sm_count(requests, 1, WORKSPACE, counter) for requests in (1, 2, 4)] == [40] * 3
    assert split.sm_count(CAPACITY, 1, WORKSPACE, counter) == CAPACITY


def test_the_budget_replaces_flashinfers_sm_count_inside_the_callers_launch_alone(monkeypatch):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    lengths = torch.empty(3, device="meta")
    failures = []

    def decode(seq_lens, workspace_buffer, backend, q_len_per_req=None, max_q_len=None):
        with ThreadPoolExecutor(max_workers=1) as executor:
            other_thread = executor.submit(flashinfer_decode.get_device_sm_count, seq_lens.device)
        if failures:
            raise ValueError(failures[0])

        return flashinfer_decode.get_device_sm_count(seq_lens.device), other_thread.result()

    monkeypatch.setattr(vllm_flashinfer, "trtllm_batch_decode_with_kv_cache", decode)
    monkeypatch.setattr(flashinfer_decode, "get_device_sm_count", lambda device: DEVICE_SMS)
    launch = Tp1DecodeSplit.install(CAPACITY, DECODE_SMS)
    assert vllm_flashinfer.trtllm_batch_decode_with_kv_cache is launch

    # a uniform call by position and a packed one by keyword, each alone in its thread with its budget
    assert launch(lengths, WORKSPACE, TRTLLM_GEN, 1) == (3 * DECODE_SMS, DEVICE_SMS)
    packed = {"seq_lens": lengths[:1], "workspace_buffer": WORKSPACE, "backend": TRTLLM_GEN}
    assert launch(**packed, q_len_per_req=None, max_q_len=BLOCK) == (VERIFY_SMS, DEVICE_SMS)
    # another decode backend launches on the physical count, as every caller does after a failed launch
    assert launch(lengths, WORKSPACE, FlashInferDecodeKernel.XQA.value, 1) == (DEVICE_SMS, DEVICE_SMS)
    failures.append("decode failed")
    with pytest.raises(ValueError, match="decode failed"):
        launch(lengths, WORKSPACE, TRTLLM_GEN, 1)
    assert flashinfer_decode.get_device_sm_count(lengths.device) == DEVICE_SMS
    # the next engine's install keeps the one launcher and takes that engine's budget
    failures.clear()
    assert Tp1DecodeSplit.install(CAPACITY, DRAFTING_SMS) is launch
    assert launch(lengths, WORKSPACE, TRTLLM_GEN, 1)[0] == 3 * DRAFTING_SMS


@pytest.mark.parametrize(
    "max_model_len, pieces",
    [
        (Tp1VerifyAttention.TOKENS_PER_UNIT, 1),  # one unit of context: a piece a KV head of the layer it runs
        (Tp1VerifyAttention.TOKENS_PER_UNIT + 1, 2),
        (MAX_MODEL_LEN, Tp1VerifyAttention.CTAS_PER_HEAD),
    ],
)
def test_the_process_s_verifier_gives_a_request_the_ctas_its_context_fills(monkeypatch, max_model_len, pieces):
    calls = []
    monkeypatch.setattr(
        torch.ops.pear_deploy_blackwell_tp1, "verify_attention", Recorder(calls, "verify"), raising=False
    )
    monkeypatch.setattr(VerifyAttention, "instance", None)
    device, workspace_shape = torch.device("cpu"), (2 * BLOCK, HEADS)

    Tp1VerifyAttention.create(device, KV_HEADS, max_model_len, workspace_shape)
    verifier = VerifyAttention.instance
    Tp1VerifyAttention.create(device, KV_HEADS, max_model_len, None)  # the process keeps its first verifier
    cache = torch.empty(1, LAYER_KV_HEADS, PAGE, 2 * VerifyAttention.HEAD_SIZE, dtype=torch.bfloat16)
    verifier.run("query", "key", "value", "slots", cache, "tables", "lengths", 3, BLOCK, 0.5, "output")

    # the fused verifier's fp32 partial heads, and the kernel on a grid a request without partial buffers
    assert type(verifier) is Tp1VerifyAttention and VerifyAttention.instance is verifier
    slots = (Tp1VerifyAttention.SPLITS, VerifyAttention.HEAD_SIZE + Tp1VerifyAttention.STATS)
    assert verifier.partials.shape == (*workspace_shape, *slots) and verifier.partials.dtype == torch.float32
    ctas = pieces * KV_HEADS if pieces > 1 else cache.size(1)
    operands = ("query", "key", "value", "slots", cache, "tables", "lengths", "output")
    assert calls == [("verify", (*operands, None, None, 3, BLOCK, 0.5, ctas, True))]
    assert Tp1VerifyAttention(device, KV_HEADS, max_model_len, None).partials is None


@pytest.mark.parametrize("case", ["bf16", "fp8", "draft", "partial_block", "mask", "window", "quantized_output"])
def test_only_the_targets_eight_row_blocks_on_a_bf16_cache_take_the_page_verifier(monkeypatch, case):
    width, rows = VerifyAttention.HEAD_SIZE, Tp1FlashInferImpl.VERIFY_ROWS
    query_len = rows - 1 if case == "partial_block" else rows
    query = torch.empty(rows + 1, HEADS, width, dtype=torch.bfloat16)
    key = torch.empty(rows + 1, 1, width, dtype=torch.bfloat16)
    output = torch.empty_like(query)
    cache = torch.empty(1, 1, PAGE, 2 * width, dtype=torch.uint8 if case == "fp8" else torch.bfloat16)
    slots, scale = torch.arange(rows + 1), torch.ones(1)
    layer = SimpleNamespace(is_draft_layer=case == "draft", layer_name="attention", _k_scale=scale, _v_scale=scale)
    table = torch.zeros(2, 1, dtype=torch.int32)
    lengths = torch.tensor([query_len, 0], dtype=torch.int32)
    mask = slots if case == "mask" else None
    decode = FlashInferTrtllmAPIDecode(FlashInferDecodeKernel.TRTLLM_GEN, table, lengths, PAGE, query_len)
    decode.mask = mask
    md = SimpleNamespace(decode=decode, prefill=None, causal=True, num_decodes=1, num_decode_tokens=query_len)
    impl = Tp1FlashInferImpl.__new__(Tp1FlashInferImpl)
    impl.__dict__.update(num_heads=HEADS, num_kv_heads=1, head_size=width, scale=width**-0.5)
    impl.__dict__.update(kv_sharing_target_layer_name=None, dcp_world_size=1, sinks=None, o_sf_scale=None)
    impl.cache_dtype = "fp8" if case == "fp8" else "auto"
    impl.window_left = PAGE if case == "window" else -1
    calls, shipped_output, vllm_output = [], object(), object()
    for name in ("target_cache_store", "verify_attn_tp1"):
        monkeypatch.setattr(torch.ops.pear_deploy_blackwell_tp1, name, Recorder(calls, name), raising=False)
    forward_context = SimpleNamespace(slot_mapping={"attention": slots})
    monkeypatch.setattr(tp1_attention, "get_forward_context", lambda: forward_context)
    monkeypatch.setattr(VerifyAttention, "instance", None)
    # the shipped verify kernel takes a plain BF16 cache alone: an FP8 cache runs its own check
    if case != "fp8":
        monkeypatch.setattr(impl, "attend_verify", Recorder(calls, "shipped", shipped_output))
    monkeypatch.setattr(impl, "eligible", lambda *args: False)
    monkeypatch.setattr(tp1_attention.FlashInferImpl, "forward", Recorder(calls, "vllm", vllm_output))
    output_block_scale = scale if case == "quantized_output" else None

    result = impl.forward(layer, query, key, key, cache, md, output, output_block_scale=output_block_scale)

    names = [name for name, _ in calls]
    if case == "bf16":
        # the block's keys and values into its page, then its live rows verified from the page without scratch
        assert result is output and names == ["target_cache_store", "verify_attn_tp1"]
        stored_keys, _, pages, stored_slots, *_ = calls[0][1]
        assert stored_keys.shape[0] == stored_slots.numel() == rows and pages is cache
        queries, pages, table, lengths, values, partials, _ = calls[1][1]
        assert queries.shape == values.shape == (rows, HEADS, width) and values.data_ptr() == output.data_ptr()
        assert pages is cache and table is decode.block_tables and lengths.tolist() == [rows] and partials is None
    elif case in ("fp8", "mask", "window"):
        # the target writer stores every row at the layer's scales, then vLLM's TRT-LLM decode attends
        assert result is vllm_output and names == ["target_cache_store", "vllm"]
        assert [id(operand) for operand in calls[0][1]] == [id(o) for o in (key, key, cache, slots, scale, scale)]
    else:
        assert result is shipped_output and names == ["shipped"]
