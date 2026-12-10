import pytest
import torch
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

from pear.models.qwen3_5.deploy.blackwell.batched.attention import Tp1FlashInferImpl, Tp1VerifyAttention
from pear.models.qwen3_5.deploy.blackwell.batched.extension import BlackwellTp1Extension
from pear.models.qwen3_5.deploy.blackwell.batched.gpu_backend import BlackwellTp1DeployGpuBackend
from pear.models.qwen3_5.deploy.blackwell.batched.sampler import Tp1GreedyRejectionSampler, Tp1VerifyStatus
from pear.models.qwen3_5.rollout.blackwell.attention import VerifyAttention
from pear.models.qwen3_5.rollout.nonfinite_logits import NonfiniteLogits

# the GPU backend's own tests run on the GPUs that select it
pytestmark = pytest.mark.skipif(
    not BlackwellTp1DeployGpuBackend.supports_compute_capability(current_platform.get_device_capability()),
    reason="BlackwellTp1DeployGpuBackend's kernels",
)

DEVICE = "cuda"
VOCAB = Tp1GreedyRejectionSampler.MAX_VOCABULARY  # Qwen3.5's vocabulary: the verify rows' width
ROWS = Tp1FlashInferImpl.VERIFY_ROWS  # a verify request's rows: its last token's and seven drafts'
WIDTH = VerifyAttention.HEAD_SIZE  # channels of a target head
PAGE = VerifyAttention.PAGE  # tokens of a KV cache page
MAX_REQUESTS = 128  # request-state slots, at least
FP8 = torch.float8_e4m3fn  # the E4M3 pages and queries
# a BF16 or E4M3 cache under BF16 queries, and an E4M3 cache under E4M3 queries
CACHE_AND_QUERY_DTYPES = [(torch.bfloat16, torch.bfloat16), (FP8, torch.bfloat16), (FP8, FP8)]
OPS = torch.ops.pear_deploy_blackwell_tp1  # the extension's operators
GROUP = 3  # query heads sharing one KV head
HEADS = 6  # query heads of the target's one KV head
SPLITS = Tp1VerifyAttention.SPLITS  # workspace slots a head
STATS = Tp1VerifyAttention.STATS  # the softmax peak and mass after each partial value vector
SPLIT_LENGTH = 1024  # the longest context one direct tile attends: longer ones merge splits
RELATIVE_ERROR = 0.006  # BF16 probability and output rounding relative to dense attention
REQUESTS = 64  # requests of a step compared with vLLM's
DRAWS = 8192  # requests of a statistical step: one draw of the first row each
SIGMAS = 7  # binomial deviations a frequency may miss its expectation by
SUPPORT = (11, 4099, 9220)  # the statistical rows' finite logits, in three chunks: the first one is the draft
PROBABILITIES = (0.5, 0.3, 0.2)  # the target's probabilities of those tokens at temperature 1
SUPPORT_VOCAB = 9221  # the statistical rows' width: a partial final chunk


class VerifyBatch:
    """A verify step's input batch as vLLM's V2 runner hands it to the rejection sampler: requests of k + 1 logit rows
    (the last token's and the drafts'), random logits whose greedy drafts the target takes to a random degree."""

    def __init__(self, num_reqs: int, k: int, generator: torch.Generator, dtype: torch.dtype, vocab: int = VOCAB):
        rows = k + 1
        self.k, self.num_logits = k, num_reqs * rows
        logits = torch.randn(self.num_logits, vocab, generator=generator, device=DEVICE) * 2
        # each row's draft (the next row's input) between unlikely and almost certain under the target
        drafts = torch.randint(0, vocab, (num_reqs, rows), generator=generator, device=DEVICE)
        boost = torch.rand(num_reqs, rows, generator=generator, device=DEVICE) * 14 + 6
        row_index = torch.arange(self.num_logits, device=DEVICE)
        logits[row_index[:-1], drafts.flatten()[1:]] += boost.flatten()[:-1]
        self.logits = logits.to(dtype)

        slots = max(MAX_REQUESTS, num_reqs)
        self.req_ids = [f"request-{request}" for request in range(num_reqs)]
        self.idx_mapping = torch.randperm(slots, generator=generator, device=DEVICE)[:num_reqs]
        self.expanded_idx_mapping = self.idx_mapping.repeat_interleave(rows)
        self.expanded_local_pos = torch.arange(rows, dtype=torch.int32, device=DEVICE).repeat(num_reqs)
        self.cu_num_logits = torch.arange(0, self.num_logits + 1, rows, dtype=torch.int32, device=DEVICE)
        starts = torch.randint(1000, 100000, (num_reqs,), generator=generator, device=DEVICE)
        self.positions = (starts.repeat_interleave(rows) + self.expanded_local_pos).long()
        self.logits_indices = torch.arange(self.num_logits, dtype=torch.int64, device=DEVICE)
        self.input_ids = drafts.flatten().int()
        self.seq_lens = (starts + rows).int()
        self.prefill_len = torch.zeros(slots, dtype=torch.int32, device=DEVICE)
        self.prefill_len[self.idx_mapping] = (starts - 10).int()
        self.temperature = torch.zeros(slots, device=DEVICE)
        self.seeds = torch.randint(-(2**62), 2**62, (slots,), generator=generator, device=DEVICE)

    def kernel(self, operator: str) -> tuple[torch.Tensor, ...]:
        """The TP=1 verify operator's sampled tokens, kept and rejected counts and status of each request."""
        step = (self.logits, self.input_ids, self.positions, self.logits_indices, self.cu_num_logits)
        step += (self.idx_mapping, self.seq_lens, self.prefill_len)
        if operator == "greedy":
            return OPS.verify_tp1_greedy(*step, self.k + 1)

        return OPS.verify_tp1_sample(*step, self.temperature, self.seeds, self.k + 1)

    def vllm(self) -> tuple[torch.Tensor, ...]:
        """vLLM's rejection sampler on the same batch: sampled tokens, kept and rejected counts."""
        draft_sampled, pos = gather_draft_sampled(
            self.input_ids,
            self.positions,
            self.logits_indices,
            self.expanded_idx_mapping,
            self.expanded_local_pos,
            self.prefill_len,
        )
        sampled, num_sampled = rejection_sample(
            self.logits.float(),
            None,
            draft_sampled,
            self.cu_num_logits,
            pos,
            self.idx_mapping,
            self.expanded_idx_mapping,
            self.expanded_local_pos,
            self.temperature,
            self.seeds,
            self.k,
            None,
        )
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            num_sampled, self.seq_lens, self.cu_num_logits, self.idx_mapping, self.prefill_len
        )

        return sampled.long(), num_sampled.int(), num_rejected.int()


class DrawFrequencies:
    """The outcomes of a step's draws against the probabilities they are drawn at."""

    @staticmethod
    def check(draws: torch.Tensor, probabilities: torch.Tensor) -> None:
        """Assert that each outcome's count among the draws is within SIGMAS binomial deviations of its expectation."""
        counts = torch.bincount(draws, minlength=probabilities.numel()).double()
        deviations = (draws.numel() * probabilities * (1 - probabilities)).sqrt()

        assert ((counts - draws.numel() * probabilities).abs() < SIGMAS * deviations + 1).all(), counts


@pytest.fixture(scope="module", autouse=True)
def extension():
    BlackwellTp1Extension.load()


@pytest.mark.parametrize("has_padding", [False, True])
@pytest.mark.parametrize("cache_dtype, query_dtype", CACHE_AND_QUERY_DTYPES)
def test_each_query_head_selects_its_own_token_s_value(cache_dtype, query_dtype, has_padding):
    num_keys = ROWS * GROUP
    key_ids = torch.arange(num_keys, device=DEVICE)
    channels = WIDTH - 1 - key_ids * (WIDTH // num_keys)
    query_rows = torch.zeros(num_keys, WIDTH, device=DEVICE, dtype=torch.bfloat16)
    query_rows[key_ids, channels] = 1
    # queries a channel into their rows' storage
    storage = torch.full((ROWS, GROUP, WIDTH + has_padding), torch.nan, device=DEVICE, dtype=torch.bfloat16)
    query = storage.to(query_dtype)[..., int(has_padding) :]
    query.copy_(query_rows.view_as(query))
    # one dominant score a query copies its token's one-hot value into the output
    cache = torch.zeros(2, 1, PAGE, 2 * WIDTH, dtype=torch.bfloat16, device=DEVICE)
    cache[0, 0, key_ids, channels] = WIDTH
    cache[0, 0, key_ids, WIDTH + key_ids] = 1
    table = torch.arange(cache.size(0), device=DEVICE, dtype=torch.int32)[None, :]
    lengths = torch.tensor([PAGE + ROWS], dtype=torch.int32, device=DEVICE)
    output = torch.empty_like(query_rows).view_as(query)
    partials = torch.empty(ROWS, GROUP, SPLITS, WIDTH + STATS, device=DEVICE)

    OPS.verify_attn_tp1(query, cache.to(cache_dtype), table, lengths, output, partials, 1.0)

    want_output = torch.zeros_like(query_rows)
    want_output[key_ids, key_ids] = 1
    assert torch.equal(output, want_output.view_as(output))


@pytest.mark.parametrize("cache_dtype, query_dtype", CACHE_AND_QUERY_DTYPES)
def test_a_stored_block_replays_dense_fp64_attention_over_decode_and_verify_pages(cache_dtype, query_dtype):
    # one graph over a short direct tile, complete prefix tiles and a partial final split
    capacity = SPLIT_LENGTH + PAGE
    generator = torch.Generator(DEVICE).manual_seed(0)
    query = torch.randn(ROWS, HEADS, WIDTH, generator=generator, device=DEVICE).to(query_dtype)
    key, value = torch.randn(2, ROWS, 1, WIDTH, generator=generator, device=DEVICE).bfloat16()
    history = torch.randn(capacity, 2 * WIDTH, generator=generator, device=DEVICE).to(cache_dtype)
    pages = history.clone().view(-1, 1, PAGE, 2 * WIDTH)
    output = query.new_empty(query.shape, dtype=torch.bfloat16)
    table = torch.arange(pages.size(0), device=DEVICE, dtype=torch.int32)[None, :]
    lengths = torch.full((1,), ROWS, device=DEVICE, dtype=torch.int32)
    slots = torch.arange(ROWS, device=DEVICE)
    scales = torch.ones(3, device=DEVICE).unbind()
    # an E4M3 operand's static scale, on the device: BF16 queries and pages take none
    query_scale = scales[0] if query_dtype == FP8 else None
    page_scales = scales[1:] if cache_dtype == FP8 else (None, None)
    scale = WIDTH**-0.5
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        stored_pages = pages.view(torch.uint8) if cache_dtype == FP8 else pages
        OPS.target_cache_store(key, value, stored_pages, slots, *scales[1:])
        OPS.verify_attn_tp1(query, pages, table, lengths, output, None, scale, query_scale, *page_scales)

    for length, gains in ((ROWS, (2.0, 0.5, 0.25)), (SPLIT_LENGTH + ROWS // 2, (0.5, 1.5, 2.5))):
        for scalar, gain in zip(scales, gains, strict=True):
            scalar.fill_(gain)
        lengths.fill_(length)
        slots.copy_(torch.arange(length - ROWS, length, device=DEVICE))
        pages.view_as(history).copy_(history)
        graph.replay()

        # the block's keys and values in the cache's encoding at its slots, behind the history
        query_gain, key_gain, value_gain = (gains[0] if query_dtype == FP8 else 1.0, *gains[1:])
        if cache_dtype != FP8:
            key_gain = value_gain = 1.0
        want_rows = torch.cat((key[:, 0].float() / key_gain, value[:, 0].float() / value_gain), dim=-1)
        want_rows = want_rows.to(cache_dtype)
        stored_rows = pages.view_as(history)[length - ROWS : length]
        assert torch.equal(stored_rows.view(torch.uint8), want_rows.view(torch.uint8))
        # dense causal attention over the decoded pages in fp64
        decoded = torch.cat((history[: length - ROWS].float(), want_rows.float())).double()
        keys, values = decoded.split(WIDTH, dim=-1)
        logits = query.float().double() @ (keys * key_gain).T * (scale * query_gain)
        logits.masked_fill_(torch.arange(length, device=DEVICE) > slots[:, None, None], -torch.inf)
        want_output = logits.softmax(-1) @ (values * value_gain)
        error = (output.double() - want_output).norm(dim=-1) / want_output.norm(dim=-1)
        assert error.max() <= RELATIVE_ERROR


@pytest.mark.parametrize("operator", ["greedy", "sample"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_greedy_drafts_replay_vllm_s_acceptance_token_for_token(dtype, operator):
    generator = torch.Generator(DEVICE).manual_seed(1)
    batch = VerifyBatch(REQUESTS, ROWS - 1, generator, dtype)
    # a chunked prefill samples nothing, and drafts inside a request's prefill are placeholders it rejects
    batch.seq_lens[:4] = batch.prefill_len[batch.idx_mapping[:4]] - 1
    batch.prefill_len[batch.idx_mapping[4:8]] = batch.positions[4 * ROWS : 8 * ROWS : ROWS].int() + 2
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sampled, counts, rejected, status = batch.kernel(operator)

    for _ in range(2):
        step = VerifyBatch(REQUESTS, ROWS - 1, generator, dtype)
        batch.logits.copy_(step.logits)
        batch.input_ids.copy_(step.input_ids)
        graph.replay()

        want_sampled, want_counts, want_rejected = batch.vllm()
        assert not status.any()
        assert torch.equal(counts, want_counts) and torch.equal(rejected, want_rejected)
        assert not counts[:4].any() and (counts[4:8] <= 2).all()
        for request, count in enumerate(counts.tolist()):
            assert torch.equal(sampled[request, :count], want_sampled[request, :count])
            assert (sampled[request, count:] == -1).all()
        num_accepted = (counts[8:] - 1).float().mean().item()
        assert 0.2 < num_accepted < ROWS - 1.2, f"degenerate acceptance {num_accepted}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_a_sampled_step_accepts_a_draft_as_often_as_the_target_holds_it(dtype):
    generator = torch.Generator(DEVICE).manual_seed(2)
    batch = VerifyBatch(DRAWS, 1, generator, dtype, SUPPORT_VOCAB)
    support = torch.tensor(SUPPORT, device=DEVICE)
    batch.logits.fill_(-torch.inf)
    batch.logits[:, support] = torch.tensor(PROBABILITIES, device=DEVICE).log().to(dtype)
    batch.input_ids.fill_(SUPPORT[0])
    batch.temperature.fill_(1.0)
    # the rows' distribution as the operator reads the logits, the draft's share and the rest's
    probabilities = batch.logits[0, support].double().softmax(-1)
    acceptance = torch.stack((1 - probabilities[0], probabilities[0]))
    residual = probabilities[1:] / probabilities[1:].sum()

    sampled, counts, rejected, status = batch.kernel("sample")
    _, want_counts, _ = batch.vllm()

    # lossless: the draft kept at its probability, as often as vLLM keeps it, else a token of the rest's shares
    assert not status.any() and torch.equal(counts + rejected, torch.full_like(counts, 2))
    is_accepted = counts == 2
    DrawFrequencies.check(is_accepted.long(), acceptance)
    DrawFrequencies.check((want_counts == 2).long(), acceptance)
    assert (sampled[is_accepted, 0] == SUPPORT[0]).all() and (sampled[~is_accepted, 1] == -1).all()
    recovered = (sampled[~is_accepted, 0, None] == support[1:]).int()
    assert recovered.sum(1).all()
    DrawFrequencies.check(recovered.argmax(1), residual)
    # an accepted draft's bonus row draws from the target's distribution again
    bonus = (sampled[is_accepted, 1, None] == support).int()
    assert bonus.sum(1).all()
    DrawFrequencies.check(bonus.argmax(1), probabilities)


@pytest.mark.parametrize("operator", ["greedy", "sample"])
def test_a_corrupted_request_fails_alone_with_its_status(operator):
    generator = torch.Generator(DEVICE).manual_seed(3)
    batch = VerifyBatch(5, ROWS - 1, generator, torch.float32)
    clean_outputs = batch.kernel(operator)
    # a NaN and a +inf logit, a row without a finite logit, and a request outside the state slots
    batch.logits[1, 7] = torch.nan
    batch.logits[ROWS + 2, -1] = torch.inf
    batch.logits[3 * ROWS - 1].fill_(-torch.inf)
    batch.idx_mapping[3] = batch.prefill_len.numel()

    sampled, counts, rejected, status = batch.kernel(operator)

    assert status.tolist() == [1, 1, 2, 4, 0]
    assert not counts[:4].any() and not rejected[:4].any() and (sampled[:4] == -1).all()
    for output, clean_output in zip((sampled, counts, rejected), clean_outputs[:3], strict=True):
        assert torch.equal(output[4], clean_output[4])
    # the step's output raises on the failed requests as their statuses reach the host
    NonfiniteLogits.take()
    Tp1VerifyStatus.report(Tp1GreedyRejectionSampler.STATUS_KERNEL, status, batch.req_ids)
    (report,) = NonfiniteLogits.take()
    report.copy_to_host()
    torch.cuda.synchronize()
    with pytest.raises(RuntimeError) as error:
        report.raise_if_any(0)
    assert "[('request-0', 1), ('request-1', 1), ('request-2', 2), ('request-3', 4)]" in str(error.value)
