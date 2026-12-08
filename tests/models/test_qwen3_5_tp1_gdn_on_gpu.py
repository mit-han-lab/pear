from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from vllm import _custom_ops as ops
from vllm.platforms import current_platform
from vllm.triton_utils import triton

from pear.models.qwen3_5.deploy.blackwell.batched import gdn as gdn_replay
from pear.models.qwen3_5.deploy.blackwell.batched.extension import BlackwellTp1Extension
from pear.models.qwen3_5.deploy.blackwell.batched.gdn import ScaledGatedNorm, Tp1FusedGDN, Tp1ReplayState
from pear.models.qwen3_5.deploy.blackwell.batched.norm_quant import Tp1GDNAttention
from pear.models.qwen3_5.gdn_constants import L2_NORM_EPS
from pear.models.qwen3_5.gpu_generation import GpuGeneration
from pear.models.qwen3_5.rollout.blackwell.gdn.kernels import PREP_NORM_TOKENS, GDNLaunchers
from pear.models.qwen3_5.rollout.blackwell.gdn.replay import ReplayMetadata, ReplayRecord, ReplayState

# the fused TP=1 kernels' tests run on the GPUs Tp1FusedGDN.CAPABILITY names
pytestmark = pytest.mark.skipif(
    not GpuGeneration.BLACKWELL_ULTRA.includes(current_platform.get_device_capability()),
    reason="the TP=1 Gated DeltaNet kernels' register tiles",
)

DEVICE = "cuda"
DIMS = Tp1FusedGDN.DIMS  # Qwen3.8-27B's unsharded Gated DeltaNet heads
TAPS = ReplayRecord.TAPS  # the conv window before a token
STEPS = Tp1FusedGDN.VERIFY_STEPS  # a verify block's tokens at most: the records' size
REQUESTS = 6  # requests of a replayed sequence
SEQUENCE_STEPS = 24  # verify steps of a replayed sequence
BLOCK_SIZE = 16  # the mamba block size: a state boundary every 16 tokens
MAX_COLUMNS = 20  # block-table columns per request: the blocks a sequence reaches
NORM_EPS = 1e-6  # the gated norm's epsilon
OUTPUT_TOLERANCE = 1e-2  # an output row's relative error against fp64: the bf16 rounding
STATE_TOLERANCE = 1e-4  # a state's largest error against fp64, relative to its largest entry
SEED = 0  # the random layers' seed
# a block's sequences: with the two padding ones, below and above the batch at which decode and verify change their tiles
BATCHES = (2, STEPS + 1)
GUARD = 93  # the byte of the unused head behind every token's heads
NORM_ROWS = PREP_NORM_TOKENS + 1  # a token tile and a row of the next one
FP8_SCALES = (0.017, -0.75, -0.0, float("inf"), float("nan"))  # the projection's input scale across graph replays


class Reference:
    """The fp64 Gated DeltaNet of one request: its state and conv window followed token by token."""

    def __init__(self, layer, state: torch.Tensor, window: torch.Tensor):
        self.layer = layer
        self.state = state.double().clone()
        self.window = window.double().clone()  # [TAPS, C]

    def block(self, qkvz: torch.Tensor, ba: torch.Tensor):
        """Every token's output [T, HV, V], the state after it [T, HV, V, K] and the window after it [T, TAPS, C]."""
        layer, (H, HV, K, V), C = self.layer, DIMS, DIMS.C
        T = qkvz.shape[0]
        x = torch.cat([self.window, qkvz[:, :C].double()])
        filters = layer.conv1d.weight.double().view(C, TAPS + 1).T
        conv = torch.stack([(x[j : j + TAPS + 1] * filters).sum(0) for j in range(T)])
        conv = conv * torch.sigmoid(conv)
        q, k = conv[:, : H * K].view(T, H, K), conv[:, H * K : 2 * H * K].view(T, H, K)
        q = q / torch.sqrt(q.pow(2).sum(-1, keepdim=True) + L2_NORM_EPS) * K**-0.5
        k = k / torch.sqrt(k.pow(2).sum(-1, keepdim=True) + L2_NORM_EPS)
        q, k = q.repeat_interleave(HV // H, 1), k.repeat_interleave(HV // H, 1)
        v = conv[:, 2 * H * K :].view(T, HV, V)
        b, a = ba.double().chunk(2, dim=-1)
        g = -layer.A_log.double().exp() * F.softplus(a + layer.dt_bias.double())
        beta = torch.sigmoid(b)

        state, outs, states = self.state, [], []
        for j in range(T):
            state = state * g[j].exp()[:, None, None]
            u = (v[j] - torch.einsum("hvk,hk->hv", state, k[j])) * beta[j][:, None]
            state = state + u[:, :, None] * k[j][:, None, :]
            outs.append(torch.einsum("hvk,hk->hv", state, q[j]))
            states.append(state)

        o = torch.stack(outs)
        z = qkvz[:, C:].double().view(T, HV, V)
        y = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + NORM_EPS) * layer.norm.weight.double() * F.silu(z)
        return y, torch.stack(states), torch.stack([x[j + 1 : j + TAPS + 1] for j in range(T)])

    def commit(self, states: torch.Tensor, windows: torch.Tensor, count: int) -> None:
        """The state and window after the block's first count tokens."""
        self.state, self.window = states[count - 1], windows[count - 1]

    @staticmethod
    def relative(got: torch.Tensor, want: torch.Tensor) -> float:
        """The largest |error| relative to the largest |entry| of want."""
        return float((got.double() - want).abs().max() / want.abs().max())


class FusedLayer:
    """An unsharded Gated DeltaNet layer of random weights and state pools, as the TP=1 kernels read a vLLM layer."""

    def __init__(self, num_slots: int, taps: int, is_channel_first: bool):
        self.generator = torch.Generator(device=DEVICE).manual_seed(SEED)
        C, HV, K = DIMS.C, DIMS.HV, DIMS.K
        self.tp_size, self.gqa_interleaved_layout, self.is_channel_first = 1, False, is_channel_first
        self.fused_gdn = Tp1FusedGDN
        self.num_k_heads, self.num_v_heads, self.head_k_dim, self.head_v_dim = DIMS
        self.conv1d = SimpleNamespace(weight=self.randn(C, 1, TAPS + 1, scale=0.5, dtype=torch.bfloat16))
        self.A_log = self.randn(HV, scale=0.5).add(-1.0)
        self.dt_bias = self.randn(HV, scale=0.5, dtype=torch.bfloat16)
        weight = (1 + self.randn(K, scale=0.1)).to(torch.bfloat16)
        self.norm = SimpleNamespace(weight=weight, eps=NORM_EPS, activation="silu")
        conv = self.randn(num_slots, taps, C, dtype=torch.bfloat16)
        conv = conv.transpose(1, 2).contiguous() if is_channel_first else conv
        self.kv_cache = (conv, self.randn(num_slots, HV, K, K, scale=0.1))

    def randn(self, *shape, scale: float = 1.0, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return (torch.randn(*shape, generator=self.generator, device=DEVICE) * scale).to(dtype)

    def projections(self, tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Packed rows as the merged GEMM gives them: views of one [tokens, qkvz | ba] output, drawn by draw."""
        width = DIMS.C + DIMS.HV * DIMS.V
        projection = torch.empty(tokens, width + 2 * DIMS.HV, dtype=torch.bfloat16, device=DEVICE)
        return self.draw(projection[:, :width], projection[:, width:])

    def draw(self, qkvz: torch.Tensor, ba: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Fill a step's projections with random rows in place."""
        qkvz.copy_(self.randn(*qkvz.shape, dtype=torch.bfloat16))
        ba.copy_(self.randn(*ba.shape, scale=2.0, dtype=torch.bfloat16))
        return qkvz, ba

    def inputs(self, conv: torch.Tensor) -> torch.Tensor:
        """A conv pool as [slots, taps, C], oldest input first: a slot's window is its first TAPS."""
        return conv.transpose(1, 2) if self.is_channel_first else conv


class SpeculativeBlock:
    """A block of STEPS tokens per sequence on private cache slots, behind them a null-slot and a free-row sequence."""

    def __init__(self, sequences: int, is_channel_first: bool):
        self.sequences = sequences
        self.layer = FusedLayer(sequences + 2, TAPS + 1, is_channel_first)  # a spare tap behind every window
        indices = torch.arange(sequences, device=DEVICE, dtype=torch.int32)
        self.slots = torch.cat((sequences - indices, indices.new_tensor([0, -1])))
        self.counts = torch.cat((indices % (STEPS + 1), indices.new_tensor([STEPS, 1])))  # accepted tokens: 0..STEPS
        self.qkvz, self.ba = self.layer.projections(len(self.slots) * STEPS)
        self.out = torch.empty(len(self.slots) * STEPS, DIMS.HV, DIMS.V, dtype=torch.bfloat16, device=DEVICE)
        self.initial_pools = tuple(pool.clone() for pool in self.layer.kv_cache)

    def restore(self) -> None:
        """Give the layer's pools their initial contents back."""
        for pool, initial_pool in zip(self.layer.kv_cache, self.initial_pools):
            pool.copy_(initial_pool)

    def has_pools(self, expected_pools) -> bool:
        """Whether the layer's pools hold exactly the bytes of expected_pools."""
        pools = zip(self.layer.kv_cache, expected_pools)
        return all(torch.equal(pool.view(torch.uint8), expected.view(torch.uint8)) for pool, expected in pools)

    def errors(self, out: torch.Tensor, steps: int, counts: torch.Tensor) -> dict:
        """The live sequences' largest output and committed-state errors against fp64, their windows checked bitwise."""
        layer, (conv, state), (initial_conv, initial_state) = self.layer, self.layer.kv_cache, self.initial_pools
        output_errors, state_error = [], 0.0
        for seq, (slot, count) in enumerate(zip(self.slots[: self.sequences].tolist(), counts.tolist())):
            tokens = slice(seq * STEPS, seq * STEPS + steps)
            reference = Reference(layer, initial_state[slot], layer.inputs(initial_conv)[slot, :TAPS])
            y, states, windows = reference.block(self.qkvz[tokens], self.ba[tokens])
            rows = out[seq * steps : (seq + 1) * steps].double()
            output_errors.append(((rows - y).norm(dim=-1) / y.norm(dim=-1)).flatten())
            if count:
                reference.commit(states, windows, count)
            state_error = max(state_error, Reference.relative(state[slot], reference.state))
            assert torch.equal(layer.inputs(conv)[slot, :TAPS].double(), reference.window), f"window of slot {slot}"

        assert torch.equal(layer.inputs(conv)[:, TAPS:], layer.inputs(initial_conv)[:, TAPS:]), "spare taps"
        return {"output": float(torch.cat(output_errors).max()), "state": state_error}


class ReplaySequence:
    """Verify steps of REQUESTS requests near block boundaries through ReplayState's rows and slots, the recorded core
    in a CUDA graph and the commit after sampling, each request moving on by its accepted tokens: every output against
    the fp64 recurrence, the running state, every boundary block's state and window."""

    def __init__(self, query_len: int, is_channel_first: bool):
        self.query_len = query_len
        # the pools: slot 0 the null block, a block-table row of MAX_COLUMNS blocks per request
        self.layer = FusedLayer(1 + REQUESTS * MAX_COLUMNS, TAPS + query_len - 1, is_channel_first)
        self.layer.replay_record = ReplayRecord.allocate(REQUESTS, DIMS, STEPS, torch.device(DEVICE))
        table_slots = 1 + torch.arange(REQUESTS * MAX_COLUMNS, device=DEVICE, dtype=torch.int32)
        self.tables = table_slots.view(REQUESTS, MAX_COLUMNS)
        self.state = Tp1ReplayState([[self.layer]], REQUESTS, STEPS, BLOCK_SIZE, torch.device(DEVICE))
        self.qkvz, self.ba = self.layer.projections(REQUESTS * query_len)
        self.out = torch.empty(REQUESTS * query_len, DIMS.HV, DIMS.V, dtype=torch.bfloat16, device=DEVICE)

    def run(self) -> dict:
        """The sequence's errors: outputs, running states, boundary states."""
        T, B, layer, state = self.query_len, BLOCK_SIZE, self.layer, self.state
        conv_pool, state_pool = layer.kv_cache
        # the layer's dispatch of a speculative step, recorded once over the tables every step rewrites
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            Tp1GDNAttention.replay_core(layer, self.qkvz, self.ba, self.out, ReplayMetadata(num_rows=REQUESTS))

        # requests at positions around block boundaries: their prefill left the state in the running block
        positions = [B * (2 + r % 3) - (r * 3) % (2 * T + 1) for r in range(REQUESTS)]
        first_slots = [1 + r * MAX_COLUMNS + (positions[r] - 1) // B for r in range(REQUESTS)]
        references = [Reference(layer, state_pool[slot], layer.inputs(conv_pool)[slot, :TAPS]) for slot in first_slots]

        # vLLM's align bookkeeping and the step's batch, as ReplayState reads them
        columns = torch.tensor([(position - 1) // B for position in positions], dtype=torch.int32, device=DEVICE)
        table_pointers = torch.tensor([self.tables.data_ptr()], dtype=torch.int64, device=DEVICE)
        model_state = SimpleNamespace(
            _mamba_ctx=SimpleNamespace(
                aligned_index_block_table_ptrs=table_pointers, block_table_stride_req=self.tables.stride(0)
            ),
            _mamba_state_idx_gpu=columns,
            _mamba_src_col_gpu=torch.zeros_like(columns),
            _mamba_src_off_gpu=torch.zeros_like(columns),
            num_accepted_tokens_gpu=torch.ones_like(columns),
        )
        batch = SimpleNamespace(
            num_reqs=REQUESTS,
            num_reqs_after_padding=REQUESTS,
            idx_mapping=torch.arange(REQUESTS, dtype=torch.int64, device=DEVICE),
            query_start_loc=torch.arange(0, REQUESTS * T + 1, T, dtype=torch.int32, device=DEVICE),
        )

        errors, state_error, boundary_error = [], 0.0, 0.0
        boundaries = {}  # slot -> (state, window) its boundary block must hold
        for step in range(SEQUENCE_STEPS):
            computed = torch.tensor(positions, dtype=torch.int32, device=DEVICE)
            batch.seq_lens_cpu_upper_bound = computed.cpu() + T
            state.preprocess(model_state, batch, computed, None)
            layer.draw(self.qkvz, self.ba)
            self.out.fill_(float("nan"))
            graph.replay()

            # the committed tokens: every count 1..T, the whole block at a boundary's end now and then
            sampled = [1 + (step * 7 + r * 3) % T for r in range(REQUESTS)]
            for r in range(REQUESTS):
                if (positions[r] + T) % B == 0 and step % 2 == 0:
                    sampled[r] = T
            state.postprocess(model_state, batch.idx_mapping, torch.tensor(sampled, dtype=torch.int32, device=DEVICE))
            running_slots = state.slots[0, :, 1].tolist()

            for r in range(REQUESTS):
                tokens = slice(r * T, (r + 1) * T)
                y, states, windows = references[r].block(self.qkvz[tokens], self.ba[tokens])
                errors.append(((self.out[tokens].double() - y).norm(dim=-1) / y.norm(dim=-1)).flatten())
                # the running slot holds the state at the start of this block (after a flush, at its end)
                boundary = (positions[r] // B + 1) * B
                is_flushed = boundary == positions[r] + T and sampled[r] == T
                start = states[T - 1] if is_flushed else references[r].state
                state_error = max(state_error, Reference.relative(state_pool[running_slots[r]], start))
                if boundary <= positions[r] + sampled[r]:
                    # a committed boundary: its block holds the state and the window there
                    j = boundary - positions[r] - 1
                    boundaries[1 + r * MAX_COLUMNS + boundary // B - 1] = (states[j].clone(), windows[j].clone())
                references[r].commit(states, windows, sampled[r])
                positions[r] += sampled[r]
            for slot, (boundary_state, window) in boundaries.items():
                boundary_error = max(boundary_error, Reference.relative(state_pool[slot], boundary_state))
                assert torch.equal(layer.inputs(conv_pool)[slot, :TAPS].double(), window), f"window of slot {slot}"

        return {"output": float(torch.cat(errors).max()), "state": state_error, "boundary": boundary_error}


@pytest.fixture(scope="module", autouse=True)
def extension():
    BlackwellTp1Extension.load()


@pytest.mark.parametrize("is_channel_first", [False, True], ids=["taps_first", "channels_first"])
@pytest.mark.parametrize("sequences", BATCHES)
def test_a_decode_step_follows_fp64_and_commits_its_token(sequences, is_channel_first):
    block = SpeculativeBlock(sequences, is_channel_first)
    out = block.out.new_full((len(block.slots), DIMS.HV, DIMS.V), float("nan"))

    Tp1FusedGDN.run(block.layer, block.qkvz[::STEPS], block.ba[::STEPS], out, block.slots)
    errors = block.errors(out, 1, torch.ones_like(block.counts))

    assert errors["output"] < OUTPUT_TOLERANCE and errors["state"] < STATE_TOLERANCE, errors
    assert not out[sequences:].view(torch.int16).any()


@pytest.mark.parametrize("is_channel_first", [False, True], ids=["taps_first", "channels_first"])
@pytest.mark.parametrize("sequences", BATCHES)
def test_verify_follows_fp64_and_preview_and_replay_give_its_outputs_and_cache_on_graph_replay(
    sequences, is_channel_first
):
    block = SpeculativeBlock(sequences, is_channel_first)
    counts = block.counts.clone()
    preview = torch.empty_like(block.out)
    verify_graph, preview_graph, replay_graph = (torch.cuda.CUDAGraph() for _ in range(3))
    with torch.cuda.graph(verify_graph):
        Tp1FusedGDN.run(block.layer, block.qkvz, block.ba, block.out, block.slots, counts)
    with torch.cuda.graph(preview_graph):
        Tp1FusedGDN.preview(block.layer, block.qkvz, block.ba, preview, block.slots)
    with torch.cuda.graph(replay_graph):
        Tp1FusedGDN.replay(block.layer, block.qkvz[:, : DIMS.C], block.ba, block.slots, counts)

    # the graphs read the accepted lengths of each replay: every prefix 0..STEPS, then its complement
    for accepted in (block.counts, STEPS - block.counts):
        counts.copy_(accepted)
        block.out.fill_(float("nan"))
        preview.fill_(float("nan"))
        verify_graph.replay()
        errors = block.errors(block.out, STEPS, counts)
        verified_pools = tuple(pool.clone() for pool in block.layer.kv_cache)
        assert errors["output"] < OUTPUT_TOLERANCE and errors["state"] < STATE_TOLERANCE, errors
        assert not block.out[sequences * STEPS :].view(torch.int16).any()

        block.restore()
        preview_graph.replay()
        assert torch.equal(preview.view(torch.int16), block.out.view(torch.int16))
        assert block.has_pools(block.initial_pools)

        replay_graph.replay()
        assert block.has_pools(verified_pools)
        block.restore()


@pytest.mark.parametrize("is_channel_first", [False, True], ids=["taps_first", "channels_first"])
@pytest.mark.parametrize("query_len", [TAPS, STEPS])
def test_recorded_steps_follow_fp64_through_replays_rollbacks_and_block_boundaries(
    monkeypatch, query_len, is_channel_first
):
    recorded, dispatches = Tp1FusedGDN.recorded, []
    monkeypatch.setattr(Tp1FusedGDN, "recorded", lambda *args: dispatches.append(args) or recorded(*args))
    monkeypatch.setattr(gdn_replay, "is_conv_state_dim_first", lambda: is_channel_first)
    sequence = ReplaySequence(query_len, is_channel_first)
    monkeypatch.setattr(ReplayState, "instance", sequence.state)

    errors = sequence.run()

    assert len(dispatches) == 1
    assert errors["output"] < OUTPUT_TOLERANCE, errors
    assert errors["state"] < STATE_TOLERANCE and errors["boundary"] < STATE_TOLERANCE, errors


@pytest.mark.parametrize("decodes", [0, 1])
def test_a_mixed_steps_heads_take_the_projections_live_fp8_scale_on_graph_replay(decodes):
    heads = torch.empty(NORM_ROWS, DIMS.HV, DIMS.V, device=DEVICE, dtype=torch.bfloat16)
    prefill = torch.randn_like(heads[decodes:])
    decode = torch.randn_like(heads[:decodes], dtype=torch.float32)
    gate = torch.randn(NORM_ROWS, DIMS.C + DIMS.HV * DIMS.V, device=DEVICE, dtype=heads.dtype)
    gate[0, -1] = torch.nan
    gate[-1, -DIMS.V] = torch.inf
    weight = torch.randn(DIMS.V, device=DEVICE)
    divisor = weight.new_ones(1)
    buffer = torch.full((NORM_ROWS, DIMS.HV + 1, DIMS.V), GUARD, dtype=torch.uint8, device=DEVICE)
    codes = buffer[:, : DIMS.HV].view(torch.float8_e4m3fn)

    # the mixed step's bf16 norm writes the heads whose quantization the scaled norm must give
    key = (heads.dtype, weight.dtype, DIMS)
    grid = (triton.cdiv(NORM_ROWS, PREP_NORM_TOKENS), DIMS.HV)
    operands = (prefill, decode, gate, weight)
    rows = (NORM_ROWS, decodes, gate.stride(0), NORM_EPS)
    tile = dict(ZOFF=DIMS.C, HEADS=DIMS.HV, N=DIMS.V, BT=PREP_NORM_TOKENS)
    GDNLaunchers.norm(key, grid, *operands, heads, *rows, **tile)
    ScaledGatedNorm.launch(key, grid, *operands, codes, *rows, divisor, codes.stride(0), **tile)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ScaledGatedNorm.launch(key, grid, *operands, codes, *rows, divisor, codes.stride(0), **tile)

    for scale in FP8_SCALES:
        divisor.fill_(scale)
        graph.replay()
        expected, _ = ops.scaled_fp8_quant(heads.flatten(1), divisor)
        assert torch.equal(codes.flatten(1).view(torch.uint8), expected.view(torch.uint8))
        assert (buffer[:, -1] == GUARD).all()
