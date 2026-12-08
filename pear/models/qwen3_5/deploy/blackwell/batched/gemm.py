import json
from pathlib import Path

import torch
from vllm import envs

from pear.models.qwen3_5.rollout.blackwell.gemm import GemmTableLinearMethod


class Tp1GemmTableLinearMethod(GemmTableLinearMethod):
    """The GEMM table's method of a TP1 replica: its unsharded shapes in a table of their own, which the process loads
    in place of the TP2 one."""

    # an M of zero is the fallback for every width of a TP1 projection; a negative candidate selects the stream
    # GEMM, which tiles the activation by the weight's shape and the device alone
    TABLE = Path(__file__).resolve().parent / "gemm_tp1_table.json"
    EVERY_M = 0  # kEveryM of csrc/gemm_lt.cpp: the M of a row for every batch width
    DEFAULT_CANDIDATE = 0  # kDefaultCandidate of csrc/gemm_lt.cpp: cuBLASLt's first heuristic
    STREAM_MAX_ROWS = 512  # widest batch an every-M stream row keeps outside batch invariance: a verify step's widest

    def apply(self, layer, x, bias=None):
        if bias is None and x.dim() == 2 and x.dtype == torch.bfloat16 and layer.weight.dtype == torch.bfloat16:
            return torch.ops.pear_deploy_blackwell_tp1.lt_mm(x, layer.weight)

        return super(GemmTableLinearMethod, self).apply(layer, x, bias)

    @classmethod
    def load_table(cls) -> None:
        """Hand the table's rows to the extension's lt_mm, an every-M stream row capped at STREAM_MAX_ROWS rows unless
        vLLM runs batch invariant."""
        rows = json.loads(cls.TABLE.read_text())["rows"]
        is_capped = not envs.VLLM_BATCH_INVARIANT
        capped_rows = [row for row in rows if is_capped and row[0] == cls.EVERY_M and row[-1] < 0]

        # the stream GEMM through the cap and cuBLASLt's default past it, whose reduction order differs; the table's
        # own rows follow, so a shape's exact rows still win
        for _, N, K, candidate in capped_rows:
            for width in range(1, cls.STREAM_MAX_ROWS + 1):
                torch.ops.pear_deploy_blackwell_tp1.lt_set(width, N, K, candidate)

        for M, N, K, candidate in rows:
            is_row_capped = [M, N, K, candidate] in capped_rows
            torch.ops.pear_deploy_blackwell_tp1.lt_set(M, N, K, cls.DEFAULT_CANDIDATE if is_row_capped else candidate)
