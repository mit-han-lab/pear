import math
from typing import NamedTuple

import torch


class Nvfp4Weight(NamedTuple):
    """A projection [rows, K] in NVFP4: weight = e2m1 code * e4m3 block scale * alpha * inv_in_scale."""

    codes: torch.Tensor  # uint8 [rows, K / 2]: two e2m1 codes per byte, the even K index in the low nibble
    scales: torch.Tensor  # uint8 (e4m3) [rows / 128, K / 64, 512]: the block scales in swizzled atoms
    alpha: float  # weight_global_scale * input_global_scale: the factor of the megakernel's block-scaled sums
    inv_in_scale: float  # 1 / input_global_scale: the factor of the activations' block scales


class Nvfp4Quantizer:
    """Quantizes the DFlash2 draft's projections to NVFP4 in the megakernel's swizzled block-scale layout."""

    E2M1_MAX = 6.0  # the largest e2m1 magnitude
    E4M3_MAX = 448.0  # the largest e4m3 magnitude
    BLOCK = 16  # weights per e4m3 block scale
    ATOM_ROWS = 128  # rows of a swizzled scale atom
    ATOM_BLOCKS = 4  # block scales per row of an atom (64 weights)
    ATOM_ROW_GROUP = 32  # rows per group of an atom: its bytes are [32 rows][4 groups][4 blocks]
    # the bounds between e2m1's neighbouring magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6 (a tie goes to the even code)
    E2M1_BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
    SIGN_SHIFT = 3  # an e2m1 code's sign bit: code = magnitude index | sign << 3
    QUANT_ELEMS = 1 << 24  # weights per quantized chunk: bounds the fp32 and int64 temporaries
    AMAX_ROWS = 8192  # rows per chunk of a weight's absolute maximum: no transient of a whole LM head
    INPUT_GLOBAL_SCALE = 1.0  # the activations' global scale: their e4m3 block scales alone carry the range
    KV_ROW_START = 2048  # the first K / V row of a layer's qkv projection, after its 16 query heads of 128
    # what the megakernel's draft does not apply: a checkpoint must leave each at the value that makes it a no-op
    UNAPPLIED_DRAFT_CONFIG = {
        "input_embedding_scale": 1.0,
        "output_multiplier": 1.0,
        "final_logit_softcapping": None,
        "attention_value_scale": None,
        "attention_sink_bias": False,
        "logit_scale": 1.0,
    }

    @classmethod
    def quantize(cls, weight: torch.Tensor) -> Nvfp4Weight:
        """Quantize a weight [rows, K] on its device under the power-of-two scale of its largest magnitude."""
        rows, k_dim = weight.shape
        if rows % cls.ATOM_ROWS or k_dim % (cls.BLOCK * cls.ATOM_BLOCKS):
            raise ValueError(f"an NVFP4 weight holds whole scale atoms, not {rows} x {k_dim}")

        # the power of two that maps the largest magnitude below the largest e2m1 x e4m3 one
        amax = float(torch.stack([chunk.abs().amax() for chunk in weight.split(cls.AMAX_ROWS)]).amax())
        weight_scale = 2.0 ** math.floor(math.log2(cls.E4M3_MAX * cls.E2M1_MAX / amax)) if amax > 0 else 1.0

        codes = torch.empty(rows, k_dim // 2, dtype=torch.uint8, device=weight.device)
        block_scales = torch.empty(rows, k_dim // cls.BLOCK, dtype=torch.uint8, device=weight.device)
        chunk_rows = max(cls.ATOM_ROWS, cls.QUANT_ELEMS // k_dim // cls.ATOM_ROWS * cls.ATOM_ROWS)
        for row_start in range(0, rows, chunk_rows):
            row_end = min(rows, row_start + chunk_rows)
            blocks = weight[row_start:row_end].float().view(row_end - row_start, -1, cls.BLOCK)
            scales_e4m3 = (blocks.abs().amax(-1) * (weight_scale / cls.E2M1_MAX)).clamp(max=cls.E4M3_MAX)
            scales_e4m3 = scales_e4m3.to(torch.float8_e4m3fn)
            scales_fp32 = scales_e4m3.float()
            code_scale = torch.where(scales_fp32 > 0, weight_scale / scales_fp32, 0.0).unsqueeze(-1)
            chunk_codes = cls.e2m1_codes(blocks * code_scale).view(row_end - row_start, k_dim)
            codes[row_start:row_end] = chunk_codes[:, 0::2] | (chunk_codes[:, 1::2] << 4)
            block_scales[row_start:row_end] = scales_e4m3.view(torch.uint8)

        return Nvfp4Weight(
            codes=codes,
            scales=cls.swizzle(block_scales),
            alpha=cls.INPUT_GLOBAL_SCALE / weight_scale,
            inv_in_scale=1.0 / cls.INPUT_GLOBAL_SCALE,
        )

    @classmethod
    def check_draft_config(cls, draft_config: dict) -> None:
        """Raise unless a draft's config leaves what the megakernel's draft does not apply at its no-op value."""
        dflash_config = draft_config.get("dflash_config") or {}
        config_values = {
            name: dflash_config.get(name, draft_config.get(name, default))
            for name, default in cls.UNAPPLIED_DRAFT_CONFIG.items()
        }
        changed_values = {
            name: value for name, value in config_values.items() if value != cls.UNAPPLIED_DRAFT_CONFIG[name]
        }
        if changed_values:
            raise ValueError(f"the megakernel's draft does not apply {changed_values}")
        if draft_config.get("draft_vocab_size", draft_config["vocab_size"]) != draft_config["vocab_size"]:
            raise ValueError("the megakernel's draft maps no draft vocabulary onto the target's")

    @classmethod
    def fuse_context_kv(cls, qkv_weights: list[torch.Tensor]) -> torch.Tensor:
        """The K / V rows of the layers' qkv projections stacked as the context projection [layers * 512, K]."""
        return torch.cat([weight[cls.KV_ROW_START :] for weight in qkv_weights]).contiguous()

    @classmethod
    def e2m1_codes(cls, values: torch.Tensor) -> torch.Tensor:
        """The e2m1 codes (uint8, 0..15) of fp32 values: the nearest magnitude, ties to the even code, at most 6."""
        magnitude = values.abs()
        bounds = torch.tensor(cls.E2M1_BOUNDS, device=values.device)
        magnitude_index = torch.bucketize(magnitude, bounds, right=False)
        # a tie that landed on an odd code goes to the even one above
        is_odd_tie = (magnitude_index % 2 == 1) & torch.isin(magnitude, bounds)
        magnitude_index = magnitude_index + is_odd_tie.to(magnitude_index.dtype)

        return (magnitude_index | (torch.signbit(values).to(magnitude_index.dtype) << cls.SIGN_SHIFT)).to(torch.uint8)

    @classmethod
    def swizzle(cls, block_scales: torch.Tensor) -> torch.Tensor:
        """Block scales [rows, K / 16] as swizzled atoms [rows / 128][K / 64][32 rows][4 row groups][4 blocks]."""
        rows, row_blocks = block_scales.shape
        # row = 128 a + 32 b + c, block = 4 d + e: an atom's bytes are [c][b][e]
        atoms = block_scales.view(
            rows // cls.ATOM_ROWS,
            cls.ATOM_ROWS // cls.ATOM_ROW_GROUP,
            cls.ATOM_ROW_GROUP,
            row_blocks // cls.ATOM_BLOCKS,
            cls.ATOM_BLOCKS,
        )

        return atoms.permute(0, 3, 2, 1, 4).contiguous().view(rows // cls.ATOM_ROWS, row_blocks // cls.ATOM_BLOCKS, -1)
