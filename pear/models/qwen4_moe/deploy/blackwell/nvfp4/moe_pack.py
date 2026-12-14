import torch


class MoePack:
    """One MoE layer's NVFP4 routed experts as the SM103 megakernel's tile arena: the native MMA operands of successive
    groups of 64 intermediate channels."""

    PROJECTIONS = ("gate_proj", "up_proj", "down_proj")  # the keys of an expert's tensors: w13's halves, then w2
    MMA_ROWS = 128  # weight rows of one MMA operand
    GATE_CHANNELS = MMA_ROWS // 2  # intermediate channels of a group: its gate rows and its up rows fill an operand
    WARP_ROWS = 32  # an operand's rows one warp computes
    SCALE_QUADRANTS = MMA_ROWS // WARP_ROWS  # the warps' row quadrants of an operand's scale atom
    SCALES_PER_K_TILE = 4  # block scales per row of a K tile (64 values)
    SWIZZLE_BYTES = 128  # a swizzled shared-memory row
    VECTOR_BYTES = 16  # the vectors a swizzle permutes
    SWIZZLE_ATOMS = SWIZZLE_BYTES // VECTOR_BYTES  # vectors per swizzled row
    DOWN_ROW_BYTES = GATE_CHANNELS // 2  # a down row's codes over one group's channels
    DOWN_TILES_PER_ROW = SWIZZLE_BYTES // DOWN_ROW_BYTES  # down tiles that share one swizzled row

    @classmethod
    def arena(cls, weight: dict, weight_scale: dict) -> torch.Tensor:
        """uint8 [E, bytes] of the experts' codes and block scales by projection: per group its gate / up codes, gate /
        up scale atoms, down codes and down scale atoms."""
        gate, up, down = (weight[name] for name in cls.PROJECTIONS)
        gate_scale, up_scale, down_scale = (weight_scale[name] for name in cls.PROJECTIONS)
        experts, inter, row_bytes = gate.shape
        groups = inter // cls.GATE_CHANNELS
        hidden = down.shape[1]

        gate_up = cls.gate_up_rows(gate, up)
        gate_codes = gate_up.reshape(
            experts, groups, cls.MMA_ROWS, row_bytes // cls.SWIZZLE_BYTES, cls.SWIZZLE_BYTES
        ).transpose(2, 3)
        gate_up_scale = cls.gate_up_rows(gate_scale, up_scale)
        gate_atoms = gate_up_scale.reshape(
            experts, groups, cls.SCALE_QUADRANTS, cls.WARP_ROWS, -1, cls.SCALES_PER_K_TILE
        ).permute(0, 1, 4, 3, 2, 5)

        # four adjacent 128-row down tiles supply the four 32-byte slices of a swizzled row
        down_codes = down.reshape(
            experts,
            hidden // (cls.DOWN_TILES_PER_ROW * cls.MMA_ROWS),
            cls.DOWN_TILES_PER_ROW,
            cls.MMA_ROWS,
            groups,
            cls.DOWN_ROW_BYTES,
        ).permute(0, 4, 1, 3, 2, 5)
        down_codes = down_codes.reshape(experts, groups, -1, cls.MMA_ROWS, cls.SWIZZLE_BYTES)
        down_atoms = down_scale.reshape(
            experts, hidden // cls.MMA_ROWS, cls.SCALE_QUADRANTS, cls.WARP_ROWS, groups, cls.SCALES_PER_K_TILE
        ).permute(0, 4, 1, 3, 2, 5)

        parts = (cls.swizzle(gate_codes), gate_atoms, cls.swizzle(down_codes), down_atoms)

        return torch.cat([part.reshape(experts, groups, -1) for part in parts], dim=-1).reshape(experts, -1)

    @classmethod
    def global_scales(cls, weight_scale_2: dict) -> torch.Tensor:
        """fp32 [E, 4] of the experts' global scales by projection: gate, up and down, then 0 (MoeW::scales2_sm103)."""
        columns = [weight_scale_2[name] for name in cls.PROJECTIONS]

        return torch.stack([*columns, torch.zeros_like(columns[0])], dim=1).contiguous()

    @classmethod
    def gate_up_rows(cls, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        """Matching gate and up channels in the two halves of each output warp's rows."""
        experts, inter, width = gate.shape
        groups, half = inter // cls.GATE_CHANNELS, cls.WARP_ROWS // 2
        shape = (experts, groups, cls.GATE_CHANNELS // half, half, width)
        rows = torch.stack((gate.reshape(shape), up.reshape(shape)), dim=3)

        return rows.reshape(experts, groups, cls.MMA_ROWS, width)

    @classmethod
    def swizzle(cls, codes: torch.Tensor) -> torch.Tensor:
        """Aligned 16-byte vectors permuted into the 128-byte shared-memory swizzle."""
        rows = torch.arange(cls.SWIZZLE_ATOMS, device=codes.device)[:, None]
        columns = torch.arange(cls.SWIZZLE_ATOMS, device=codes.device)[None, :]
        atoms = codes.reshape(*codes.shape[:-2], -1, cls.SWIZZLE_ATOMS, cls.SWIZZLE_ATOMS, cls.VECTOR_BYTES)

        return atoms[..., rows, rows ^ columns, :]
