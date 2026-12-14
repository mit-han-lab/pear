from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Any

import torch

from pear.models.qwen4_moe.deploy.blackwell.nvfp4.moe_pack import MoePack
from pear.models.qwen4_moe.deploy.common.step import Q4, Qwen4LayerBinder
from pear.utils.logging_utils import get_logger

if TYPE_CHECKING:  # annotations only
    from pear.models.qwen4_moe.deploy.common.extension import Qwen4MegakernelExtension

logger = get_logger(__name__, default_level="INFO")


class Prefetch(Enum):
    """A staged layer's copy with no event left to wait for."""

    JOINED = "joined"  # the previous layer's MoE waited for it (in a captured graph)
    LOADED = "loaded"  # a staging buffer's first layer, left there at load: eager runs need no copy, a graph copies it


class Qwen4ExpertPack:
    """The SM103 experts' tile arena (moe_pack.py MoePack) packed at load from vLLM's checkpoint-layout experts, and
    vLLM's converted weights, which only its prefill reads, unpacked from the arena into two alternating staging
    buffers on the device."""

    # vLLM's converted weights rebuilt on the device from the packed arena: (tensor, bytes per gathered chunk)
    UNPACKED_TENSORS = (("w13_weight", 8), ("w2_weight", 2))
    MAX_DEPTH = 6  # the object depth below a layer and its MoE method where views of its experts are looked for
    KERNEL_MODULES = "vllm.model_executor.layers"  # the MoE kernels' and quantization's objects that may hold views
    HASH_SEED, HASH_BITS = 0, 62  # the row hashes' random multipliers: their generator's seed, below 2 ** HASH_BITS
    INT64_BYTES = 8
    ALIGN = 256  # a tensor's byte offset in a layer's packed copy
    BUFFERS = 2  # staging buffers: a layer's MoE reads one while the next layer's weights unpack into the other
    is_installed = False
    ops: Any = None  # the megakernel build's ops (unpack_chunks)
    copy_stream: torch.cuda.Stream | None = None  # the side stream of the prefetched copies
    layout: list[int] = []  # the byte sizes of a staged layer's storages, in the packed copy's order
    staging: dict[int, torch.Tensor] = {}  # buffer -> the uint8 device bytes the staged layers' tensors view
    sources: dict[int, torch.Tensor] = {}  # id(unpacked layer) -> its packed arena
    tables: dict[int, tuple[torch.Tensor, ...]] = {}  # id(unpacked layer) -> its tensors' int32 chunk offsets
    table_cache: dict[tuple, tuple[torch.Tensor, ...]] = {}  # the row permutations -> their chunk offsets
    chunk_offsets: tuple[torch.Tensor, ...] | None = None  # each unpacked tensor's [rows, chunks] arena offsets
    buffer_of: dict[int, int] = {}  # id(staged layer) -> its staging buffer
    buffer_layer_ids: dict[int, int] = {}  # staging buffer -> id(layer) whose experts were last unpacked into it
    next_layer: dict[int, int | None] = {}  # id(MoE layer) -> id(the staged layer after it), in load order
    events: dict[int, tuple[torch.cuda.Event, torch.cuda.Event]] = {}  # id(staged layer) -> its prefetch's events
    # id(staged layer) -> the event of its prefetched copy, or the Prefetch state of a copy with none to wait for
    pending_prefetches: dict[int, torch.cuda.Event | Prefetch] = {}

    @classmethod
    def install(cls, extension: type[Qwen4MegakernelExtension]) -> None:
        """Wrap ModelOpt's NVFP4 MoE weight processing (pack, then rebuild vLLM's converted weights from the arena on
        the device for its prefill) and its MoE calls."""
        if cls.is_installed:
            return

        cls.ops = extension.ops()
        cls.copy_stream = torch.cuda.Stream()
        logger.info("SM103 prefill experts: vLLM's converted weights unpacked from the arena on the device")

        from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4FusedMoE

        vllm_process = ModelOptNvFp4FusedMoE.process_weights_after_loading
        vllm_apply = ModelOptNvFp4FusedMoE.apply
        vllm_apply_monolithic = ModelOptNvFp4FusedMoE.apply_monolithic

        def process_weights_after_loading(self: Any, layer: torch.nn.Module) -> None:
            setattr(layer, Qwen4LayerBinder.PACKED_ATTRIBUTE, cls.pack(layer))
            # an expert's checkpoint rows: vLLM's conversion reorders them, which the unpacking reproduces
            checkpoint_rows = [getattr(layer, name)[0].view(torch.uint8).clone() for name, _ in cls.UNPACKED_TENSORS]
            vllm_process(self, layer)
            cls.to_unpacked(self, layer, checkpoint_rows)

        def apply(self: Any, layer: torch.nn.Module, *args: Any, **kwargs: Any) -> Any:
            cls.stage(layer)
            output = vllm_apply(self, layer, *args, **kwargs)
            cls.join(layer)

            return output

        def apply_monolithic(self: Any, layer: torch.nn.Module, *args: Any, **kwargs: Any) -> Any:
            cls.stage(layer)
            output = vllm_apply_monolithic(self, layer, *args, **kwargs)
            cls.join(layer)

            return output

        ModelOptNvFp4FusedMoE.process_weights_after_loading = process_weights_after_loading
        ModelOptNvFp4FusedMoE.apply = apply
        ModelOptNvFp4FusedMoE.apply_monolithic = apply_monolithic
        cls.is_installed = True

    @classmethod
    def pack(cls, layer: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
        """A layer's arena and global scales from vLLM's loaded tensors: w13 rows [w1 = gate | w3 = up], w2."""
        w13, w13_scale = layer.w13_weight.view(torch.uint8), layer.w13_weight_scale.view(torch.uint8)
        assert w13.shape[1] == Q4.W13_ROWS and w13_scale.shape[1] == Q4.W13_ROWS, (w13.shape, w13_scale.shape)

        weight = dict(zip(MoePack.PROJECTIONS, (w13[:, : Q4.MOE_INTER], w13[:, Q4.MOE_INTER :], layer.w2_weight)))
        weight_scale = dict(
            zip(
                MoePack.PROJECTIONS,
                (w13_scale[:, : Q4.MOE_INTER], w13_scale[:, Q4.MOE_INTER :], layer.w2_weight_scale.view(torch.uint8)),
            )
        )
        w13_scale_2 = layer.w13_weight_scale_2.reshape(Q4.NEXP, -1)
        weight_scale_2 = dict(
            zip(MoePack.PROJECTIONS, (w13_scale_2[:, 0], w13_scale_2[:, -1], layer.w2_weight_scale_2))
        )

        return MoePack.arena(weight, weight_scale), MoePack.global_scales(weight_scale_2)

    @classmethod
    def to_unpacked(cls, method: Any, layer: torch.nn.Module, checkpoint_rows: list[torch.Tensor]) -> None:
        """Point a layer's converted weights (every view of them) at a staging buffer the arena is unpacked into before
        its MoE runs, its scales left in place, and check the unpacking against vLLM's bytes."""
        tensors = [getattr(layer, name) for name, _ in cls.UNPACKED_TENSORS]
        permutations = tuple(
            tuple(cls.row_permutation(rows, tensor[0].view(torch.uint8)))
            for rows, tensor in zip(checkpoint_rows, tensors)
        )
        if permutations not in cls.table_cache:
            tables = []
            for (name, chunk), offsets, permutation in zip(cls.UNPACKED_TENSORS, cls.arena_offsets(), permutations):
                table = offsets[list(permutation)].reshape(-1)
                if (table < 0).any() or (table % chunk != 0).any() or (table + chunk > Q4.SM103_EXPERT_BYTES).any():
                    raise RuntimeError(f"{name}'s unpacking reads outside an expert's aligned arena chunks")
                tables.append(table.to(torch.int32).to(tensors[0].device))
            cls.table_cache[permutations] = tuple(tables)

        sizes = [tensor.untyped_storage().nbytes() for tensor in tensors]
        if any(tensor.numel() * tensor.element_size() != size for tensor, size in zip(tensors, sizes)):
            raise RuntimeError("vLLM's converted weights are not whole storages")
        offsets, total = cls.packed_offsets(sizes)
        if cls.layout and sizes != cls.layout:
            raise RuntimeError(f"vLLM's converted weights differ between MoE layers: {sizes}, {cls.layout} before")
        cls.layout = sizes

        # the layer's experts into its staging buffer, checked against vLLM's converted bytes
        layer_id = id(layer)
        buffer = len(cls.sources) % cls.BUFFERS
        if buffer not in cls.staging:
            cls.staging[buffer] = torch.empty(total, dtype=torch.uint8, device=tensors[0].device)
        cls.sources[layer_id] = getattr(layer, Qwen4LayerBinder.PACKED_ATTRIBUTE)[0]
        cls.tables[layer_id] = cls.table_cache[permutations]
        cls.buffer_of[layer_id] = buffer
        cls.fill(layer_id)
        for tensor, offset, size in zip(tensors, offsets, sizes):
            if not torch.equal(cls.staging[buffer][offset : offset + size], tensor.view(torch.uint8).reshape(-1)):
                raise RuntimeError("the experts unpacked from the arena differ from vLLM's converted bytes")

        # every view of the converted weights onto the staging buffer
        moves = {
            tensor.untyped_storage().data_ptr(): (cls.staging[buffer], offset)
            for tensor, offset in zip(tensors, offsets)
        }
        cls.repoint([layer, method], moves, set(), 0)
        remaining_views = cls.repoint([layer, method], moves, set(), 0, is_check=True)
        if remaining_views:
            raise RuntimeError(f"views of a layer's experts the unpacking cannot reach: {remaining_views}")

        # the buffer holds this layer now, which follows each earlier layer without a successor
        cls.events[layer_id] = (torch.cuda.Event(), torch.cuda.Event())
        for earlier_layer_id in [key for key in cls.pending_prefetches if cls.buffer_of[key] == buffer]:
            cls.pending_prefetches.pop(earlier_layer_id)
        cls.buffer_layer_ids[buffer] = layer_id
        cls.pending_prefetches[layer_id] = Prefetch.LOADED
        for earlier_layer_id in [key for key, next_layer_id in cls.next_layer.items() if next_layer_id is None]:
            cls.next_layer[earlier_layer_id] = layer_id
        cls.next_layer[layer_id] = None

    @classmethod
    def row_permutation(cls, checkpoint_rows: torch.Tensor, converted_rows: torch.Tensor) -> list[int]:
        """The checkpoint row of each of vLLM's converted rows (an expert's uint8 [rows, bytes]), matched by content."""
        generator = torch.Generator().manual_seed(cls.HASH_SEED)
        count = checkpoint_rows.shape[1] // cls.INT64_BYTES
        multipliers = torch.randint(1, 1 << cls.HASH_BITS, (count,), generator=generator)
        multipliers = multipliers.to(checkpoint_rows.device)
        checkpoint_hashes, converted_hashes = (
            (rows.view(torch.int64) * multipliers).sum(-1).tolist() for rows in (checkpoint_rows, converted_rows)
        )

        row_of = {value: row for row, value in enumerate(checkpoint_hashes)}
        if any(value not in row_of for value in converted_hashes):
            raise RuntimeError("vLLM's converted experts are not a row permutation of the checkpoint's")
        permutation = [row_of[value] for value in converted_hashes]
        if not torch.equal(checkpoint_rows[permutation], converted_rows):
            raise RuntimeError("vLLM's converted experts' rows do not match the checkpoint's")

        return permutation

    @classmethod
    def arena_offsets(cls) -> tuple[torch.Tensor, ...]:
        """Each unpacked tensor's [rows, chunks] arena byte offsets of an expert's checkpoint rows (int64): MoePack run
        on element ids (w13's rows [gate | up], then w2), its scales' bytes marked -1."""
        if cls.chunk_offsets is not None:
            return cls.chunk_offsets

        w13_bytes, w2_bytes = Q4.W13_ROWS * Q4.HID // 2, Q4.HID * Q4.MOE_INTER // 2
        w13 = torch.arange(w13_bytes, dtype=torch.int64).view(1, Q4.W13_ROWS, Q4.HID // 2)
        w2 = torch.arange(w13_bytes, w13_bytes + w2_bytes, dtype=torch.int64).view(1, Q4.HID, Q4.MOE_INTER // 2)
        weights = dict(zip(MoePack.PROJECTIONS, (w13[:, : Q4.MOE_INTER], w13[:, Q4.MOE_INTER :], w2)))
        scale_shapes = ((Q4.MOE_INTER, Q4.HID), (Q4.MOE_INTER, Q4.HID), (Q4.HID, Q4.MOE_INTER))
        scales = {
            name: torch.full((1, rows, k_dim // Q4.NVFP4_BLOCK), -1, dtype=torch.int64)
            for name, (rows, k_dim) in zip(MoePack.PROJECTIONS, scale_shapes)
        }
        ids = MoePack.arena(weights, scales)[0]
        if ids.numel() != Q4.SM103_EXPERT_BYTES:
            raise RuntimeError(f"an expert's arena holds {ids.numel()} bytes, not {Q4.SM103_EXPERT_BYTES}")

        offset = torch.full((w13_bytes + w2_bytes,), -1, dtype=torch.int64)
        byte_positions = (ids >= 0).nonzero().flatten()
        offset[ids[byte_positions]] = byte_positions
        offsets = []
        for (name, chunk), (start, rows, row_bytes) in zip(
            cls.UNPACKED_TENSORS, ((0, Q4.W13_ROWS, Q4.HID // 2), (w13_bytes, Q4.HID, Q4.MOE_INTER // 2))
        ):
            tensor = offset[start : start + rows * row_bytes].view(rows, row_bytes // chunk, chunk)
            if (tensor[..., :1] + torch.arange(chunk) != tensor).any():  # each chunk's bytes are adjacent
                raise RuntimeError(f"MoePack splits {name}'s chunks of {chunk} bytes")
            offsets.append(tensor[..., 0])
        cls.chunk_offsets = tuple(offsets)

        return cls.chunk_offsets

    @classmethod
    def repoint(
        cls,
        holders: list[Any],
        moves: dict[int, tuple[torch.Tensor, int]],
        visited_ids: set[int],
        depth: int,
        is_check: bool = False,
    ) -> list[str]:
        """Point the tensors held by holders (attributes, lists, dicts, tuples; vLLM objects below them) that view a
        moved storage (by its address: the staging buffer and the byte offset of its copy) at the same bytes there;
        with is_check, only name those that still view it."""
        view_names = []
        for holder in holders:
            if id(holder) in visited_ids or depth > cls.MAX_DEPTH:
                continue
            visited_ids.add(id(holder))

            if isinstance(holder, torch.nn.Module):  # its own tensors and plain attributes, not its submodules
                attributes = [(key, value) for key, value in vars(holder).items() if not key.startswith("_")]
                items = [*holder._parameters.items(), *holder._buffers.items(), *attributes]
            elif isinstance(holder, dict):
                items = list(holder.items())
            elif isinstance(holder, (list, tuple)):
                items = list(enumerate(holder))
            elif type(holder).__module__.startswith(cls.KERNEL_MODULES) and hasattr(holder, "__dict__"):
                items = list(vars(holder).items())
            else:
                continue

            for key, value in items:
                if not isinstance(value, torch.Tensor):
                    view_names += cls.repoint([value], moves, visited_ids, depth + 1, is_check)
                    continue
                target = moves.get(value.untyped_storage().data_ptr()) if value.is_cuda else None
                if target is None:
                    continue
                if is_check:
                    view_names.append(f"{type(holder).__name__}.{key}")
                    continue

                staging, offset = target
                view = torch.empty(0, dtype=value.dtype, device=staging.device)
                start = offset // value.element_size() + value.storage_offset()
                view.set_(staging.untyped_storage(), start, value.shape, value.stride())
                if isinstance(value, torch.nn.Parameter):
                    value.data = view
                elif isinstance(holder, (dict, list)):
                    holder[key] = view
                elif isinstance(holder, tuple):
                    view_names.append(f"tuple.{key}")  # an immutable holder: reported by the check
                else:
                    object.__setattr__(holder, key, view)

        return view_names

    @classmethod
    def stage(cls, layer: torch.nn.Module) -> None:
        """Have a staged layer's experts in its staging buffer before its MoE runs, and start unpacking the next
        layer's."""
        layer_id = id(layer)
        if layer_id not in cls.buffer_of:
            raise RuntimeError(
                "an NVFP4 MoE layer runs whose experts were not unpacked into the staging buffers: the buffers hold "
                "another layer's"
            )

        stream = torch.cuda.current_stream()
        is_capturing = torch.cuda.is_current_stream_capturing()
        pending_event = cls.pending_prefetches.pop(layer_id, None)
        buffer = cls.buffer_of[layer_id]
        # not prefetched, or another layer's since, or a graph's own unpack
        if (
            pending_event is None
            or (pending_event is Prefetch.LOADED and is_capturing)
            or cls.buffer_layer_ids.get(buffer) != layer_id
        ):
            cls.retire(buffer, stream)
            cls.fill(layer_id)
            cls.buffer_layer_ids[buffer] = layer_id
        elif isinstance(pending_event, torch.cuda.Event):
            stream.wait_event(pending_event)

        next_layer_id = cls.next_layer.get(layer_id)
        next_event = cls.pending_prefetches.get(next_layer_id)
        if next_layer_id is not None and (next_event is None or (next_event is Prefetch.LOADED and is_capturing)):
            cls.pending_prefetches[next_layer_id] = cls.prefetch(next_layer_id, stream)

    @classmethod
    def retire(cls, buffer: int, stream: torch.cuda.Stream) -> None:
        """Order a buffer's copy on stream after any prefetch still writing it, and forget that prefetch (its layer
        copies again when it runs)."""
        for layer_id in [layer_id for layer_id in cls.pending_prefetches if cls.buffer_of[layer_id] == buffer]:
            pending_event = cls.pending_prefetches.pop(layer_id)
            if isinstance(pending_event, torch.cuda.Event):
                stream.wait_event(pending_event)

    @classmethod
    def prefetch(cls, layer_id: int, stream: torch.cuda.Stream) -> torch.cuda.Event:
        """Copy a staged layer's experts into its staging buffer on the side stream once the work queued on stream
        (the previous user of that buffer included) is done; the layer's second event marks the copy's end."""
        start_event, done_event = cls.events[layer_id]
        start_event.record(stream)
        cls.copy_stream.wait_event(start_event)
        with torch.cuda.stream(cls.copy_stream):
            cls.fill(layer_id)
        done_event.record(cls.copy_stream)
        cls.buffer_layer_ids[cls.buffer_of[layer_id]] = layer_id

        return done_event

    @classmethod
    def join(cls, layer: torch.nn.Module) -> None:
        """In a CUDA graph capture, wait for the next staged layer's copy before the layer's MoE ends: a capture's
        side stream joins back within the captured piece (eager runs wait at that layer's MoE instead)."""
        next_layer_id = cls.next_layer.get(id(layer))
        next_event = cls.pending_prefetches.get(next_layer_id)
        if isinstance(next_event, torch.cuda.Event) and torch.cuda.is_current_stream_capturing():
            torch.cuda.current_stream().wait_event(next_event)
            cls.pending_prefetches[next_layer_id] = Prefetch.JOINED

    @classmethod
    def fill(cls, layer_id: int) -> None:
        """Unpack a staged layer's experts from its arena into its staging buffer on the current stream."""
        staging = cls.staging[cls.buffer_of[layer_id]]
        offsets, _ = cls.packed_offsets(cls.layout)
        for (_, chunk), table, offset, size in zip(cls.UNPACKED_TENSORS, cls.tables[layer_id], offsets, cls.layout):
            cls.ops.unpack_chunks(cls.sources[layer_id], table, chunk, staging[offset : offset + size])

    @classmethod
    def packed_offsets(cls, sizes: list[int]) -> tuple[list[int], int]:
        """Each storage's byte offset in a layer's packed copy (after the previous one's end, ALIGN-aligned) and the
        copy's bytes."""
        offsets, end = [], 0
        for size in sizes:
            offsets.append(-(-end // cls.ALIGN) * cls.ALIGN)
            end = offsets[-1] + size

        return offsets, end
