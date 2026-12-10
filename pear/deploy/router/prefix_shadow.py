from collections import OrderedDict


class ReplicaPrefixShadow:
    """The router's picture of one replica's two cache tiers: the prefix blocks it sent there."""

    # evicted blocks the host tier remembers per block it holds: a block saved again within about as many turnovers of
    # the tier counts as asked for again, as in the engine's host tier
    EVICTED_BLOCKS_PER_HOST_BLOCK = 4

    def __init__(self, hbm_blocks: int, host_blocks: int) -> None:
        self.hbm_blocks = hbm_blocks
        self.host_blocks = host_blocks
        # HBM's blocks as its prefix cache keeps them, each with the count of running requests that hold it: it cannot
        # drop those, and drops the others least recently released first
        self.hbm: dict[int, int] = {}
        self.released_blocks: OrderedDict[int, None] = OrderedDict()
        # the blocks HBM holds before it drops one, at most hbm_blocks, as its engine's KV cache usage last sized them
        self.hbm_capacity: float = hbm_blocks
        self.is_calibrated = False  # whether its engine's KV cache usage has sized HBM
        # the blocks of the requests that stream output, each with their count: the engine allocated their pages
        self.streaming_blocks: dict[int, int] = {}
        # the host tier's blocks, each with whether its prefix is asked for again: it saves a copy of each block the
        # replica serves, so it holds a block whether or not HBM still does, and drops the blocks asked for once first
        self.host: dict[int, bool] = {}
        # its blocks by that mark, not asked for again first, each least recently used first
        self.host_queues: tuple[OrderedDict[int, None], OrderedDict[int, None]] = (OrderedDict(), OrderedDict())
        self.host_evictions: OrderedDict[int, bool] = OrderedDict()  # the latest blocks it dropped, oldest first

    def match(self, digests: list[int]) -> tuple[int, int]:
        """Returns the leading blocks of a prompt held in HBM, and those held in HBM or in the host tier."""
        hot_blocks = 0
        while hot_blocks < len(digests) and digests[hot_blocks] in self.hbm:
            hot_blocks += 1

        warm_blocks = hot_blocks
        while warm_blocks < len(digests) and (digests[warm_blocks] in self.hbm or digests[warm_blocks] in self.host):
            warm_blocks += 1

        return hot_blocks, warm_blocks

    def place(self, digests: list[int]) -> None:
        """Holds a routed prompt's blocks in HBM until its release, and saves them in the host tier."""
        if self.hbm_blocks:
            for digest in digests:
                self.released_blocks.pop(digest, None)
                self.hbm[digest] = self.hbm.get(digest, 0) + 1
            self._drop_released()

        if self.host_blocks:
            self._save(digests)

    def stream(self, digests: list[int]) -> None:
        """Counts a routed request's blocks as allocated by the engine, once the request streams its first output."""
        if self.hbm_blocks:
            for digest in digests:
                self.streaming_blocks[digest] = self.streaming_blocks.get(digest, 0) + 1

    def calibrate(self, kv_usage: float, calibration_kv_usage: float) -> None:
        """Sizes HBM from its engine's KV cache usage past calibration_kv_usage, and drops the blocks past that size."""
        # the blocks of the requests that stream output fill that share of the engine's KV cache
        if self.streaming_blocks and kv_usage > calibration_kv_usage:
            self.hbm_capacity = min(self.hbm_blocks, len(self.streaming_blocks) / kv_usage)
            self.is_calibrated = True
            self._drop_released()

    def release(self, digests: list[int], *, evict: bool = False) -> None:
        """Takes a finished request's blocks off those streaming, and off HBM's held ones once no request holds them."""
        if self.hbm_blocks:
            # deepest block first, so a prefix is more recent than its extensions and outlives them
            for digest in reversed(digests):
                if digest in self.streaming_blocks:
                    self.streaming_blocks[digest] -= 1
                    if not self.streaming_blocks[digest]:
                        del self.streaming_blocks[digest]
                if digest in self.hbm:
                    self.hbm[digest] -= 1
                    if not self.hbm[digest]:
                        if evict:
                            del self.hbm[digest]
                            self.released_blocks.pop(digest, None)
                        else:
                            self.released_blocks[digest] = None
            self._drop_released()

        if evict and self.host_blocks:
            for digest in digests:
                if digest not in self.hbm and digest in self.host:
                    is_reused = self.host.pop(digest)
                    self.host_queues[is_reused].pop(digest, None)

    def _save(self, digests: list[int]) -> None:
        """Saves a prompt's blocks in the host tier as the engine's host tier does, then drops the tier's overflow."""
        # its lookup finds the leading blocks the tier holds: their prefix is asked for again
        for digest in digests:
            if digest not in self.host:
                break
            if not self.host[digest]:
                del self.host_queues[False][digest]
                self.host[digest] = True

        # a new block is asked for again when the tier dropped it not long before or when its parent is
        is_parent_reused = False
        for digest in digests:
            if digest not in self.host:
                self.host[digest] = self.host_evictions.pop(digest, False) or is_parent_reused
            is_parent_reused = self.host[digest]

        # deepest block first, as for HBM
        for digest in reversed(digests):
            queue = self.host_queues[self.host[digest]]
            queue[digest] = None
            queue.move_to_end(digest)

        # the least recently used block asked for once goes first, one asked for again only when none is left
        while len(self.host) > self.host_blocks:
            digest = (self.host_queues[False] or self.host_queues[True]).popitem(last=False)[0]
            del self.host[digest]
            self.host_evictions[digest] = True
            if len(self.host_evictions) > self.EVICTED_BLOCKS_PER_HOST_BLOCK * self.host_blocks:
                self.host_evictions.popitem(last=False)

    def _drop_released(self) -> None:
        """Drops HBM's least recently released blocks while it holds more than its capacity."""
        while len(self.hbm) > self.hbm_capacity and self.released_blocks:
            del self.hbm[self.released_blocks.popitem(last=False)[0]]
