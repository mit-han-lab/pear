import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from omegaconf import DictConfig, OmegaConf

from pear.deploy.router.prefix_shadow import ReplicaPrefixShadow
from pear.deploy.router.replica_load import ReplicaLoad
from pear.utils.logging_utils import get_logger

logger = get_logger(__name__, default_level="INFO")


@dataclass
class RouteDecision:
    """Where the router sent one request, what of its prompt the replica held and the prefill it queued there."""

    replica: int
    hot_units: int  # the prompt's leading units in the replica's HBM
    warm_units: int  # the prompt's leading units in its HBM or its host tier
    pending_units: int  # the prefill the request adds to the replica's queue until its first output
    digests: list[int]  # of the prompt's blocks, which the replica's HBM holds until the request is released
    is_prefilling: bool = True
    is_failed: bool = False  # set when the upstream failed before streaming any output


class PrefixAwareRouter:
    """The router of a node's replicas: a prompt goes where its prefill ends first, by the prefix held and the load."""

    # the router's defaults, which a node's launcher composes a router's config from: their policy is this class's
    ROUTER_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "router.yaml"
    ROOT_DIGEST = 0  # the digest a prompt's first block chains from
    # the lowest and highest value of each number of the policy: a NaN or an infinity in its YAML would leave the
    # costs unordered or equal, a zero limit would divide by zero, and a promotion costs no more than a prefill
    CONFIG_RANGES = {
        "block_units": (1, math.inf),
        "hbm_blocks": (0, math.inf),
        "host_blocks": (0, math.inf),
        "promote_cost": (0.0, 1.0),
        "running_weight": (0.0, math.inf),
        "kv_weight": (0.0, math.inf),
        "max_running_requests": (1, math.inf),
        "max_pending_prefill_units": (1, math.inf),
        "max_kv_usage": (0.0, 1.0),
        "max_request_spread": (1, math.inf),
        "calibration_kv_usage": (0.0, 1.0),
    }

    INT_KEYS = frozenset(
        {
            "block_units",
            "hbm_blocks",
            "host_blocks",
            "max_running_requests",
            "max_pending_prefill_units",
            "max_request_spread",
        }
    )

    def __init__(self, config: DictConfig, replica_count: int) -> None:
        for key, (low, high) in self.CONFIG_RANGES.items():
            value = config[key]
            if isinstance(value, bool) or not (math.isfinite(value) and low <= value <= high):
                raise ValueError(f"the router policy's {key} is {value}, not a finite number in [{low}, {high}]")
            if key in self.INT_KEYS and not isinstance(value, int):
                raise ValueError(f"the router policy's {key} is {value}, not an integer in [{low}, {high}]")

        # the numbers as plain attributes: a DictConfig's attribute read walks its node, and every route reads them
        # for each replica
        self.config = SimpleNamespace(**OmegaConf.to_container(config, resolve=True))
        self.shadows = [ReplicaPrefixShadow(config.hbm_blocks, config.host_blocks) for _ in range(replica_count)]
        self.loads = [ReplicaLoad() for _ in range(replica_count)]

    def select(self, prompt: str) -> RouteDecision:
        """Routes a request by its prompt key and counts it on its replica until it is released."""
        digests = self.digests(prompt)
        matches = [shadow.match(digests) for shadow in self.shadows]
        units = [
            (hot_blocks * self.config.block_units, warm_blocks * self.config.block_units)
            for hot_blocks, warm_blocks in matches
        ]

        # past the saturated replicas, unless all are: then the queue that drains first takes it
        requests = [load.requests() for load in self.loads]
        candidates = [replica for replica, load in enumerate(self.loads) if not load.is_saturated(self.config)]
        candidates = candidates or range(len(self.loads))

        # and past those max_request_spread requests ahead of the least loaded: a prefix's holder otherwise keeps every
        # request that shares it, and a replica that never held it stays idle
        spread_limit = min(requests[replica] for replica in candidates) + self.config.max_request_spread
        replica = min(
            (replica for replica in candidates if requests[replica] < spread_limit),
            key=lambda index: (self.cost(self.loads[index], len(prompt), *units[index]), requests[index], index),
        )

        hot_units, warm_units = units[replica]
        decision = RouteDecision(replica, hot_units, warm_units, len(prompt) - warm_units, digests)
        self.shadows[replica].place(digests)
        self.loads[replica].routed_requests += 1
        self.loads[replica].pending_prefill_units += decision.pending_units

        return decision

    def first_output(self, decision: RouteDecision) -> None:
        """Takes a request's prefill off its replica's queue at its first output, and counts its blocks as allocated."""
        if decision.is_prefilling:
            decision.is_prefilling = False
            self.loads[decision.replica].pending_prefill_units -= decision.pending_units
            self.shadows[decision.replica].stream(decision.digests)

    def release(self, decision: RouteDecision) -> None:
        """Takes a request off its replica once its stream ends, however it ends, and lets its HBM drop its blocks."""
        evict = decision.is_failed and decision.is_prefilling
        if evict:
            decision.is_prefilling = False
            self.loads[decision.replica].pending_prefill_units -= decision.pending_units
        else:
            self.first_output(decision)
        self.loads[decision.replica].routed_requests -= 1
        self.shadows[decision.replica].release(decision.digests, evict=evict)

    def observe(self, replica: int, running_requests: float, waiting_requests: float, kv_usage: float) -> None:
        """Records a replica's engine metrics, and sizes its HBM picture by the fraction of its KV cache in use."""
        self.loads[replica].reported_requests = running_requests + waiting_requests
        self.loads[replica].kv_usage = kv_usage

        shadow = self.shadows[replica]
        was_calibrated = shadow.is_calibrated
        shadow.calibrate(kv_usage, self.config.calibration_kv_usage)
        if shadow.is_calibrated and not was_calibrated:
            logger.info(
                "Replica %d's KV cache usage %.3f sizes its HBM picture at %.0f of %d blocks, from %d streaming blocks",
                replica,
                kv_usage,
                shadow.hbm_capacity,
                shadow.hbm_blocks,
                len(shadow.streaming_blocks),
            )

    def digests(self, prompt: str) -> list[int]:
        """The digests of a prompt key's whole blocks, each over the prefix that ends with it."""
        block_units = self.config.block_units
        digests = []
        digest = self.ROOT_DIGEST
        for start in range(0, len(prompt) - block_units + 1, block_units):
            digest = hash((digest, prompt[start : start + block_units]))
            digests.append(digest)

        return digests

    def cost(self, load: ReplicaLoad, prompt_units: int, hot_units: int, warm_units: int) -> float:
        """The cost of a prompt on a replica: the prefill queued there and its own, its requests and its KV usage."""
        config = self.config
        prefill_units = prompt_units - warm_units + config.promote_cost * (warm_units - hot_units)

        return (
            (load.pending_prefill_units + prefill_units) / config.max_pending_prefill_units
            + config.running_weight * load.requests() / config.max_running_requests
            + config.kv_weight * load.kv_usage
        )
