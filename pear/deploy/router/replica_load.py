from dataclasses import dataclass
from types import SimpleNamespace


@dataclass
class ReplicaLoad:
    """What one replica has to do: the requests the router sent it, the prefill they queue and its engine's report."""

    routed_requests: int = 0  # sent by the router and not yet released
    pending_prefill_units: int = 0  # of the routed requests whose first output has not arrived
    reported_requests: float = 0.0  # running and waiting, as the engine's metrics last said
    kv_usage: float = 0.0  # the fraction of its KV cache in use, as the engine's metrics last said

    def requests(self) -> float:
        """The requests on the replica: the router's own count, or the engine's when that is larger."""
        return max(self.routed_requests, self.reported_requests)

    def is_saturated(self, config: SimpleNamespace) -> bool:
        """Whether the replica takes no request while another replica has room: its queue or its KV cache is full."""
        return (
            self.requests() >= config.max_running_requests
            or self.pending_prefill_units >= config.max_pending_prefill_units
            or self.kv_usage >= config.max_kv_usage
        )
