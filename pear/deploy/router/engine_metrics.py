import math
from collections.abc import Collection, Iterator

from prometheus_client.parser import text_string_to_metric_families
from prometheus_client.samples import Sample


class EngineMetrics:
    """One reading of a replica engine's Prometheus metrics: its load, which the router routes by, and the size of its
    KV cache, which the node launcher sizes the router's picture of the replica by."""

    PATH = "/metrics"  # the engine's route of its metrics
    # the engine's gauges the router routes by: its running requests, its waiting ones and its KV cache usage
    RUNNING_REQUESTS = "vllm:num_requests_running"
    WAITING_REQUESTS = "vllm:num_requests_waiting"
    KV_USAGE = "vllm:kv_cache_usage_perc"
    # the engine's gauge whose labels are its cache config's fields, its KV cache's tokens among them
    CACHE_INFO = "vllm:cache_config_info"
    CACHE_TOKENS_LABEL = "kv_cache_size_tokens"

    def __init__(self, text: str) -> None:
        self.text = text  # the engine's answer on PATH

    def load(self) -> tuple[float, float, float]:
        """The engine's running requests, its waiting ones and the fraction of its KV cache in use: the queue gauges
        summed over their series, the cache usage the largest of its series."""
        readings = {self.RUNNING_REQUESTS: [], self.WAITING_REQUESTS: [], self.KV_USAGE: []}
        series = set()

        try:
            for sample in self.samples(readings):
                identity = (sample.name, frozenset(sample.labels.items()))
                if identity in series:
                    raise ValueError("Duplicate replica metric series")
                series.add(identity)
                value = float(sample.value)
                if not math.isfinite(value) or value < 0:
                    raise ValueError("Invalid replica gauge")
                readings[sample.name].append(value)
        except OverflowError as error:
            raise ValueError("Replica metrics exceed the numeric range") from error

        if not all(readings.values()) or max(readings[self.KV_USAGE]) > 1:
            raise ValueError("Incomplete or out-of-range replica metrics")

        running_requests = sum(readings[self.RUNNING_REQUESTS])
        waiting_requests = sum(readings[self.WAITING_REQUESTS])
        if not math.isfinite(running_requests + waiting_requests):
            raise ValueError("Replica queue totals must remain finite")

        return running_requests, waiting_requests, max(readings[self.KV_USAGE])

    def cache_tokens(self) -> int:
        """The tokens of the engine's KV cache."""
        labels = next((sample.labels for sample in self.samples({self.CACHE_INFO})), {})
        cache_tokens = labels.get(self.CACHE_TOKENS_LABEL, "")
        if not cache_tokens.isdigit():
            raise ValueError("The engine's metrics report no KV cache size")

        return int(cache_tokens)

    def samples(self, names: Collection[str]) -> Iterator[Sample]:
        """The reading's samples of some gauges, in its order."""
        for family in text_string_to_metric_families(self.text):
            for sample in family.samples:
                if sample.name in names:
                    yield sample
