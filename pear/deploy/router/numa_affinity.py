import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ReplicaAffinity:
    """The CPU slice, PCI device and memory node assigned to one replica process."""

    replica: int
    pci_bus: str
    cpus: frozenset[int]
    memory_node: int
    pid: int | None = None

    def __post_init__(self) -> None:
        for name in ("replica", "memory_node"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")

        if self.pid is not None and (type(self.pid) is not int or self.pid <= 0):
            raise ValueError("pid must be a positive integer or None")


@dataclass(frozen=True)
class AffinityReport:
    """Verified topology and optional process and scoped locality with shared-policy coverage."""

    replica: int
    thread_count: int
    resident_bytes: int
    local_fraction: float | None
    shared_memory_policy: str | None = None
    unbound_shared_mappings: int = 0
    unbound_shared_bytes: int = 0
    locality_scope: str | None = None
    checked_resident_bytes: int = 0
    checked_local_fraction: float | None = None


@dataclass(frozen=True)
class MemoryResidency:
    """Sampled process and scoped bytes with shared mappings without the assigned bind policy."""

    resident_bytes: int
    local_bytes: int
    unbound_shared_mappings: int
    unbound_shared_bytes: int
    checked_resident_bytes: int
    checked_local_bytes: int


class NumaAffinityVerifier:
    """Verifies CPU isolation, PCI locality, thread masks and memory residency or binding."""

    MIN_LOCAL_FRACTION = 0.95  # minimum local share of checked bytes and each recognized shared mapping
    SYS_ROOT = Path("/sys")  # kernel topology records
    PROC_ROOT = Path("/proc")  # process affinity and allocation records
    # a PCI address, its domain of four hexadecimal digits as the kernel writes it or of eight as GPU tools do
    PCI_PATTERN = re.compile(r"(?P<domain>[0-9a-fA-F]{4}|[0-9a-fA-F]{8}):[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]")
    MAX_PCI_DOMAIN = 0xFFFF  # Linux PCI domains occupy sixteen bits
    NODE_PATTERN = re.compile(r"N([0-9]+)=([0-9]+)")  # a mapping's page count on one NUMA node, in numa_maps
    SHARED_FILE_PREFIXES = ("/dev/shm/", "/memfd:", "/SYSV")  # recognizable shared-memory backing paths
    SHARED_MEMORY_POLICY = "bind"  # shared mappings require local binding unless residency mode is explicit
    SHARED_MEMORY_POLICIES = (SHARED_MEMORY_POLICY, "resident")  # the latter checks residency without binding
    LOCALITY_SCOPE = "process"  # all process pages count unless a narrower scope is explicit
    LOCALITY_SCOPES = (LOCALITY_SCOPE, "anonymous-and-shared")  # the latter leaves named file mappings out
    AFFINITY_FIELDS = ("Cpus_allowed_list", "Mems_allowed_list")  # each thread mask must appear exactly once
    START_TIME_INDEX = 19  # field 22 in proc stat, relative to the state after the parenthesized command

    def __init__(
        self,
        sys_root: Path = SYS_ROOT,
        proc_root: Path = PROC_ROOT,
        min_local_fraction: float = MIN_LOCAL_FRACTION,
        shared_memory_policy: str = SHARED_MEMORY_POLICY,
        locality_scope: str = LOCALITY_SCOPE,
    ) -> None:
        if not math.isfinite(min_local_fraction) or not 0 < min_local_fraction <= 1:
            raise ValueError("The local-memory fraction must lie in (0, 1]")
        if shared_memory_policy not in self.SHARED_MEMORY_POLICIES:
            raise ValueError("Unknown shared-memory policy")
        if locality_scope not in self.LOCALITY_SCOPES:
            raise ValueError("Unknown locality scope")

        self.sys_root = sys_root
        self.proc_root = proc_root
        self.min_local_fraction = min_local_fraction
        self.shared_memory_policy = shared_memory_policy
        self.locality_scope = locality_scope

    def verify(self, replicas: Sequence[ReplicaAffinity]) -> list[AffinityReport]:
        """Validates every allocation and fails closed on missing kernel evidence."""
        if not replicas:
            raise ValueError("At least one replica allocation is required")

        cpu_owners = {}
        pci_owners = set()
        replica_ids = set()
        reports = []
        online_cpus = self.cpu_set((self.sys_root / "devices/system/cpu/online").read_text())

        for replica in replicas:
            pci_bus = self.pci_address(replica.pci_bus)
            if replica.replica in replica_ids or pci_bus in pci_owners:
                raise ValueError("Replica indices and PCI devices must be distinct")
            replica_ids.add(replica.replica)
            pci_owners.add(pci_bus)
            if not replica.cpus or not replica.cpus <= online_cpus:
                raise ValueError("Replica CPU slices must be nonempty and online")

            self._topology(replica, pci_bus)
            for cpu in replica.cpus:
                sibling_path = self.sys_root / f"devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
                siblings = self.cpu_set(sibling_path.read_text())
                if cpu not in siblings:
                    raise ValueError("Incomplete physical-core topology")

                for sibling in siblings:
                    owner = cpu_owners.setdefault(sibling, replica.replica)
                    if owner != replica.replica:
                        raise ValueError("Replica CPU slices share a physical core")

            try:
                report = (
                    self._process(replica) if replica.pid is not None else AffinityReport(replica.replica, 0, 0, None)
                )
            except ValueError as error:
                raise ValueError(
                    f"Replica {replica.replica} (pid={replica.pid}, memory_node={replica.memory_node}): {error}"
                ) from error
            reports.append(report)

        return reports

    @staticmethod
    def cpu_set(text: str) -> frozenset[int]:
        """Parses the kernel's comma-separated CPU or NUMA range list."""
        indices = set()
        for item in text.strip().split(","):
            if not item or not re.fullmatch(r"[0-9]+(?:-[0-9]+)?", item):
                raise ValueError("Invalid CPU or NUMA range list")

            bounds = item.split("-")
            start, end = int(bounds[0]), int(bounds[-1])
            if start > end:
                raise ValueError("Descending CPU or NUMA range")
            indices.update(range(start, end + 1))

        return frozenset(indices)

    @classmethod
    def pci_address(cls, text: str) -> str:
        """Normalizes kernel and GPU-tool PCI addresses without accepting path components."""
        match = cls.PCI_PATTERN.fullmatch(text)
        if match is None:
            raise ValueError("Invalid PCI bus address")

        domain = int(match["domain"], 16)
        if domain > cls.MAX_PCI_DOMAIN:
            raise ValueError("PCI domain is outside the kernel address range")

        return f"{domain:04x}:{text.split(':', 1)[1].lower()}"

    def _topology(self, replica: ReplicaAffinity, pci_bus: str) -> None:
        """Checks that a replica's memory node is its PCI device's and that its CPUs are local to both."""
        device = self.sys_root / "bus/pci/devices" / pci_bus
        node_text = (device / "numa_node").read_text().strip()
        if not re.fullmatch(r"-1|[0-9]+", node_text):
            raise ValueError("Malformed PCI NUMA node")

        device_node = int(node_text)
        local_cpus = self.cpu_set((device / "local_cpulist").read_text())
        if device_node < 0 or device_node != replica.memory_node:
            raise ValueError("The memory node must match the PCI device's known NUMA node")

        node_path = self.sys_root / f"devices/system/node/node{device_node}/cpulist"
        node_cpus = self.cpu_set(node_path.read_text())
        if not replica.cpus <= local_cpus & node_cpus:
            raise ValueError("Replica CPUs must be local to both the PCI device and memory node")

    def _process(self, replica: ReplicaAffinity) -> AffinityReport:
        """Reports a replica process's threads and memory locality, read while its identity and threads hold."""
        process = self.proc_root / str(replica.pid)
        start_time = self._process_start(process, replica.pid)
        threads = self._threads(process, replica)

        memory = self._memory((process / "numa_maps").read_text(), replica.memory_node)
        if threads.keys() != set((process / "task").iterdir()) or start_time != self._process_start(
            process, replica.pid
        ):
            raise ValueError("The process identity or thread set changed during verification")
        if threads != self._threads(process, replica):
            raise ValueError("A thread's identity or affinity changed during verification")

        local_fraction = memory.local_bytes / memory.resident_bytes
        checked_local_fraction = memory.checked_local_bytes / memory.checked_resident_bytes
        if checked_local_fraction < self.min_local_fraction:
            raise ValueError(
                "Resident memory is below the required NUMA-local fraction "
                f"(local_fraction={checked_local_fraction}, min_local_fraction={self.min_local_fraction}, "
                f"local_bytes={memory.checked_local_bytes}, resident_bytes={memory.checked_resident_bytes}, "
                f"locality_scope={self.locality_scope})"
            )

        return AffinityReport(
            replica.replica,
            len(threads),
            memory.resident_bytes,
            local_fraction,
            self.shared_memory_policy,
            memory.unbound_shared_mappings,
            memory.unbound_shared_bytes,
            self.locality_scope,
            memory.checked_resident_bytes,
            checked_local_fraction,
        )

    def _threads(self, process: Path, replica: ReplicaAffinity) -> dict:
        """Reads each thread's start time and masks, and refuses a thread that escapes the replica's allocation."""
        threads = {}
        for task in sorted((process / "task").iterdir()):
            start_time = self._process_start(task, int(task.name))
            cpus, nodes = self._thread_masks((task / "status").read_text())
            if not cpus <= replica.cpus or replica.memory_node not in nodes:
                raise ValueError("A thread's affinity escapes its replica allocation")
            threads[task] = (start_time, cpus, nodes)

        if not threads:
            raise ValueError("No process threads are available for verification")

        return threads

    @classmethod
    def _thread_masks(cls, text: str) -> tuple[frozenset[int], frozenset[int]]:
        """Parses the allowed CPUs and NUMA nodes of a thread from its status record."""
        fields = {}
        for line in text.splitlines():
            name, delimiter, value = line.partition(":")
            if delimiter and name in cls.AFFINITY_FIELDS:
                if name in fields:
                    raise ValueError(f"Duplicate thread affinity field: {name}")
                fields[name] = value

        for name in cls.AFFINITY_FIELDS:
            if name not in fields:
                raise ValueError(f"Missing thread affinity field: {name}")

        return cls.cpu_set(fields["Cpus_allowed_list"]), cls.cpu_set(fields["Mems_allowed_list"])

    @classmethod
    def _process_start(cls, process: Path, pid: int) -> int:
        """Parses the start time that, with its ID, identifies a process or a thread."""
        process_id, delimiter, record = (process / "stat").read_text().partition(" (")
        _, closing_delimiter, suffix = record.rpartition(")")
        fields = suffix.split()
        if not delimiter or not closing_delimiter or process_id != str(pid) or len(fields) <= cls.START_TIME_INDEX:
            raise ValueError("Malformed process identity record")

        if not re.fullmatch(r"[0-9]+", fields[cls.START_TIME_INDEX]):
            raise ValueError("Invalid process start time")

        return int(fields[cls.START_TIME_INDEX])

    def _memory(self, text: str, memory_node: int) -> MemoryResidency:
        """Sums a process's resident bytes by locality, and refuses memory without the assigned binding or residency."""
        resident_bytes = 0
        local_bytes = 0
        checked_resident_bytes = 0
        checked_local_bytes = 0
        unbound_shared_mappings = 0
        unbound_shared_bytes = 0
        has_bound_anonymous_memory = False
        mapping_addresses = set()

        for line in text.splitlines():
            fields = line.split()
            if len(fields) < 2:  # each mapping begins with its address and allocation policy
                raise ValueError("Malformed NUMA mapping")
            if not re.fullmatch(r"[0-9a-fA-F]+", fields[0]):
                raise ValueError("Malformed NUMA mapping address")
            address = int(fields[0], 16)
            if address in mapping_addresses:
                raise ValueError("Duplicate NUMA mapping address")
            mapping_addresses.add(address)

            attributes, pages = self._mapping_fields(fields)
            has_anonymous_memory = int(attributes.get("anon", "0")) > 0 or "heap" in fields or "stack" in fields
            filename = attributes.get("file", "").removesuffix(r"\040(deleted)")
            has_shared_memory = filename == "/dev/zero" or filename.startswith(self.SHARED_FILE_PREFIXES)
            has_local_binding = fields[1] == f"bind:{memory_node}"
            if has_anonymous_memory or (has_shared_memory and self.shared_memory_policy == self.SHARED_MEMORY_POLICY):
                if not has_local_binding:
                    raise ValueError("Anonymous or shared memory must use the assigned node's bind policy")
            if has_shared_memory and not has_local_binding:
                unbound_shared_mappings += 1

            if not pages:
                continue

            page_bytes = int(attributes["kernelpagesize_kB"]) * 1024
            mapping_bytes = sum(pages.values()) * page_bytes
            mapping_local_bytes = pages.get(memory_node, 0) * page_bytes
            if has_shared_memory and mapping_bytes and mapping_local_bytes / mapping_bytes < self.min_local_fraction:
                raise ValueError(
                    "Shared memory is below the required NUMA-local fraction "
                    f"(mapping={fields[0]}, local_fraction={mapping_local_bytes / mapping_bytes}, "
                    f"min_local_fraction={self.min_local_fraction}, "
                    f"local_bytes={mapping_local_bytes}, resident_bytes={mapping_bytes})"
                )
            if has_anonymous_memory and mapping_bytes:
                has_bound_anonymous_memory = True
            if has_shared_memory and not has_local_binding:
                unbound_shared_bytes += mapping_bytes

            resident_bytes += mapping_bytes
            local_bytes += mapping_local_bytes
            if self.locality_scope == self.LOCALITY_SCOPE or not filename or has_anonymous_memory or has_shared_memory:
                checked_resident_bytes += mapping_bytes
                checked_local_bytes += mapping_local_bytes

        if not resident_bytes or not has_bound_anonymous_memory:
            raise ValueError("No resident bound anonymous memory is available for verification")

        return MemoryResidency(
            resident_bytes,
            local_bytes,
            unbound_shared_mappings,
            unbound_shared_bytes,
            checked_resident_bytes,
            checked_local_bytes,
        )

    @classmethod
    def _mapping_fields(cls, fields: list[str]) -> tuple[dict[str, str], dict[int, int]]:
        """Parses a NUMA mapping's attributes by name and its page counts by node."""
        attributes = {}
        pages = {}

        for field in fields[2:]:  # address and policy precede mapping attributes
            if field.startswith("N"):
                match = cls.NODE_PATTERN.fullmatch(field)
                if match is None or int(match[1]) in pages:
                    raise ValueError("Malformed or duplicate NUMA node residency")
                pages[int(match[1])] = int(match[2])
            elif field in {"anon", "file", "kernelpagesize_kB"}:
                raise ValueError("Missing separator in NUMA mapping attribute")
            elif "=" in field:
                name, value = field.split("=", 1)
                if name in attributes:
                    raise ValueError("Duplicate NUMA mapping attribute")
                if name in {"anon", "kernelpagesize_kB"}:
                    if not re.fullmatch(r"[0-9]+", value) or (name == "kernelpagesize_kB" and int(value) == 0):
                        raise ValueError("Invalid NUMA page count or size")
                attributes[name] = value

        if pages and "kernelpagesize_kB" not in attributes:
            raise ValueError("Missing NUMA page size for node residency")

        return attributes, pages
