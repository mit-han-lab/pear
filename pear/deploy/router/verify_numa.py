import argparse
import json
from collections.abc import Hashable
from dataclasses import asdict
from pathlib import Path

import yaml

from pear.deploy.router.numa_affinity import NumaAffinityVerifier, ReplicaAffinity


class PlacementLoader(yaml.SafeLoader):
    """Loads safe YAML placement records without discarding repeated mapping declarations."""

    MERGE_KEY = object()  # merge directives are distinct from quoted string keys

    def construct_document(self, node: yaml.Node) -> object:
        """Checks explicit keys throughout the alias graph before expanding merge defaults."""
        node_stack = [node]
        visited_nodes = set()

        while node_stack:
            current_node = node_stack.pop()
            if current_node in visited_nodes:
                continue
            visited_nodes.add(current_node)

            if isinstance(current_node, yaml.MappingNode):
                self._mapping_keys(current_node)
                node_stack.extend(child for pair in current_node.value for child in pair)
            elif isinstance(current_node, yaml.SequenceNode):
                node_stack.extend(current_node.value)

        return super().construct_document(node)

    def _mapping_keys(self, node: yaml.MappingNode) -> None:
        """Refuses a mapping that declares a key twice, a merge directive included."""
        keys = set()

        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                key = self.MERGE_KEY
            elif key_node.tag == "tag:yaml.org,2002:value":
                key = key_node.value
            else:
                key = self.construct_object(key_node)
            if not isinstance(key, Hashable):
                raise yaml.constructor.ConstructorError(
                    "while constructing a placement mapping", node.start_mark, "unhashable key", key_node.start_mark
                )
            if key in keys:
                raise yaml.constructor.ConstructorError(
                    "while constructing a placement mapping",
                    node.start_mark,
                    f"duplicate key: {key_node.value}",
                    key_node.start_mark,
                )
            keys.add(key)


class NumaCommand:
    """Validates a runtime placement manifest and emits process-locality evidence."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args

    @classmethod
    def from_cli(cls) -> "NumaCommand":
        """Parses a manifest of replica indices, PCI addresses, CPU ranges, nodes and optional process IDs."""
        parser = argparse.ArgumentParser(description="Verify replica CPU and memory locality.")
        parser.add_argument("manifest", type=Path)
        parser.add_argument("--sys-root", type=Path, default=NumaAffinityVerifier.SYS_ROOT)
        parser.add_argument("--proc-root", type=Path, default=NumaAffinityVerifier.PROC_ROOT)
        parser.add_argument("--min-local-fraction", type=float, default=NumaAffinityVerifier.MIN_LOCAL_FRACTION)
        parser.add_argument(
            "--shared-memory-policy",
            choices=NumaAffinityVerifier.SHARED_MEMORY_POLICIES,
            default=NumaAffinityVerifier.SHARED_MEMORY_POLICY,
            help="Require shared mappings to bind locally, or check their sampled residency without requiring binding.",
        )
        parser.add_argument(
            "--locality-scope",
            choices=NumaAffinityVerifier.LOCALITY_SCOPES,
            default=NumaAffinityVerifier.LOCALITY_SCOPE,
            help="Check all process pages, or exclude named file mappings without anonymous or recognized shared memory.",
        )

        return cls(parser.parse_args())

    def run(self) -> None:
        """Reads the placement manifest and prints reports only after all replicas verify."""
        config = yaml.load(self.args.manifest.read_text(), Loader=PlacementLoader)
        replicas = [
            ReplicaAffinity(
                replica=entry["replica"],
                pci_bus=entry["pci_bus"],
                cpus=NumaAffinityVerifier.cpu_set(str(entry["cpus"])),
                memory_node=entry["memory_node"],
                pid=entry.get("pid"),
            )
            for entry in config["replicas"]
        ]
        verifier = NumaAffinityVerifier(
            self.args.sys_root,
            self.args.proc_root,
            self.args.min_local_fraction,
            self.args.shared_memory_policy,
            self.args.locality_scope,
        )
        reports = verifier.verify(replicas)
        print(json.dumps([asdict(report) for report in reports]))


def main() -> None:
    NumaCommand.from_cli().run()


if __name__ == "__main__":
    main()
