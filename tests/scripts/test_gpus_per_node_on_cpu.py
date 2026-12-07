import subprocess

import pytest

from repository import REPO

SCRIPT = REPO / "scripts" / "gpus_per_node.sh"


class GpusPerNode:
    """The GPUS_PER_NODE a recipe gets from scripts/gpus_per_node.sh, sourced in a shell of only the given variables."""

    @staticmethod
    def sourced(**variables: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", "-c", f'source "{SCRIPT}" && echo "$GPUS_PER_NODE"'],
            env={"PATH": "/usr/bin:/bin", **variables},
            capture_output=True,
            text=True,
        )


@pytest.mark.parametrize(("gpu", "gpus"), [("gb300", "4"), ("h100", "8")])
def test_a_known_gpu_gives_its_machine_s_gpus(gpu, gpus):
    process = GpusPerNode.sourced(GPU=gpu)

    assert process.returncode == 0 and process.stdout.strip() == gpus


def test_gpus_per_node_set_stands_for_a_machine_of_any_other_gpu():
    process = GpusPerNode.sourced(GPU="b200", GPUS_PER_NODE="8")

    assert process.returncode == 0 and process.stdout.strip() == "8"


def test_an_unknown_gpu_without_gpus_per_node_ends_the_recipe():
    process = GpusPerNode.sourced(GPU="b200")

    assert process.returncode != 0 and "unknown GPU b200" in process.stderr
