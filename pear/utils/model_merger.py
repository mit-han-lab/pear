from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from omegaconf import OmegaConf


def export_tinker(checkpoint: str, output: Path, config_path: Path | None = None, export_format: str = "model") -> None:
    """Resolve a PEAR checkpoint and delegate external-weight export and conversion to Cookbook."""
    if output.exists():
        raise FileExistsError(f"output directory already exists: {output}")
    if not checkpoint.startswith("tinker://"):
        root = Path(checkpoint)
        manifest = root if root.is_file() else root / "latest.json"
        if not manifest.is_file():
            manifest = root / "ckpt/latest.json"
        checkpoint = json.loads(manifest.read_text())["model_path"]
        if config_path is None:
            config_path = manifest.parent.parent / "training.yaml"
    if config_path is None or not config_path.is_file():
        raise ValueError("set RUN_CONFIG to the Tinker run's training.yaml to select its pinned base-model revision")
    config = OmegaConf.load(config_path)
    service_model = OmegaConf.select(config, "tinker.base_model")
    revision = OmegaConf.select(config, "tinker.model_revision")
    if not service_model or not revision:
        raise ValueError(f"{config_path} must specify tinker.base_model and tinker.model_revision")
    base_model = service_model.split(":")[0]

    # These dependencies stay optional for verl exports.
    import tinker
    from huggingface_hub import snapshot_download
    from tinker_cookbook import weights

    parsed = tinker.ParsedCheckpointTinkerPath.from_tinker_path(checkpoint)
    if parsed.checkpoint_type == "sampler":
        raise ValueError(
            "export a persistent training checkpoint or external weights; sampler checkpoints are ephemeral"
        )
    info = tinker.RestClient().get_weights_info_by_tinker_path(checkpoint).result()
    if info.base_model.split(":")[0] != base_model:
        raise ValueError(f"checkpoint base model {info.base_model} differs from the run's {service_model}")
    with TemporaryDirectory(prefix="pear-tinker-export-") as temporary:
        # Cookbook restores training checkpoints, calls save_weights_external, downloads/decrypts the
        # adapter, and deletes its temporary service export. External-weight paths download directly.
        print(f"Downloading external weights for {checkpoint}", flush=True)
        adapter = weights.download(tinker_path=checkpoint, output_dir=str(Path(temporary) / "adapter"))
        if list(Path(adapter).glob("*.age")):
            raise ValueError("this external export is encrypted; pass its training checkpoint for automatic decryption")
        # Cookbook accepts a local snapshot, so its tokenizer, processor and weights use the run's revision.
        print(f"Loading {base_model} at revision {revision}", flush=True)
        base = snapshot_download(repo_id=base_model, revision=revision)
        options = {
            "base_model": base,
            "adapter_path": adapter,
            "output_path": str(output),
            "trust_remote_code": bool(
                OmegaConf.select(config, "actor_rollout_ref.model.trust_remote_code", default=False)
            ),
        }
        print(f"Writing {export_format} to {output}", flush=True)
        if export_format == "adapter":
            weights.build_lora_adapter(**options)
            # A portable PEFT adapter must name the pinned Hub model, not this machine's cache directory.
            path = output / "adapter_config.json"
            metadata = json.loads(path.read_text())
            metadata.update(base_model_name_or_path=base_model, revision=revision)
            path.write_text(json.dumps(metadata, indent=2) + "\n")
        else:
            weights.build_hf_model(**options, merge_strategy="shard", device="cpu")


class PearModelMerger:
    """verl's model merger with the fp32 modules of a PEAR run: the weights the run's replicas load in fp32
    (rollout.fp32_modules in its config) are written in fp32, the others in bf16."""

    FP32_MODULES_KEY = "actor_rollout_ref.rollout.fp32_modules"  # in a run's config

    def __init__(self, config_path: Path, verl_arguments: list[str]) -> None:
        self.config_path = config_path  # what Hydra recorded at the run's launch
        self.verl_arguments = verl_arguments  # verl's command line, which names no fp32 module

    @classmethod
    def from_command_line(cls) -> PearModelMerger:
        """The merger of the command line: --config, then verl's own arguments (scripts/export_checkpoint.sh)."""
        parser = argparse.ArgumentParser(description=cls.__doc__)
        parser.add_argument("--config", type=Path, required=True, help="the config Hydra recorded at the run's launch")

        args, verl_arguments = parser.parse_known_args()

        return cls(args.config, verl_arguments)

    def run(self) -> None:
        fp32_modules = OmegaConf.select(OmegaConf.load(self.config_path), self.FP32_MODULES_KEY)
        # PEAR's trainer config always holds the key, [] for none: a file without it is not a run's config
        if fp32_modules is None:
            raise ValueError(f"{self.config_path} holds no {self.FP32_MODULES_KEY}: it is not the config of a PEAR run")

        command = [sys.executable, "-m", "verl.model_merger", *self.verl_arguments, "--fp32_modules", *fp32_modules]
        os.execv(sys.executable, command)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--tinker"]:
        parser = argparse.ArgumentParser(description="Export a Tinker checkpoint with Cookbook's weight utilities")
        parser.add_argument("--tinker", required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--config", type=Path)
        parser.add_argument("--format", choices=("model", "adapter"), default="model")
        args = parser.parse_args()
        export_tinker(args.tinker, args.output, args.config, args.format)
    else:
        PearModelMerger.from_command_line().run()
