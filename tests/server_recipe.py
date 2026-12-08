from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig

from repository import REPO

SERVER_RECIPE_DIR = REPO / "examples/models/qwen3_8_27b_pear/deploy"  # the server's recipe and its gpu/ files


class ServerRecipeConfig:
    """The server's config as run_server.sh composes it: the recipe's directory searched for gpu/<GPU>.yaml, which
    overrides the family's deploy config."""

    @classmethod
    def of(cls, gpu: str) -> DictConfig:
        return cls.of_arguments([f"--config-dir={SERVER_RECIPE_DIR}", "+qwen3_5=deploy", f"+gpu={gpu}", "model=/model"])

    @staticmethod
    def of_arguments(arguments: list[str]) -> DictConfig:
        """The server's config of a command's Hydra arguments: its overrides, and each --config-dir searched after the
        model families, from the repository's root."""
        config_dirs = [argument.split("=", 1)[1] for argument in arguments if argument.startswith("--config-dir=")]
        overrides = [argument for argument in arguments if not argument.startswith("--config-dir=")]
        search_path = ",".join(["pkg://pear.models", *(f"file://{REPO / directory}" for directory in config_dirs)])
        GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=str(REPO / "pear" / "configs"), version_base=None):
            return compose(config_name="server", overrides=[f"hydra.searchpath=[{search_path}]", *overrides])
