from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig

from repository import REPO

SERVER_RECIPE_DIR = REPO / "examples/models/qwen3_8_27b_pear/deploy"  # the server's recipe and its gpu/ files
QWEN4_SERVER_RECIPE_DIR = REPO / "examples/models/qwen4_35b_a3b/deploy"  # Qwen4's server recipe and its gpu/ files


class ServerRecipeConfig:
    """The server's config as run_server.sh composes it: the recipe's directory searched for gpu/<GPU>.yaml, which
    overrides the family's deploy config."""

    RECIPE_DIR = SERVER_RECIPE_DIR
    FAMILY = "qwen3_5"  # the family whose deploy config the recipe composes

    @classmethod
    def of(cls, gpu: str) -> DictConfig:
        overrides = [
            f"hydra.searchpath=[pkg://pear.models,file://{cls.RECIPE_DIR}]",
            f"+{cls.FAMILY}=deploy",
            f"+gpu={gpu}",
        ]
        GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=str(REPO / "pear" / "configs"), version_base=None):
            return compose(config_name="server", overrides=[*overrides, "model=/model"])


class Qwen4ServerRecipeConfig(ServerRecipeConfig):
    """Qwen4-35B-A3B's server's config as its run_server.sh composes it."""

    RECIPE_DIR = QWEN4_SERVER_RECIPE_DIR
    FAMILY = "qwen4_moe"
