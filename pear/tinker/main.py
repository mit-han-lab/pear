import hydra
from omegaconf import DictConfig

from pear.tinker.async_trainer import AsyncTrainer


@hydra.main(config_path="../configs/tinker", config_name="training", version_base=None)
def main(config: DictConfig) -> None:
    AsyncTrainer(config).run()


if __name__ == "__main__":
    main()
