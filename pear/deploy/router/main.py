import argparse
from pathlib import Path

import uvloop
from aiohttp import web
from omegaconf import DictConfig, OmegaConf

from pear.deploy.router.proxy_monitor import ProxyMonitor
from pear.deploy.router.router import PrefixAwareRouter
from pear.deploy.router.stream_proxy import ProxyConfig, StreamingProxy


class RouterCommand:
    """Runs the streaming router of a node's replicas from its one config."""

    def __init__(self, config: DictConfig) -> None:
        self.config = config  # pear/configs/router.yaml's keys, as a node's launcher writes them

    @classmethod
    def from_cli(cls) -> "RouterCommand":
        """The router of the config a command line names."""
        parser = argparse.ArgumentParser(description="Serve the prefix-aware streaming router.")
        parser.add_argument("--config", type=Path, required=True)

        return cls(OmegaConf.load(parser.parse_args().config))

    def run(self) -> None:
        """Starts uvloop with immediate request cancellation when clients disconnect."""
        backlog = self.config.backlog
        if type(backlog) is not int or backlog <= 0:
            raise ValueError("backlog must be a positive integer")

        web.run_app(
            self.application(),
            host=self.config.host,
            port=self.config.port,
            backlog=backlog,
            loop=uvloop.new_event_loop(),
            handler_cancellation=True,
            access_log=None,
        )

    async def application(self) -> web.Application:
        """Constructs the router and owns the monitor alongside its transport session."""
        replica_urls = list(self.config.replica_urls)
        router = PrefixAwareRouter(self.config.policy, len(replica_urls))
        proxy = StreamingProxy(router, replica_urls, ProxyConfig(**self.config.proxy))
        app = proxy.application()
        app.cleanup_ctx.append(ProxyMonitor(proxy).lifecycle)

        return app


def main() -> None:
    RouterCommand.from_cli().run()


if __name__ == "__main__":
    main()
