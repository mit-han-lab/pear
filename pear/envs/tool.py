from __future__ import annotations

from typing import Any

from pear.envs.conversation import EnvironmentConversation
from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionParametersSchema, OpenAIFunctionSchema, OpenAIFunctionToolSchema
from verl.utils.import_utils import resolve_config_path


class EnvironmentTool(EnvironmentConversation, BaseTool):
    """An environment family as verl's agent loop sees it: the family's conversation as the tool a row selects."""

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema | None = None) -> None:
        # one instance per agent-loop process (PEAR's trainer config keeps verl's dataset from building the tools on
        # the driver); the loop's episodes run on its client
        EnvironmentConversation.__init__(self, config)
        BaseTool.__init__(self, config, tool_schema)

    @staticmethod
    def load_configs(tool_config_path: str) -> list[dict[str, Any]]:
        """Returns the config of every tool of a tool config file, the variables it names resolved in this process."""
        return EnvironmentConversation.configs(resolve_config_path(tool_config_path))

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        # verl's BaseTool requires a named schema and keys its tools by that name: the tool config's env class, by
        # which a row selects its tool (EpisodeDataset); the model never sees the schema (the system prompt carries the
        # protocol)
        return OpenAIFunctionToolSchema(
            type="function",
            function=OpenAIFunctionSchema(
                name=self.config["env_class"],
                description="Execute the next action and return the observation.",
                parameters=OpenAIFunctionParametersSchema(type="object", properties={}),
            ),
        )
