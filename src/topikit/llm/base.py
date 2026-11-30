"""LLM client interface: what a step needs from a chat model, and its settings."""

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from pydantic import Field, NonNegativeInt, PositiveInt, SecretStr, field_validator

from nuikit.config import Schema


class LLMConfig(Schema):
    """Settings of the chat model that steps call."""

    model: str | None = Field(
        default=None, description="null: no LLM, steps that call one are refused"
    )
    base_url: str | None = Field(
        default=None, description="null: OPENAI_BASE_URL, else the OpenAI API"
    )
    api_key: SecretStr | None = Field(
        default=None,
        description="required when model is set, also for an endpoint that checks none",
    )
    max_concurrent_requests: PositiveInt = 128
    max_retries: NonNegativeInt = Field(
        default=5,
        description="per request, by the openai client: connection errors, "
        "timeouts, 408, 409, 429 and 5xx",
    )

    @field_validator("model", "base_url", "api_key", mode="before")
    @classmethod
    def _empty_is_unset(cls, value: Any) -> Any:
        """Read an empty value, such as `LLM_API_KEY=` in .env, as not set."""
        return None if value == "" else value


class LLMClient(Protocol):
    """Chat model that answers each prompt by calling one tool."""

    def call_tool(
        self, prompts: Sequence[str], *, system_prompt: str, tool: Mapping[str, Any]
    ) -> list[dict[str, Any] | None]:
        """Return the tool arguments the model gave for each prompt, in order.

        Args:
            prompts: user messages, one request each.
            system_prompt: system message of every request.
            tool: function definition in the OpenAI format: `name`, `description`
                and `parameters`, a JSON schema.

        Returns:
            One item per prompt; None where the request failed or the model did not
            call the tool with a JSON object.
        """
        ...

    def check(self) -> None:
        """Raise ConfigError unless the model answers a request with a tool call."""
        ...
