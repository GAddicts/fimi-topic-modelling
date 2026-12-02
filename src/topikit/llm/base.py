"""LLM client interface: what a step needs from a chat model, and its settings."""

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from pydantic import Field, NonNegativeInt, PositiveInt, SecretStr, field_validator

from nuikit.config import Schema


class LLMConfig(Schema):
    """Settings of the chat model that steps call."""

    model: str | None = Field(
        default=None,
        description="litellm model id, provider first: `anthropic/<model>`, "
        "`gemini/<model>`, `openai/<model>`, the last also for a self-hosted "
        "OpenAI-compatible server named by base_url; null: no LLM, steps that "
        "call one are refused",
    )
    base_url: str | None = Field(
        default=None,
        description="null: the provider's variable, such as OPENAI_BASE_URL or "
        "ANTHROPIC_BASE_URL, else its own API",
    )
    api_key: SecretStr | None = Field(
        default=None,
        description="null: the variable the provider reads, such as "
        "ANTHROPIC_API_KEY, GEMINI_API_KEY or OPENAI_API_KEY; a self-hosted server "
        "that checks no key still needs any value",
    )
    max_concurrent_requests: PositiveInt = 128
    max_retries: NonNegativeInt = Field(
        default=5,
        description="per request, by litellm; it pauses, longer each time, only "
        "after a 429",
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
