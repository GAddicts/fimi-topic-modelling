"""OpenAI-compatible client: tool calls over the chat completions API."""

import asyncio
import json
from collections.abc import Mapping, Sequence
from typing import Any

import structlog
from attrs import define
lazy import httpx2
lazy import openai

from nuikit.errors import ConfigError

from topikit.llm.base import LLMConfig

log = structlog.stdlib.get_logger()


@define
class OpenAIClient:
    """Client of one model behind an OpenAI-compatible endpoint."""

    model: str
    api_key: str
    base_url: str | None = None
    max_concurrent_requests: int = 128
    max_retries: int = 5
    # Replaces the network in tests; None: real HTTP.
    transport: httpx2.AsyncBaseTransport | None = None

    def check(self) -> None:
        asyncio.run(self._ping())

    async def _ping(self) -> None:
        async with self._client() as client:
            try:
                await client.chat.completions.create(
                    model=self.model, messages=[{"role": "user", "content": "ping"}]
                )
            except openai.APIError as e:
                raise ConfigError(
                    f"the LLM {self.model} does not answer: {_reason(e)}; check "
                    "LLM_MODEL_NAME, LLM_API_KEY and LLM_BASE_URL in .env"
                ) from e

    def _client(self) -> openai.AsyncOpenAI:
        http_client = (
            httpx2.AsyncClient(transport=self.transport) if self.transport else None
        )
        return openai.AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            max_retries=self.max_retries,
            http_client=http_client,
        )

    def call_tool(
        self, prompts: Sequence[str], *, system_prompt: str, tool: Mapping[str, Any]
    ) -> list[dict[str, Any] | None]:
        return asyncio.run(self._call_all(prompts, system_prompt, tool))

    async def _call_all(
        self, prompts: Sequence[str], system_prompt: str, tool: Mapping[str, Any]
    ) -> list[dict[str, Any] | None]:
        async with self._client() as client:
            limit = asyncio.Semaphore(self.max_concurrent_requests)
            calls = (self._call(client, limit, p, system_prompt, tool) for p in prompts)
            return list(await asyncio.gather(*calls))

    async def _call(
        self,
        client: openai.AsyncOpenAI,
        limit: asyncio.Semaphore,
        prompt: str,
        system_prompt: str,
        tool: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        async with limit:
            try:
                response = await client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    tools=[{"type": "function", "function": dict(tool)}],  # pyright: ignore[reportArgumentType]
                    tool_choice={
                        "type": "function",
                        "function": {"name": tool["name"]},
                    },
                )
            except openai.AuthenticationError as e:
                raise ConfigError(
                    f"the LLM {self.model} refused the key: {_reason(e)}; "
                    "check LLM_API_KEY in .env"
                ) from e
            except openai.APIError as e:
                log.warning("llm_request_failed", error=_reason(e))
                return None
        return _tool_arguments(response)


def from_config(config: LLMConfig) -> OpenAIClient | None:
    """Build the client `config` describes; None when it names no model."""
    if config.model is None:
        return None
    if config.api_key is None:
        raise ConfigError(f"no key for the LLM {config.model}; set LLM_API_KEY in .env")
    return OpenAIClient(
        model=config.model,
        api_key=config.api_key.get_secret_value(),
        base_url=config.base_url,
        max_concurrent_requests=config.max_concurrent_requests,
        max_retries=config.max_retries,
    )


def _reason(error: Exception) -> str:
    """Return the first line of an API error, without a trailing period."""
    return str(error).partition("\n")[0].rstrip(".")


def _tool_arguments(response: Any) -> dict[str, Any] | None:
    """Return the arguments of the first tool call; None unless a JSON object."""
    calls = response.choices[0].message.tool_calls if response.choices else None
    if not calls:
        return None
    try:
        arguments = json.loads(calls[0].function.arguments)
    except json.JSONDecodeError:
        return None
    return arguments if isinstance(arguments, dict) else None
