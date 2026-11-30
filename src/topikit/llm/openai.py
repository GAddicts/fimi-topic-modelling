"""OpenAI-compatible client: tool calls over the chat completions API."""

import asyncio
import importlib.util
import json
from collections.abc import Coroutine, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import structlog
from attrs import define, field
lazy import httpx2
lazy import openai

from nuikit.errors import ConfigError

from topikit.llm.base import LLMConfig

log = structlog.stdlib.get_logger()

# What `check` asks the model to call: the smallest tool there is.
_PING_TOOL = {
    "name": "ping",
    "description": "Answer the ping.",
    "parameters": {"type": "object", "properties": {}},
}


@define
class OpenAIClient:
    """Client of one model behind an OpenAI-compatible endpoint."""

    model: str
    # Kept out of the repr, which tracebacks and logs print.
    api_key: str = field(repr=False)
    base_url: str | None = None
    max_concurrent_requests: int = 128
    max_retries: int = 5
    # Replaces the network in tests; None: real HTTP.
    transport: httpx2.AsyncBaseTransport | None = None

    def check(self) -> None:
        _run(self._ping())

    async def _ping(self) -> None:
        """Send the kind of request steps send: one forced call of a tool."""
        # One retry: a wrong address or an empty quota should not take a minute.
        async with self._client(max_retries=min(self.max_retries, 1)) as client:
            try:
                response = await client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": "Call the ping tool."}],
                    tools=[{"type": "function", "function": _PING_TOOL}],  # pyright: ignore[reportArgumentType]
                    tool_choice={"type": "function", "function": {"name": "ping"}},
                )
            except openai.APIError as e:
                raise ConfigError(
                    f"the LLM {self.model} does not answer: {_reason(e)}; check "
                    "LLM_MODEL_NAME, LLM_API_KEY and LLM_BASE_URL in .env"
                ) from e
        if _tool_arguments(response) is None:
            raise ConfigError(
                f"the LLM {self.model} at {self.base_url or 'the OpenAI API'} answers "
                "without calling the tool it was told to call; use a model and an "
                "endpoint that support forced tool calls (`tool_choice`)"
            )

    def _client(self, *, max_retries: int | None = None) -> openai.AsyncOpenAI:
        http_client = (
            httpx2.AsyncClient(transport=self.transport) if self.transport else None
        )
        return openai.AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            max_retries=self.max_retries if max_retries is None else max_retries,
            http_client=http_client,
        )

    def call_tool(
        self, prompts: Sequence[str], *, system_prompt: str, tool: Mapping[str, Any]
    ) -> list[dict[str, Any] | None]:
        return _run(self._call_all(prompts, system_prompt, tool))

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
    if importlib.util.find_spec("openai") is None:
        raise ConfigError(
            f"the LLM {config.model} needs openai, which is not installed; "
            "run `uv sync --extra llm`"
        )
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
    """Return the arguments of the first tool call; None unless a JSON object.

    Endpoints that only resemble the API answer 200 with other shapes, such as an
    HTML page or a message without tool calls: all of them are None.
    """
    try:
        arguments = response.choices[0].message.tool_calls[0].function.arguments
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
    except AttributeError, IndexError, TypeError, ValueError:
        return None
    return arguments if isinstance(arguments, dict) else None


def _run[T](coroutine: Coroutine[Any, Any, T]) -> T:
    """Run `coroutine` to its end, also where a loop already runs, as in a notebook."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coroutine).result()
