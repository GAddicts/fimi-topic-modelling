"""litellm client: forced tool calls to any provider litellm knows."""

import asyncio
import importlib.util
import json
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import structlog
from attrs import define, field

from nuikit.errors import ConfigError

from topikit.llm.base import LLMConfig

log = structlog.stdlib.get_logger()

_PING_TOOL = {
    "name": "ping",
    "description": "Answer the ping.",
    "parameters": {"type": "object", "properties": {}},
}


@define
class LiteLLMClient:
    """Client of one model of one provider, hosted or self-hosted."""

    model: str
    api_key: str | None = field(default=None, repr=False)
    base_url: str | None = None
    max_concurrent_requests: int = 128
    max_retries: int = 5
    complete: Callable[..., Awaitable[Any]] | None = None

    def check(self) -> None:
        _run(self._ping())

    async def _ping(self) -> None:
        """Send the kind of request steps send: one forced call of a tool."""
        import litellm

        try:
            response = await self._request(
                "Call the ping tool.",
                system_prompt=None,
                tool=_PING_TOOL,
                max_retries=min(self.max_retries, 1),
            )
        except tuple(litellm.exceptions.LITELLM_EXCEPTION_TYPES) as e:
            raise ConfigError(
                f"the LLM {self.model} does not answer: {_reason(e)}; check "
                "LLM_MODEL_NAME, LLM_BASE_URL and the provider's key in .env"
            ) from e
        if _tool_arguments(response) is None:
            raise ConfigError(
                f"the LLM {self.model} answers without calling the tool it was told "
                "to call; use a model and an endpoint that support forced tool "
                "calls (`tool_choice`)"
            )

    def call_tool(
        self, prompts: Sequence[str], *, system_prompt: str, tool: Mapping[str, Any]
    ) -> list[dict[str, Any] | None]:
        return _run(self._call_all(prompts, system_prompt, tool))

    async def _call_all(
        self, prompts: Sequence[str], system_prompt: str, tool: Mapping[str, Any]
    ) -> list[dict[str, Any] | None]:
        limit = asyncio.Semaphore(self.max_concurrent_requests)
        calls = (self._call(p, limit, system_prompt, tool) for p in prompts)
        return list(await asyncio.gather(*calls))

    async def _call(
        self,
        prompt: str,
        limit: asyncio.Semaphore,
        system_prompt: str,
        tool: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        import litellm

        async with limit:
            try:
                response = await self._request(
                    prompt,
                    system_prompt=system_prompt,
                    tool=tool,
                    max_retries=self.max_retries,
                )
            except litellm.exceptions.AuthenticationError as e:
                raise ConfigError(
                    f"the LLM {self.model} refused the key: {_reason(e)}; "
                    "check the provider's key in .env"
                ) from e
            except tuple(litellm.exceptions.LITELLM_EXCEPTION_TYPES) as e:
                log.warning("llm_request_failed", error=_reason(e))
                return None
        return _tool_arguments(response)

    async def _request(
        self,
        prompt: str,
        *,
        system_prompt: str | None,
        tool: Mapping[str, Any],
        max_retries: int,
    ) -> Any:
        """Ask the model to call `tool` about `prompt`; return litellm's response."""
        messages = [{"role": "user", "content": prompt}]
        if system_prompt is not None:
            messages.insert(0, {"role": "system", "content": system_prompt})
        complete = self.complete or _acompletion()
        return await complete(
            model=self.model,
            messages=messages,
            tools=[{"type": "function", "function": dict(tool)}],
            tool_choice={"type": "function", "function": {"name": tool["name"]}},
            api_key=self.api_key,
            base_url=self.base_url,
            num_retries=max_retries,
        )


def from_config(config: LLMConfig) -> LiteLLMClient | None:
    """Build the client `config` describes; None when it names no model."""
    if config.model is None:
        return None
    if importlib.util.find_spec("litellm") is None:
        raise ConfigError(
            f"the LLM {config.model} needs litellm, which is not installed; "
            "run `uv sync --extra llm`"
        )
    return LiteLLMClient(
        model=config.model,
        api_key=config.api_key.get_secret_value() if config.api_key else None,
        base_url=config.base_url,
        max_concurrent_requests=config.max_concurrent_requests,
        max_retries=config.max_retries,
    )


def _acompletion() -> Callable[..., Awaitable[Any]]:
    """Return litellm's completion call, with its advice printed on errors off."""
    import litellm

    litellm.suppress_debug_info = True
    return litellm.acompletion


def _reason(error: Exception) -> str:
    """Return the first line of an API error, without a trailing period."""
    return str(error).partition("\n")[0].rstrip(".")


def _tool_arguments(response: Any) -> dict[str, Any] | None:
    """Return the arguments of the first tool call; None unless a JSON object."""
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
