"""The litellm client forces one tool call per prompt and returns its arguments."""

import asyncio
from types import SimpleNamespace
from typing import Any

import litellm
import pytest
from attrs import define, field
from pydantic import SecretStr

from nuikit.errors import ConfigError

from topikit.llm import LLMConfig
from topikit.llm.litellm import LiteLLMClient, from_config

TOOL = {"name": "return_label", "parameters": {"type": "object"}}


def _response(arguments: object) -> SimpleNamespace:
    calls = (
        None
        if arguments is None
        else [SimpleNamespace(function=SimpleNamespace(arguments=arguments))]
    )
    message = SimpleNamespace(tool_calls=calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


@define
class FakeCompletion:
    """Stand-in for `litellm.acompletion` that answers by the user's prompt."""

    answers: dict[str, Any]
    requests: list[dict[str, Any]] = field(factory=list)
    running: int = 0
    most_running: int = 0

    async def __call__(self, **request: Any) -> SimpleNamespace:
        self.requests.append(request)
        self.running += 1
        self.most_running = max(self.most_running, self.running)
        await asyncio.sleep(0)
        self.running -= 1
        answer = self.answers[request["messages"][-1]["content"]]
        if isinstance(answer, Exception):
            raise answer
        return _response(answer)


def _client(answers, **settings):
    complete = FakeCompletion(answers)
    return LiteLLMClient(model="anthropic/m", complete=complete, **settings), complete


def test_call_tool_returns_the_arguments_of_each_prompt_in_order():
    client, complete = _client({"a": '{"label": 1}', "b": {"label": 2}}, api_key="k")

    answers = client.call_tool(["a", "b"], system_prompt="sys", tool=TOOL)

    assert answers == [{"label": 1}, {"label": 2}]
    request = complete.requests[0]
    assert request["model"] == "anthropic/m"
    assert request["api_key"] == "k"
    assert request["messages"][0] == {"role": "system", "content": "sys"}
    assert request["tools"] == [{"type": "function", "function": TOOL}]
    assert request["tool_choice"]["function"] == {"name": "return_label"}


@pytest.mark.parametrize("arguments", [None, "not json", "[1]", 3])
def test_an_answer_that_is_not_a_tool_call_with_an_object_is_none(arguments):
    client, _ = _client({"a": arguments})

    assert client.call_tool(["a"], system_prompt="s", tool=TOOL) == [None]


def test_a_failed_request_is_none_and_the_others_still_answer():
    error = litellm.exceptions.RateLimitError("slow down", "anthropic", "m")
    client, _ = _client({"a": error, "b": "{}"})

    assert client.call_tool(["a", "b"], system_prompt="s", tool=TOOL) == [None, {}]


def test_a_refused_key_is_a_config_error():
    error = litellm.exceptions.AuthenticationError("bad key", "anthropic", "m")
    client, _ = _client({"a": error})

    with pytest.raises(ConfigError, match="refused the key"):
        client.call_tool(["a"], system_prompt="s", tool=TOOL)


def test_no_more_requests_run_at_once_than_the_limit():
    client, complete = _client(
        {str(i): "{}" for i in range(9)}, max_concurrent_requests=2
    )

    client.call_tool([str(i) for i in range(9)], system_prompt="s", tool=TOOL)

    assert complete.most_running == 2


def test_check_passes_when_the_model_calls_the_ping_tool_with_one_retry():
    client, complete = _client({"Call the ping tool.": "{}"})

    client.check()

    assert complete.requests[0]["num_retries"] == 1
    assert [m["role"] for m in complete.requests[0]["messages"]] == ["user"]


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (None, "without calling the tool"),
        (
            litellm.exceptions.APIConnectionError("no route", "openai", "m"),
            "does not answer",
        ),
    ],
)
def test_check_refuses_a_model_that_cannot_be_forced_to_call_a_tool(answer, message):
    client, _ = _client({"Call the ping tool.": answer})

    with pytest.raises(ConfigError, match=message):
        client.check()


def test_from_config_builds_a_client_only_when_a_model_is_named():
    config = LLMConfig(model="gemini/m", api_key=SecretStr("k"), base_url="http://x")

    client = from_config(config)

    assert from_config(LLMConfig()) is None
    assert client == LiteLLMClient(model="gemini/m", api_key="k", base_url="http://x")
    assert "k'" not in repr(client)
    assert from_config(LLMConfig(model="gemini/m")) == LiteLLMClient(model="gemini/m")
