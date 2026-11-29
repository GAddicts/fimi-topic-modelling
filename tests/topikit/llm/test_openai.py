"""The OpenAI client forces one tool call per prompt and returns its arguments."""

import json

import httpx2
import pytest
from pydantic import SecretStr

from nuikit.errors import ConfigError

from topikit.llm import LLMConfig
from topikit.llm.openai import OpenAIClient, from_config

TOOL = {"name": "return_label", "parameters": {"type": "object"}}


def _completion(arguments: str | None) -> dict:
    calls = (
        [
            {
                "id": "1",
                "type": "function",
                "function": {"name": "t", "arguments": arguments},
            }
        ]
        if arguments is not None
        else None
    )
    message = {"role": "assistant", "content": None, "tool_calls": calls}
    return {
        "id": "c",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
    }


def _client(handler) -> OpenAIClient:
    return OpenAIClient(
        model="m",
        api_key="test-key",
        base_url="http://llm.test/v1",
        max_retries=0,
        transport=httpx2.MockTransport(handler),
    )


def test_each_prompt_gets_the_arguments_of_its_own_tool_call_in_order():
    requests = []

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        prompt = body["messages"][1]["content"]
        return httpx2.Response(
            200, json=_completion(json.dumps({"label": prompt.upper()}))
        )

    answers = _client(handler).call_tool(["a", "b"], system_prompt="sys", tool=TOOL)

    assert answers == [{"label": "A"}, {"label": "B"}]
    assert (
        requests[0]["messages"][0],
        requests[0]["tools"],
        requests[0]["tool_choice"]["function"],
    ) == (
        {"role": "system", "content": "sys"},
        [{"type": "function", "function": TOOL}],
        {"name": "return_label"},
    )


@pytest.mark.parametrize(
    "response",
    [
        httpx2.Response(500, json={"error": {"message": "down"}}),
        httpx2.Response(200, json=_completion(None)),
        httpx2.Response(200, json=_completion("not json")),
        httpx2.Response(200, json=_completion("[1, 2]")),
    ],
    ids=["server_error", "no_tool_call", "invalid_json", "not_an_object"],
)
def test_prompt_without_a_usable_tool_call_gives_none(response):
    answers = _client(lambda request: response).call_tool(
        ["a"], system_prompt="sys", tool=TOOL
    )

    assert answers == [None]


def test_refused_key_stops_the_calls_with_a_config_error():
    refused = httpx2.Response(401, json={"error": {"message": "bad key"}})

    with pytest.raises(ConfigError, match="LLM_API_KEY"):
        _client(lambda request: refused).call_tool(["a"], system_prompt="s", tool=TOOL)


def test_check_passes_when_the_model_answers_and_names_the_settings_when_not():
    answers = httpx2.Response(200, json=_completion(None))
    missing = httpx2.Response(404, json={"error": {"message": "no such model"}})

    _client(lambda request: answers).check()

    with pytest.raises(ConfigError, match="LLM_MODEL_NAME"):
        _client(lambda request: missing).check()


def test_config_without_a_model_builds_no_client():
    assert from_config(LLMConfig()) is None


def test_config_with_a_model_and_no_key_names_the_variable_to_set():
    with pytest.raises(ConfigError, match="LLM_API_KEY"):
        from_config(LLMConfig(model="m"))


def test_config_with_a_model_and_a_key_builds_the_client():
    config = LLMConfig(model="m", api_key=SecretStr("k"), max_concurrent_requests=2)

    client = from_config(config)

    assert client is not None
    assert (client.model, client.api_key, client.max_concurrent_requests) == (
        "m",
        "k",
        2,
    )
