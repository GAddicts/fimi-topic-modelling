"""The OpenAI client forces one tool call per prompt and returns its arguments."""

import asyncio
import json

import httpx2
import pytest
from pydantic import SecretStr

from nuikit.errors import ConfigError

from topikit.llm import LLMConfig
from topikit.llm.openai import OpenAIClient, from_config

TOOL = {"name": "return_label", "parameters": {"type": "object"}}


def _completion(arguments: object) -> dict:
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
        httpx2.Response(200, json={**_completion(None), "choices": []}),
        httpx2.Response(
            200,
            json={
                **_completion(None),
                "choices": [{"index": 0, "message": None, "finish_reason": "stop"}],
            },
        ),
        httpx2.Response(200, text="<html>gateway</html>"),
        httpx2.Response(200, json=[1, 2]),
        httpx2.Response(429, json={"error": {"message": "quota"}}),
    ],
    ids=[
        "server_error",
        "no_tool_call",
        "invalid_json",
        "not_an_object",
        "no_choices",
        "no_message",
        "html_page",
        "json_list",
        "rate_limit",
    ],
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


def test_arguments_given_as_an_object_are_taken_as_they_are():
    response = httpx2.Response(200, json=_completion({"label": "A"}))

    answers = _client(lambda request: response).call_tool(
        ["a"], system_prompt="sys", tool=TOOL
    )

    assert answers == [{"label": "A"}]


def test_one_unusable_response_does_not_lose_the_other_answers():
    def handler(request):
        prompt = json.loads(request.content)["messages"][1]["content"]
        if prompt == "bad":
            return httpx2.Response(200, text="<html>gateway</html>")
        return httpx2.Response(200, json=_completion(json.dumps({"label": prompt})))

    answers = _client(handler).call_tool(
        ["a", "bad", "c"], system_prompt="sys", tool=TOOL
    )

    assert answers == [{"label": "a"}, None, {"label": "c"}]


def test_check_sends_a_forced_tool_call_and_passes_when_the_model_makes_it():
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx2.Response(200, json=_completion("{}"))

    _client(handler).check()

    assert requests[0]["tool_choice"] == {
        "type": "function",
        "function": {"name": "ping"},
    }


@pytest.mark.parametrize(
    ("response", "named"),
    [
        (httpx2.Response(404, json={"error": {"message": "no model"}}), "LLM_MODEL"),
        (httpx2.Response(200, json=_completion(None)), "forced tool calls"),
        (httpx2.Response(200, text="<html>gateway</html>"), "forced tool calls"),
    ],
    ids=["api_error", "answers_without_the_tool", "html_page"],
)
def test_check_refuses_an_endpoint_that_cannot_do_what_steps_ask(response, named):
    with pytest.raises(ConfigError, match=named):
        _client(lambda request: response).check()


async def _call_inside_a_loop(client: OpenAIClient) -> list:
    return client.call_tool(["a"], system_prompt="sys", tool=TOOL)


def test_client_works_where_an_event_loop_already_runs():
    response = httpx2.Response(200, json=_completion(json.dumps({"label": "A"})))
    client = _client(lambda request: response)

    answers = asyncio.run(_call_inside_a_loop(client))

    assert answers == [{"label": "A"}]


def test_key_is_not_in_the_clients_repr():
    assert "test-key" not in repr(_client(lambda request: None))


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


def test_empty_settings_from_the_environment_count_as_not_set():
    config = LLMConfig.model_validate({"model": "", "base_url": "", "api_key": ""})

    assert (config.model, config.base_url, config.api_key) == (None, None, None)
