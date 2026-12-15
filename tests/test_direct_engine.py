"""vvl/engines/direct.py: OpenAI with the user's own key, with no per-model table."""

import json

import httpx
import pytest

from vvl.engines import direct
from vvl.engines.base import EngineError, ModelRef, OCRRequest, ParseRequest

SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"], "additionalProperties": False}


def reply(text, **usage):
    return httpx.Response(200, json={"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                                     "usage": usage or {"prompt_tokens": 10, "completion_tokens": 5}})


def refuse(message, status=400):
    return httpx.Response(status, json={"error": {"message": message}})


OFF = {"generation": {"ocr": {"reasoning": "off"}, "parse": {"reasoning": "off"}}}


def make(handler, settings=OFF, name="gpt-test"):
    direct.forget_learned()
    seen = []

    def transport(request):
        body = json.loads(request.content)
        seen.append(body)
        assert request.headers["Authorization"] == "Bearer sk-test"
        return handler(body)

    client = httpx.Client(transport=httpx.MockTransport(transport))
    engine = direct.DirectEngine(ModelRef(f"api:openai:{name}", "api", name, provider="openai"), service="OpenAI",
                                 api_key="sk-test", base_url="https://example.test/v1", settings=settings,
                                 client=client, sleep=lambda s: None)
    return engine, seen


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "x.jpg"
    path.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 32)
    return str(path)


def test_reasoning_model_gets_none_and_the_schema(image):
    engine, seen = make(lambda body: reply('{"a": "1"}', prompt_tokens=100, completion_tokens=40,
                                           completion_tokens_details={"reasoning_tokens": 8}))
    ocr = engine.ocr(OCRRequest(image_path=image, prompt_text="read", prompt_key="k", thinking_level=""))
    assert ocr.tokens_in == 100 and ocr.thinking_tokens == 8 and ocr.total_cost == 0
    assert seen[0]["reasoning_effort"] == "none" and seen[0]["max_completion_tokens"] == 8192
    assert "max_tokens" not in seen[0] and "response_format" not in seen[0]
    assert seen[0]["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    parsed = engine.parse(ParseRequest(prompt_text="p", template={"a": ""}, json_schema=SCHEMA, thinking_level=""))
    assert parsed.record == {"a": "1"}
    assert seen[1]["response_format"]["json_schema"]["strict"] is True
    assert len(seen) == 2


def test_refused_fields_are_dropped_and_remembered(image):
    def handler(body):
        if "reasoning_effort" in body:
            return refuse("Unrecognized request argument supplied: reasoning_effort")
        if "response_format" in body:
            return refuse("Invalid parameter: 'response_format' of type 'json_schema' is not supported with this model.")
        if "max_completion_tokens" in body:
            return refuse("Unsupported parameter: 'max_completion_tokens'. Use 'max_tokens' instead.")
        return reply('{"a": "x"}')

    engine, seen = make(handler)
    request = ParseRequest(prompt_text="p", template={"a": ""}, json_schema=SCHEMA, thinking_level="")
    assert engine.parse(request).record == {"a": "x"}
    # none, minimal, low, then no effort; then without the schema; then the other token field
    assert [b.get("reasoning_effort") for b in seen] == ["none", "minimal", "low", None, None, None]
    assert "max_tokens" in seen[-1] and "response_format" not in seen[-1]
    before = len(seen)
    assert engine.parse(request).record == {"a": "x"}
    assert len(seen) == before + 1      # straight through the second time


def test_reasoning_on_uses_the_chosen_level(image):
    settings = {"generation": {"ocr": {"reasoning": "on", "strength": "high"}}}
    engine, seen = make(lambda body: reply("text"), settings=settings)
    engine.ocr(OCRRequest(image_path=image, prompt_text="read", prompt_key="k", thinking_level=""))
    assert seen[0]["reasoning_effort"] == "high" and seen[0]["max_completion_tokens"] == 16384
    # With nothing chosen, the app default is reasoning on at "low".
    engine, seen = make(lambda body: reply("text"), settings={})
    engine.ocr(OCRRequest(image_path=image, prompt_text="read", prompt_key="k", thinking_level=""))
    assert seen[0]["reasoning_effort"] == "low"


def test_other_errors_are_not_retried_and_read_plainly(image):
    engine, seen = make(lambda body: refuse("Incorrect API key provided: sk-te***", status=401))
    with pytest.raises(EngineError) as caught:
        engine.ocr(OCRRequest(image_path=image, prompt_text="read", prompt_key="k", thinking_level=""))
    assert str(caught.value) == "OpenAI rejected the saved key. Check it on the Keys tab."
    assert caught.value.code == "UPSTREAM_AUTH_FAILED" and len(seen) == 1

    engine, seen = make(lambda body: refuse("Invalid image.", status=400))
    with pytest.raises(EngineError):
        engine.ocr(OCRRequest(image_path=image, prompt_text="read", prompt_key="k", thinking_level=""))
    assert len(seen) == 1


def test_hidden_model_names():
    import re

    from vvl.registry import loader

    hide = re.compile(loader.find_provider("openai").models.hide)
    assert [m for m in ("gpt-6.3-astra", "gpt-5.4-mini", "gpt-4o", "chat-latest", "gpt-5.3-codex") if hide.search(m)] == []
    for name in ("gpt-image-2", "gpt-4o-mini-tts", "whisper-1", "text-embedding-3-large", "gpt-5.5-2026-04-23",
                 "tts-1-1106", "gpt-realtime-2", "omni-moderation-latest", "gpt-live-1.1", "gpt-5-search-api"):
        assert hide.search(name), name


def test_dates_from_the_list_and_cost_from_a_list_price(image):
    from types import SimpleNamespace

    from vvl import providers

    spec = SimpleNamespace(id_path="data[].id", strip_prefix="", added_key="created", retires_key="shutdown_date", label_key=None)
    payload = {"data": [{"id": "a", "created": 1765000000, "shutdown_date": "2027-04-01"}, {"id": "b", "created": 0}]}
    assert providers.extract_details(payload, spec) == {
        "a": {"added": "2025-12-06", "retires": "2027-04-01", "label": None, "lifecycle": None},
        "b": {"added": None, "retires": None, "label": None, "lifecycle": None}}

    engine, _seen = make(lambda body: reply("text", prompt_tokens=1_000_000, completion_tokens=500_000,
                                           completion_tokens_details={"reasoning_tokens": 100_000}))
    engine._price = {"price_in": 2.0, "price_out": 8.0}
    result = engine.ocr(OCRRequest(image_path=image, prompt_text="read", prompt_key="k", thinking_level=""))
    assert (result.cost_in, result.cost_out, result.thinking_cost) == (2.0, 3.2, 0.8)
    assert (result.rates_in, result.rates_out) == (2.0, 8.0)
