"""vvl/engines/anthropic.py: Claude with the user's own key, built from what the Models API reports."""

import json

import httpx
import pytest

from vvl.engines import anthropic as engine_mod
from vvl.engines.base import EngineError, ModelRef, OCRRequest, ParseRequest

SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"], "additionalProperties": False}
OFF = {"generation": {"ocr": {"reasoning": "off"}, "parse": {"reasoning": "off"}}}


def model(name, *, efforts=("low", "medium", "high", "xhigh", "max"), thinking=("adaptive", "disabled"), image=True, json_out=True):
    yes = {"supported": True}
    return {"id": name, "display_name": name.title(), "max_tokens": 128000, "capabilities": {
        "image_input": {"supported": image}, "structured_outputs": {"supported": json_out},
        "effort": {"supported": bool(efforts), **{level: yes for level in efforts}},
        "thinking": {"supported": True, "types": {kind: yes for kind in thinking}}}}


def reply(text, stop="end_turn", **usage):
    return httpx.Response(200, json={"content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": text}],
                                     "stop_reason": stop, "usage": usage or {"input_tokens": 10, "output_tokens": 5}})


def refuse(message, status=400):
    return httpx.Response(status, json={"type": "error", "error": {"type": "invalid_request_error", "message": message}})


def make(handler, item, settings=OFF):
    seen = []

    def transport(request):
        assert request.headers["x-api-key"] == "sk-ant-test" and request.headers["anthropic-version"] == "2026-10-21"
        assert request.url.path == "/v1/messages"
        seen.append(json.loads(request.content))
        return handler(seen[-1])

    name = item["id"] if item else "claude-x"
    engine = engine_mod.AnthropicEngine(
        ModelRef(f"api:anthropic:{name}", "api", name, provider="anthropic"), api_key="sk-ant-test",
        base_url="https://example.test/v1", settings=settings, item=item,
        client=httpx.Client(transport=httpx.MockTransport(transport)), sleep=lambda s: None,
        price={"price_in": 1.0, "price_out": 5.0})
    return engine, seen


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "x.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
    return str(path)


def ocr(engine, image, level=""):
    return engine.ocr(OCRRequest(image_path=image, prompt_text="read", prompt_key="k", thinking_level=level))


def test_reasoning_off_disables_thinking_where_the_model_allows_it(image):
    engine, seen = make(lambda body: reply("text", input_tokens=1000, output_tokens=200, cache_read_input_tokens=500), model("claude-haiku"))
    result = ocr(engine, image)
    body = seen[0]
    assert body["thinking"] == {"type": "disabled"} and body["output_config"] == {"effort": "low"} and body["max_tokens"] == 8192
    assert body["messages"][0]["content"][0]["source"]["media_type"] == "image/png"
    assert "temperature" not in body
    assert result.text == "text" and result.tokens_in == 1500 and result.tokens_out == 200
    assert result.cost_in == pytest.approx(0.0015) and result.cost_out == pytest.approx(0.001)
    assert result.thinking_budget_requested == "off"


def test_reasoning_off_on_models_that_cannot_stop_thinking(image):
    engine, seen = make(lambda body: reply("t"), model("claude-sonnet", thinking=("adaptive", "between_tools")))
    ocr(engine, image)
    assert seen[0]["thinking"] == {"type": "between_tools"}
    engine, seen = make(lambda body: reply("t"), model("claude-opus", thinking=("adaptive",)))
    assert ocr(engine, image).thinking_budget_requested == "low"
    assert "thinking" not in seen[0] and seen[0]["output_config"] == {"effort": "low"}


def test_reasoning_on_uses_the_level_the_model_has(image):
    settings = {"generation": {"ocr": {"reasoning": "on", "strength": "xhigh"}, "parse": {"reasoning": "on", "strength": "medium"}}}
    engine, seen = make(lambda body: reply('{"a": "1"}'), model("claude-old", efforts=("low", "medium", "high", "max")), settings)
    ocr(engine, image)
    assert seen[0]["output_config"] == {"effort": "high"} and seen[0]["thinking"] == {"type": "adaptive"}   # no xhigh: high
    assert seen[0]["max_tokens"] == 16384
    parsed = engine.parse(ParseRequest(prompt_text="p", template={"a": ""}, json_schema=SCHEMA, thinking_level=""))
    assert parsed.record == {"a": "1"}
    assert seen[1]["output_config"] == {"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}}
    assert seen[1]["messages"][0]["content"] == "p"
    # A model with a thinking budget instead of effort levels.
    engine, seen = make(lambda body: reply("t"), model("claude-haiku-old", efforts=(), thinking=("enabled", "disabled")), settings)
    assert engine.capabilities.thinking_levels == ("low", "medium", "high")
    ocr(engine, image, level="medium")
    assert seen[0]["thinking"] == {"type": "enabled", "budget_tokens": 4096} and "output_config" not in seen[0]


def test_a_refused_field_is_dropped_once(image):
    def handler(body):
        if "format" in body.get("output_config", {}):
            return refuse("output_config.format: schema is too complex")
        return reply('{"a": "x"}')

    engine, seen = make(handler, model("claude-haiku"))
    assert engine.parse(ParseRequest(prompt_text="p", template={"a": ""}, json_schema=SCHEMA, thinking_level="")).record == {"a": "x"}
    assert len(seen) == 2 and "format" not in seen[1]["output_config"]


def test_errors_read_plainly(image):
    engine, seen = make(lambda body: refuse("Your credit balance is too low to access the Anthropic API."), model("claude-haiku"))
    with pytest.raises(EngineError) as caught:
        ocr(engine, image)
    assert str(caught.value) == "The Anthropic account has no credit left for this request." and len(seen) == 1
    engine, seen = make(lambda body: refuse("invalid x-api-key", status=401), model("claude-haiku"))
    with pytest.raises(EngineError) as caught:
        ocr(engine, image)
    assert caught.value.code == "UPSTREAM_AUTH_FAILED"
    engine, _ = make(lambda body: reply("", stop="refusal"), model("claude-haiku"))
    with pytest.raises(EngineError, match="declined"):
        ocr(engine, image)
    engine, _ = make(lambda body: reply("t"), model("claude-text", image=False))
    with pytest.raises(EngineError, match="cannot read images"):
        ocr(engine, image)


def test_overloaded_is_retried(image):
    answers = [refuse("Overloaded", status=529), reply("ok")]
    engine, seen = make(lambda body: answers.pop(0), model("claude-haiku"))
    assert ocr(engine, image).text == "ok" and len(seen) == 2


def test_list_gives_names_dates_abilities_and_prices(tmp_path):
    from types import SimpleNamespace

    from vvl import catalog, openrouter, providers
    from vvl.engines import direct
    from vvl.registry import loader

    spec = loader.find_provider("anthropic")
    payload = {"data": [dict(model("claude-haiku-5-5"), display_name="Claude Haiku 5.5", created_at="2026-10-07T00:00:00Z",
                             retires_at=None, lifecycle="active"),
                        dict(model("claude-old-1"), display_name="Claude Old", created_at="2025-01-01T00:00:00Z",
                             retires_at="2027-01-22T00:00:00Z", lifecycle="deprecated")]}
    details = providers.extract_details(payload, spec.models)
    assert details["claude-haiku-5-5"] == {"added": "2026-10-07", "retires": None, "label": "Claude Haiku 5.5", "lifecycle": "active"}
    assert details["claude-old-1"]["retires"] == "2027-01-22"
    engine_mod.forget_models()
    engine_mod.remember(payload["data"])
    assert catalog._direct_abilities(spec, "claude-haiku-5-5") == {
        "vision": True, "structured_output": True, "thinking_levels": ["low", "medium", "high", "xhigh"]}
    assert catalog._direct_abilities(spec, "claude-unknown")["vision"] is None

    # The list price is found by the exact display name among that owner's models.
    models = [{"id": "anthropic/claude-haiku-5.5", "name": "Claude Haiku 5.5", "price_in": 0.1, "price_out": 0.5},
              {"id": "anthropic/claude-haiku-5.5:batch", "name": "Claude Haiku 5.5 (batch)", "price_in": 0.05, "price_out": 0.25},
              {"id": "other/claude-haiku-5.5", "name": "Claude Haiku 5.5", "price_in": 9, "price_out": 9}]
    fake = SimpleNamespace(find=lambda slug: None, snapshot=lambda **kw: {"models": models})
    original = openrouter.catalog
    openrouter.catalog = fake
    try:
        assert direct.list_price(spec, "claude-haiku-5-5", "Claude Haiku 5.5") == {"price_in": 0.1, "price_out": 0.5}
        assert direct.list_price(spec, "claude-haiku-5-5", "Claude Haiku") is None
        assert direct.list_price(spec, "claude-haiku-5-5") is None
    finally:
        openrouter.catalog = original
        engine_mod.forget_models()
