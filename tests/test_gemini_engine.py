"""vvl/engines/gemini.py: Gemini with the user's own Google AI Studio key."""

import json

import httpx
import pytest

from vvl.engines import gemini as engine_mod
from vvl.engines.base import EngineError, ModelRef, OCRRequest, ParseRequest

SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"], "additionalProperties": False}
OFF = {"generation": {"ocr": {"reasoning": "off"}, "parse": {"reasoning": "off"}}}
THINKER = {"name": "models/gemini-x", "displayName": "Gemini X", "thinking": True, "outputTokenLimit": 65536,
           "supportedGenerationMethods": ["generateContent"]}


def reply(text, reason="STOP", **usage):
    return httpx.Response(200, json={
        "candidates": [{"content": {"parts": [{"text": "hidden", "thought": True}, {"text": text}]}, "finishReason": reason}],
        "usageMetadata": usage or {"promptTokenCount": 10, "candidatesTokenCount": 5}})


def refuse(message, status=400):
    return httpx.Response(status, json={"error": {"code": status, "message": message, "status": "INVALID_ARGUMENT"}})


def make(handler, item=THINKER, settings=OFF, name="gemini-x"):
    seen = []

    def transport(request):
        assert request.headers["x-goog-api-key"] == "AIza-test" and "key=" not in str(request.url)
        assert request.url.path == f"/v1beta/models/{name}:generateContent"
        seen.append(json.loads(request.content)["generationConfig"])
        return handler(seen[-1])

    engine = engine_mod.GeminiEngine(
        ModelRef(f"api:gemini:{name}", "api", name, provider="gemini"), api_key="AIza-test",
        base_url="https://example.test/v1beta", settings=settings, item=item,
        client=httpx.Client(transport=httpx.MockTransport(transport)), sleep=lambda s: None,
        price={"price_in": 1.0, "price_out": 4.0})
    return engine, seen


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "x.jpg"
    path.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 32)
    return str(path)


def ocr(engine, image, level=""):
    return engine.ocr(OCRRequest(image_path=image, prompt_text="read", prompt_key="k", thinking_level=level))


def test_reasoning_off_and_the_cost_of_thinking(image):
    engine, seen = make(lambda config: reply("text", promptTokenCount=1000, candidatesTokenCount=200, thoughtsTokenCount=100))
    result = ocr(engine, image)
    assert seen[0] == {"maxOutputTokens": 8192, "thinkingConfig": {"thinkingLevel": "minimal"}}
    assert result.text == "text" and (result.tokens_in, result.tokens_out, result.thinking_tokens) == (1000, 200, 100)
    assert result.cost_in == pytest.approx(0.001) and result.cost_out == pytest.approx(0.0008)
    assert result.thinking_cost == pytest.approx(0.0004) and result.thinking_budget_requested == "off"


def test_levels_a_model_does_not_have_step_down_and_are_remembered(image):
    def handler(config):
        level = (config.get("thinkingConfig") or {}).get("thinkingLevel")
        if level in ("minimal", "medium"):
            return refuse(f"Thinking level {level} is not supported for this model.")
        return reply("ok")

    settings = {"generation": {"ocr": {"reasoning": "on", "strength": "medium", "image_detail": "high"}}}
    engine, seen = make(handler, settings=settings)
    assert ocr(engine, image).thinking_budget_requested == "low"
    assert [c["thinkingConfig"] for c in seen] == [{"thinkingLevel": "medium"}, {"thinkingLevel": "low"}]
    assert seen[0]["mediaResolution"] == "MEDIA_RESOLUTION_HIGH" and seen[0]["maxOutputTokens"] == 16384
    ocr(engine, image)
    assert len(seen) == 3 and seen[2]["thinkingConfig"] == {"thinkingLevel": "low"}      # straight through
    # Off on the same model: minimal is refused, low is next.
    engine, seen = make(handler)
    ocr(engine, image)
    assert [c["thinkingConfig"]["thinkingLevel"] for c in seen] == ["minimal", "low"]


def test_older_models_get_a_budget_and_non_thinkers_get_nothing(image):
    def handler(config):
        if "thinkingLevel" in (config.get("thinkingConfig") or {}):
            return refuse("thinking_level is not supported by this model; use thinking_budget.")
        return reply("ok")

    engine, seen = make(handler)
    ocr(engine, image)
    assert seen[-1]["thinkingConfig"] == {"thinkingBudget": 0}
    plain = dict(THINKER, thinking=None)
    engine, seen = make(lambda config: reply("ok"), item=plain)
    ocr(engine, image)
    assert "thinkingConfig" not in seen[0] and engine.capabilities.thinking_levels == ()


def test_json_schema_then_plain_json(image):
    def handler(config):
        if "responseJsonSchema" in config:
            return refuse("The response schema is too complex.")
        return reply('{"a": "x"}')

    engine, seen = make(handler)
    request = ParseRequest(prompt_text="p", template={"a": ""}, json_schema=SCHEMA, thinking_level="")
    assert engine.parse(request).record == {"a": "x"}
    assert seen[0]["responseJsonSchema"] == SCHEMA and seen[0]["responseMimeType"] == "application/json"
    assert seen[1]["responseMimeType"] == "application/json" and "responseJsonSchema" not in seen[1]
    engine.parse(request)
    assert len(seen) == 3


def test_errors_read_plainly(image):
    engine, seen = make(lambda config: refuse("API key not valid. Please pass a valid API key."))
    with pytest.raises(EngineError) as caught:
        ocr(engine, image)
    assert str(caught.value) == "Google Gemini rejected the saved key. Check it on the Keys tab." and len(seen) == 1
    engine, _ = make(lambda config: httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}}))
    with pytest.raises(EngineError, match="declined"):
        ocr(engine, image)
    engine, _ = make(lambda config: httpx.Response(200, json={"candidates": [{"finishReason": "RECITATION"}]}))
    with pytest.raises(EngineError, match="recitation"):
        ocr(engine, image)
    answers = [refuse("overloaded", status=503), reply("ok")]
    engine, seen = make(lambda config: answers.pop(0))
    assert ocr(engine, image).text == "ok" and len(seen) == 2


def test_the_list_hides_models_that_cannot_read_a_label():
    import re

    from vvl import catalog
    from vvl.registry import loader

    spec = loader.find_provider("gemini")
    hide = re.compile(spec.models.hide)
    shown = ["gemini-3.1-flash-lite", "gemini-4-neon", "gemini-3.8-flash", "gemini-2.5-pro", "gemma-4-31b-it", "gemini-3-flash-preview"]
    assert [m for m in shown if hide.search(m)] == []
    for name in ("gemini-3.8-flash-tts", "gemini-3.1-flash-image", "gemini-embedding-2", "lyria-3.5", "gemini-flash-latest",
                 "gemini-4-live", "gemini-nano-banana-3", "gemini-2.5-computer-use-preview-10-2025", "gemini-transcribe-1"):
        assert hide.search(name), name
    engine_mod.remember([THINKER, {"name": "models/gemini-embed", "supportedGenerationMethods": ["embedContent"]}])
    assert catalog._direct_abilities(spec, "gemini-x") == {"vision": None, "structured_output": None, "thinking_levels": ["low", "medium", "high"]}
    assert not engine_mod.generates_text(engine_mod.known("gemini-embed"))
