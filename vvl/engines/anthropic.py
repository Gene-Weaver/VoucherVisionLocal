"""`api:anthropic:<model>`: Claude with the user's own Anthropic key (Messages API).

Same code path as every other model (prompts, TextCollage, sanitizing,
enrichment); only the two model calls go to `{base_url}/messages`.

Nothing about a model is written down here. Anthropic's Models API says, per
model, whether it reads images, returns JSON that follows a schema, which
effort levels it takes, and which thinking modes it has. The request is built
from that answer (fetched once per model and kept while the app runs):

    reasoning on    `output_config.effort` at the chosen level (the nearest level the
                    model has), with adaptive thinking where the model has it
    reasoning off   thinking `disabled` where the model allows it, else `between_tools`,
                    else the lowest effort (some models cannot stop thinking)
    JSON            `output_config.format` with the prompt's schema, when supported

A field the service still refuses (HTTP 400 naming it) is dropped and the
request sent once more. Anthropic reports no prices; see `direct.list_price`.
"""

from __future__ import annotations

import base64
import logging
import random
import threading
import time

import httpx

from vvl.engines import direct
from vvl.engines.base import (
    EngineCapabilities,
    EngineError,
    ModelNotAvailable,
    ModelRef,
    OCRRequest,
    OCRResult,
    ParseRequest,
    ParseResult,
    ResolveContext,
)
from vvl.engines.openai_compat import _get_shared_client, _sniff_mime, parse_json_reply

logger = logging.getLogger(__name__)

KIND = "anthropic"
API_VERSION = "2026-10-21"
SERVICE = "Anthropic"
EFFORT_ORDER = ("low", "medium", "high", "xhigh", "max")
OFFERED_LEVELS = ("low", "medium", "high", "xhigh")     # the levels the settings chips know
TIMEOUT_SECONDS = 600.0
CONNECT_TIMEOUT_SECONDS = 10.0
MAX_RETRIES = 4
BACKOFF_SECONDS = (2.0, 5.0, 10.0, 20.0)
RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}
MAX_ATTEMPTS = 4
# Thinking budgets for older models that take a fixed budget instead of an effort level.
BUDGET_TOKENS = {"low": 1024, "medium": 4096, "high": 8192, "xhigh": 16384}

# model name -> the Models API object for it (or a shaped subset). Filled by the
# model list (catalog) and, for a model not listed yet, by one GET per model.
_models: dict[str, dict] = {}
_models_lock = threading.Lock()


def remember(items) -> None:
    """Keep what the Models API said about each model."""
    with _models_lock:
        for item in items or []:
            if isinstance(item, dict) and isinstance(item.get("id"), str):
                _models[item["id"]] = item


def known(name: str) -> dict | None:
    with _models_lock:
        return _models.get(name)


def forget_models() -> None:
    with _models_lock:
        _models.clear()


def _supported(node) -> bool:
    return isinstance(node, dict) and node.get("supported") is True


def facts(item: dict | None) -> dict:
    """What VVL needs to know about a model, from its Models API object. An
    unknown model is assumed to be a current one (images, JSON, adaptive thinking)."""
    if not isinstance(item, dict) or not isinstance(item.get("capabilities"), dict):
        return {"vision": True, "structured_output": True, "efforts": list(EFFORT_ORDER[:3]),
                "thinking": ["adaptive"], "max_tokens": None, "known": False}
    caps = item["capabilities"]
    effort = caps.get("effort") if isinstance(caps.get("effort"), dict) else {}
    thinking = caps.get("thinking") if isinstance(caps.get("thinking"), dict) else {}
    types = thinking.get("types") if isinstance(thinking.get("types"), dict) else {}
    return {
        "vision": _supported(caps.get("image_input")),
        "structured_output": _supported(caps.get("structured_outputs")),
        "efforts": [level for level in EFFORT_ORDER if _supported(effort.get(level))],
        "thinking": [name for name in ("adaptive", "enabled", "disabled", "between_tools") if _supported(types.get(name))],
        "max_tokens": item.get("max_tokens") if isinstance(item.get("max_tokens"), int) else None,
        "known": True,
    }


def thinking_levels(item: dict | None) -> tuple[str, ...]:
    """The reasoning strengths the settings chips offer for a model."""
    info = facts(item)
    if info["efforts"]:
        return tuple(level for level in OFFERED_LEVELS if level in info["efforts"])
    return OFFERED_LEVELS[:3] if "enabled" in info["thinking"] else ()


def capabilities_for(item: dict | None) -> EngineCapabilities:
    info = facts(item)
    return EngineCapabilities(vision=info["vision"], structured_output=info["structured_output"],
                              thinking_levels=thinking_levels(item))


def nearest_effort(level: str, efforts: list[str]) -> str | None:
    """The chosen level, or the closest one below it that the model has (else the lowest)."""
    if not efforts:
        return None
    wanted = EFFORT_ORDER.index(level) if level in EFFORT_ORDER else 0
    below = [e for e in efforts if EFFORT_ORDER.index(e) <= wanted]
    return below[-1] if below else efforts[0]


def reasoning_fields(info: dict, level: str | None, max_tokens: int) -> tuple[dict, str]:
    """(request fields, what was asked for) for reasoning at `level`, or off when None."""
    fields: dict = {}
    types, efforts = info["thinking"], info["efforts"]
    if level:
        effort = nearest_effort(level, efforts)
        if effort:
            fields["output_config"] = {"effort": effort}
        if "adaptive" in types:
            fields["thinking"] = {"type": "adaptive"}
        elif "enabled" in types:
            budget = min(BUDGET_TOKENS.get(level, 1024), max(1024, max_tokens - 1024))
            fields["thinking"] = {"type": "enabled", "budget_tokens": budget}
        return fields, effort or level
    lowest = efforts[0] if efforts else None
    if lowest:
        fields["output_config"] = {"effort": lowest}
    if "disabled" in types:
        fields["thinking"] = {"type": "disabled"}
        return fields, "off"
    if "between_tools" in types:
        fields["thinking"] = {"type": "between_tools"}
        return fields, "off"
    return fields, lowest or "off"       # this model always thinks: the lowest effort is the least


def _refused(error: EngineError) -> str | None:
    """Which request field an HTTP 400 complains about: thinking, effort, schema, or None."""
    if getattr(error, "upstream_status", None) != 400:
        return None
    text = str(error).lower()
    if "output_config.format" in text or "schema" in text or "structured" in text:
        return "schema"
    if "thinking" in text or "budget_tokens" in text:
        return "thinking"
    if "effort" in text:
        return "effort"
    return None


class AnthropicEngine:
    notice = None

    def __init__(self, ref: ModelRef, *, api_key: str, base_url: str, settings: dict | None, item: dict | None,
                 client=None, sleep=time.sleep, limiter=None, price: dict | None = None):
        self.model_id = ref.model_id
        self.name = ref.name
        self.item = item
        self.info = facts(item)
        self.label = (item or {}).get("display_name") or ref.name
        self.capabilities = capabilities_for(item)
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._settings = settings or {}
        self._client = client
        self._sleep = sleep
        self._limiter = limiter or direct._limiter_for(ref.provider or KIND)
        self._concurrency = direct.concurrency(self._settings, ref.provider or KIND)
        self._price = price or {}

    # -- transport ---------------------------------------------------------

    def _error(self, message: str, status: int | None = None) -> EngineError:
        error = EngineError(message, code="UPSTREAM_UNAVAILABLE", status=502)
        error.upstream_status = status
        return error

    def _post(self, body: dict) -> dict:
        headers = {"Content-Type": "application/json", "Accept": "application/json",
                   "x-api-key": self._api_key, "anthropic-version": API_VERSION}
        timeout = httpx.Timeout(TIMEOUT_SECONDS, connect=CONNECT_TIMEOUT_SECONDS)
        client = self._client or _get_shared_client()
        attempt = 0
        while True:
            try:
                response = client.post(self._base_url + "/messages", json=body, headers=headers, timeout=timeout)
            except httpx.ReadTimeout:
                raise self._error(f"{SERVICE} did not answer within {int(TIMEOUT_SECONDS)} seconds.") from None
            except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError,
                    httpx.ConnectTimeout, httpx.PoolTimeout) as exc:
                if attempt < MAX_RETRIES:
                    self._backoff(attempt, None)
                    attempt += 1
                    continue
                raise self._error(f"Could not reach {SERVICE} ({type(exc).__name__}).") from None
            except httpx.HTTPError as exc:
                raise self._error(f"The request to {SERVICE} failed ({type(exc).__name__}).") from None
            status = response.status_code
            retry = status in RETRY_STATUS and response.headers.get("x-should-retry") != "false"
            if retry and attempt < MAX_RETRIES:
                logger.info("%s answered HTTP %s for %s; trying again (attempt %d).", SERVICE, status, self.name, attempt + 1)
                self._backoff(attempt, response)
                attempt += 1
                continue
            try:
                data = response.json()
            except ValueError:
                data = None
            if status != 200:
                detail = ((data or {}).get("error") or {}).get("message") if isinstance(data, dict) else None
                text = f"{SERVICE} answered HTTP {status}" + (f": {str(detail)[:300]}" if detail else "")
                raise self._error(text + ".", status)
            if not isinstance(data, dict) or not isinstance(data.get("content"), list):
                raise self._error(f"{SERVICE} sent a reply that could not be read.")
            return data

    def _backoff(self, attempt: int, response) -> None:
        delay = float(BACKOFF_SECONDS[min(attempt, len(BACKOFF_SECONDS) - 1)]) * random.uniform(0.75, 1.25)
        if response is not None:
            try:
                delay = max(0.0, min(60.0, float(response.headers.get("retry-after"))))
            except (TypeError, ValueError):
                pass
        self._sleep(delay)

    # -- request building ----------------------------------------------------

    def _wanted(self, step: str, thinking_level: str) -> tuple[str | None, int]:
        """(reasoning level or None for off, output token limit) from the user's choices."""
        from vvl import generation

        chosen = generation.choices(self._settings)[step]
        levels = self.capabilities.thinking_levels
        if thinking_level in EFFORT_ORDER:
            level = thinking_level
        elif chosen.get("reasoning") == "on":
            level = chosen.get("strength") if chosen.get("strength") in EFFORT_ORDER else "low"
        else:
            level = None
        if level and not levels:
            level = None                      # this model has no reasoning setting
        limit = generation.openrouter_max_tokens(step, chosen.get("output_length", "standard"), "on" if level else "off")
        if self.info["max_tokens"]:
            limit = min(limit, self.info["max_tokens"])
        return level, limit

    def _friendly(self, error: EngineError) -> EngineError:
        status = getattr(error, "upstream_status", None)
        text = str(error).lower()
        message, code = None, error.code
        if status == 401:
            message, code = f"{SERVICE} rejected the saved key. Check it on the Keys tab.", "UPSTREAM_AUTH_FAILED"
        elif status == 400 and "credit balance" in text:
            message, code = f"The {SERVICE} account has no credit left for this request.", "UPSTREAM_QUOTA_EXHAUSTED"
        elif status == 429:
            message, code = (f"{SERVICE} is rate-limiting this account. Lower Parallel on the Models tab, or wait a minute.",
                             "UPSTREAM_QUOTA_EXHAUSTED")
        elif status == 529:
            message = f"{SERVICE} is overloaded right now. Try again in a minute."
        elif status in (403, 404):
            message = f"This {SERVICE} key cannot use the model {self.name}."
        if not message:
            return error
        friendly = EngineError(message, code=code, status=error.status)
        friendly.upstream_status = status
        return friendly

    def _run(self, step: str, content, thinking_level: str, max_output_tokens: int, schema: dict | None):
        level, limit = self._wanted(step, thinking_level)
        if max_output_tokens:
            limit = min(limit, int(max_output_tokens))
        reasoning, asked = reasoning_fields(self.info, level, limit)
        use_schema = bool(schema) and self.info["structured_output"]
        drop: set[str] = set()
        last = None
        with self._limiter.slot(self._concurrency):
            for _ in range(MAX_ATTEMPTS):
                body: dict = {"model": self.name, "max_tokens": limit, "messages": [{"role": "user", "content": content}]}
                output_config = dict(reasoning.get("output_config") or {}) if "effort" not in drop else {}
                if use_schema and "schema" not in drop:
                    output_config["format"] = {"type": "json_schema", "schema": schema}
                if output_config:
                    body["output_config"] = output_config
                if "thinking" in reasoning and "thinking" not in drop:
                    body["thinking"] = reasoning["thinking"]
                try:
                    data = self._post(body)
                except EngineError as error:
                    last = error
                    what = _refused(error)
                    logger.info("%s refused a request for %s (HTTP %s, field: %s).", SERVICE, self.name,
                                getattr(error, "upstream_status", None), what)
                    if what is None or what in drop:
                        break
                    drop.add(what)
                    continue
                return data, asked
        raise self._friendly(last) from None

    def _result_fields(self, data: dict) -> dict:
        if data.get("stop_reason") == "refusal":
            raise self._error(f"{self.label} declined this request.")
        text = "".join(block.get("text", "") for block in data["content"]
                       if isinstance(block, dict) and block.get("type") == "text").strip()
        if data.get("stop_reason") == "max_tokens":
            logger.warning("The reply from %s stopped at the output token limit.", self.model_id)
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        # Input tokens read from or written to the cache are counted apart; add them back.
        tokens_in = sum(int(usage.get(key) or 0) for key in
                        ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
        tokens_out = int(usage.get("output_tokens") or 0)
        rate_in = float(self._price.get("price_in") or 0.0)
        rate_out = float(self._price.get("price_out") or 0.0)
        return {"text": text, "tokens_in": tokens_in, "tokens_out": tokens_out,
                "cost_in": tokens_in * rate_in / 1_000_000, "cost_out": tokens_out * rate_out / 1_000_000,
                "rates": (rate_in, rate_out)}

    # -- the two calls --------------------------------------------------------

    def ocr(self, request: OCRRequest) -> OCRResult:
        if not self.capabilities.vision:
            raise EngineError(f"{self.label} cannot read images, so it cannot be used for OCR.",
                              code="MODEL_NOT_AVAILABLE", status=409)
        try:
            with open(request.image_path, "rb") as handle:
                raw = handle.read()
        except OSError as exc:
            raise self._error(f"The image could not be read ({type(exc).__name__}).") from None
        content = [
            {"type": "image", "source": {"type": "base64", "media_type": _sniff_mime(raw),
                                         "data": base64.b64encode(raw).decode("ascii")}},
            {"type": "text", "text": request.prompt_text},
        ]
        data, asked = self._run("ocr", content, request.thinking_level, request.max_output_tokens, None)
        got = self._result_fields(data)
        return OCRResult(text=got["text"], model_id=self.model_id, tokens_in=got["tokens_in"], tokens_out=got["tokens_out"],
                         cost_in=got["cost_in"], cost_out=got["cost_out"], rates_in=got["rates"][0], rates_out=got["rates"][1],
                         thinking_budget_requested=asked)

    def parse(self, request: ParseRequest) -> ParseResult:
        schema = request.json_schema if isinstance(request.json_schema, dict) else None
        data, asked = self._run("parse", request.prompt_text, request.thinking_level, request.max_output_tokens, schema)
        got = self._result_fields(data)
        record = parse_json_reply(got["text"])
        if record is None:
            logger.warning("Parsing reply from %s was not a JSON object.", self.model_id)
        return ParseResult(record=record, model_id=self.model_id, raw_text=got["text"], tokens_in=got["tokens_in"],
                           tokens_out=got["tokens_out"], cost_in=got["cost_in"], cost_out=got["cost_out"],
                           thinking_budget_requested=asked)


def fetch_model(base_url: str, api_key: str, name: str, client=None) -> dict | None:
    """One model's Models API object (a free request). None when it cannot be read."""
    try:
        response = (client or _get_shared_client()).get(
            f"{base_url.rstrip('/')}/models/{name}", timeout=httpx.Timeout(20.0, connect=10.0),
            headers={"x-api-key": api_key, "anthropic-version": API_VERSION, "Accept": "application/json"})
        if response.status_code != 200:
            return None
        item = response.json()
    except (httpx.HTTPError, ValueError):
        return None
    if isinstance(item, dict) and item.get("id") == name:
        remember([item])
        return item
    return None


def availability(ref: ModelRef, context: ResolveContext) -> tuple[bool, str | None]:
    return direct.availability(ref, context)


def create(ref: ModelRef, context: ResolveContext) -> AnthropicEngine:
    spec = direct._spec(ref, context)
    api_key = direct._key(ref.provider, context)
    if not api_key or spec is None:
        raise ModelNotAvailable(ref.model_id, direct.no_key_reason(spec.label if spec else SERVICE))
    item = known(ref.name) or fetch_model(spec.base_url, api_key, ref.name)
    return AnthropicEngine(ref, api_key=api_key, base_url=spec.base_url, settings=getattr(context, "settings", None),
                           item=item, price=direct.list_price(spec, ref.name, (item or {}).get("display_name")))
