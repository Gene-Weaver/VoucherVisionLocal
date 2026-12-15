"""`api:gemini:<model>`: Gemini with the user's own Google AI Studio key (generateContent).

Same code path as every other model (prompts, TextCollage, sanitizing,
enrichment); only the two model calls go to
`{base_url}/models/<model>:generateContent`.

Google's model list says little about a model (its name, size limits, and
whether it thinks), and the thinking levels differ from model to model. So, as
with OpenAI (vvl/engines/direct.py), the first request to a model asks for what
the user chose, and a field the service refuses (HTTP 400 naming it, which
costs nothing) is replaced by the next choice and remembered while the app runs:

    reasoning on    `thinkingConfig.thinkingLevel` at the chosen level, then each lower
                    level, then a `thinkingBudget` (older models), then nothing
    reasoning off   `thinkingLevel` "minimal", then "low", then `thinkingBudget: 0`,
                    then nothing
    JSON            `responseMimeType: application/json` with `responseJsonSchema`;
                    then without the schema; then plain text
    image detail    "high" sends `mediaResolution: MEDIA_RESOLUTION_HIGH`

Thinking tokens are reported apart from the answer's tokens and are billed at
the output price. Google reports no prices; see `direct.list_price`.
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

KIND = "gemini"
SERVICE = "Google Gemini"
LEVEL_ORDER = ("minimal", "low", "medium", "high", "xhigh")
OFFERED_LEVELS = ("low", "medium", "high")
BUDGET_TOKENS = {"low": 1024, "medium": 8192, "high": 24576, "xhigh": 24576}
TIMEOUT_SECONDS = 600.0
CONNECT_TIMEOUT_SECONDS = 10.0
MAX_RETRIES = 4
BACKOFF_SECONDS = (2.0, 5.0, 10.0, 20.0)
RETRY_STATUS = {408, 429, 500, 502, 503, 504}
MAX_ATTEMPTS = 10
BLOCKED_REASONS = {"SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "LANGUAGE", "OTHER"}

# model name -> its object from the model list.
_models: dict[str, dict] = {}
# model name -> what it accepted: {"on:<level>": index, "off": index, "json": index, "media": bool}
_learned: dict[str, dict] = {}
_lock = threading.Lock()


def remember(items) -> None:
    """Keep what the model list said about each model (names arrive as "models/<id>")."""
    with _lock:
        for item in items or []:
            name = item.get("name") if isinstance(item, dict) else None
            if isinstance(name, str) and name:
                _models[name.removeprefix("models/")] = item


def known(name: str) -> dict | None:
    with _lock:
        return _models.get(name)


def forget() -> None:
    with _lock:
        _models.clear()
        _learned.clear()


def generates_text(item: dict | None) -> bool:
    """False for a listed model that does not take generateContent (embeddings, live audio)."""
    methods = (item or {}).get("supportedGenerationMethods")
    return not isinstance(methods, list) or "generateContent" in methods


def thinks(item: dict | None) -> bool:
    """Whether the model reasons. A model the list has not described is assumed to."""
    return True if item is None else bool(item.get("thinking"))


def thinking_levels(item: dict | None) -> tuple[str, ...]:
    return OFFERED_LEVELS if thinks(item) else ()


def capabilities_for(item: dict | None) -> EngineCapabilities:
    return EngineCapabilities(vision=True, structured_output=True, thinking_levels=thinking_levels(item))


def thinking_choices(level: str | None) -> list[dict | None]:
    """The `thinkingConfig` values to try, in order, for reasoning at `level` (None: off)."""
    if level is None:
        return [{"thinkingLevel": "minimal"}, {"thinkingLevel": "low"}, {"thinkingBudget": 0}, None]
    at = LEVEL_ORDER.index(level) if level in LEVEL_ORDER else 1
    lower = [name for name in reversed(LEVEL_ORDER[1:at + 1])]       # the level, then each lower one down to "low"
    return [{"thinkingLevel": name} for name in lower] + [{"thinkingBudget": BUDGET_TOKENS.get(level, 1024)}, None]


def json_choices(schema: dict | None) -> list[dict]:
    """The structured-output fields to try, in order."""
    if not schema:
        return [{}]
    return [{"responseMimeType": "application/json", "responseJsonSchema": schema},
            {"responseMimeType": "application/json"}, {}]


def _refused(error: EngineError) -> str | None:
    """Which request field an HTTP 400 complains about: thinking, json, media, or None."""
    if getattr(error, "upstream_status", None) != 400:
        return None
    text = str(error).lower()
    if "thinking" in text or "thinking_level" in text or "budget" in text:
        return "thinking"
    if "schema" in text or "response_mime_type" in text or "responsemimetype" in text or "json mode" in text:
        return "json"
    if "media_resolution" in text or "mediaresolution" in text or "media resolution" in text:
        return "media"
    return None


class GeminiEngine:
    notice = None
    service = SERVICE

    def __init__(self, ref: ModelRef, *, api_key: str, base_url: str, settings: dict | None, item: dict | None,
                 client=None, sleep=time.sleep, limiter=None, price: dict | None = None):
        self.model_id = ref.model_id
        self.name = ref.name
        self.item = item
        self.label = (item or {}).get("displayName") or ref.name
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

    def _target(self) -> tuple[str, dict]:
        """(address, sign-in headers) for one request. The key goes in a header, never
        in the address, so it cannot end up in a log."""
        return f"{self._base_url}/models/{self.name}:generateContent", {"x-goog-api-key": self._api_key}

    def _post(self, body: dict) -> dict:
        url, auth = self._target()
        headers = {"Content-Type": "application/json", "Accept": "application/json", **auth}
        timeout = httpx.Timeout(TIMEOUT_SECONDS, connect=CONNECT_TIMEOUT_SECONDS)
        client = self._client or _get_shared_client()
        attempt = 0
        while True:
            try:
                response = client.post(url, json=body, headers=headers, timeout=timeout)
            except httpx.ReadTimeout:
                raise self._error(f"{self.service} did not answer within {int(TIMEOUT_SECONDS)} seconds.") from None
            except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError,
                    httpx.ConnectTimeout, httpx.PoolTimeout) as exc:
                if attempt < MAX_RETRIES:
                    self._backoff(attempt, None)
                    attempt += 1
                    continue
                raise self._error(f"Could not reach {self.service} ({type(exc).__name__}).") from None
            except httpx.HTTPError as exc:
                raise self._error(f"The request to {self.service} failed ({type(exc).__name__}).") from None
            status = response.status_code
            if status in RETRY_STATUS and attempt < MAX_RETRIES:
                logger.info("%s answered HTTP %s for %s; trying again (attempt %d).", self.service, status, self.name, attempt + 1)
                self._backoff(attempt, response)
                attempt += 1
                continue
            try:
                data = response.json()
            except ValueError:
                data = None
            if status != 200:
                inner = (data or {}).get("error") if isinstance(data, dict) else None
                detail = inner.get("message") if isinstance(inner, dict) else None
                text = f"{self.service} answered HTTP {status}" + (f": {str(detail)[:300]}" if detail else "")
                raise self._error(text + ".", status)
            if not isinstance(data, dict):
                raise self._error(f"{self.service} sent a reply that could not be read.")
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

    def _wanted(self, step: str, thinking_level: str) -> tuple[str | None, int, bool]:
        """(reasoning level or None for off, output token limit, high image detail)."""
        from vvl import generation

        chosen = generation.choices(self._settings)[step]
        if thinking_level in LEVEL_ORDER:
            level = thinking_level
        elif chosen.get("reasoning") == "on":
            level = chosen.get("strength") if chosen.get("strength") in LEVEL_ORDER else "low"
        else:
            level = None
        limit = generation.openrouter_max_tokens(step, chosen.get("output_length", "standard"), "on" if level else "off")
        out_limit = (self.item or {}).get("outputTokenLimit")
        if isinstance(out_limit, int) and out_limit > 0:
            limit = min(limit, out_limit)
        return level, limit, step == "ocr" and chosen.get("image_detail") == "high"

    def _friendly(self, error: EngineError) -> EngineError:
        status = getattr(error, "upstream_status", None)
        text = str(error).lower()
        message, code = None, error.code
        if status in (401, 403) or (status == 400 and "api key" in text):
            message, code = self._denied(status, text), "UPSTREAM_AUTH_FAILED"
        elif status == 429:
            message, code = (f"{self.service} is limiting this account (rate limit or quota). Lower Parallel on the Models tab, "
                             "or wait a minute."), "UPSTREAM_QUOTA_EXHAUSTED"
        elif status == 503:
            message = f"{self.service} is overloaded right now. Try again in a minute."
        elif status == 404:
            message = f"This {self.service} key cannot use the model {self.name}."
        if not message:
            return error
        friendly = EngineError(message, code=code, status=error.status)
        friendly.upstream_status = status
        return friendly

    def _denied(self, status: int, text: str) -> str:
        return f"{self.service} rejected the saved key. Check it on the Keys tab."

    def _run(self, step: str, parts: list, thinking_level: str, max_output_tokens: int, schema: dict | None):
        level, limit, high_detail = self._wanted(step, thinking_level)
        if max_output_tokens:
            limit = min(limit, int(max_output_tokens))
        thinking = thinking_choices(level) if thinks(self.item) else [None]
        formats = json_choices(schema)
        think_key = f"on:{level}" if level else "off"
        with _lock:
            memo = dict(_learned.get(self.name) or {})
        think_at = min(int(memo.get(think_key, 0)), len(thinking) - 1)
        json_at = min(int(memo.get("json", 0)), len(formats) - 1) if schema else 0
        media = high_detail and memo.get("media", True)
        last = None
        with self._limiter.slot(self._concurrency):
            for _ in range(MAX_ATTEMPTS):
                config: dict = {"maxOutputTokens": limit, **formats[json_at]}
                if thinking[think_at] is not None:
                    config["thinkingConfig"] = thinking[think_at]
                if media:
                    config["mediaResolution"] = "MEDIA_RESOLUTION_HIGH"
                body = {"contents": [{"role": "user", "parts": parts}], "generationConfig": config}
                try:
                    data = self._post(body)
                except EngineError as error:
                    last = error
                    what = _refused(error)
                    logger.info("%s refused a request for %s (HTTP %s, field: %s).", self.service, self.name,
                                getattr(error, "upstream_status", None), what)
                    if what == "thinking" and think_at < len(thinking) - 1:
                        think_at += 1
                    elif what == "json" and json_at < len(formats) - 1:
                        json_at += 1
                    elif what == "media" and media:
                        media = False
                    else:
                        break
                    continue
                facts = {think_key: think_at, "media": bool(media) if high_detail else memo.get("media", True)}
                if schema:
                    facts["json"] = json_at
                with _lock:
                    _learned.setdefault(self.name, {}).update(facts)
                sent = thinking[think_at] or {}
                asked = str(sent.get("thinkingLevel") or (f"budget {sent['thinkingBudget']}" if "thinkingBudget" in sent else ""))
                return data, (asked if level else "off")
        raise self._friendly(last) from None

    def _result_fields(self, data: dict) -> dict:
        feedback = data.get("promptFeedback") if isinstance(data.get("promptFeedback"), dict) else {}
        if feedback.get("blockReason"):
            raise self._error(f"{self.label} declined this request ({str(feedback['blockReason']).lower()}).")
        candidates = data.get("candidates") if isinstance(data.get("candidates"), list) else []
        first = candidates[0] if candidates and isinstance(candidates[0], dict) else {}
        content = first.get("content") if isinstance(first.get("content"), dict) else {}
        text = "".join(part.get("text", "") for part in content.get("parts") or []
                       if isinstance(part, dict) and not part.get("thought") and isinstance(part.get("text"), str)).strip()
        reason = str(first.get("finishReason") or "")
        if not text and reason in BLOCKED_REASONS:
            raise self._error(f"{self.label} declined this request ({reason.lower()}).")
        if reason == "MAX_TOKENS":
            logger.warning("The reply from %s stopped at the output token limit.", self.model_id)
        usage = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else {}
        tokens_in = int(usage.get("promptTokenCount") or 0)
        tokens_out = int(usage.get("candidatesTokenCount") or 0)
        thinking = int(usage.get("thoughtsTokenCount") or 0)
        rate_in = float(self._price.get("price_in") or 0.0)
        rate_out = float(self._price.get("price_out") or 0.0)
        return {"text": text, "tokens_in": tokens_in, "tokens_out": tokens_out, "thinking_tokens": thinking,
                "cost_in": tokens_in * rate_in / 1_000_000, "cost_out": tokens_out * rate_out / 1_000_000,
                "thinking_cost": thinking * rate_out / 1_000_000, "rates": (rate_in, rate_out)}

    # -- the two calls --------------------------------------------------------

    def ocr(self, request: OCRRequest) -> OCRResult:
        try:
            with open(request.image_path, "rb") as handle:
                raw = handle.read()
        except OSError as exc:
            raise self._error(f"The image could not be read ({type(exc).__name__}).") from None
        parts = [{"inlineData": {"mimeType": _sniff_mime(raw), "data": base64.b64encode(raw).decode("ascii")}},
                 {"text": request.prompt_text}]
        data, asked = self._run("ocr", parts, request.thinking_level, request.max_output_tokens, None)
        got = self._result_fields(data)
        return OCRResult(text=got["text"], model_id=self.model_id, tokens_in=got["tokens_in"], tokens_out=got["tokens_out"],
                         thinking_tokens=got["thinking_tokens"], cost_in=got["cost_in"], cost_out=got["cost_out"],
                         thinking_cost=got["thinking_cost"], rates_in=got["rates"][0], rates_out=got["rates"][1],
                         thinking_budget_requested=asked)

    def parse(self, request: ParseRequest) -> ParseResult:
        schema = request.json_schema if isinstance(request.json_schema, dict) else None
        data, asked = self._run("parse", [{"text": request.prompt_text}], request.thinking_level,
                                request.max_output_tokens, schema)
        got = self._result_fields(data)
        record = parse_json_reply(got["text"])
        if record is None:
            logger.warning("Parsing reply from %s was not a JSON object.", self.model_id)
        return ParseResult(record=record, model_id=self.model_id, raw_text=got["text"], tokens_in=got["tokens_in"],
                           tokens_out=got["tokens_out"], thinking_tokens=got["thinking_tokens"], cost_in=got["cost_in"],
                           cost_out=got["cost_out"], thinking_cost=got["thinking_cost"], thinking_budget_requested=asked)


def availability(ref: ModelRef, context: ResolveContext) -> tuple[bool, str | None]:
    return direct.availability(ref, context)


def create(ref: ModelRef, context: ResolveContext) -> GeminiEngine:
    spec = direct._spec(ref, context)
    api_key = direct._key(ref.provider, context)
    if not api_key or spec is None:
        raise ModelNotAvailable(ref.model_id, direct.no_key_reason(spec.label if spec else SERVICE))
    item = known(ref.name)
    return GeminiEngine(ref, api_key=api_key, base_url=spec.base_url, settings=getattr(context, "settings", None),
                        item=item, price=direct.list_price(spec, ref.name, (item or {}).get("displayName")))
