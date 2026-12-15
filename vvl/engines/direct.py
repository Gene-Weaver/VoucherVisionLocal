"""`api:<provider>:<model>` for providers of kind `openai_compat` (OpenAI): the user's own key.

Same code path as every other model (prompts, TextCollage, sanitizing,
enrichment); only the two model calls go to `{base_url}/chat/completions`.

OpenAI's model list gives a name and dates, nothing about what a model can do.
So nothing here is looked up in a table: the first request to a model asks for
everything (the chosen reasoning setting, the prompt's JSON schema, the
`max_completion_tokens` limit), and when the service refuses a field (HTTP 400
naming it, which costs nothing) the request is sent again without it. What a
model accepted is remembered for the life of the process, so later requests go
straight through. A new model works the day it appears in the list.

    reasoning on   `reasoning_effort: <level>`; dropped when the model has no reasoning
    reasoning off  `reasoning_effort` "none", then "minimal", then "low", then left out
    JSON           `response_format` with the strict schema; dropped when refused
    token limit    `max_completion_tokens`; `max_tokens` when the service asks for it

The service reports no prices. When OpenRouter's public catalog lists a model of
exactly the same name, its list price is used for the cost estimate; otherwise
results carry token counts and a cost of 0.
"""

from __future__ import annotations

import dataclasses
import logging
import threading

from vvl import openrouter
from vvl.engines.base import (
    EngineCapabilities,
    EngineError,
    ModelNotAvailable,
    ModelRef,
    OCRRequest,
    ParseRequest,
    ResolveContext,
)
from vvl.engines.openai_compat import OpenAICompatConfig, OpenAICompatEngine, StepOptions

logger = logging.getLogger(__name__)

KIND = "openai_compat"
THINKING_LEVELS = ("low", "medium", "high")
TIMEOUT_SECONDS = 600.0
MAX_RETRIES = 4
BACKOFF_SECONDS = (2.0, 5.0, 10.0, 20.0)
CONCURRENCY_MIN = 1
CONCURRENCY_MAX = 32
CONCURRENCY_DEFAULT = 32
OFF_EFFORTS = ("none", "minimal", "low", None)
TOKEN_FIELDS = ("max_completion_tokens", "max_tokens")
MAX_ATTEMPTS = 8

# What each model accepted: (base_url, model) -> {"off": effort, "on": bool, "schema": bool, "tokens": field}
_learned: dict[tuple[str, str], dict] = {}
_learned_lock = threading.Lock()
_limiters: dict[str, openrouter.RequestLimiter] = {}


def forget_learned() -> None:
    with _learned_lock:
        _learned.clear()


def _limiter_for(provider_id: str) -> openrouter.RequestLimiter:
    with _learned_lock:
        return _limiters.setdefault(provider_id, openrouter.RequestLimiter())


def _spec(ref: ModelRef, context: ResolveContext):
    providers = getattr(context, "providers", None)
    return next((p for p in getattr(providers, "providers", []) or [] if p.id == ref.provider), None)


def _key(provider_id: str, context: ResolveContext) -> str | None:
    store = getattr(context, "secrets", None)
    if store is None:
        return None
    try:
        return store.get_value(provider_id, "api_key") or None
    except Exception:  # noqa: BLE001 - an unreadable credentials file means "no key"
        return None


def added_models(settings: dict | None, provider_id: str) -> list[str]:
    """The models the user added on the "Direct models" tab for one provider."""
    block = ((settings or {}).get("direct") or {}).get(provider_id) or {}
    return [m for m in block.get("models") or [] if isinstance(m, str)]


def concurrency(settings: dict | None, provider_id: str) -> int:
    """How many requests run at once for one provider (setting `direct.<id>.concurrency`)."""
    block = ((settings or {}).get("direct") or {}).get(provider_id) or {}
    value = block.get("concurrency")
    if not isinstance(value, int) or isinstance(value, bool):
        value = CONCURRENCY_DEFAULT
    return max(CONCURRENCY_MIN, min(CONCURRENCY_MAX, value))


def list_price(spec, name: str, label: str | None = None) -> dict | None:
    """{"price_in", "price_out"} in USD per 1,000,000 tokens, or None.

    The provider reports no prices, so this is the list price OpenRouter's public
    catalog shows for the same model: the one whose id is exactly the provider's
    prefix + this name or, when the provider gives a display name (`label`), the
    one of that owner with exactly that display name. No guessing: no exact
    match, no price.
    """
    prefix = getattr(getattr(spec, "models", None), "price_prefix", "") or ""
    if not prefix:
        return None
    known = openrouter.catalog.find(prefix + name)
    if known is None and label:
        same = [m for m in openrouter.catalog.snapshot(fetch_if_stale=False)["models"]
                if m.get("id", "").startswith(prefix) and m.get("name") == label]
        known = same[0] if len(same) == 1 else None
    if not known or known.get("price_in") is None or known.get("price_out") is None:
        return None
    return {"price_in": float(known["price_in"]), "price_out": float(known["price_out"])}


def no_key_reason(label: str) -> str:
    return f"Add a key for {label} first (Keys tab)."


def availability(ref: ModelRef, context: ResolveContext) -> tuple[bool, str | None]:
    spec = _spec(ref, context)
    if not _key(ref.provider, context):
        return False, no_key_reason(spec.label if spec else ref.provider)
    return True, None


def _refused(error: EngineError) -> str | None:
    """Which request field an HTTP 400 complains about: reasoning, schema, tokens, or None."""
    if getattr(error, "upstream_status", None) != 400:
        return None
    text = str(error).lower()
    if "max_completion_tokens" in text or "max_tokens" in text:
        return "tokens"
    if "reasoning" in text:
        return "reasoning"
    if "response_format" in text or "json_schema" in text or "schema" in text:
        return "schema"
    return None


class DirectEngine:
    notice = None
    capabilities = EngineCapabilities(vision=True, structured_output=True, thinking_levels=THINKING_LEVELS)

    def __init__(self, ref: ModelRef, *, service: str, api_key: str, base_url: str, settings: dict | None,
                 client=None, sleep=None, limiter: openrouter.RequestLimiter | None = None,
                 price: dict | None = None):
        self.model_id = ref.model_id
        self.name = ref.name
        self.label = ref.name
        self.service = service
        self._api_key = api_key
        self._base_url = base_url
        self._settings = settings or {}
        self._client = client
        self._sleep = sleep
        self._limiter = limiter or _limiter_for(ref.provider or "")
        self._concurrency = concurrency(self._settings, ref.provider or "")
        self._memo_key = (base_url, ref.name)
        self._price = price or {}

    # -- what this model accepted -------------------------------------------

    def _memo(self) -> dict:
        with _learned_lock:
            return dict(_learned.get(self._memo_key) or {})

    def _remember(self, **facts) -> None:
        with _learned_lock:
            _learned.setdefault(self._memo_key, {}).update(facts)

    # -- request building ---------------------------------------------------

    def _wanted(self, step: str, thinking_level: str) -> tuple[str | None, int, str | None]:
        """(reasoning level or None for off, output token limit, image detail) from the user's choices."""
        from vvl import generation

        chosen = generation.choices(self._settings)[step]
        if thinking_level in THINKING_LEVELS:
            level = thinking_level
        elif chosen.get("reasoning") == "on":
            level = chosen.get("strength") if chosen.get("strength") in THINKING_LEVELS else "low"
            if chosen.get("strength") == "xhigh":
                level = "high"
        else:
            level = None
        limit = generation.openrouter_max_tokens(step, chosen.get("output_length", "standard"), "on" if level else "off")
        detail = "high" if step == "ocr" and chosen.get("image_detail") == "high" else None
        return level, limit, detail

    def _engine(self, *, effort: str | None, limit: int, detail: str | None, token_field: str,
                structured: bool) -> OpenAICompatEngine:
        options = StepOptions(max_tokens=limit, max_tokens_field=token_field, sampling={}, image_first=True,
                              extra_body={"reasoning_effort": effort} if effort else {}, image_detail=detail)
        config = OpenAICompatConfig(
            base_url=self._base_url, api_key=self._api_key, model=self.name, model_id=self.model_id,
            label=self.label, capabilities=dataclasses.replace(self.capabilities, structured_output=structured),
            ocr=options, parse=options, timeout_seconds=TIMEOUT_SECONDS, max_retries=MAX_RETRIES,
            retry_backoff_seconds=BACKOFF_SECONDS, error_code="UPSTREAM_UNAVAILABLE", service_label=self.service,
        )
        kwargs = {"client": self._client}
        if self._sleep is not None:
            kwargs["sleep"] = self._sleep
        return OpenAICompatEngine(config, **kwargs)

    def _friendly(self, error: EngineError) -> EngineError:
        status = getattr(error, "upstream_status", None)
        text = str(error).lower()
        message, code = None, error.code
        if status == 401:
            message, code = f"{self.service} rejected the saved key. Check it on the Keys tab.", "UPSTREAM_AUTH_FAILED"
        elif status == 429 and ("quota" in text or "billing" in text):
            message, code = f"The {self.service} account has no credit left for this request.", "UPSTREAM_QUOTA_EXHAUSTED"
        elif status == 429:
            message, code = f"{self.service} is rate-limiting this account. Wait a minute and try again.", "UPSTREAM_QUOTA_EXHAUSTED"
        elif status in (403, 404):
            message = f"This {self.service} key cannot use the model {self.name}."
        if not message:
            return error
        friendly = EngineError(message, code=code, status=error.status)
        friendly.upstream_status = status
        return friendly

    def _priced(self, result):
        """Estimated cost from the list price, when one is known (reasoning is billed as output)."""
        rate_in = float(self._price.get("price_in") or 0.0)
        rate_out = float(self._price.get("price_out") or 0.0)
        thinking = min(int(result.thinking_tokens or 0), int(result.tokens_out or 0))
        result.cost_in = result.tokens_in * rate_in / 1_000_000
        result.cost_out = (result.tokens_out - thinking) * rate_out / 1_000_000
        result.thinking_cost = thinking * rate_out / 1_000_000
        if hasattr(result, "rates_in"):
            result.rates_in, result.rates_out = rate_in, rate_out
        return result

    # -- the two calls --------------------------------------------------------

    def _run(self, step: str, request, want_schema: bool):
        level, limit, detail = self._wanted(step, request.thinking_level)
        if request.max_output_tokens:
            limit = min(limit, int(request.max_output_tokens))
        memo = self._memo()
        if level:
            efforts = [level, None] if memo.get("on", True) else [None]
        else:
            efforts = list(OFF_EFFORTS)
            if "off" in memo:
                efforts = efforts[efforts.index(memo["off"]):]
        token_fields = list(TOKEN_FIELDS)
        if memo.get("tokens") in token_fields:
            token_fields = token_fields[token_fields.index(memo["tokens"]):]
        use_schema = want_schema and memo.get("schema", True)
        last = None
        with self._limiter.slot(self._concurrency):
            for _ in range(MAX_ATTEMPTS):
                effort = efforts[0]
                engine = self._engine(effort=effort, limit=limit, detail=detail, token_field=token_fields[0],
                                      structured=use_schema)
                try:
                    result = engine.ocr(request) if step == "ocr" else engine.parse(request)
                except EngineError as error:
                    last = error
                    what = _refused(error)
                    logger.info("%s refused a request for %s (HTTP %s, field: %s).", self.service, self.name,
                                getattr(error, "upstream_status", None), what)
                    if what == "reasoning" and len(efforts) > 1:
                        efforts.pop(0)
                    elif what == "schema" and use_schema:
                        use_schema = False
                    elif what == "tokens" and len(token_fields) > 1:
                        token_fields.pop(0)
                    else:
                        break
                    continue
                facts = {"tokens": token_fields[0]}
                if level:
                    facts["on"] = effort is not None
                else:
                    facts["off"] = effort
                if want_schema:
                    facts["schema"] = use_schema
                self._remember(**facts)
                result.thinking_budget_requested = effort or ("off" if not level else "")
                return self._priced(result)
        raise self._friendly(last) from None

    def ocr(self, request: OCRRequest):
        return self._run("ocr", request, False)

    def parse(self, request: ParseRequest):
        return self._run("parse", request, bool(request.json_schema))


def create(ref: ModelRef, context: ResolveContext) -> DirectEngine:
    spec = _spec(ref, context)
    label = spec.label if spec else (ref.provider or "The provider")
    api_key = _key(ref.provider, context)
    if not api_key or spec is None:
        raise ModelNotAvailable(ref.model_id, no_key_reason(label))
    return DirectEngine(ref, service=label, api_key=api_key, base_url=spec.base_url,
                        settings=getattr(context, "settings", None), price=list_price(spec, ref.name))
