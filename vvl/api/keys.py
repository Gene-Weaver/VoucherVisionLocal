"""Providers and keys:

    GET    /v1/providers
    PUT    /v1/keys/<provider_id>          {"fields": {"api_key": "..."}}  ("" removes)
    DELETE /v1/keys/<provider_id>
    POST   /v1/keys/<provider_id>/test
    POST   /v1/providers/<provider_id>/models/refresh
    PUT    /v1/providers/<provider_id>/models      {"add": [...], "remove": [...]}
"""

from __future__ import annotations

from flask import Blueprint, jsonify

from vvl import openrouter, settings
from vvl import providers as provider_service
from vvl.api.common import find_provider, json_body, provider_state, providers_registry, secret_store, settings_file
from vvl.engines import direct as direct_engines
from vvl.catalog import DIRECT_KINDS, api_provider_entry
from vvl.errors import ApiError

bp = Blueprint("vvl_keys", __name__)


@bp.get("/v1/providers")
def list_providers():
    store = secret_store()
    state = provider_state()
    items = [
        provider_service.provider_object(spec, store, state)
        for spec in providers_registry().providers
        if spec.enabled
    ]
    return jsonify({"providers": items})


@bp.put("/v1/keys/<provider_id>")
def save_keys(provider_id):
    spec = find_provider(provider_id)
    body = json_body()
    unknown = sorted(set(body) - {"fields"})
    if unknown:
        raise ApiError("INVALID_INPUT", f"Unknown key(s) in the request body: {', '.join(unknown)}.", status=400)
    fields = body.get("fields")
    if not isinstance(fields, dict):
        raise ApiError("INVALID_INPUT", 'Send {"fields": {"<field name>": "<value>"}}.', status=400)
    store = secret_store()
    store.set_fields(spec.id, fields, spec.field_names())
    state = provider_state()
    state.clear_provider(spec.id)
    return jsonify(provider_service.provider_object(spec, store, state))


@bp.delete("/v1/keys/<provider_id>")
def delete_keys(provider_id):
    spec = find_provider(provider_id)
    store = secret_store()
    store.delete_provider(spec.id)
    state = provider_state()
    state.clear_provider(spec.id)
    return jsonify(provider_service.provider_object(spec, store, state))


@bp.post("/v1/keys/<provider_id>/test")
def test_key(provider_id):
    spec = find_provider(provider_id)
    result = provider_service.run_key_test(spec, secret_store(), provider_state())
    return jsonify(result)


@bp.post("/v1/providers/<provider_id>/models/refresh")
def refresh_models(provider_id):
    spec = find_provider(provider_id)
    if spec.role != "model_provider" or spec.models.source != "list_endpoint":
        raise ApiError("INVALID_INPUT", f"{spec.label} has no model list.", status=400)
    store = secret_store()
    state = provider_state()
    provider_service.refresh_models(spec, store, state)
    if spec.models.price_prefix:
        # List prices come from OpenRouter's public catalog (no key needed).
        router = find_provider(openrouter.PROVIDER_ID)
        openrouter.catalog.snapshot(router.base_url)
    return jsonify(api_provider_entry(spec, store, state, settings.load(settings_file())))


@bp.put("/v1/providers/<provider_id>/models")
def put_models(provider_id):
    """{"add": [...], "remove": [...], "concurrency": n}: which of this provider's models the
    pickers offer, and how many requests run at once."""
    spec = find_provider(provider_id)
    if spec.role != "model_provider" or spec.kind not in DIRECT_KINDS:
        raise ApiError("INVALID_INPUT", f"Models of {spec.label} cannot be added here.", status=400)
    body = json_body()
    unknown = sorted(set(body) - {"add", "remove", "concurrency"})
    if unknown:
        raise ApiError("INVALID_INPUT", "Unknown fields.", status=400, details={"unknown_keys": unknown})
    names = {}
    for key in ("add", "remove"):
        value = body.get(key, [])
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ApiError("INVALID_INPUT", f"{key} must be a list of model names.", status=400)
        names[key] = value
    path = settings_file()
    current = settings.load(path)
    state = provider_state()
    cache = provider_service.cached_models(spec, state)
    listed = cache.get("models") if cache else None
    if listed is not None:
        missing = [m for m in names["add"] if m not in listed]
        if missing:
            raise ApiError("INVALID_INPUT", f"'{missing[0]}' is not in the model list of {spec.label}.", status=400,
                           details={"unknown_models": missing[:20]})
    before = direct_engines.added_models(current, spec.id)
    wanted = [m for m in before if m not in set(names["remove"])]
    wanted += [m for m in names["add"] if m not in wanted]
    direct = dict(current.get("direct") or {})
    block = dict(direct.get(spec.id) or {})
    block["models"] = wanted
    if "concurrency" in body:
        block["concurrency"] = body["concurrency"]
    direct[spec.id] = block
    try:
        changes = settings.validate_update({"direct": direct})
    except settings.SettingsError as exc:
        raise ApiError("INVALID_INPUT", str(exc), status=400, details=exc.details) from None
    # A removed model cannot stay chosen for OCR or parsing.
    prefix = f"api:{spec.id}:"
    kept = set(wanted)
    gone = lambda model_id: isinstance(model_id, str) and model_id.startswith(prefix) and model_id[len(prefix):] not in kept  # noqa: E731
    sel = current["selection"]
    ocr = [m for m in sel["ocr"] if not gone(m)] or [settings.DEMO_MODEL_ID]
    parse = settings.DEMO_MODEL_ID if gone(sel["parse"]) else sel["parse"]
    if ocr != sel["ocr"] or parse != sel["parse"]:
        changes["selection"] = {"ocr": ocr, "parse": parse}
    saved = settings.save(changes, path)
    return jsonify(api_provider_entry(spec, secret_store(), state, saved))
