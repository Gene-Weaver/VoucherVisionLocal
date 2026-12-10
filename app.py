"""VoucherVisionLocal server: the Flask app object `app`.

Started from VoucherVisionGO's app.py (commit 2658891, see UPSTREAM.md) and cut
down to a local, single-user server. Kept, following VoucherVisionGO closely:
the /process and /process-url request handling, image resizing and HEIF, the
guarded URL fetchers, TextCollage pre-processing, the synchronous PDF path, the
response JSON (same field names and order), the error envelope, /prompts,
/health, and /api-costs. Everything that existed only for the hosted service
(Firebase/Firestore/GCS, accounts, quotas, billing, analytics, email, async
PDF jobs, CORS, Gemini credential passing) is gone.

The pipeline lives in vvl/pipeline.py and the model calls in vvl/engines; the
/v1 API for the desktop UI lives in vvl/api; the managed llama.cpp engine, model
downloads, and background jobs live in vvl/llama, vvl/local_models.py, and
vvl/jobs.py, held per app by vvl.runtime.Runtime. Run with `uv run vvl serve`.
"""

from __future__ import annotations

import io
import json
import logging
import os
import secrets
import uuid
from pathlib import Path

from flask import Blueprint, Flask, current_app, g, jsonify, make_response, request, send_from_directory
from werkzeug.datastructures import FileStorage
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

import vvl
from vvl import outputs, paths, prompts, security, settings, viewer
from vvl.api import register_blueprints
from vvl.engines import (
    ALLOWED_THINKING_LEVELS,
    DEFAULT_THINKING_LEVEL,
    ModelIdError,
    ModelNotAvailable,
    ResolveContext,
    resolve_engine,
)
from vvl.errors import ApiError, _error_payload, _error_response, current_request_id  # noqa: F401  (_error_payload: contract name)
from vvl.fetch.policy import TERMINAL_FETCH_FAILURES, check_url_destination, classify_fetch_failure, fetch_image
from vvl.images import process_uploaded_file_with_resize
from vvl.llama.supervisor import SupervisorError
from vvl.local_models import StoreError
from vvl.pipeline import MAX_CONCURRENT_REQUESTS, VoucherVisionProcessor
from vvl.process_jobs import JobsFull, ProcessJobs
from vvl.providers import ProviderState
from vvl.runtime import Runtime
from vvl.registry.loader import RegistryError, load_api_costs, load_local_models, load_providers
from vvl.secrets.store import SecretsFileError, SecretStore, SecretValueError
from vvl.settings import MAX_OCR_ENGINES, SettingsError

logger = logging.getLogger("vvl.app")


class OrderedJsonEncoder(json.JSONEncoder):
    """Keeps the result envelope's key order (VoucherVisionGO)."""

    def __init__(self, **kwargs):
        kwargs["sort_keys"] = False
        super().__init__(**kwargs)


def _json_response(payload, status):
    response = make_response(json.dumps(payload, cls=OrderedJsonEncoder), status)
    response.headers["Content-Type"] = "application/json"
    return response


# ------------------------------------------------------- request parsing --

def resolve_thinking_levels(ocr_thinking_level=None, llm_thinking_level=None):
    """Return validated, normalized OCR and parsing thinking levels."""
    resolved = []
    for field_name, raw_value in (
        ("ocr_thinking_level", ocr_thinking_level),
        ("llm_thinking_level", llm_thinking_level),
    ):
        level = DEFAULT_THINKING_LEVEL if raw_value in (None, "") else str(raw_value).strip().lower()
        if level not in ALLOWED_THINKING_LEVELS:
            allowed = ", ".join(ALLOWED_THINKING_LEVELS)
            raise ValueError(f"Invalid {field_name} '{raw_value}'. Allowed values: {allowed}.")
        resolved.append(level)
    return tuple(resolved)


def _as_bool(value, default):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes", "on")


def _model_list(values):
    """`engines` may repeat or be comma-separated; order kept, duplicates dropped."""
    if values is None:
        return None
    if isinstance(values, str):
        values = [values]
    out = []
    for value in values:
        for part in str(value).split(","):
            part = part.strip()
            if part and part not in out:
                out.append(part)
    return out


def app_config(key):
    return current_app.config.get(key)


def _settings_file():
    override = app_config("VVL_SETTINGS_PATH")
    return Path(override) if override else paths.settings_path()


def resolve_models(engine_options, llm_model_name, *, ocr_only=False, notebook_mode=False, skip_ocr=False):
    """Apply the saved selection as defaults and resolve engines at the request edge.

    Raises ModelIdError (400) or ModelNotAvailable (409) before any work is done.
    Returns (ocr_engines, parse_engine_or_None, current_settings).
    """
    current = settings.load(_settings_file())
    ocr_ids = engine_options or list(current["selection"]["ocr"])
    if not skip_ocr and len(ocr_ids) > MAX_OCR_ENGINES:
        raise ApiError("INVALID_INPUT", f"At most {MAX_OCR_ENGINES} OCR models per request.", status=400)
    parse_id = (llm_model_name or "").strip() or current["selection"]["parse"]
    context = ResolveContext(
        providers=load_providers(app_config("VVL_PROVIDERS_PATH")),
        local_models=load_local_models(app_config("VVL_LOCAL_MODELS_PATH")),
        secrets=SecretStore(app_config("VVL_PRIVATE_PATH")),
        settings=current,
        runtime=current_app.extensions["vvl"]["runtime"],
    )
    ocr_engines = [] if skip_ocr else [resolve_engine(model_id, context) for model_id in ocr_ids]
    parse_engine = None
    if not (ocr_only or notebook_mode):
        parse_engine = resolve_engine(parse_id, context)
    return ocr_engines, parse_engine, current


def _processor() -> VoucherVisionProcessor:
    return current_app.extensions["vvl"]["processor"]


def _prepare(params, *, skip_ocr=False, skip_parse=False):
    """Shared /process and /process-url preflight: validate, resolve models and the
    prompt. Returns the keyword arguments for the processor (url_source empty)."""
    try:
        ocr_thinking_level, llm_thinking_level = resolve_thinking_levels(
            params["ocr_thinking_level"], params["llm_thinking_level"])
    except ValueError as exc:
        raise ApiError("INVALID_INPUT", str(exc), status=400,
                       details={"allowed_thinking_levels": list(ALLOWED_THINKING_LEVELS)}) from None
    # Empty string means "not explicitly overridden on this request; use saved generation settings".
    if params["ocr_thinking_level"] in (None, ""):
        ocr_thinking_level = ""
    if params["llm_thinking_level"] in (None, ""):
        llm_thinking_level = ""

    stage = _stage(params.get("stage"))
    ocr_only, notebook_mode = params["ocr_only"], params["notebook_mode"]
    if stage == "collage":
        current = settings.load(_settings_file())
        ocr_engines, parse_engine = [], None
        prompt_name, prompt_path = params["prompt"], None
    else:
        ocr_engines, parse_engine, current = resolve_models(
            params["engines"], params["llm_model"],
            ocr_only=ocr_only or skip_parse, notebook_mode=notebook_mode, skip_ocr=skip_ocr)
        prompt_name, prompt_path = params["prompt"], None
        if not skip_parse and (prompt_name or not (ocr_only or notebook_mode)):
            prompt_path, _source = prompts.resolve(prompt_name)
            prompt_name = prompt_path.name

    return dict(
        ocr_engines=ocr_engines,
        parse_engine=parse_engine,
        prompt=prompt_name,
        prompt_path=prompt_path,
        ocr_only=ocr_only,
        include_wfo=params["include_wfo"],
        include_cop90=params["include_cop90"],
        url_source="",
        notebook_mode=notebook_mode,
        skip_label_collage=params["skip_label_collage"],
        ocr_thinking_level=ocr_thinking_level,
        llm_thinking_level=llm_thinking_level,
        elevation_enabled=bool(current["enrichment"]["elevation"]),
        stage=stage,
        model_parallel=_parallel(params.get("parallel")),
        output=_output_batch(params.get("output_batch")),
        compact=bool(params.get("compact")),
    )


def _output_batch(batch_id):
    """The results folder named by `output_batch` (POST /v1/output/batches), or None: nothing is saved."""
    if batch_id in (None, ""):
        return None
    try:
        return current_app.extensions["vvl"]["outputs"].get(batch_id)
    except outputs.OutputError as exc:
        raise ApiError(exc.code, str(exc), status=exc.status) from None


def _parallel(value):
    """`parallel`: the most images of this batch that are with the models at one time
    (1 to 96), or None for no limit of the batch's own."""
    if value in (None, ""):
        return None
    try:
        number = int(str(value).strip())
    except ValueError:
        number = 0
    if not 1 <= number <= MAX_CONCURRENT_REQUESTS:
        raise ApiError("INVALID_INPUT", f"parallel must be a number from 1 to {MAX_CONCURRENT_REQUESTS}.", status=400)
    return number


def _stage(value):
    """`stage` of a staged batch request: None (one pass), "collage", or "ocr"."""
    if value in (None, ""):
        return None
    if value in ("collage", "ocr"):
        return value
    raise ApiError("INVALID_INPUT", "stage must be \"collage\", \"ocr\", or left out.", status=400)


def _params_from_form(form):
    return {
        "stage": form.get("stage") or None,
        "output_batch": form.get("output_batch") or None,
        "engines": _model_list(form.getlist("engines")) if "engines" in form else None,
        "prompt": form.get("prompt") or None,
        "ocr_only": _as_bool(form.get("ocr_only"), False),
        "notebook_mode": _as_bool(form.get("notebook_mode"), False),
        "skip_label_collage": _as_bool(form.get("skip_label_collage"), False),
        "include_wfo": _as_bool(form.get("include_wfo"), True),
        "include_cop90": _as_bool(form.get("include_cop90"), True),
        "llm_model": form.get("llm_model") or None,
        "ocr_thinking_level": form.get("ocr_thinking_level"),
        "llm_thinking_level": form.get("llm_thinking_level"),
        "parallel": form.get("parallel"),
        "compact": _as_bool(form.get("compact"), False),
    }


def _params_from_json(data):
    return {
        "stage": data.get("stage") or None,
        "output_batch": data.get("output_batch") or None,
        "engines": _model_list(data.get("engines")),
        "prompt": data.get("prompt") or None,
        "ocr_only": _as_bool(data.get("ocr_only"), False),
        "notebook_mode": _as_bool(data.get("notebook_mode"), False),
        "skip_label_collage": _as_bool(data.get("skip_label_collage"), False),
        "include_wfo": _as_bool(data.get("include_wfo"), True),
        "include_cop90": _as_bool(data.get("include_cop90"), True),
        "llm_model": data.get("llm_model") or None,
        "ocr_thinking_level": data.get("ocr_thinking_level"),
        "llm_thinking_level": data.get("llm_thinking_level"),
        "parallel": data.get("parallel"),
        "compact": _as_bool(data.get("compact"), False),
    }


# ----------------------------------------------------------------- routes --

core = Blueprint("core", __name__)


@core.get("/health")
def health_check():
    """Public. Server status for the desktop shell's startup wait."""
    throttler = _processor().throttler
    active_requests = throttler.get_active_count()
    max_requests = throttler.max_concurrent
    return jsonify({
        "status": "ok",
        "app": vvl.APP_NAME,
        "version": vvl.__version__,
        "pid": os.getpid(),
        "active_requests": active_requests,
        "max_concurrent_requests": max_requests,
        "server_load": f"{(active_requests / max_requests) * 100:.1f}%",
        "api_status": "available",
    })


def _wants_async(source) -> bool:
    """`async=1` (form or JSON): answer with a job id now, the result later (vvl/process_jobs.py)."""
    return _as_bool(source.get("async") if source is not None else None, False)


def _answer(work, run_async):
    """Run `work(cancel_event) -> (body, status)` now, or as a background job that answers 202 with its id."""
    if not run_async:
        body, status = work(None)
        return _json_response(body, status)

    flask_app = current_app._get_current_object()
    request_id = current_request_id()

    def in_app(func, *args):
        with flask_app.app_context():
            g.request_id = request_id       # the log lines of the job carry the request's id
            return func(*args)

    def failed(exc):
        logger.error("Background image job failed (request_id=%s)", request_id, exc_info=exc)
        return _error_payload(
            "INTERNAL_ERROR", "The request could not be completed. Quote the request id when reporting this."), 500

    try:
        job_id = current_app.extensions["vvl"]["process_jobs"].submit(
            lambda cancel_event: in_app(work, cancel_event), lambda exc: in_app(failed, exc), pass_cancel=True)
    except JobsFull as exc:
        return _error_response("SERVER_BUSY", str(exc), status=429)
    return _json_response({"job": job_id, "state": "queued"}, 202)


@core.post("/process")
def process_image():
    """Process an uploaded image (or PDF) with automatic resizing."""
    if "file" not in request.files:
        return _error_response("NO_FILE", "No file provided", status=400)
    file = request.files["file"]
    if not file.filename:
        return _error_response("NO_FILE", "No file selected", status=400)
    processor = _processor()
    if not processor.allowed_file(file.filename):
        return _error_response(
            "BAD_FILE_TYPE",
            f'File type not allowed. Supported types: {", ".join(sorted(processor.ALLOWED_EXTENSIONS))}',
            status=415, details={"allowed_extensions": sorted(processor.ALLOWED_EXTENSIONS)},
        )

    process_kwargs = _prepare(_params_from_form(request.form))
    # The upload's stream closes with the request: keep the bytes for the work below.
    filename, content_type, data = file.filename, file.content_type, file.read()

    def work(cancel_event):
        from vvl.process_jobs import JobCancelled

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelled()
        upload = FileStorage(stream=io.BytesIO(data), filename=filename, content_type=content_type)
        if filename.lower().endswith(".pdf"):
            logger.info("PDF upload detected: %s", filename)
            process_kwargs["stage"] = None      # PDFs are always processed in one pass
            return processor.process_pdf_request(file=upload, cancel_event=cancel_event, **process_kwargs)
        try:
            upload = process_uploaded_file_with_resize(upload)
        except Exception:
            logger.exception("Image preparation failed (request_id=%s)", current_request_id())
            return _error_payload(
                "INVALID_INPUT",
                "The uploaded image could not be read. It may be corrupt or an unsupported format."), 400
        return processor.process_image_request(file=upload, cancel_event=cancel_event, **process_kwargs)

    return _answer(work, _wants_async(request.form))


@core.post("/v1/process/finish")
def process_finish():
    """Resume a staged image job by `stage_token`:
      - stage="parse" (default): parse an OCR-staged token.
      - stage="llm": run OCR (+ parse unless ocr_only/notebook_mode) on a collage-staged token.
      - stage="ocr": run OCR only on a collage-staged token, returning an OCR stage token.
    """
    if request.is_json:
        data = request.get_json(silent=True)
        data = data if isinstance(data, dict) else {}
        params = _params_from_json(data)
    else:
        data = request.form
        params = _params_from_form(request.form)
    token = data.get("stage_token")
    if not isinstance(token, str) or not token.strip():
        return _error_response("INVALID_INPUT", "Send the stage_token returned by the previous pass.", status=400)
    target_stage = str(data.get("stage") or "parse").strip().lower()
    if target_stage not in ("parse", "llm", "ocr"):
        return _error_response("INVALID_INPUT", "stage must be \"parse\", \"llm\", or \"ocr\".", status=400)
    params["stage"] = None
    if target_stage == "parse":
        params["ocr_only"] = params["notebook_mode"] = False
        process_kwargs = _prepare(params, skip_ocr=True)
    elif target_stage == "ocr":
        process_kwargs = _prepare(params, skip_parse=True)
    else:
        process_kwargs = _prepare(params)
    process_kwargs["stage"] = target_stage
    processor = _processor()

    def work(cancel_event):
        return processor.process_image_request(
            file=None, stage_token=token.strip(), cancel_event=cancel_event, **process_kwargs)

    return _answer(work, _wants_async(data))


@core.post("/process-url")
def process_image_by_url():
    """Process an image fetched from a URL (JSON or form body)."""
    if request.is_json:
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or not data.get("image_url"):
            return _error_response("INVALID_INPUT", "No image URL provided", status=400)
        image_url = str(data.get("image_url")).strip()
        params = _params_from_json(data)
    else:
        data = request.form
        if not request.form.get("image_url"):
            return _error_response("INVALID_INPUT", "No image URL provided", status=400)
        image_url = request.form.get("image_url").strip()
        params = _params_from_form(request.form)

    process_kwargs = _prepare(params)
    process_kwargs["url_source"] = image_url

    # Terminal before any fetch: a malformed or refused URL never downloads.
    url_error = check_url_destination(image_url)
    if url_error is not None:
        logger.warning("Rejected image URL (request_id=%s): %s", current_request_id(), url_error.error_code)
        return _error_response(url_error.error_code, url_error.error, status=url_error.status,
                               details={"url_source": image_url})
    processor = _processor()

    def work(cancel_event):
        from vvl.process_jobs import JobCancelled

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelled()
        file_obj = None
        try:
            try:
                file_obj, _filename = fetch_image(image_url)
            except TERMINAL_FETCH_FAILURES as e:
                code, status, message = classify_fetch_failure(e)
                logger.warning("Terminal fetch failure (request_id=%s): %s -> %s",
                               current_request_id(), type(e).__name__, code)
                return _error_payload(code, message, details={"url_source": image_url}), status
            except Exception as e:
                code, status, message = classify_fetch_failure(e)
                logger.error("URL fetch failed (request_id=%s) -> %s %s (%s)",
                             current_request_id(), code, status, type(e).__name__)
                return _error_payload(code, message, details={"url_source": image_url}), status

            return processor.process_image_request(file=file_obj, cancel_event=cancel_event, **process_kwargs)
        finally:
            # The downloader may hand back a FileStorage wrapping a spooled temp file.
            try:
                close = getattr(file_obj, "close", None)
                if callable(close):
                    close()
            except Exception:
                logger.debug("Could not close the fetched image stream", exc_info=True)

    return _answer(work, _wants_async(data))


def _job_ids():
    data = request.get_json(silent=True)
    ids = data.get("ids") if isinstance(data, dict) else None
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        raise ApiError("INVALID_INPUT", "Send {\"ids\": [job ids]}.", status=400)
    return ids, data


@core.post("/v1/process/results")
def process_results():
    """The finished jobs among `ids`, each handed out once. `wait_seconds` (0 to 25) holds
    the request until one of them is finished."""
    ids, data = _job_ids()
    wait = data.get("wait_seconds")
    wait = float(wait) if isinstance(wait, (int, float)) and not isinstance(wait, bool) else 0.0
    return _json_response(current_app.extensions["vvl"]["process_jobs"].collect(ids, wait), 200)


@core.post("/v1/process/cancel")
def process_cancel():
    """Cancel these jobs (a stopped batch) and discard any abandoned two-pass stage tokens."""
    from vvl import stages

    ids, data = _job_ids()
    cancelled = current_app.extensions["vvl"]["process_jobs"].cancel(ids)
    tokens = data.get("stage_tokens") if isinstance(data, dict) else None
    if isinstance(tokens, list):
        for tok in tokens[:2000]:
            if isinstance(tok, str) and tok:
                stages.discard(tok)
    return jsonify({"cancelled": cancelled})


@core.get("/v1/process/capacity")
def process_capacity():
    """What a batch needs to pace itself. `collage_workers` label collages are built at a
    time (worked out from this computer); a batch keeps `lookahead` more images going than
    its models take at once, so collages are ready before a model call ends."""
    collage = _processor().collage_gate.status()
    return jsonify({
        "collage_workers": collage["workers"],
        "collage": collage,
        "lookahead": max(2, collage["workers"]),
        "max_images": _processor().throttler.max_concurrent,
        "jobs": current_app.extensions["vvl"]["process_jobs"].status(),
    })


@core.get("/prompts")
def list_prompts_api():
    """List prompt templates (built-in + user) in VoucherVisionGO's shape."""
    format_type = request.args.get("format", "json")
    view_details = request.args.get("view", "false").lower() == "true"
    specific_prompt = request.args.get("prompt")

    entries = [(paths.prompts_builtin_dir() / n, "builtin") for n in prompts.builtin_names()]
    entries += [(paths.prompts_user_dir() / n, "user") for n in prompts.user_names()]

    if specific_prompt:
        match = next(((p, s) for p, s in entries if p.name == specific_prompt), None)
        if match is None:
            available = [p.name for p, _ in entries]
            if format_type == "text":
                return (f"Prompt '{specific_prompt}' not found.\nAvailable prompts: {', '.join(available)}",
                        404, {"Content-Type": "text/plain"})
            return _error_response("PROMPT_NOT_FOUND", f"Prompt '{specific_prompt}' not found.", status=404,
                                   details={"available_prompts": available})
        path, source = match
        prompt_details = prompts.extract_prompt_details(path)
        if format_type == "text":
            return prompts.format_prompt_as_text(path.name, prompt_details), 200, {"Content-Type": "text/plain"}
        return jsonify({
            "status": "success",
            "prompt": {
                "filename": path.name,
                "prompt_ref": path.name,
                "source": source,
                "is_user_generated": source == "user",
                "details": prompt_details,
            },
        })

    prompt_info_list = []
    for path, source in entries:
        info = prompts.extract_prompt_info(path)
        info["source"] = source
        info["is_user_generated"] = source == "user"
        info["prompt_ref"] = info.get("filename")
        if view_details:
            info["details"] = prompts.extract_prompt_details(path)
        prompt_info_list.append(info)

    if not prompt_info_list:
        if format_type == "text":
            return "No prompt files found.", 404, {"Content-Type": "text/plain"}
        return _error_response("PROMPT_NOT_FOUND", "No prompt files found.", status=404)

    if format_type == "text":
        return prompts.format_prompts_as_text_table(prompt_info_list), 200, {"Content-Type": "text/plain"}
    return jsonify({"status": "success", "count": len(prompt_info_list), "prompts": prompt_info_list})


@core.get("/api-costs")
def api_costs():
    """The api_cost.yaml contents, for the cost calculator."""
    return jsonify(load_api_costs())


@core.get("/")
def ui_index():
    ui = paths.ui_dir()
    if not (ui / "index.html").is_file():
        return _error_response("NOT_FOUND", "The UI files are missing (ui/index.html).", status=404)
    response = send_from_directory(ui, "index.html", max_age=0)
    response.headers["Cache-Control"] = "no-store"
    return response


@core.get("/ui/<path:filename>")
def ui_file(filename):
    response = send_from_directory(paths.ui_dir(), filename, max_age=0)
    response.headers["Cache-Control"] = "no-store"
    return response


# ------------------------------------------------------------ app factory --

def _register_error_handlers(app: Flask) -> None:
    @app.errorhandler(ApiError)
    def _api_error(e):
        return e.to_response()

    @app.errorhandler(ModelIdError)
    def _model_id_error(e):
        return _error_response("INVALID_INPUT", str(e), status=400, details={"model_id": e.model_id})

    @app.errorhandler(ModelNotAvailable)
    def _model_not_available(e):
        return _error_response(
            "MODEL_NOT_AVAILABLE", f"Model '{e.model_id}' is not available.", message=e.reason,
            status=409, details={"model_id": e.model_id, "unavailable_reason": e.reason},
        )

    @app.errorhandler(StoreError)
    def _store_error(e):
        return _error_response(e.code, e.message, status=e.status, details=e.details or None)

    @app.errorhandler(SupervisorError)
    def _supervisor_error(e):
        return _error_response(e.code, e.message, status=e.status, details=e.details or None)

    @app.errorhandler(SettingsError)
    def _settings_error(e):
        return _error_response("INVALID_INPUT", str(e), status=400, details=e.details or None)

    @app.errorhandler(SecretValueError)
    def _secret_value_error(e):
        return _error_response("INVALID_INPUT", str(e), status=400)

    @app.errorhandler(SecretsFileError)
    def _secrets_file_error(e):
        return _error_response("INTERNAL_ERROR", str(e), status=500)

    @app.errorhandler(RegistryError)
    def _registry_error(e):
        logger.error("Registry error: %s", e)
        return _error_response("INTERNAL_ERROR", "A registry file is invalid. See the server log.", status=500)

    @app.errorhandler(RequestEntityTooLarge)
    def _too_large(e):
        limit = app.config.get("MAX_CONTENT_LENGTH")
        return _error_response(
            "PAYLOAD_TOO_LARGE", f"The upload is larger than the {limit // (1024 * 1024)} MB limit.", status=413,
        )

    @app.errorhandler(HTTPException)
    def _http_error(e):
        code = {400: "INVALID_INPUT", 403: "FORBIDDEN", 404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED",
                409: "CONFLICT", 415: "BAD_FILE_TYPE", 501: "NOT_IMPLEMENTED"}.get(e.code, "INTERNAL_ERROR")
        return _error_response(code, e.name, message=e.description, status=e.code or 500)

    @app.errorhandler(Exception)
    def _unhandled(e):
        logger.exception("Unhandled error (request_id=%s)", current_request_id())
        return _error_response(
            "INTERNAL_ERROR", "The request could not be completed. Quote the request id when reporting this.",
            status=500,
        )


def create_app(*, token: str | None = None, config: dict | None = None) -> Flask:
    """Build the app. `token` defaults to $VVL_TOKEN, else a fresh random token."""
    flask_app = Flask(__name__, static_folder=None)
    flask_app.json.sort_keys = False
    flask_app.config["MAX_CONTENT_LENGTH"] = VoucherVisionProcessor.MAX_CONTENT_LENGTH
    flask_app.config["VVL_TOKEN"] = token or os.environ.get("VVL_TOKEN") or secrets.token_urlsafe(32)
    flask_app.config.update(config or {})

    # VVL_DETECTOR_FACTORY (tests): () -> detector, instead of the downloaded label detector.
    processor = VoucherVisionProcessor(detector_factory=flask_app.config.get("VVL_DETECTOR_FACTORY"))
    runtime_obj = Runtime(flask_app.config)
    def _detector_installed():
        processor.reset_collage()
        runtime_obj.detector_gpu.maybe_auto_install()

    runtime_obj.detector.on_installed = _detector_installed
    # "Include WFO validation": the local World Flora Online database, once it is downloaded.
    processor.wfo_lookup = runtime_obj.wfo.lookup
    # Unload any running CUDA worker before replacing its DLLs on Windows/upgrades.
    runtime_obj.detector_gpu.before_replace = processor.unload_collage
    # The GPU runtime is ready: load the detector again, now on the GPU.
    runtime_obj.detector_gpu.on_installed = processor.reset_collage

    process_jobs = ProcessJobs()
    outputs_store = outputs.OutputStore()
    viewer_store = viewer.ViewerStore()

    from vvl.engines.openai_compat import close_shared_client

    runtime_obj.add_shutdown_hook(process_jobs.shutdown, phase="before")
    runtime_obj.add_shutdown_hook(processor.unload_collage, phase="after")
    runtime_obj.add_shutdown_hook(outputs_store.flush_all, phase="after")
    runtime_obj.add_shutdown_hook(viewer_store.shutdown, phase="after")
    runtime_obj.add_shutdown_hook(runtime_obj.wfo.close, phase="after")
    runtime_obj.add_shutdown_hook(close_shared_client, phase="after")

    flask_app.extensions["vvl"] = {
        "processor": processor,
        # Images sent with async=1: run in the background, collected later (vvl/process_jobs.py).
        "process_jobs": process_jobs,
        "provider_state": ProviderState(),
        # The results folders of this run of the app (vvl/outputs.py).
        "outputs": outputs_store,
        # JSON results viewer & independent-process image decoder (vvl/viewer.py).
        "viewer": viewer_store,
        # Phase 2: jobs, local model store, engine installer and supervisor.
        "runtime": runtime_obj,
    }

    @flask_app.before_request
    def begin_request():
        # First hook: every response, including 401/403, carries a request id.
        g.request_id = str(uuid.uuid4())

    security.install(flask_app)

    @flask_app.after_request
    def _add_correlation_headers(response):
        request_id = getattr(g, "request_id", None)
        if request_id:
            response.headers["X-Request-ID"] = request_id
        return response

    flask_app.register_blueprint(core)
    register_blueprints(flask_app)
    _register_error_handlers(flask_app)
    return flask_app


app = create_app()
