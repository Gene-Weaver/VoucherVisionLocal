"""GET /v1/app and POST /v1/shutdown."""

from __future__ import annotations

import logging
import os
import platform
import threading
import time

from flask import Blueprint, current_app, jsonify

import vvl
from vvl import changelog, paths, settings
from vvl.api.common import runtime, secret_store, settings_file
from vvl.enrichment.vvgo_client import WFO_NOT_INSTALLED_REASON
from vvl.engines import API_UNAVAILABLE_REASON

logger = logging.getLogger(__name__)

bp = Blueprint("vvl_app", __name__)

FEATURES = {
    "demo_engine": True,
    "local_inference": True,
    "api_inference": True,
    "engine_install": True,
    "model_download": True,
    "enrichment_elevation": True,
    # True once the World Flora Online database is downloaded (see features()).
    "enrichment_wfo": False,
}


def features() -> tuple[dict, dict]:
    """The feature flags and, for each one that is off, the reason."""
    flags, notes = dict(FEATURES), {}
    try:
        flags["enrichment_wfo"] = runtime().wfo.available()
    except Exception:  # noqa: BLE001
        logger.exception("Could not read the World Flora Online database state.")
    if not flags["enrichment_wfo"]:
        notes["enrichment_wfo"] = WFO_NOT_INSTALLED_REASON
    return flags, notes


SHUTDOWN_DELAY_SECONDS = 0.25


@bp.get("/v1/app")
def app_info():
    current = settings.load(settings_file())
    flags, notes = features()
    return jsonify({
        "name": vvl.APP_NAME,
        "version": vvl.__version__,
        "phase": vvl.PHASE,
        "from_source": paths.from_source(),
        # The Python running this server, and whether it is the installed desktop app
        # (the desktop shell sets VVL_PACKAGED=1 there).
        "python": platform.python_version(),
        "packaged": os.environ.get("VVL_PACKAGED") == "1",
        "paths": {
            "home": str(paths.home()),
            "models_dir": current["models_dir"],
            # The path only; the file is never opened for this route.
            "private_file": str(secret_store().path),
            "settings_file": str(settings_file()),
            "prompts_builtin": str(paths.prompts_builtin_dir()),
            "prompts_user": str(paths.prompts_user_dir()),
        },
        "features": flags,
        "feature_notes": notes,
    })


@bp.get("/v1/changelog")
def get_changelog():
    return jsonify(changelog.load())


@bp.post("/v1/shutdown")
def shutdown():
    exit_func = current_app.config.get("VVL_EXIT_FUNC") or os._exit
    rt = runtime()

    def _later():
        time.sleep(SHUTDOWN_DELAY_SECONDS)
        logger.info("Shutting down (requested by the client).")
        # os._exit skips atexit: stop the engine (frees graphics memory) first.
        try:
            rt.shutdown(timeout=15.0)
        except Exception:  # noqa: BLE001
            logger.exception("Engine shutdown failed.")
        exit_func(0)

    threading.Thread(target=_later, name="vvl-shutdown", daemon=True).start()
    return jsonify({"ok": True})
