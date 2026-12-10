"""GET /v1/wfo, POST /v1/wfo/install and DELETE /v1/wfo: the World Flora Online
database behind "Include WFO validation"."""

from __future__ import annotations

from flask import Blueprint, jsonify

from vvl.api.common import runtime
from vvl.errors import ApiError

bp = Blueprint("vvl_wfo", __name__)


@bp.get("/v1/wfo")
def wfo_status():
    return jsonify(runtime().wfo.state())


@bp.post("/v1/wfo/install")
def wfo_install():
    """Start (or retry) the download. Returns the running job if one is already going."""
    store = runtime().wfo
    if store.is_installed():
        raise ApiError("CONFLICT", "The World Flora Online database is already downloaded.", status=409)
    job = store.install()
    return jsonify({"job": job.to_dict()}), 202


@bp.delete("/v1/wfo")
def wfo_remove():
    """Delete the database (and stop its download). It is not downloaded again until asked for."""
    store = runtime().wfo
    store.remove()
    return jsonify(store.state())
