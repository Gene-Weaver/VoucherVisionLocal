"""Signing in to Google from the Keys tab (docs/API.md section 23):

    GET  /v1/google/signin           the tool, the sign-in, and a sign-in in progress
    POST /v1/google/signin/install   download Google's sign-in tool (a job)
    POST /v1/google/signin/start     open Google's sign-in page and wait for it
    POST /v1/google/signin/cancel    stop waiting
    POST /v1/google/signout          forget the sign-in on this computer
"""

from __future__ import annotations

from flask import Blueprint, jsonify

from vvl.api.common import runtime
from vvl.errors import ApiError
from vvl.jobs import JobError

bp = Blueprint("vvl_google", __name__)


@bp.get("/v1/google/signin")
def status():
    return jsonify(runtime().google.state())


@bp.post("/v1/google/signin/install")
def install():
    google = runtime().google
    if google.tool()["installed"]:
        raise ApiError("CONFLICT", "The Google sign-in tool is already installed.", status=409)
    try:
        job = google.install()
    except JobError as exc:
        raise ApiError("INVALID_INPUT", str(exc), status=400) from None
    return jsonify({"job": job.to_dict()}), 202


@bp.post("/v1/google/signin/start")
def start():
    google = runtime().google
    google.start_login()
    return jsonify(google.state())


@bp.post("/v1/google/signin/cancel")
def cancel():
    google = runtime().google
    google.cancel_login()
    return jsonify(google.state())


@bp.post("/v1/google/signout")
def sign_out():
    google = runtime().google
    google.sign_out()
    return jsonify(google.state())
