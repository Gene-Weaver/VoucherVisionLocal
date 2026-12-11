"""POST /v1/preview-url and POST /v1/preview-file: reliable specimen thumbnails for Step 4.

Remote herbarium portals frequently block direct browser `<img>` loads via Referer checks,
CORS headers, bot walls, or non-browser formats (TIFF/JP2). `POST /v1/preview-url` reuses
VVL's anti-bot fetcher (`vvl.fetch.anti_bot_fetch`) and Pillow to return a compact JPEG
data URL cached in memory. `POST /v1/preview-file` renders PDF pages (via PyMuPDF) or
non-browser image formats (TIFF/HEIC) into the same thumbnail shape.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import threading
import time
from collections import OrderedDict

from flask import Blueprint, jsonify, request
from PIL import Image, ImageOps

from vvl.api.common import json_body
from vvl.errors import ApiError
from vvl.fetch.policy import TERMINAL_FETCH_FAILURES, check_url_destination, classify_fetch_failure, fetch_image
from vvl.images import _to_rgb_for_jpeg

logger = logging.getLogger(__name__)

bp = Blueprint("vvl_preview", __name__)

MAX_PREVIEW_DIM = 900
PREVIEW_JPEG_QUALITY = 82
PREVIEW_PDF_DPI = 120
CACHE_MAX_ENTRIES = 32
CACHE_TTL_SECONDS = 600.0

_cache_lock = threading.Lock()
_url_cache: "OrderedDict[str, tuple[float, dict]]" = OrderedDict()


def _cache_get(url: str) -> dict | None:
    now = time.monotonic()
    with _cache_lock:
        entry = _url_cache.get(url)
        if entry is None:
            return None
        ts, payload = entry
        if now - ts > CACHE_TTL_SECONDS:
            _url_cache.pop(url, None)
            return None
        _url_cache.move_to_end(url)
        return dict(payload, cached=True)


def _cache_put(url: str, payload: dict) -> None:
    now = time.monotonic()
    with _cache_lock:
        _url_cache[url] = (now, dict(payload))
        _url_cache.move_to_end(url)
        while len(_url_cache) > CACHE_MAX_ENTRIES:
            _url_cache.popitem(last=False)


def _clear_cache() -> None:
    with _cache_lock:
        _url_cache.clear()


def _encode_preview_jpeg(image: Image.Image) -> tuple[str, int, int]:
    """Return `(data_url, orig_width, orig_height)` for a PIL Image."""
    image = ImageOps.exif_transpose(image)
    orig_w, orig_h = image.size
    thumb = image.copy()
    thumb.thumbnail((MAX_PREVIEW_DIM, MAX_PREVIEW_DIM), Image.Resampling.LANCZOS)
    rgb = _to_rgb_for_jpeg(thumb)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=PREVIEW_JPEG_QUALITY, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}", int(orig_w), int(orig_h)


@bp.post("/v1/preview-url")
def preview_url():
    body = json_body()
    url = str(body.get("url") or "").strip()
    if not url:
        raise ApiError("INVALID_INPUT", "Provide an image URL to preview.", status=400)
    url_error = check_url_destination(url)
    if url_error is not None:
        raise ApiError(url_error.error_code, url_error.error, status=url_error.status,
                       details={"url": url})

    if not body.get("refresh"):
        cached = _cache_get(url)
        if cached is not None:
            return jsonify(cached)

    file_obj = None
    try:
        try:
            file_obj, filename = fetch_image(url)
        except TERMINAL_FETCH_FAILURES as exc:
            code, status, message = classify_fetch_failure(exc)
            raise ApiError(code, message, status=status, details={"url": url}) from None
        except Exception as exc:  # noqa: BLE001
            code, status, message = classify_fetch_failure(exc)
            raise ApiError(code, message, status=status, details={"url": url}) from None

        try:
            file_obj.stream.seek(0)
            with Image.open(file_obj.stream) as img:
                img.load()
                fmt = (img.format or "IMAGE").upper()
                data_url, orig_w, orig_h = _encode_preview_jpeg(img)
        except Exception as exc:  # noqa: BLE001
            raise ApiError("BAD_FILE_TYPE", f"The URL did not return a readable image ({type(exc).__name__}).",
                           status=415, details={"url": url}) from None

        payload = {
            "data_url": data_url,
            "width": orig_w,
            "height": orig_h,
            "filename": filename or os.path.basename(url.split("?", 1)[0]) or "image.jpg",
            "format": fmt,
            "cached": False,
        }
        _cache_put(url, payload)
        return jsonify(payload)
    finally:
        try:
            close = getattr(file_obj, "close", None)
            if callable(close):
                close()
        except Exception:  # noqa: BLE001
            pass


@bp.post("/v1/preview-file")
def preview_file():
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        raise ApiError("INVALID_INPUT", "Upload a file to preview.", status=400)
    filename = upload.filename
    raw_page = request.form.get("page", "0")
    try:
        page_req = max(0, int(raw_page))
    except ValueError:
        page_req = 0

    is_pdf = filename.lower().endswith(".pdf") or (upload.mimetype or "").lower() == "application/pdf"
    if is_pdf:
        import pymupdf

        pdf_bytes = upload.read()
        if not pdf_bytes:
            raise ApiError("INVALID_INPUT", "The PDF file is empty.", status=400)
        try:
            doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        except Exception as exc:  # noqa: BLE001
            raise ApiError("BAD_FILE_TYPE", f"Could not read PDF ({type(exc).__name__}).", status=415) from None
        try:
            page_count = len(doc)
            if page_count <= 0:
                raise ApiError("BAD_FILE_TYPE", "The PDF has no pages.", status=415)
            page_idx = min(page_req, page_count - 1)
            page = doc.load_page(page_idx)
            pix = page.get_pixmap(dpi=PREVIEW_PDF_DPI)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            data_url, orig_w, orig_h = _encode_preview_jpeg(img)
            return jsonify({
                "data_url": data_url,
                "width": orig_w,
                "height": orig_h,
                "page": page_idx,
                "page_count": page_count,
                "filename": filename,
                "format": "PDF",
            })
        finally:
            doc.close()

    try:
        upload.stream.seek(0)
        with Image.open(upload.stream) as img:
            img.load()
            fmt = (img.format or "IMAGE").upper()
            data_url, orig_w, orig_h = _encode_preview_jpeg(img)
    except Exception as exc:  # noqa: BLE001
        raise ApiError("BAD_FILE_TYPE", f"Could not read image ({type(exc).__name__}).", status=415) from None

    return jsonify({
        "data_url": data_url,
        "width": orig_w,
        "height": orig_h,
        "filename": filename,
        "format": fmt,
    })
