"""Tests for POST /v1/preview-url and POST /v1/preview-file."""

from __future__ import annotations

import io
from PIL import Image
from werkzeug.datastructures import FileStorage

from vvl.api import preview as preview_mod


def _make_image_bytes(fmt: str = "JPEG", size=(1200, 1600)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=(120, 160, 100)).save(buf, format=fmt)
    return buf.getvalue()


def _make_pdf_bytes(pages: int = 2) -> bytes:
    import pymupdf

    doc = pymupdf.open()
    for i in range(pages):
        page = doc.new_page(width=200, height=280)
        page.insert_text((20, 40), f"Specimen page {i + 1}")
    raw = doc.tobytes()
    doc.close()
    return raw


def test_preview_url_validates_and_proxies_with_cache(client, auth, monkeypatch):
    preview_mod._clear_cache()

    bad = client.post("/v1/preview-url", headers=auth, json={"url": "http://127.0.0.1/secret.jpg"})
    assert bad.status_code == 403

    calls = []

    def fake_fetch(url):
        calls.append(url)
        raw = _make_image_bytes("JPEG", (1400, 1800))
        return FileStorage(stream=io.BytesIO(raw), filename="specimen.jpg", content_type="image/jpeg"), "specimen.jpg"

    monkeypatch.setattr(preview_mod, "check_url_destination", lambda url: None)
    monkeypatch.setattr(preview_mod, "fetch_image", fake_fetch)

    target = "https://example.org/herbarium/specimen.jpg"
    r1 = client.post("/v1/preview-url", headers=auth, json={"url": target})
    assert r1.status_code == 200
    b1 = r1.get_json()
    assert b1["data_url"].startswith("data:image/jpeg;base64,")
    assert b1["width"] == 1400 and b1["height"] == 1800
    assert b1["filename"] == "specimen.jpg" and b1["cached"] is False
    assert len(calls) == 1

    # Second call hits cache without re-fetching.
    r2 = client.post("/v1/preview-url", headers=auth, json={"url": target})
    assert r2.status_code == 200 and r2.get_json()["cached"] is True
    assert len(calls) == 1

    # Explicit refresh bypasses cache.
    r3 = client.post("/v1/preview-url", headers=auth, json={"url": target, "refresh": True})
    assert r3.status_code == 200 and r3.get_json()["cached"] is False
    assert len(calls) == 2


def test_preview_file_renders_pdf_pages_and_tiff(client, auth):
    pdf_bytes = _make_pdf_bytes(pages=3)
    r_p0 = client.post(
        "/v1/preview-file",
        headers=auth,
        data={"file": (io.BytesIO(pdf_bytes), "notebook.pdf"), "page": "0"},
        content_type="multipart/form-data",
    )
    assert r_p0.status_code == 200
    body0 = r_p0.get_json()
    assert body0["format"] == "PDF" and body0["page"] == 0 and body0["page_count"] == 3
    assert body0["data_url"].startswith("data:image/jpeg;base64,")

    r_p2 = client.post(
        "/v1/preview-file",
        headers=auth,
        data={"file": (io.BytesIO(pdf_bytes), "notebook.pdf"), "page": "2"},
        content_type="multipart/form-data",
    )
    assert r_p2.status_code == 200 and r_p2.get_json()["page"] == 2

    tiff_bytes = _make_image_bytes("TIFF", (600, 800))
    r_tif = client.post(
        "/v1/preview-file",
        headers=auth,
        data={"file": (io.BytesIO(tiff_bytes), "voucher.tif")},
        content_type="multipart/form-data",
    )
    assert r_tif.status_code == 200
    tif_body = r_tif.get_json()
    assert tif_body["data_url"].startswith("data:image/jpeg;base64,")
    assert tif_body["width"] == 600 and tif_body["height"] == 800
