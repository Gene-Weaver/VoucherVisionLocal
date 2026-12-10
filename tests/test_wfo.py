"""World Flora Online: the pinned database download, the lookup, its API, the
pipeline hook, and (opt-in) the real database.

The real-database test runs when the pinned wfo_backbone.db is in vvl/enrichment/
(gitignored), or when VVL_TEST_WFO_DB points at it.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path

import pytest
import yaml

from conftest import FileRoute
from fakes import fake_wfo
from p2util import wait_job
from test_pipeline import post_image

from vvl import wfo_store
from vvl.enrichment.wfo_local import WFOLocalLookup
from vvl.jobs import JobManager

WFO_KEYS = ["WFO_exact_match", "WFO_exact_match_name", "WFO_candidate_names", "WFO_best_match", "WFO_placement",
            "WFO_override_OCR"]


@pytest.fixture
def fake_wfo_lock(tmp_path, fake_server):
    data, archive = fake_wfo.packed(tmp_path)
    lock = {
        "repo": "TestOrg/test_wfo", "repo_type": "dataset", "revision": "0123456789abcdef0123",
        "wfo_release": "2025-12", "wfo_title": "World Flora Online Plant List December 2025",
        "source_doi": "10.5281/zenodo.18007552", "license": "CC0-1.0",
        "archive": {"path": "wfo_backbone.db.xz", "size_bytes": len(archive),
                    "sha256": hashlib.sha256(archive).hexdigest()},
        "database": {"path": "wfo_backbone.db", "size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()},
    }
    path = tmp_path / "wfo.lock.yaml"
    path.write_text(yaml.safe_dump(lock), encoding="utf-8")
    fake_server.files[_route(lock)] = FileRoute(archive)
    return path


def _route(lock):
    return f"/datasets/{lock['repo']}/resolve/{lock['revision']}/{lock['archive']['path']}"


def _store(fake_wfo_lock, fake_server, **kw):
    return wfo_store.WfoStore(JobManager(), lock=lambda: wfo_store.load_lock(fake_wfo_lock),
                              hf_base_url=fake_server.base_url, **kw)


# ----------------------------------------------------------------- download --

def test_download_unpacks_verifies_and_opens(fake_wfo_lock, fake_server):
    installed = []
    store = _store(fake_wfo_lock, fake_server, on_installed=lambda: installed.append(1))
    state = store.state()
    assert state["state"] == "not_installed" and state["usable"] is False and state["wfo_release"] == "2025-12"
    assert store.lookup() is None

    done = wait_job(store.install())
    assert done["state"] == "done", done
    assert done["kind"] == "wfo_download" and done["label"] == "World Flora Online database"
    assert [f["state"] for f in done["files"]] == ["done", "done"]
    assert installed == [1]
    lock = store.lock()
    root = wfo_store.install_dir(lock)
    assert hashlib.sha256((root / "wfo_backbone.db").read_bytes()).hexdigest() == lock["database"]["sha256"]
    assert sorted(p.name for p in root.iterdir()) == ["verified.json", "wfo_backbone.db"]   # the .xz is gone
    assert json.loads((root / "verified.json").read_text())["wfo_release"] == "2025-12"

    state = store.state()
    assert state["state"] == "installed" and state["usable"] is True and state["load_error"] is None
    result = store.lookup().check_wfo({"scientificName": "Quercus alba", "scientificNameAuthorship": "L.",
                                       "genus": "Quercus", "specificEpithet": "alba"})
    assert result["WFO_exact_match"] is True and result["WFO_best_match"] == "Quercus alba L."
    assert result["WFO_placement"] == "Plantae|Angiosperms||Fagales|Fagaceae|Quercus|Quercus alba"
    store.close()

    # With the database in place, a second install re-checks it and downloads nothing.
    hits = fake_server.files[_route(lock)].hits
    (root / "verified.json").unlink()
    assert not store.is_installed()
    again = wait_job(store.install())
    assert again["state"] == "done" and [f["state"] for f in again["files"]] == ["skipped", "skipped"]
    assert fake_server.files[_route(lock)].hits == hits and store.is_installed()
    store.close()


def test_a_damaged_download_fails_the_check(fake_wfo_lock, fake_server):
    store = _store(fake_wfo_lock, fake_server)
    lock = store.lock()
    fake_server.files[_route(lock)] = FileRoute(b"X" * int(lock["archive"]["size_bytes"]))
    done = wait_job(store.install())
    assert done["state"] == "error" and done["error"]["code"] == "CHECKSUM_MISMATCH"
    assert store.state()["state"] == "error" and not store.is_installed() and store.lookup() is None


def test_an_archive_that_unpacks_to_something_else_is_refused(fake_wfo_lock, fake_server, tmp_path):
    lock = yaml.safe_load(fake_wfo_lock.read_text())
    lock["database"]["sha256"] = "0" * 64
    fake_wfo_lock.write_text(yaml.safe_dump(lock), encoding="utf-8")
    store = _store(fake_wfo_lock, fake_server)
    done = wait_job(store.install())
    assert done["state"] == "error" and done["error"]["code"] == "CHECKSUM_MISMATCH"
    root = wfo_store.install_dir(store.lock())
    assert not (root / "wfo_backbone.db").exists() and not store.is_installed()


def test_not_enough_disk_space(fake_wfo_lock, fake_server, monkeypatch):
    monkeypatch.setattr(wfo_store.downloads, "free_bytes", lambda path: 1000)
    store = _store(fake_wfo_lock, fake_server)
    done = wait_job(store.install())
    assert done["state"] == "error" and done["error"]["code"] == "INSUFFICIENT_DISK_SPACE"
    assert fake_server.files[_route(store.lock())].hits == 0


def test_remove_deletes_and_stops_the_automatic_download(fake_wfo_lock, fake_server, monkeypatch):
    monkeypatch.setenv("VVL_WFO_AUTO_DOWNLOAD", "1")
    store = _store(fake_wfo_lock, fake_server)
    job = store.maybe_auto_install()           # first start: it downloads by itself
    assert job is not None and wait_job(job)["state"] == "done"
    assert store.lookup() is not None
    assert store.maybe_auto_install() is None  # already there

    store.remove()
    root = wfo_store.install_dir(store.lock())
    assert not root.exists() and not store.is_installed() and store.lookup() is None
    state = store.state()
    assert state["declined"] is True and state["state"] == "not_installed"
    assert store.maybe_auto_install() is None  # removed by the user: not again by itself

    assert wait_job(store.install())["state"] == "done"   # asked for: downloads, and forgets the removal
    assert store.state()["declined"] is False and store.is_installed()
    store.close()


def test_automatic_download_can_be_turned_off(fake_wfo_lock, fake_server, monkeypatch):
    monkeypatch.setenv("VVL_WFO_AUTO_DOWNLOAD", "0")
    store = _store(fake_wfo_lock, fake_server)
    assert store.maybe_auto_install() is None and store.state()["state"] == "not_installed"


def test_an_old_release_is_deleted_after_a_new_install(fake_wfo_lock, fake_server):
    old = wfo_store.wfo_root() / "test_wfo@000000000000"
    old.mkdir(parents=True)
    (old / "wfo_backbone.db").write_bytes(b"old")
    store = _store(fake_wfo_lock, fake_server)
    assert wait_job(store.install())["state"] == "done"
    assert not old.exists() and store.is_installed()


def test_a_checkout_copy_is_used_instead_of_a_download(fake_wfo_lock, fake_server, tmp_path, monkeypatch):
    copy = tmp_path / "enrichment" / "wfo_backbone.db"
    copy.parent.mkdir()
    data, _archive = fake_wfo.packed(tmp_path / "enrichment")
    copy.write_bytes(data)
    monkeypatch.setenv("VVL_WFO_LOCAL_COPY", str(copy))
    monkeypatch.setenv("VVL_WFO_AUTO_DOWNLOAD", "1")
    store = _store(fake_wfo_lock, fake_server)
    state = store.state()
    assert state["state"] == "installed" and state["usable"] and state["local_copy"] is True
    assert state["path"] == str(copy.parent)
    assert store.maybe_auto_install() is None and fake_server.files[_route(store.lock())].hits == 0
    assert store.lookup().check_wfo({"scientificName": "Quercus alba", "scientificNameAuthorship": "L.",
                                     "genus": "Quercus", "specificEpithet": "alba"})["WFO_exact_match"] is True
    assert (copy.parent / "wfo_backbone.db.verified.json").is_file()

    store.remove()                               # stops using it; the file stays
    assert copy.read_bytes() == data and not store.is_installed() and store.lookup() is None
    assert store.state()["local_copy"] is False
    done = wait_job(store.install())             # asked for again: the copy is picked up, nothing is downloaded
    assert done["state"] == "done" and [f["state"] for f in done["files"]] == ["skipped", "skipped"]
    assert store.is_installed() and fake_server.files[_route(store.lock())].hits == 0
    store.close()

    # A file of the right size that is not the pinned database is not used.
    copy.write_bytes(b"X" * len(data))
    other = _store(fake_wfo_lock, fake_server)
    assert not other.is_installed() and other.state()["local_copy"] is False


def test_a_database_that_cannot_be_opened_reports_it(fake_wfo_lock, fake_server, monkeypatch):
    store = _store(fake_wfo_lock, fake_server)
    assert wait_job(store.install())["state"] == "done"

    def broken(path):
        raise RuntimeError("no such tokenizer: trigram")

    monkeypatch.setattr(wfo_store, "open_lookup", broken)
    assert store.lookup() is None
    state = store.state()
    assert state["state"] == "installed" and state["usable"] is False and "trigram" in state["load_error"]


def test_the_pinned_lock_is_complete():
    lock = wfo_store.load_lock()
    assert lock["repo"] == "phyloforfun/wfo_backbone_sqlite" and len(lock["revision"]) == 40
    assert str(lock["wfo_release"]) == "2025-12" and lock["license"] == "CC0-1.0"
    for part in ("archive", "database"):
        assert len(lock[part]["sha256"]) == 64 and lock[part]["size_bytes"] > 0
    assert wfo_store.archive_url(lock) == (
        f"https://huggingface.co/datasets/phyloforfun/wfo_backbone_sqlite/resolve/{lock['revision']}"
        "/wfo_backbone.db.xz")


# ------------------------------------------------------------------- lookup --

def test_lookup_results_have_the_server_shape(tmp_path):
    lookup = wfo_store.open_lookup(fake_wfo.build(tmp_path / "wfo.db"))
    assert lookup.NULL_DICT == WFOLocalLookup.NULL_DICT
    record = {"scientificName": "Galax aphylla L.", "scientificNameAuthorship": "L.", "genus": "Galax",
              "specificEpithet": "aphylla"}
    before = dict(record)
    result = lookup.check_wfo(record, replace_if_success_wfo=False)
    assert record == before                      # the record is never rewritten
    assert {k: v for k, v in result.items() if not k.startswith("_")} == {
        "WFO_exact_match": True, "WFO_exact_match_name": "Galax aphylla L.",
        "WFO_candidate_names": "Galax aphylla L.", "WFO_best_match": "Galax aphylla L.",
        "WFO_placement": "Plantae|Angiosperms||Ericales|Diapensiaceae|Galax|Galax aphylla",
        "WFO_override_OCR": False,
    }
    # A misspelled name: no exact match, candidates from the genus.
    fuzzy = lookup.check_wfo({"scientificName": "Quercus albba", "scientificNameAuthorship": "",
                              "genus": "Quercus", "specificEpithet": "albba"})
    assert fuzzy["WFO_exact_match"] is False and fuzzy["WFO_best_match"] == "Quercus alba L."
    assert fuzzy["WFO_candidate_names"][0] == "Quercus alba L."
    # A record without name fields: the empty answer.
    assert lookup.check_wfo({"catalogNumber": "1"}) == WFOLocalLookup.NULL_DICT
    lookup.close()


def test_lookup_from_many_threads(tmp_path):
    lookup = wfo_store.open_lookup(fake_wfo.build(tmp_path / "wfo.db"))
    record = {"scientificName": "Quercus rubra", "scientificNameAuthorship": "L.", "genus": "Quercus",
              "specificEpithet": "rubra"}
    results, errors = [], []

    def work():
        try:
            for _ in range(40):
                results.append(lookup.check_wfo(dict(record))["WFO_best_match"])
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and results == ["Quercus rubra L."] * 320
    lookup.close()


# ---------------------------------------------------------------------- API --

def test_wfo_routes_and_feature_flag(make_app, auth, fake_wfo_lock, fake_server):
    app = make_app(VVL_WFO_LOCK_PATH=str(fake_wfo_lock), VVL_HF_BASE_URL=fake_server.base_url)
    client = app.test_client()
    body = client.get("/v1/wfo", headers=auth).get_json()
    assert body["state"] == "not_installed" and body["usable"] is False
    assert body["wfo_release"] == "2025-12" and body["download_bytes"] > 0 and body["size_bytes"] > 0
    info = client.get("/v1/app", headers=auth).get_json()
    assert info["features"]["enrichment_wfo"] is False and "Setup" in info["feature_notes"]["enrichment_wfo"]

    started = client.post("/v1/wfo/install", headers=auth, json={})
    assert started.status_code == 202
    job = app.extensions["vvl"]["runtime"].jobs.get(started.get_json()["job"]["id"])
    assert wait_job(job)["state"] == "done"
    assert client.get("/v1/wfo", headers=auth).get_json()["state"] == "installed"
    assert client.post("/v1/wfo/install", headers=auth, json={}).status_code == 409
    info = client.get("/v1/app", headers=auth).get_json()
    assert info["features"]["enrichment_wfo"] is True and "enrichment_wfo" not in info["feature_notes"]

    removed = client.delete("/v1/wfo", headers=auth)
    assert removed.status_code == 200 and removed.get_json()["state"] == "not_installed"
    assert removed.get_json()["declined"] is True
    assert client.get("/v1/app", headers=auth).get_json()["features"]["enrichment_wfo"] is False
    assert client.get("/v1/wfo").status_code in (401, 403)


# ----------------------------------------------------------------- pipeline --

def _installed_app(make_app, fake_wfo_lock, fake_server):
    app = make_app(VVL_WFO_LOCK_PATH=str(fake_wfo_lock), VVL_HF_BASE_URL=fake_server.base_url)
    assert wait_job(app.extensions["vvl"]["runtime"].wfo.install())["state"] == "done"
    return app


def test_process_fills_wfo_info(make_app, auth, fake_wfo_lock, fake_server):
    app = _installed_app(make_app, fake_wfo_lock, fake_server)
    client = app.test_client()
    body = post_image(client, auth, {"prompt": "SLTPvM_default.yaml"}).get_json()   # include_wfo defaults to true
    # An exact match also carries the server's "_ranked_candidates": [] (kept, to answer exactly as it does).
    assert list(body["WFO_info"]) == WFO_KEYS + ["_ranked_candidates"]
    assert body["WFO_info"]["WFO_exact_match"] is True
    assert body["WFO_info"]["WFO_best_match"] == "Galax aphylla L."
    assert body["WFO_info"]["WFO_placement"].endswith("|Diapensiaceae|Galax|Galax aphylla")
    assert body["formatted_json"]["scientificName"] == "Galax aphylla L."   # never rewritten

    off = post_image(client, auth, {"prompt": "SLTPvM_default.yaml", "include_wfo": "false"}).get_json()
    assert off["WFO_info"] == ""
    # OCR only and notebook mode never run WFO, as on the server.
    assert post_image(client, auth, {"ocr_only": "true"}).get_json()["WFO_info"] == ""
    app.extensions["vvl"]["runtime"].wfo.close()


def test_process_without_the_database_leaves_wfo_info_empty(client, auth):
    assert post_image(client, auth, {"prompt": "SLTPvM_default.yaml", "include_wfo": "true"}).get_json()["WFO_info"] == ""


def test_a_failing_lookup_gives_the_empty_answer(make_app, auth):
    class Broken:
        NULL_DICT = WFOLocalLookup.NULL_DICT

        def check_wfo(self, record, replace_if_success_wfo=False):
            raise RuntimeError("database is locked")

    app = make_app()
    app.extensions["vvl"]["processor"].wfo_lookup = lambda: Broken()
    body = post_image(app.test_client(), auth, {"prompt": "SLTPvM_default.yaml"}).get_json()
    assert body["WFO_info"] == WFOLocalLookup.NULL_DICT


# ------------------------------------------------------------ real database --

_REPO_DB = Path(__file__).resolve().parent.parent / "vvl" / "enrichment" / "wfo_backbone.db"
REAL_DB = os.environ.get("VVL_TEST_WFO_DB") or (str(_REPO_DB) if _REPO_DB.is_file() else None)


@pytest.mark.skipif(not REAL_DB, reason="put wfo_backbone.db in vvl/enrichment/, or set VVL_TEST_WFO_DB")
def test_real_database_matches_the_pinned_lock_and_answers():
    lock = wfo_store.load_lock()
    assert os.path.getsize(REAL_DB) == lock["database"]["size_bytes"]
    assert wfo_store.downloads.sha256_of_file(Path(REAL_DB)) == lock["database"]["sha256"]
    lookup = wfo_store.open_lookup(REAL_DB)
    exact = lookup.check_wfo({"scientificName": "Quercus alba", "scientificNameAuthorship": "L.",
                              "genus": "Quercus", "specificEpithet": "alba"})
    assert exact["WFO_exact_match"] is True and exact["WFO_best_match"] == "Quercus alba L."
    assert exact["WFO_placement"] == "Plantae|Angiosperms||Fagales|Fagaceae|Quercus|Quercus alba"
    fuzzy = lookup.check_wfo({"scientificName": "Quercus albba", "scientificNameAuthorship": "",
                              "genus": "Quercus", "specificEpithet": "albba"})
    assert fuzzy["WFO_exact_match"] is False and len(fuzzy["WFO_candidate_names"]) == 10
    assert fuzzy["WFO_best_match"].startswith("Quercus alba")
    lookup.close()
