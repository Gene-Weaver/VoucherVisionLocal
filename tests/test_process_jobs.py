"""Background image jobs (async=1), the automatic collage gate, and GET /v1/process/capacity."""

from __future__ import annotations

import io
import threading
import time

import pytest

from conftest import FIXTURE_IMAGE
from vvl.collage_auto import MAX_BUILDERS, START_BUILDERS, CollageGate
from vvl.process_jobs import ProcessJobs

pytestmark = pytest.mark.usefixtures("no_network")

GB = 1024 ** 3


# ------------------------------------------------------------ collage gate --

def gate(cores=12, free=64 * GB):
    return CollageGate(cores=lambda: cores, free_memory=lambda: free)


def test_gate_starts_small_and_follows_the_detector_share():
    g = gate()
    assert g.limit() == START_BUILDERS
    g.record(0.18, 0.09)                    # detector is half of the work: 2 + 1 builders
    assert g.limit() == 3
    fast = gate()
    fast.record(0.10, 0.02)                 # a fast GPU detector: 5 + 1 builders
    assert fast.limit() == 6
    cpu = gate()
    cpu.record(2.1, 2.0)                    # the detector on the CPU is nearly all of it
    assert cpu.limit() == 3
    assert cpu.status()["limited_by"] == "detector"


def test_gate_never_exceeds_cores_or_free_memory():
    small = gate(cores=2)
    small.record(1.0, 0.01)
    assert small.limit() == 2
    tight = gate(free=500 * 1024 * 1024)    # room for one builder
    tight.record(1.0, 0.01)
    assert tight.limit() == 1 and tight.status()["limited_by"] == "memory"
    whole_images = gate(cores=64)
    whole_images.record(0.05, 0.0)          # no detector in the way
    assert whole_images.limit() == MAX_BUILDERS
    unknown = CollageGate(cores=lambda: 8, free_memory=lambda: None)
    assert unknown.limit() == START_BUILDERS


def test_gate_holds_back_builders_over_the_limit():
    g = gate(cores=3)                       # 2 builders
    inside, peak, release = [], [], threading.Event()

    def build():
        with g.slot():
            inside.append(1)
            peak.append(len(inside))
            release.wait(5)
            inside.pop()

    threads = [threading.Thread(target=build) for _ in range(5)]
    for t in threads:
        t.start()
    deadline = time.monotonic() + 5
    while g.status()["waiting"] < 3 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert g.status()["active"] == 2 and g.status()["waiting"] == 3
    release.set()
    for t in threads:
        t.join(5)
    assert max(peak) == 2 and g.status()["active"] == 0


def test_collages_overlap_outside_the_detector(flask_app):
    """Several images are read and encoded at once; only the detector takes one at a time."""
    from fakes.fake_detector import FakeDetector

    processor = flask_app.extensions["vvl"]["processor"]
    in_detector, peak_detector = [], []

    class Slow(FakeDetector):
        def detect(self, image):
            in_detector.append(1)
            peak_detector.append(len(in_detector))
            time.sleep(0.05)
            in_detector.pop()
            return super().detect(image)

    processor.detector_factory = Slow
    processor.collage_gate = gate()
    results = []
    threads = [threading.Thread(target=lambda: results.append(
        processor._run_collage(str(FIXTURE_IMAGE), use_original=False))) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    assert len(results) == 6 and all(ran for _data, ran in results)
    assert max(peak_detector) == 1
    status = processor.collage_gate.status()
    assert status["built"] == 6 and status["detector_seconds"] >= 0.04
    assert status["seconds_per_image"] >= status["detector_seconds"]


# -------------------------------------------------------------- job store --

def test_jobs_run_and_are_collected_once():
    jobs = ProcessJobs(max_workers=2)
    gate_open = threading.Event()
    first = jobs.submit(lambda: ({"n": 1}, 200), None)
    slow = jobs.submit(lambda: (gate_open.wait(5), ({"n": 2}, 200))[1], None)
    got = jobs.collect([first, slow, "nope"], wait_seconds=5)
    assert got["done"] == {first: {"status": 200, "body": {"n": 1}}}
    assert got["pending"] == [slow] and got["unknown"] == ["nope"]
    assert jobs.collect([first])["unknown"] == [first]          # handed out once
    gate_open.set()
    assert jobs.collect([slow], wait_seconds=5)["done"][slow]["body"] == {"n": 2}
    jobs.shutdown()


def test_job_errors_become_answers_and_cancelled_jobs_never_run():
    jobs = ProcessJobs(max_workers=1)
    hold = threading.Event()
    ran = []

    def boom():
        raise ValueError("no")

    blocker = jobs.submit(lambda: (hold.wait(5), ({}, 200))[1], None)
    failing = jobs.submit(boom, lambda exc: ({"error_code": "INTERNAL_ERROR", "why": str(exc)}, 500))
    never = jobs.submit(lambda: (ran.append(1), ({}, 200))[1], None)
    assert jobs.cancel([never, "nope"]) == 1
    hold.set()
    got = jobs.collect([failing], wait_seconds=5)
    assert got["done"][failing] == {"status": 500, "body": {"error_code": "INTERNAL_ERROR", "why": "no"}}
    assert jobs.collect([blocker], wait_seconds=5)["done"]
    deadline = time.monotonic() + 5
    while jobs.status() != {"queued": 0, "running": 0, "done": 0} and time.monotonic() < deadline:
        time.sleep(0.01)
    assert ran == [] and jobs.collect([never])["unknown"] == [never]
    jobs.shutdown()


# ------------------------------------------------------------------ routes --

def post_async(client, auth, **data):
    body = {"engines": "demo:mock", "llm_model": "demo:mock", "async": "1", **data}
    body["file"] = (io.BytesIO(FIXTURE_IMAGE.read_bytes()), "MICH_16205594.jpg")
    return client.post("/process", headers=auth, data=body, content_type="multipart/form-data")


def collect(client, auth, ids, wait=20):
    return client.post("/v1/process/results", headers=auth, json={"ids": ids, "wait_seconds": wait}).get_json()


def test_async_process_gives_the_same_result_as_the_plain_request(client, auth):
    plain = client.post("/process", headers=auth, content_type="multipart/form-data", data={
        "engines": "demo:mock", "llm_model": "demo:mock",
        "file": (io.BytesIO(FIXTURE_IMAGE.read_bytes()), "MICH_16205594.jpg")}).get_json()
    queued = post_async(client, auth)
    assert queued.status_code == 202
    job = queued.get_json()["job"]
    got = collect(client, auth, [job])
    assert got["pending"] == [] and got["done"][job]["status"] == 200
    assert got["done"][job]["body"] == plain
    assert collect(client, auth, [job], wait=0)["unknown"] == [job]


def test_async_many_images_at_once(client, auth):
    ids = [post_async(client, auth).get_json()["job"] for _ in range(12)]
    done, left, deadline = {}, list(ids), time.monotonic() + 60
    while left and time.monotonic() < deadline:
        got = collect(client, auth, left, wait=5)
        done.update(got["done"])
        left = got["pending"]
    assert sorted(done) == sorted(ids)
    assert all(entry["status"] == 200 and entry["body"]["formatted_json"] for entry in done.values())


def test_async_request_errors_are_still_answered_at_once(client, auth):
    bad_model = post_async(client, auth, engines="local:missing")
    assert bad_model.status_code in (400, 409) and "job" not in bad_model.get_json()
    no_file = client.post("/process", headers=auth, data={"async": "1"}, content_type="multipart/form-data")
    assert no_file.status_code == 400


def test_async_unreadable_image_fails_in_the_job(client, auth):
    body = {"engines": "demo:mock", "llm_model": "demo:mock", "async": "1",
            "file": (io.BytesIO(b"not an image"), "broken.jpg")}
    job = client.post("/process", headers=auth, data=body, content_type="multipart/form-data").get_json()["job"]
    entry = collect(client, auth, [job])["done"][job]
    assert entry["status"] == 400 and entry["body"]["error_code"] == "INVALID_INPUT"


def test_two_pass_async(client, auth):
    job = post_async(client, auth, stage="ocr").get_json()["job"]
    first = collect(client, auth, [job])["done"][job]["body"]
    assert first["staged"] is True and first["stage_token"]
    queued = client.post("/v1/process/finish", headers=auth,
                         json={"stage_token": first["stage_token"], "llm_model": "demo:mock", "async": True})
    assert queued.status_code == 202
    second = queued.get_json()["job"]
    body = collect(client, auth, [second])["done"][second]["body"]
    assert body["formatted_json"] and body["filename"] == "MICH_16205594.jpg"


def test_results_and_cancel_need_ids_and_a_token(client, auth):
    assert client.post("/v1/process/results", json={"ids": []}).status_code == 401
    assert client.post("/v1/process/results", headers=auth, json={"ids": "x"}).status_code == 400
    assert client.post("/v1/process/cancel", headers=auth, json={}).status_code == 400
    job = post_async(client, auth).get_json()["job"]
    assert client.post("/v1/process/cancel", headers=auth, json={"ids": [job]}).get_json() == {"cancelled": 1}
    assert collect(client, auth, [job], wait=0)["done"] == {}


def test_capacity_reports_the_automatic_collage_workers(client, auth, flask_app):
    flask_app.extensions["vvl"]["processor"].collage_gate = gate(cores=12)
    body = client.get("/v1/process/capacity", headers=auth).get_json()
    assert body["collage_workers"] == START_BUILDERS and body["lookahead"] == START_BUILDERS
    assert body["max_images"] == 96 and body["collage"]["limited_by"] == "detector"
    detector = client.get("/v1/detector", headers=auth).get_json()
    assert detector["collage"]["workers"] == START_BUILDERS


def test_parallel_limits_the_images_with_the_models(client, auth, flask_app):
    """`parallel` holds extra images back before the model calls, after their collage is built."""
    processor = flask_app.extensions["vvl"]["processor"]
    with_models, peak, collages = [], [], []
    real_ocr, real_collage = processor.perform_ocr, processor._run_collage

    def slow_ocr(*args, **kwargs):
        with_models.append(1)
        peak.append(len(with_models))
        time.sleep(0.15)
        try:
            return real_ocr(*args, **kwargs)
        finally:
            with_models.pop()

    def counted_collage(*args, **kwargs):
        collages.append(time.monotonic())
        return real_collage(*args, **kwargs)

    processor.perform_ocr, processor._run_collage = slow_ocr, counted_collage
    started = time.monotonic()
    ids = [post_async(client, auth, parallel="2", ocr_only="true").get_json()["job"] for _ in range(6)]
    done, left = {}, list(ids)
    while left and time.monotonic() < started + 60:
        got = collect(client, auth, left, wait=5)
        done.update(got["done"])
        left = got["pending"]
    assert len(done) == 6 and all(entry["status"] == 200 for entry in done.values())
    assert max(peak) == 2
    # All six collages were built while the first model calls were still running.
    assert len(collages) == 6 and max(collages) - min(collages) < 0.4
    assert post_async(client, auth, parallel="0").status_code == 400


def test_frontloaded_collage_unload_and_llm_finish_with_compact(client, auth, flask_app):
    """Frontload collage -> unload detector -> finish LLM with compact response + on-demand full item."""
    batch = client.post("/v1/output/batches", headers=auth, json={"name": "frontload"}).get_json()
    job1 = post_async(client, auth, stage="collage", output_batch=batch["id"]).get_json()["job"]
    staged = collect(client, auth, [job1])["done"][job1]["body"]
    assert staged["staged"] is True and staged["stage"] == "collage" and staged["stage_token"]

    unloaded = client.post("/v1/detector/unload", headers=auth)
    assert unloaded.status_code == 200 and "unloaded" in unloaded.get_json()

    queued = client.post("/v1/process/finish", headers=auth, json={
        "stage": "llm", "stage_token": staged["stage_token"],
        "engines": ["demo:mock"], "llm_model": "demo:mock",
        "output_batch": batch["id"], "compact": True, "async": True,
    })
    assert queued.status_code == 202
    job2 = queued.get_json()["job"]
    compact_body = collect(client, auth, [job2])["done"][job2]["body"]
    assert compact_body["formatted_json"]
    assert "base64image_text_collage" not in compact_body["collage_info"]
    assert "base64image_input_resized" not in compact_body["collage_info"]
    assert compact_body["output_stem"]

    # Full JSON is saved on disk and retrievable on demand via GET /v1/output/batches/<id>/item/<stem>.
    full = client.get(f"/v1/output/batches/{batch['id']}/item/{compact_body['output_stem']}", headers=auth)
    assert full.status_code == 200
    full_body = full.get_json()
    assert full_body["collage_info"]["base64image_text_collage"]
    assert full_body["collage_info"]["base64image_input_resized"]


def test_cooperative_cancel_stops_jobs_waiting_in_model_gate(client, auth, flask_app):
    """Cancelling jobs parked in ModelStageGate stops them before perform_ocr runs."""
    processor = flask_app.extensions["vvl"]["processor"]
    real_ocr = processor.perform_ocr
    entered = threading.Event()
    release = threading.Event()
    ocr_calls = []

    def blocking_ocr(*args, **kwargs):
        ocr_calls.append(1)
        entered.set()
        release.wait(10)
        return real_ocr(*args, **kwargs)

    processor.perform_ocr = blocking_ocr
    first = post_async(client, auth, parallel="1", ocr_only="true").get_json()["job"]
    assert entered.wait(10)
    waiters = [post_async(client, auth, parallel="1", ocr_only="true").get_json()["job"] for _ in range(3)]
    time.sleep(0.15)
    assert client.post("/v1/process/cancel", headers=auth, json={"ids": waiters}).get_json() == {"cancelled": 3}
    release.set()
    got = collect(client, auth, [first], wait=10)
    assert got["done"][first]["status"] == 200
    time.sleep(0.2)
    assert len(ocr_calls) == 1, "cancelled jobs waiting on ModelStageGate must never enter OCR"
