"""Images processed in the background: send the image, get a job id, collect the result later.

A batch in the desktop window cannot hold one open request per image: the
window keeps at most six requests to this server open at a time, far fewer
than the model calls a batch may run (32 on OpenRouter). So a batch sends
each image with `async=1`, which answers at once with a job id, and collects
the results with POST /v1/process/results.

Each job runs the same code as the plain request, on its own thread:

    read the image -> build the label collage -> OCR -> parsing
                      (vvl.collage_auto gate)     (the model's own limit: OpenRouter's
                                                   limiter, or the local engine's slots)

The batch keeps a few more jobs going than the models can take, so the next
collages are already built when a model call finishes.

Results are kept in memory until they are collected (once), or for an hour.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

MAX_WORKERS = 64                    # jobs running at one time; the rest wait their turn
MAX_JOBS = 2000                     # waiting, running and finished-but-not-collected
RESULT_TTL_SECONDS = 3600.0
MAX_WAIT_SECONDS = 25.0             # the longest POST /v1/process/results holds a request
MAX_IDS_PER_CALL = 500


class JobsFull(RuntimeError):
    pass


class JobCancelled(Exception):
    """Raised inside a background job when its cancel event is set."""


class _Job:
    __slots__ = ("id", "state", "status", "body", "finished_at", "cancelled", "cancel_event")

    def __init__(self, job_id: str):
        self.id = job_id
        self.state = "queued"            # queued, running, done
        self.status = None
        self.body = None
        self.finished_at = None
        self.cancelled = False
        self.cancel_event = threading.Event()


class ProcessJobs:
    def __init__(self, max_workers: int = MAX_WORKERS, clock=time.monotonic):
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="vvl-process")
        self._cond = threading.Condition()
        self._jobs: dict[str, _Job] = {}
        self._clock = clock

    # ------------------------------------------------------------ submit --

    def submit(self, work, on_error, *, pass_cancel: bool = False) -> str:
        """Run `work() -> (body, status)` in the background. `on_error(exc) -> (body, status)`
        turns an exception into the answer the plain request would have given."""
        job = _Job(uuid.uuid4().hex)
        with self._cond:
            self._purge_locked()
            if len(self._jobs) >= MAX_JOBS:
                raise JobsFull("Too many images are waiting. Collect the finished results first.")
            self._jobs[job.id] = job
        self._pool.submit(self._run, job, work, on_error, pass_cancel)
        return job.id

    def _run(self, job: _Job, work, on_error, pass_cancel: bool = False) -> None:
        with self._cond:
            if job.cancelled or job.cancel_event.is_set():
                self._jobs.pop(job.id, None)
                return
            job.state = "running"
        try:
            body, status = work(job.cancel_event) if pass_cancel else work()
        except JobCancelled:
            with self._cond:
                self._jobs.pop(job.id, None)
                self._cond.notify_all()
            return
        except BaseException as exc:  # noqa: BLE001 - a job always ends with an answer
            try:
                body, status = on_error(exc)
            except Exception:  # noqa: BLE001
                logger.exception("A background image job failed and its error could not be reported.")
                body, status = {"error": "The request could not be completed.", "error_code": "INTERNAL_ERROR"}, 500
        with self._cond:
            if job.cancelled or job.cancel_event.is_set():
                self._jobs.pop(job.id, None)
            else:
                job.state, job.body, job.status, job.finished_at = "done", body, status, self._clock()
            self._cond.notify_all()

    # ----------------------------------------------------------- collect --

    def _purge_locked(self) -> None:
        cutoff = self._clock() - RESULT_TTL_SECONDS
        for job_id in [k for k, j in self._jobs.items() if j.state == "done" and j.finished_at < cutoff]:
            del self._jobs[job_id]

    def collect(self, ids, wait_seconds: float = 0.0) -> dict:
        """The finished jobs among `ids` (each handed out once), waiting up to `wait_seconds`
        for the first one. {"done": {id: {"status", "body"}}, "pending": [...], "unknown": [...]}"""
        ids = [str(i) for i in ids][:MAX_IDS_PER_CALL]
        deadline = self._clock() + max(0.0, min(float(wait_seconds or 0.0), MAX_WAIT_SECONDS))
        with self._cond:
            self._purge_locked()
            while True:
                done, pending, unknown = {}, [], []
                for job_id in ids:
                    job = self._jobs.get(job_id)
                    if job is None:
                        unknown.append(job_id)
                    elif job.state == "done":
                        done[job_id] = job
                    else:
                        pending.append(job_id)
                remaining = deadline - self._clock()
                if done or not pending or remaining <= 0:
                    break
                self._cond.wait(remaining)
            for job_id in done:
                del self._jobs[job_id]
        return {
            "done": {job_id: {"status": job.status, "body": job.body} for job_id, job in done.items()},
            "pending": pending,
            "unknown": unknown,
        }

    def cancel(self, ids) -> int:
        """Cancel these jobs. Queued jobs never run; running jobs are signaled via cancel_event
        to stop at the next gate or stage boundary without writing outputs."""
        count = 0
        with self._cond:
            for job_id in [str(i) for i in ids][:MAX_JOBS]:
                job = self._jobs.get(job_id)
                if job is None:
                    continue
                count += 1
                job.cancelled = True
                job.cancel_event.set()
                if job.state == "done":
                    del self._jobs[job_id]
            self._cond.notify_all()
        return count

    def cancel_all(self) -> int:
        """Cancel every active and queued job (used during shutdown)."""
        with self._cond:
            ids = list(self._jobs)
        return self.cancel(ids)

    def status(self) -> dict:
        with self._cond:
            states = [j.state for j in self._jobs.values() if not j.cancelled]
        return {"queued": states.count("queued"), "running": states.count("running"), "done": states.count("done")}

    def shutdown(self) -> None:
        self.cancel_all()
        self._pool.shutdown(wait=False, cancel_futures=True)
