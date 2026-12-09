"""How many label collages are built at the same time: decided here, not by the user.

Building a collage is three kinds of work: reading the image and cutting and
encoding the crops (processor cores, several images at once), and finding the
labels (the label detector, one image at a time on its GPU or on all cores).
The detector is the part that cannot be shared, so the useful number of
builders is the one that always has the next image decoded and waiting for it:

    builders = time per image / time in the detector, rounded up, plus one

measured while the app runs (a moving average), and never more than the
processor cores or the free memory allow. A fast GPU detector gets several
builders; a detector on the CPU, which already uses every core, gets three
(one in the detector, the next ones read and waiting).

The gate is asked again for every image, so the number follows the computer:
a detector that moves from the CPU to the GPU, or memory that fills up,
changes it without a restart.
"""

from __future__ import annotations

import contextlib
import math
import os
import threading

# Memory one builder may need: the decoded image, its crops and the encoded copies.
BUILDER_BYTES = 384 * 1024 * 1024
MEMORY_RESERVE_BYTES = 1024 * 1024 * 1024   # leave OS headroom before sizing builders
START_BUILDERS = 4          # before anything was measured
MAX_BUILDERS = 16
SMOOTHING = 0.2             # weight of the newest measurement


def cpu_cores() -> int:
    try:
        return len(os.sched_getaffinity(0))       # Linux: the cores this process may use
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def free_memory_bytes() -> int | None:
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception:  # noqa: BLE001 - unknown memory must not stop a collage
        return None


class CollageGate:
    """At most `limit()` collages are built at a time; the limit is worked out on every call."""

    def __init__(self, cores=cpu_cores, free_memory=free_memory_bytes):
        self._cores = cores
        self._free_memory = free_memory
        self._cond = threading.Condition()
        self._active = 0
        self._waiting = 0
        self._built = 0
        self._total_seconds: float | None = None       # one image, start to finish, without waiting
        self._detector_seconds: float | None = None    # of that, the time inside the detector

    # ----------------------------------------------------------- measuring --

    def record(self, total_seconds: float, detector_seconds: float) -> None:
        """One finished collage: its whole time and the detector's share (waiting left out of both)."""
        total_seconds = max(float(total_seconds), 0.0)
        detector_seconds = min(max(float(detector_seconds), 0.0), total_seconds)
        with self._cond:
            if self._total_seconds is None:
                self._total_seconds, self._detector_seconds = total_seconds, detector_seconds
            else:
                keep = 1.0 - SMOOTHING
                self._total_seconds = keep * self._total_seconds + SMOOTHING * total_seconds
                self._detector_seconds = keep * self._detector_seconds + SMOOTHING * detector_seconds
            self._built += 1
            self._cond.notify_all()

    # -------------------------------------------------------------- limit --

    def _limits(self) -> dict:
        cores = max(1, int(self._cores() or 1))
        by_cores = max(1, cores - 1) if cores > 2 else cores
        free = self._free_memory()
        usable = max(0, free - MEMORY_RESERVE_BYTES) if free is not None else None
        by_memory = max(1, int(usable // BUILDER_BYTES)) if usable is not None else MAX_BUILDERS
        if self._total_seconds is None:
            by_detector = START_BUILDERS
        elif self._detector_seconds <= 0.0:
            by_detector = MAX_BUILDERS          # no detector in the way: only cores and memory count
        else:
            by_detector = int(math.ceil(self._total_seconds / self._detector_seconds)) + 1
        return {"cores": by_cores, "memory": by_memory, "detector": by_detector}

    def limit(self) -> int:
        with self._cond:
            return self._limit_locked()

    def _limit_locked(self) -> int:
        return max(1, min(MAX_BUILDERS, *self._limits().values()))

    @contextlib.contextmanager
    def slot(self, cancel=None):
        from vvl.process_jobs import JobCancelled

        with self._cond:
            self._waiting += 1
            try:
                while self._active >= self._limit_locked():
                    if cancel is not None and cancel.is_set():
                        raise JobCancelled()
                    # Woken when a builder finishes; the timeout re-reads free memory and checks cancel.
                    self._cond.wait(0.25 if cancel is not None else 1.0)
                if cancel is not None and cancel.is_set():
                    raise JobCancelled()
            finally:
                self._waiting -= 1
            self._active += 1
        try:
            yield
        finally:
            with self._cond:
                self._active -= 1
                self._cond.notify_all()

    def status(self) -> dict:
        """For GET /v1/detector, GET /v1/process/capacity and `vvl doctor`."""
        with self._cond:
            limits = self._limits()
            workers = max(1, min(MAX_BUILDERS, *limits.values()))
            return {
                "workers": workers,
                "limited_by": min(limits, key=lambda k: limits[k]),
                "active": self._active,
                "waiting": self._waiting,
                "built": self._built,
                "seconds_per_image": round(self._total_seconds, 4) if self._total_seconds is not None else None,
                "detector_seconds": round(self._detector_seconds, 4) if self._detector_seconds is not None else None,
            }

