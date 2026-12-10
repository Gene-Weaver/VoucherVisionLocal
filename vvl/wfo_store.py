"""The World Flora Online database: its download, and the lookup the pipeline uses.

"Include WFO validation" checks a parsed record's scientific name against a local
SQLite copy of the WFO Plant List, the same file and the same matching code
(`vvl/enrichment/wfo_local.py`) as the VoucherVisionGO server. The database is
pinned in `vvl/registry/wfo_backbone.lock.yaml`.

The download is optional but on by default: `vvl serve` starts it at first start
(job kind `wfo_download`; `VVL_WFO_AUTO_DOWNLOAD=0` turns that off). Removing the
database leaves a `declined` marker, so it does not download again by itself.
The compressed file is downloaded into `<VVL_HOME>/wfo/<repo>@<revision>/`,
checked against its sha256, unpacked, and the unpacked database is checked
against its own sha256; `verified.json` then records it. Until the database is
installed, `WFO_info` stays empty.

A source checkout can hold its own copy instead: `vvl/enrichment/wfo_backbone.db`,
beside the lookup code (gitignored, so it is never committed or put in a build). When that file is the pinned database (same size and
sha256; checked once, then remembered in `wfo_backbone.db.verified.json` beside
it) the app uses it and downloads nothing. `VVL_WFO_LOCAL_COPY=0` turns that off
(the tests do), and a path in `VVL_WFO_LOCAL_COPY` points at another copy.
Removing the database on the Setup page never deletes this file; it only stops
the app from using it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import lzma
import os
import shutil
import threading
from pathlib import Path
from typing import Callable

import yaml

from vvl import downloads, paths
from vvl.jobs import Job, JobError, JobManager

logger = logging.getLogger(__name__)

JOB_KIND = "wfo_download"
JOB_LABEL = "World Flora Online database"
JOB_TARGET = "wfo_backbone"
MARKER = "verified.json"
DECLINED = "declined"
DISK_MARGIN_BYTES = 500 * 1024 * 1024
DEFAULT_HF_BASE_URL = "https://huggingface.co"
CHUNK = 1024 * 1024


def lock_path() -> Path:
    return paths.registry_dir() / "wfo_backbone.lock.yaml"


def load_lock(path: str | os.PathLike | None = None) -> dict:
    with open(path or lock_path(), encoding="utf-8") as handle:
        lock = yaml.safe_load(handle)
    for key in ("repo", "revision", "wfo_release", "archive", "database"):
        if key not in lock:
            raise ValueError(f"wfo_backbone.lock.yaml has no {key!r}")
    for part in ("archive", "database"):
        for key in ("path", "size_bytes", "sha256"):
            if key not in lock[part]:
                raise ValueError(f"wfo_backbone.lock.yaml: {part} has no {key!r}")
    return lock


def wfo_root() -> Path:
    return paths.home() / "wfo"


def install_dir(lock: dict) -> Path:
    name = lock["repo"].rsplit("/", 1)[-1]
    return wfo_root() / f"{name}@{lock['revision'][:12]}"


def local_copy_path(lock: dict) -> Path | None:
    """Where a source checkout may keep its own copy (vvl/enrichment/, gitignored), or None when turned off."""
    override = os.environ.get("VVL_WFO_LOCAL_COPY", "").strip()
    if override == "0":
        return None
    if override:
        return Path(override).expanduser()
    return Path(__file__).resolve().parent / "enrichment" / lock["database"]["path"]


_local_copy_lock = threading.Lock()


def local_copy(lock: dict) -> Path | None:
    """The checkout's own copy, when it is the pinned database (size and sha256), else None."""
    path = local_copy_path(lock)
    if path is None or (wfo_root() / DECLINED).is_file():
        return None
    database = lock["database"]
    try:
        stat = path.stat()
    except OSError:
        return None
    if stat.st_size != int(database["size_bytes"]):
        return None
    marker_path = path.with_name(path.name + ".verified.json")
    stamp = {"sha256": database["sha256"], "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    with _local_copy_lock:
        try:
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            marker = None
        if marker == stamp:
            return path
        if isinstance(marker, dict) and marker.get("mismatch") == [stat.st_size, stat.st_mtime_ns]:
            return None
        ok = downloads.sha256_of_file(path) == database["sha256"]
        try:
            marker_path.write_text(json.dumps(stamp if ok else {"mismatch": [stat.st_size, stat.st_mtime_ns]}) + "\n",
                                   encoding="utf-8")
        except OSError:
            pass
        if not ok:
            logger.warning("%s is not the pinned World Flora Online database; it is not used.", path)
        return path if ok else None


def database_path(lock: dict) -> Path:
    return local_copy(lock) or install_dir(lock) / lock["database"]["path"]


def archive_url(lock: dict, base_url: str | None = None) -> str:
    base = (base_url or DEFAULT_HF_BASE_URL).rstrip("/")
    prefix = "datasets/" if lock.get("repo_type", "dataset") == "dataset" else ""
    return f"{base}/{prefix}{lock['repo']}/resolve/{lock['revision']}/{lock['archive']['path']}"


def _read_marker(root: Path) -> dict:
    try:
        data = json.loads((root / MARKER).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def is_installed(lock: dict) -> bool:
    """The database was verified by sha256 and is still on disk at its size."""
    if local_copy(lock) is not None:
        return True
    root = install_dir(lock)
    database = lock["database"]
    if _read_marker(root).get(database["path"]) != database["sha256"]:
        return False
    try:
        return (root / database["path"]).stat().st_size == int(database["size_bytes"])
    except OSError:
        return False


def _record_verified(lock: dict) -> None:
    root = install_dir(lock)
    marker = {lock["database"]["path"]: lock["database"]["sha256"], "wfo_release": str(lock["wfo_release"])}
    tmp = root / f"{MARKER}.tmp"
    tmp.write_text(json.dumps(marker, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, root / MARKER)


def unpack_xz(archive: Path, dest: Path, *, cancel=None, progress: Callable[[int], None] | None = None) -> str:
    """Unpack `archive` to `dest` (through a partial file). Returns the sha256 of the unpacked data."""
    part = dest.with_name(dest.name + ".unpacking")
    digest = hashlib.sha256()
    done = 0
    try:
        with lzma.open(archive, "rb") as src, open(part, "wb") as out:
            while True:
                if cancel is not None and cancel.is_set():
                    from vvl.jobs import JobCanceled

                    raise JobCanceled()
                chunk = src.read(CHUNK)
                if not chunk:
                    break
                out.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if progress is not None:
                    progress(done)
            out.flush()
            os.fsync(out.fileno())
        os.replace(part, dest)
    except (lzma.LZMAError, EOFError) as exc:
        raise JobError("CHECKSUM_MISMATCH", "The World Flora Online download could not be unpacked.",
                       {"reason": str(exc)}) from exc
    finally:
        try:
            part.unlink()
        except OSError:
            pass
    return digest.hexdigest()


class LockedLookup:
    """One open `WFOLocalLookup`, shared by every request thread: one query at a time."""

    def __init__(self, lookup):
        self._lookup = lookup
        self._lock = threading.Lock()
        self.NULL_DICT = lookup.NULL_DICT

    def check_wfo(self, record, replace_if_success_wfo=False):
        with self._lock:
            return self._lookup.check_wfo(record, replace_if_success_wfo=replace_if_success_wfo)

    def close(self) -> None:
        with self._lock:
            try:
                self._lookup.conn.close()
            except Exception:  # noqa: BLE001
                pass


def open_lookup(db_path: str | os.PathLike) -> LockedLookup:
    """Open the database and make sure this Python's SQLite can run every query the lookup uses."""
    from vvl.enrichment.wfo_local import WFOLocalLookup

    lookup = WFOLocalLookup(str(db_path))
    try:
        lookup.conn.execute("SELECT 1 FROM taxa LIMIT 1").fetchone()
        # The trigram full-text index needs SQLite 3.34 or newer.
        lookup.conn.execute("SELECT rowid FROM taxa_fts WHERE taxa_fts MATCH ? LIMIT 1", ('"abc"',)).fetchone()
    except Exception:
        lookup.conn.close()
        raise
    return LockedLookup(lookup)


class WfoStore:
    """Install state, the download job, and the open lookup: for the API, the Setup page and the pipeline."""

    def __init__(self, jobs: JobManager, *, lock: Callable[[], dict] = load_lock,
                 hf_base_url: str | None = None, on_installed: Callable[[], None] | None = None):
        self.jobs = jobs
        self._lock_loader = lock
        self.hf_base_url = hf_base_url
        self.on_installed = on_installed
        self._submit_lock = threading.Lock()
        self._lookup_lock = threading.Lock()
        self._lookup: LockedLookup | None = None
        self._lookup_path: Path | None = None
        self._load_error: str | None = None
        self._load_error_path: Path | None = None

    def lock(self) -> dict:
        return self._lock_loader()

    def is_installed(self) -> bool:
        return is_installed(self.lock())

    # -- the lookup ----------------------------------------------------------

    def lookup(self) -> LockedLookup | None:
        """The open lookup, or None when the database is not installed or cannot be opened."""
        lock = self.lock()
        path = database_path(lock)
        with self._lookup_lock:
            if self._lookup is not None and self._lookup_path == path:
                return self._lookup
            if self._load_error is not None and self._load_error_path == path:
                return None
            if not is_installed(lock):
                return None
            self._close_locked()
            try:
                self._lookup = open_lookup(path)
                self._lookup_path = path
                self._load_error = self._load_error_path = None
                logger.info("World Flora Online database loaded (%s).", lock["wfo_release"])
            except Exception as exc:  # noqa: BLE001
                self._load_error, self._load_error_path = f"{type(exc).__name__}: {exc}", path
                logger.exception("The World Flora Online database could not be opened.")
                return None
            return self._lookup

    def available(self) -> bool:
        return self.lookup() is not None

    def _close_locked(self) -> None:
        if self._lookup is not None:
            self._lookup.close()
        self._lookup = self._lookup_path = None

    def close(self) -> None:
        with self._lookup_lock:
            self._close_locked()

    # -- state ---------------------------------------------------------------

    def declined(self) -> bool:
        return (wfo_root() / DECLINED).is_file()

    def state(self) -> dict:
        lock = self.lock()
        job = self.jobs.latest_for(JOB_KIND, JOB_TARGET)
        installed = is_installed(lock)
        load_error = None
        if installed:
            self.lookup()
            load_error = self._load_error
        if installed:
            state = "installed"
        elif job is not None and job.active:
            state = "downloading"
        elif job is not None and job.state == "error":
            state = "error"
        else:
            state = "not_installed"
        return {
            "state": state,
            "usable": installed and load_error is None,
            "load_error": load_error,
            "declined": self.declined(),
            "repo": lock["repo"],
            "revision": lock["revision"],
            "wfo_release": str(lock["wfo_release"]),
            "wfo_title": lock.get("wfo_title"),
            "source_doi": lock.get("source_doi"),
            "license": lock.get("license"),
            "download_bytes": int(lock["archive"]["size_bytes"]),
            "size_bytes": int(lock["database"]["size_bytes"]),
            "path": str(database_path(lock).parent),
            # True when the checkout's own copy (vvl/enrichment/) is used instead of a download.
            "local_copy": installed and local_copy(lock) is not None,
            "job": job.to_dict() if job is not None else None,
            "error": (job.error if job is not None and job.state == "error" and not installed else None),
        }

    # -- install / remove ----------------------------------------------------

    def maybe_auto_install(self) -> Job | None:
        """First start: download unless it is installed, turned off, or was removed by the user."""
        if os.environ.get("VVL_WFO_AUTO_DOWNLOAD", "1") == "0":
            return None
        if self.is_installed() or self.declined():
            return None
        logger.info("Downloading the World Flora Online database (first start).")
        return self.install(clear_declined=False)

    def install(self, *, clear_declined: bool = True) -> Job:
        """Start the download (or return the one already running)."""
        with self._submit_lock:
            lock = self.lock()
            active = self.jobs.active_job(JOB_KIND)
            if active is not None:
                return active
            if clear_declined:
                try:
                    (wfo_root() / DECLINED).unlink()
                except OSError:
                    pass
            files = [{"path": lock[part]["path"], "size_bytes": int(lock[part]["size_bytes"])}
                     for part in ("archive", "database")]
            return self.jobs.submit(JOB_KIND, JOB_TARGET, JOB_LABEL, files, self._runner(lock),
                                    on_finish=self._finished)

    def remove(self) -> None:
        """Delete the downloaded database and remember the choice, so it is not downloaded again
        by itself. A checkout's own copy (vvl/enrichment/) is left on disk and no longer used."""
        with self._submit_lock:
            active = self.jobs.active_job(JOB_KIND)
            if active is not None:
                self.jobs.cancel(active)
                self.jobs.wait(active, timeout=30.0)
            self.close()
            with self._lookup_lock:
                self._load_error = self._load_error_path = None
            root = wfo_root()
            if root.is_dir():
                for child in root.iterdir():
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
            root.mkdir(parents=True, exist_ok=True)
            (root / DECLINED).write_text("The World Flora Online database was removed in VoucherVisionLocal.\n",
                                         encoding="utf-8")

    def _finished(self, job: Job) -> None:
        if job.state != "done":
            return
        with self._lookup_lock:
            self._load_error = self._load_error_path = None
        if self.on_installed is not None:
            try:
                self.on_installed()
            except Exception:  # noqa: BLE001
                logger.exception("The step after the World Flora Online download failed.")

    def _runner(self, lock: dict):
        base_url = self.hf_base_url

        def run(job: Job):
            archive, database = lock["archive"], lock["database"]
            if local_copy(lock) is not None:      # the checkout's own copy: nothing to download
                for part in (archive, database):
                    job.set_file_state(part["path"], "skipped", bytes_done=int(part["size_bytes"]))
                return {"wfo_release": str(lock["wfo_release"]), "path": str(local_copy(lock).parent)}
            root = install_dir(lock)
            root.mkdir(parents=True, exist_ok=True)
            archive_path, db_path = root / archive["path"], root / database["path"]
            archive_size, db_size = int(archive["size_bytes"]), int(database["size_bytes"])

            have_archive = archive_path.is_file() and archive_path.stat().st_size == archive_size
            needed = db_size + (0 if have_archive else archive_size)
            free = downloads.free_bytes(root)
            if free is not None and free < needed + DISK_MARGIN_BYTES:
                raise JobError("INSUFFICIENT_DISK_SPACE",
                               "Not enough free disk space for the World Flora Online database.",
                               {"required_bytes": needed + DISK_MARGIN_BYTES, "free_bytes": free})

            # A database left by an earlier run counts only if it still matches its checksum.
            if db_path.is_file():
                if db_path.stat().st_size == db_size:
                    job.set_file_state(database["path"], "verifying", bytes_done=0)
                    digest = downloads.sha256_of_file(
                        db_path, cancel=job.cancel_event,
                        progress=lambda n: job.set_file_bytes(database["path"], n))
                    if digest == database["sha256"]:
                        job.set_file_state(archive["path"], "skipped", bytes_done=archive_size)
                        job.set_file_state(database["path"], "skipped", bytes_done=db_size)
                        return self._finish_install(job, lock, root, archive_path)
                db_path.unlink()
                job.set_file_state(database["path"], "pending", bytes_done=0)

            job.check_canceled()
            # A complete download left by an interrupted unpack is used again if it still matches.
            if have_archive:
                job.set_file_state(archive["path"], "verifying", bytes_done=0)
                digest = downloads.sha256_of_file(
                    archive_path, cancel=job.cancel_event,
                    progress=lambda n: job.set_file_bytes(archive["path"], n))
                if digest != archive["sha256"]:
                    archive_path.unlink()
                    have_archive = False
            elif archive_path.is_file():
                archive_path.unlink()
            if have_archive:
                job.set_file_state(archive["path"], "skipped", bytes_done=archive_size)
            else:
                job.set_file_state(archive["path"], "running", bytes_done=0)

                def progress(done, net):
                    job.set_file_bytes(archive["path"], done)
                    if net:
                        job.add_network_bytes(net)

                # download_file resumes a partial file.
                downloads.download_file(archive_url(lock, base_url), archive_path, size_bytes=archive_size,
                                        sha256=archive["sha256"], cancel=job.cancel_event, progress=progress)
                job.set_file_state(archive["path"], "done", bytes_done=archive_size)

            job.check_canceled()
            job.set_file_state(database["path"], "running", bytes_done=0)
            digest = unpack_xz(archive_path, db_path, cancel=job.cancel_event,
                               progress=lambda n: job.set_file_bytes(database["path"], n))
            if digest != database["sha256"] or db_path.stat().st_size != db_size:
                db_path.unlink(missing_ok=True)
                archive_path.unlink(missing_ok=True)
                raise JobError("CHECKSUM_MISMATCH",
                               "The World Flora Online database did not match its checksum after unpacking.")
            job.set_file_state(database["path"], "done", bytes_done=db_size)
            return self._finish_install(job, lock, root, archive_path)

        return run

    def _finish_install(self, job: Job, lock: dict, root: Path, archive_path: Path) -> dict:
        job.set_state("verifying")
        _record_verified(lock)
        if not is_installed(lock):
            raise JobError("CHECKSUM_MISMATCH", "The World Flora Online database could not be verified.")
        archive_path.unlink(missing_ok=True)
        try:
            downloads.partial_path(archive_path).unlink()
        except OSError:
            pass
        # Databases of other releases are no longer used.
        for child in wfo_root().iterdir():
            if child.is_dir() and child != root:
                self.close()
                shutil.rmtree(child, ignore_errors=True)
        logger.info("World Flora Online database (%s) downloaded and verified.", lock["wfo_release"])
        return {"wfo_release": str(lock["wfo_release"]), "path": str(root)}
