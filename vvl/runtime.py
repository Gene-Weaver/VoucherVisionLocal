"""Per-app runtime objects for Phase 2: jobs, model store, engine installer, supervisor.

`create_app()` builds one `Runtime` and keeps it in `app.extensions["vvl"]["runtime"]`.
Everything reads settings, the registries, and keys at the moment it needs
them, so a settings change (models_dir, engine settings) applies without a
restart. Test and scratch runs can override, through app config:

    VVL_SETTINGS_PATH       settings file
    VVL_LOCAL_MODELS_PATH   models_local.yaml
    VVL_ENGINE_LOCK_PATH    engine.lock.yaml
    VVL_HF_BASE_URL         Hugging Face base URL (default https://huggingface.co)
    VVL_SYSTEM_REPORT       callable(refresh: bool) -> report dict
    VVL_PRIVATE_PATH        credentials file (for the Hugging Face token)
    VVL_DETECTOR_LOCK_PATH  archival_detector.lock.yaml
    VVL_DETECTOR_GPU_LOCK_PATH  detector_gpu.lock.yaml
    VVL_DETECTOR_GPU_BASE_URL   tests: serve the GPU runtime wheels from here
    VVL_WFO_LOCK_PATH       wfo_backbone.lock.yaml
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Callable

from vvl import paths, settings
from vvl.jobs import JobManager
from vvl.detector_gpu import GpuRuntimeStore
from vvl.detector_gpu import load_lock as load_detector_gpu_lock
from vvl.label_detector import DetectorStore
from vvl.label_detector import load_lock as load_detector_lock
from vvl.llama.installer import EngineInstaller
from vvl.llama.lock import load_lock
from vvl.local_models import LocalModelStore
from vvl.registry.loader import load_local_models
from vvl.secrets.store import SecretStore
from vvl.wfo_store import WfoStore
from vvl.wfo_store import load_lock as load_wfo_lock

logger = logging.getLogger(__name__)

HF_PROVIDER_ID = "huggingface"
HF_TOKEN_FIELD = "token"


def _default_report(refresh: bool = False) -> dict | None:
    from vvl.api.system import get_system_report

    return get_system_report(refresh=refresh)


class Runtime:
    def __init__(self, config: dict | None = None):
        self.config = config if config is not None else {}
        self.jobs = JobManager()
        self.models = LocalModelStore(
            self.jobs,
            registry=self.local_registry,
            models_dir=self.models_dir,
            hf_token=self.hf_token,
            hf_base_url=self.config.get("VVL_HF_BASE_URL"),
            loaded_model=lambda: self.supervisor.loaded_models() if self.supervisor else None,
        )
        self.installer = EngineInstaller(
            self.jobs,
            lock=self.engine_lock,
            models_dir=self.models_dir,
            report=lambda: self.system_report(False),
            is_running=lambda: bool(self.supervisor and self.supervisor.is_running()),
        )
        # The TextCollage label detector's files (downloaded at first start).
        self.detector = DetectorStore(
            self.jobs,
            lock=lambda: load_detector_lock(self.config.get("VVL_DETECTOR_LOCK_PATH")),
            hf_base_url=self.config.get("VVL_HF_BASE_URL"),
        )
        # Its NVIDIA runtime (onnxruntime-gpu + CUDA/cuDNN wheels), downloaded when a usable GPU is found.
        self.detector_gpu = GpuRuntimeStore(
            self.jobs,
            lock=lambda: load_detector_gpu_lock(self.config.get("VVL_DETECTOR_GPU_LOCK_PATH")),
            report=lambda: self.system_report(False),
            base_url=self.config.get("VVL_DETECTOR_GPU_BASE_URL"),
        )
        # The World Flora Online database for "Include WFO validation" (optional; downloaded at first start).
        self.wfo = WfoStore(
            self.jobs,
            lock=lambda: load_wfo_lock(self.config.get("VVL_WFO_LOCK_PATH")),
            hf_base_url=self.config.get("VVL_HF_BASE_URL"),
        )
        # Signing in to Google from the Keys tab, for Gemini on Vertex AI.
        from vvl.google_signin import GoogleSignIn, load_lock as load_google_cli_lock

        self.google = GoogleSignIn(
            self.jobs,
            lock=lambda: load_google_cli_lock(self.config.get("VVL_GOOGLE_CLI_LOCK_PATH")),
            base_url=self.config.get("VVL_GOOGLE_CLI_BASE_URL"),
        )
        from vvl.llama.pool import EnginePool

        # `supervisor` is the engine pool: it has the single supervisor's interface
        # and runs one or more llama-server engines behind it.
        self.supervisor = EnginePool(self)
        self._shutdown_lock = threading.Lock()
        self._shutdown_done = threading.Event()
        self._shut_down = False
        self._before_shutdown: list[Callable[[], None]] = []
        self._after_shutdown: list[Callable[[], None]] = []
        self._before_shutdown.append(self.google.shutdown)      # a sign-in left waiting on the browser

    # -- live configuration ------------------------------------------------

    def settings_file(self) -> Path:
        override = self.config.get("VVL_SETTINGS_PATH")
        return Path(override) if override else paths.settings_path()

    def settings(self) -> dict:
        return settings.load(self.settings_file())

    def models_dir(self) -> str:
        return self.settings()["models_dir"]

    def engine_settings(self) -> dict:
        return dict(self.settings()["engine"])

    def local_registry(self):
        return load_local_models(self.config.get("VVL_LOCAL_MODELS_PATH"))

    def engine_lock(self):
        return load_lock(self.config.get("VVL_ENGINE_LOCK_PATH"))

    def system_report(self, refresh: bool = False) -> dict | None:
        func: Callable | None = self.config.get("VVL_SYSTEM_REPORT")
        try:
            return (func or _default_report)(refresh)
        except Exception as exc:  # noqa: BLE001
            logger.info("System report unavailable (%s).", type(exc).__name__)
            return None

    def secret_store(self) -> SecretStore:
        override = self.config.get("VVL_PRIVATE_PATH")
        return SecretStore(Path(override) if override else None)

    def hf_token(self) -> str | None:
        try:
            return self.secret_store().get_value(HF_PROVIDER_ID, HF_TOKEN_FIELD)
        except Exception:  # noqa: BLE001 - an unreadable PRIVATE.yaml means "no token"
            return None

    # -- lifecycle -----------------------------------------------------------

    def startup(self) -> None:
        """Called once by `vvl serve`: clean up an engine left by a crashed VVL."""
        self.supervisor.reap_stale()
        self.supervisor.start_background()

    def add_shutdown_hook(self, fn: Callable[[], None], *, phase: str = "after") -> None:
        """Register a best-effort cleanup callback run during `shutdown()`."""
        with self._shutdown_lock:
            if phase == "before":
                self._before_shutdown.append(fn)
            else:
                self._after_shutdown.append(fn)

    def shutdown(self, timeout: float = 15.0) -> None:
        """Stop the engine, jobs, and app subsystems. Safe to call more than once;
        concurrent callers wait until the in-progress shutdown finishes."""
        with self._shutdown_lock:
            if self._shut_down:
                already = True
            else:
                already = False
                self._shut_down = True
                before = list(self._before_shutdown)
                after = list(self._after_shutdown)
        if already:
            self._shutdown_done.wait(timeout=max(1.0, float(timeout)))
            return
        try:
            for fn in before:
                try:
                    fn()
                except Exception:  # noqa: BLE001
                    logger.exception("Pre-shutdown cleanup hook failed.")

            # Run engine stop and job cancellation concurrently within the shared timeout budget.
            def _stop_engine():
                try:
                    self.supervisor.shutdown(timeout=timeout)
                except Exception:  # noqa: BLE001
                    logger.exception("Engine shutdown failed.")

            def _stop_jobs():
                try:
                    self.jobs.cancel_all(timeout=min(5.0, max(1.0, float(timeout))))
                except Exception:  # noqa: BLE001
                    logger.exception("Job shutdown failed.")

            t_engine = threading.Thread(target=_stop_engine, name="vvl-stop-engine", daemon=True)
            t_jobs = threading.Thread(target=_stop_jobs, name="vvl-stop-jobs", daemon=True)
            t_engine.start()
            t_jobs.start()
            t_engine.join(timeout=max(1.0, float(timeout)) + 1.0)
            t_jobs.join(timeout=min(5.0, max(1.0, float(timeout))) + 1.0)

            for fn in after:
                try:
                    fn()
                except Exception:  # noqa: BLE001
                    logger.exception("Post-shutdown cleanup hook failed.")
        finally:
            self._shutdown_done.set()


_live: list[Runtime] = []
_live_lock = threading.Lock()


def register(runtime: Runtime) -> None:
    with _live_lock:
        _live.append(runtime)


def shutdown_all(timeout: float = 15.0) -> None:
    with _live_lock:
        runtimes = list(_live)
    for runtime in runtimes:
        runtime.shutdown(timeout=timeout)
