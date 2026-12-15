"""Sign in to Google from the Keys tab, for Gemini on Vertex AI (docs/API.md section 23).

Google only lets a desktop program sign a person in through the browser, and
only for a program Google knows. Google's own command-line tool (the Google
Cloud CLI, "gcloud") is such a program, so the app drives it:

    1. Install   the app downloads a pinned copy of the tool into its own folder
                 (vvl/registry/google_cli.lock.yaml: size and sha256 checked) and runs
                 it on the app's own Python. A `gcloud` already on this computer is
                 used instead when there is no copy of the app's own.
    2. Sign in   the app starts `gcloud auth application-default login`. The tool opens
                 Google's sign-in page in the browser and waits; the app shows the same
                 address as a link. When the person finishes, the tool saves a sign-in
                 file and exits.
    3. Use       vvl/google_auth.py trades that file for one-hour access tokens.

Everything the tool writes goes to <VVL_HOME>/google/config, never to the
person's own gcloud settings. The tool's usage reporting and update checks are
turned off. Nothing here logs the sign-in address, the sign-in file, or a token.
"""

from __future__ import annotations

import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from pathlib import Path
from typing import Callable

import yaml

from vvl import downloads, google_auth, paths
from vvl.jobs import Job, JobError, JobManager

logger = logging.getLogger(__name__)

JOB_KIND = "google_cli_install"
JOB_TARGET = "google-cli"
JOB_LABEL = "Google sign-in tool"
LOGIN_TIMEOUT_SECONDS = 600
SCOPES = "openid,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/cloud-platform"
SIGN_IN_FILE = "application_default_credentials.json"
_URL = re.compile(r"https://accounts\.google\.com/\S+")
MARKER = "vvl-install.json"


def lock_path() -> Path:
    return paths.registry_dir() / "google_cli.lock.yaml"


def load_lock(path: str | os.PathLike | None = None) -> dict:
    data = yaml.safe_load(Path(path or lock_path()).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("assets"), dict) or not data.get("cli_version"):
        raise ValueError("google_cli.lock.yaml is not valid")
    return data


def platform_key() -> str | None:
    """Which download this computer needs, or None when there is none for it."""
    machine = platform.machine().lower()
    if sys.platform.startswith("linux"):
        return {"x86_64": "linux-x86_64", "amd64": "linux-x86_64"}.get(machine)
    if sys.platform == "darwin":
        return "darwin-arm" if machine in ("arm64", "aarch64") else None
    if sys.platform == "win32":
        return "windows-x86_64" if machine in ("amd64", "x86_64") else None
    return None


def root_dir() -> Path:
    return paths.home() / "google"


def config_dir() -> Path:
    return root_dir() / "config"


def sign_in_file() -> Path:
    """The file the tool saves when a person signs in from the app."""
    return config_dir() / SIGN_IN_FILE


def saved_sign_in() -> Path | None:
    """The sign-in to use: the app's own, else the one GOOGLE_APPLICATION_CREDENTIALS names."""
    own = sign_in_file()
    if own.is_file():
        return own
    named = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    if named and Path(named).expanduser().is_file():
        return Path(named).expanduser()
    return None


class GoogleSignIn:
    """One instance per app. `lock` is a callable so tests can point it at a fake download."""

    def __init__(self, jobs: JobManager, lock: Callable[[], dict] = load_lock, base_url: str | None = None,
                 popen=subprocess.Popen, which=shutil.which):
        self.jobs = jobs
        self._lock_file = lock
        self._base_url = base_url
        self._popen = popen
        self._which = which
        self._state_lock = threading.RLock()
        self._process = None
        self._login = {"state": "idle", "url": None, "message": None}
        self._account: tuple[str, str | None] | None = None      # (sign-in file stamp, email)

    # -- the tool -----------------------------------------------------------

    def _cli_dir(self) -> Path:
        return root_dir() / "cli" / str(self._lock_file()["cli_version"])

    def _managed_script(self) -> Path:
        return self._cli_dir() / "google-cloud-sdk" / "lib" / "gcloud.py"

    def tool(self) -> dict:
        """Where the tool is: {"installed", "source": "app" | "system" | None, "command", "version"}."""
        script = self._managed_script()
        if script.is_file() and (self._cli_dir() / MARKER).is_file():
            return {"installed": True, "source": "app", "command": [sys.executable, str(script)],
                    "version": str(self._lock_file()["cli_version"])}
        system = self._which("gcloud")
        if system:
            return {"installed": True, "source": "system", "command": [system], "version": None}
        return {"installed": False, "source": None, "command": None, "version": None}

    def _env(self, tool: dict) -> dict:
        env = dict(os.environ)
        env.update({
            "CLOUDSDK_CONFIG": str(config_dir()),
            "CLOUDSDK_CORE_DISABLE_USAGE_REPORTING": "true",
            "CLOUDSDK_CORE_DISABLE_PROMPTS": "1",
            "CLOUDSDK_COMPONENT_MANAGER_DISABLE_UPDATE_CHECK": "true",
            "PYTHONUNBUFFERED": "1",
        })
        if tool["source"] == "app":
            env["CLOUDSDK_PYTHON"] = sys.executable
        return env

    def _asset(self) -> dict | None:
        key = platform_key()
        asset = self._lock_file()["assets"].get(key) if key else None
        return dict(asset) if isinstance(asset, dict) else None

    def install(self) -> Job:
        """Download and unpack the pinned tool. Returns the running job if one is going."""
        running = next(iter(self.jobs.active_jobs(JOB_KIND)), None)
        if running is not None:
            return running
        asset = self._asset()
        if asset is None:
            raise JobError("UNSUPPORTED", "There is no download of Google's sign-in tool for this computer. "
                                          "Install the Google Cloud CLI yourself, then come back.")
        lock = self._lock_file()
        url = f"{(self._base_url or lock['base_url']).rstrip('/')}/{asset['file']}"
        target = self._cli_dir()

        def run(job: Job):
            downloads_dir = root_dir() / "cli" / "downloads"
            downloads_dir.mkdir(parents=True, exist_ok=True)
            archive = downloads_dir / asset["file"]
            job.set_file_state(asset["file"], "running")

            def progress(done, net):
                job.set_file_bytes(asset["file"], done)
                if net:
                    job.add_network_bytes(net)

            downloads.download_file(url, archive, size_bytes=int(asset["size_bytes"]), sha256=str(asset["sha256"]),
                                    cancel=job.cancel_event, progress=progress)
            job.set_state("verifying")
            staging = target.with_name(target.name + ".unpacking")
            shutil.rmtree(staging, ignore_errors=True)
            staging.mkdir(parents=True)
            if asset["file"].endswith(".zip"):
                with zipfile.ZipFile(archive) as bundle:
                    bundle.extractall(staging)
            else:
                with tarfile.open(archive) as bundle:
                    bundle.extractall(staging, filter="data")
            if not (staging / "google-cloud-sdk" / "lib" / "gcloud.py").is_file():
                shutil.rmtree(staging, ignore_errors=True)
                raise JobError("INSTALL_FAILED", "The downloaded tool did not unpack as expected.")
            (staging / MARKER).write_text(f'{{"version": "{lock["cli_version"]}", "sha256": "{asset["sha256"]}"}}\n')
            shutil.rmtree(target, ignore_errors=True)
            staging.rename(target)
            archive.unlink(missing_ok=True)
            job.set_file_state(asset["file"], "done", bytes_done=int(asset["size_bytes"]))
            logger.info("Google sign-in tool %s installed.", lock["cli_version"])
            return {"version": lock["cli_version"]}

        files = [{"path": asset["file"], "size_bytes": int(asset["size_bytes"])}]
        return self.jobs.submit(JOB_KIND, JOB_TARGET, JOB_LABEL, files, run)

    # -- signing in ---------------------------------------------------------

    def start_login(self) -> dict:
        """Start the browser sign-in. Returns at once; `state()` reports how it goes."""
        with self._state_lock:
            if self._process is not None and self._process.poll() is None:
                return dict(self._login)
            tool = self.tool()
            if not tool["installed"]:
                self._login = {"state": "error", "url": None, "message": "Install the Google sign-in tool first."}
                return dict(self._login)
            config_dir().mkdir(parents=True, exist_ok=True)
            command = tool["command"] + ["auth", "application-default", "login", f"--scopes={SCOPES}"]
            try:
                process = self._popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, env=self._env(tool), start_new_session=True)
            except OSError as exc:
                self._login = {"state": "error", "url": None, "message": f"The sign-in tool could not be started ({type(exc).__name__})."}
                return dict(self._login)
            self._process = process
            self._login = {"state": "waiting", "url": None, "message": None}
            self._account = None
            threading.Thread(target=self._watch, args=(process,), name="google-signin", daemon=True).start()
            return dict(self._login)

    def _watch(self, process) -> None:
        deadline = time.monotonic() + LOGIN_TIMEOUT_SECONDS
        timer = threading.Timer(LOGIN_TIMEOUT_SECONDS, process.terminate)
        timer.daemon = True
        timer.start()
        said = ""
        try:
            for line in process.stdout:
                found = _URL.search(line)
                if found:
                    with self._state_lock:
                        if self._process is process:
                            self._login["url"] = found.group(0)
                elif line.strip() and "browser has been opened" not in line:
                    said = line.strip()[:200]          # the tool's own last words, never the address
            code = process.wait()
        finally:
            timer.cancel()
        google_auth.forget_tokens()
        with self._state_lock:
            if self._process is not process:
                return
            self._process = None
            if code == 0 and sign_in_file().is_file():
                self._login = {"state": "done", "url": None, "message": None}
                logger.info("Signed in to Google.")
            elif self._login.get("state") == "canceled":
                self._login = {"state": "idle", "url": None, "message": None}
            elif time.monotonic() >= deadline:
                self._login = {"state": "error", "url": None, "message": "The sign-in was not finished in time. Try again."}
            else:
                self._login = {"state": "error", "url": None,
                               "message": "The sign-in did not finish." + (f" The tool said: {said}" if said else "")}
                logger.info("Google sign-in ended with exit code %s.", code)

    def cancel_login(self) -> dict:
        with self._state_lock:
            process = self._process
            if process is not None and process.poll() is None:
                self._login = {"state": "canceled", "url": None, "message": None}
                process.terminate()
            else:
                self._login = {"state": "idle", "url": None, "message": None}
            return {"state": "idle", "url": None, "message": None}

    def sign_out(self) -> None:
        """Forget the sign-in on this computer, and ask Google to end it."""
        self.cancel_login()
        path = sign_in_file()
        if path.is_file():
            try:
                google_auth.revoke(google_auth.load_sign_in(path))
            except google_auth.ServiceAccountError:
                pass
            path.unlink(missing_ok=True)
        google_auth.forget_tokens()
        with self._state_lock:
            self._account = None
            self._login = {"state": "idle", "url": None, "message": None}
        logger.info("Signed out of Google.")

    def account(self) -> str | None:
        """The email of the signed-in Google account (asked from Google once per sign-in)."""
        path = saved_sign_in()
        if path is None:
            return None
        stamp = f"{path}:{path.stat().st_mtime_ns}"
        with self._state_lock:
            if self._account and self._account[0] == stamp:
                return self._account[1]
        try:
            email = google_auth.account_email(google_auth.load_sign_in(path))
        except google_auth.ServiceAccountError:
            email = None
        with self._state_lock:
            self._account = (stamp, email)
        return email

    def state(self) -> dict:
        tool = self.tool()
        asset = self._asset()
        job = self.jobs.latest_for(JOB_KIND, JOB_TARGET)
        path = saved_sign_in()
        with self._state_lock:
            login = dict(self._login)
        return {
            "tool": {"installed": tool["installed"], "source": tool["source"], "version": tool["version"],
                     "can_download": asset is not None, "download_bytes": int(asset["size_bytes"]) if asset else None,
                     "job": job.to_dict() if job is not None and (job.active or job.state == "error") else None},
            "signed_in": path is not None,
            "from_app": path is not None and path == sign_in_file(),
            "account": self.account() if path is not None else None,
            "login": login,
        }

    def shutdown(self) -> None:
        with self._state_lock:
            process = self._process
        if process is not None and process.poll() is None:
            process.terminate()
