# Building and releasing VoucherVisionLocal

The desktop app is built and released the same way as VoucherVisionGO-Editor:
`./deploy.sh` runs on a Mac, builds every platform, notarizes the Mac builds,
and creates a GitHub release. Installed apps update themselves from the
latest GitHub release.

## What a release contains

| File | Who uses it |
|---|---|
| `VoucherVisionLocal-<v>-arm64.dmg` | people installing on macOS (Apple Silicon) |
| `VoucherVisionLocal-<v>-arm64.zip` (+ `.blockmap`) | the macOS updater |
| `VoucherVisionLocal-Setup-<v>-x64.exe` (+ `.blockmap`) | Windows: the installer, and the Windows updater |
| `VoucherVisionLocal-<v>-x86_64.AppImage` | Linux: download, `chmod +x`, run; it also updates itself |
| `latest-mac.yml`, `latest.yml` (Windows), `latest-linux.yml` | the updater: newest version, file names, sha512 sums |

The `.blockmap` files let the updaters download only the parts that changed.

**No Intel Mac build.** `pymupdf` 2.1 and its dependency `onnxruntime` 1.32.0
have no macOS x86_64 wheels (onnxruntime has no source package either), so
`uv sync` fails on an Intel Mac and the first-launch setup cannot finish.
Checked under Rosetta on 2026-11-20 (0.1.0 also had `openvino`, now gone; the
label detector uses Core ML on a Mac, and `coremltools` has Intel wheels). To bring Intel back:
add `sys_platform == 'darwin' and platform_machine == 'x86_64'` to
`tool.uv.required-environments` in `pyproject.toml` (uv then locks versions
that have Intel wheels, or says none exist), re-lock, add `x64` to the `mac`
targets in `desktop/package.json`, and build both Mac architectures in one
`--mac --arm64 --x64` run in `deploy.sh` so `latest-mac.yml` lists both zips.

**Windows is not code-signed** (neither is the Editor's). SmartScreen shows
"Windows protected your PC" until the user clicks More info, then Run anyway.
Updates still work. To sign, put `WIN_CSC_LINK` (the .pfx file) and
`WIN_CSC_KEY_PASSWORD` in `.env.signing`; electron-builder picks them up.
The Windows build is made on the Mac and has not been run on Windows yet.

## Versions

`VERSION` (repo root) is the only version number. `npm run stage` copies it
into `desktop/package.json` and `package-lock.json`; the Python backend reads
it directly. The git tag is `v<VERSION>`.

Every commit to `main` raises the third number by one, counted in four digits
from 1001: 0.3.1001, 0.3.1002, ... up to 0.3.1999, which is 999 commits per minor
version. The first commit of the next minor version is 0.4.1001. In each commit,
set `VERSION`, run `node scripts/sync-version.js` in `desktop/`, and include the
three changed files. Releases are made only when the owner asks, from any of
these commits. (Zero padding such as 0.3.001 is not possible: electron-builder and
the updater need semver, which does not allow leading zeros.)

The pinned pieces move only with a release:

- Python packages: `uv.lock`. Python itself: `.python-version`.
- uv (bundled in the installer): `desktop/bundled-uv.json` (version + sha256 per target).
- llama.cpp: `vvl/llama/engine.lock.yaml`. The Setup page offers an engine
  update when an installed engine differs from the pinned one.
- The TextCollage label detector: `vvl/registry/archival_detector.lock.yaml`
  (Hugging Face revision + sha256 of every file). Downloaded at first start into
  `<data>/detector/`; a new revision downloads once after the update.
- The label detector's NVIDIA runtime (Linux x86_64, Windows x64):
  `vvl/registry/detector_gpu.lock.yaml`, generated from the `detector-gpu` group in
  `uv.lock` by `uv run python tools/lock_detector_gpu.py` (a test fails when the two
  disagree). onnxruntime-gpu stays on 1.26.x, the last CUDA 12 build, until the
  oldest supported NVIDIA driver is 580 or newer. Downloaded when a usable NVIDIA GPU
  is found into `<data>/runtime/detector-gpu/`.
- Electron, electron-builder, electron-updater: exact versions in `desktop/package.json`.

## Releasing (on the Mac)

1. Update `CHANGELOG.md`: add a `## [<VERSION>] - YYYY-MM-DD` section summarizing the major user-facing changes in this release (moving items out of `## [Unreleased]`).
2. Push the commit to release; it already carries its version (see Versions).
3. `./deploy.sh`

`deploy.sh` requires a matching `## [<VERSION>]` section in `CHANGELOG.md` and includes it automatically in the GitHub release notes. The same file powers the Changelog section on the Setup page.

Build from a git clone outside any synced folder (Dropbox, iCloud Drive). A
synced `node_modules`, `desktop/build` or `.git` is shared with the other
computers, and a Mac build there replaces their Linux Electron and can leave
their git objects half-copied.

`deploy.sh` refuses to run unless the working tree is clean and `main` equals
`origin/main`, and it refuses to release Mac builds that are not signed and
accepted by Gatekeeper. Signing secrets come from `.env.signing` (gitignored;
template in `.env.signing.example`). `./deploy.sh --skip-release` builds
without publishing; add `--allow-unsigned` for a local unsigned test build.

Re-running `deploy.sh` for a version that is already released deletes that
release and its tag first (same as the Editor).

## What the installed app does

- **Installer contents.** Electron shell (`desktop/main.js`, `preload.js`,
  `runtime.js`, `updater.js`), the backend source (`resources/backend`: no
  `pyproject.toml`, so the backend keeps user files in its data folder, never
  in the app), the uv project files (`resources/python`) and the pinned uv
  (`resources/uv`). Built by `desktop/scripts/stage.js`.
- **First launch.** `runtime.js` runs the bundled uv: `uv sync --frozen
  --no-dev --no-install-project --python <pinned>` into
  `<data>/runtime/venv` with uv-managed Python in `<data>/runtime/python`.
  The start screen shows progress. It runs again only when `uv.lock`, the
  Python version, or the uv version changes (`<data>/runtime/runtime.json`).
- **Data folder** (`<data>`): Linux `~/.local/share/VoucherVisionLocal`,
  macOS `~/Library/Application Support/VoucherVisionLocal`, Windows
  `%LOCALAPPDATA%\VoucherVisionLocal`. Electron's own profile is in
  `<data>/electron`. Models stay in the user's chosen models folder.
- **Updates.** One check at launch. A newer release downloads quietly; an
  "Update ready" button appears next to the version number. Clicking it
  asks first if a batch, download or engine install is running, then
  restarts into the new version. Otherwise the update is installed the next
  time the app quits. Off in `npm start` runs and with `VVL_NO_UPDATE=1`.
  Log: `<data>/logs/updater.log`.

## Building and testing on Linux

```bash
cd desktop
npm run dist                     # stage + AppImage in desktop/build/
```

Run a test copy without touching your real data:

```bash
VVL_HOME=/some/scratch/home VVL_USER_DATA_DIR=/some/scratch/profile VVL_PORT=8694 \
  ./build/VoucherVisionLocal-<v>-x86_64.AppImage
```

Test an update locally: build a higher version into a folder (set `VERSION`,
`npm run dist`, copy the new AppImage and `latest-linux.yml`, restore
`VERSION`), serve it with `python3 -m http.server 8697 --bind 127.0.0.1`, and
start the older AppImage with `VVL_UPDATE_URL=http://127.0.0.1:8697/` (only
loopback http URLs are accepted). Both paths were verified this way on
2026-11-20: "Update ready" (replaced the file and relaunched the new version)
and install-on-quit (replaced the file, no relaunch).

Ubuntu 24.04 and newer do not install `libfuse2` by default, which AppImages
need: `sudo apt install libfuse2t64`. (electron-builder's FUSE-free AppImage
runtime is still marked beta; the Editor uses the same classic runtime.)
