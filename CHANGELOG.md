# Changelog

Major changes for each VoucherVisionLocal release.

## [0.3.1031] - 2026-12-14

- **Use your own provider keys (OpenAI, Anthropic, Google AI Studio, Vertex AI)**: Run OpenAI, Claude, and Gemini models directly with your own accounts instead of OpenRouter. For **Google Vertex AI**, enter your Google Cloud project ID and sign in with Google inside the app—the app installs Google's sign-in tool automatically, with no API key to copy. OpenAI batches run up to 32 requests at a time by default with a **Parallel** control, and reasoning, output length, and image detail controls work across supported direct models.
- **Direct models tab**: Added a **Direct** tab under **Models** listing the models offered by your connected OpenAI, Anthropic, Google AI Studio, and Vertex AI accounts, with single-line cost estimates per 1,000 images, capabilities, and retirement dates.
- **Redesigned Keys tab**: Services appear on the left with a status dot (green check: working, orange: saved but not working, gray: not used), settings in the middle, and step-by-step guides with screenshots on the right. The **VoucherVisionGO** key requirement was removed (elevation lookups still work with no key).
- **Shared Hugging Face models folder**: Local models now download to the default Hugging Face folder so other Hugging Face apps can share them. When using a custom models folder, a new checkbox lets you also include models already in the Hugging Face folder, with separate disk bars when they are on different drives.
- **New local models**: Added **Qwen3-VL 32B (F16)**, **Qwen3-VL Thinking 32B (F16)**, and **Qwen4 35B-A3B** (**Q8** and **BF16**).
- **Setup, UI, and hardware monitor polish**: Setup now offers **Cloud** first with a link to the Keys tab, local model **Download** buttons moved to the left of each row, hover hints render in a floating bubble so nothing covers them, and NVIDIA GPU meters recover automatically if hardware reporting temporarily drops while loading a large model.

## [0.3.1019] - 2026-12-11

- **Redesigned Step 4 (Input)**: Switched to a 3-pane layout with a left source rail (`Single` and `Batch`), clickable file/URL lists, a collapsible `Save to` drawer in the bottom action bar, and a uniform right-hand Specimen Preview across all 5 input types (with backend proxy preview for remote URLs, PDF page stepping, and TIFF/HEIC support).

## [0.3.1017] - 2026-12-10

- **World Flora Online validation**: "Include WFO validation" now works on this computer. The World Flora Online plant list (December 2025, 189 MB download, 703 MB on disk) downloads at first start and can be removed on the Setup page. Results match the VoucherVisionGO server and appear in each result's JSON and in the Viewer.

## [0.3.1016] - 2026-12-10

- **Release changelog**: Added a Changelog section to the Setup page and automatic release notes in GitHub releases.

## [0.3.1014] - 2026-12-10

- **Apple Silicon status bar**: Combined duplicate RAM and GPU readings into a single **Memory** meter with live app memory usage and fit warnings. Linux and Windows status bars are unchanged.

## [0.3.1013] - 2026-12-10

- **Local batch stability on Mac**: Defaulted Apple Silicon and CPU local engines to 1 request at a time to prevent Metal GPU errors, and added automatic engine recovery if a backend compute error occurs.
- **Clearer batch progress**: Multi-step local batches now show per-step progress (`Step 1 of 2: Detecting labels` → `Step 2 of 2: Processing`) matching the image counter.

## [0.3.1012] - 2026-12-09

- **Frontloaded local batches**: Local runs now detect and crop all labels first, unload the detector to free memory, and then run the language model.
- **Unified reasoning controls**: OpenRouter and local models share the same chip-bar settings UI, defaulting to **Reasoning: On (Low)** with **Off** cleanly supported.
- **Cleaner output saving**: Removed duplicate automatic CSV downloads to the Downloads folder and redundant batch ZIP/CSV buttons; manual exports now open a Save dialog.
- **Reliability and memory fixes**: Fixed Apple Silicon memory budgeting, added cooperative batch cancellation, reduced memory use on large batches, and improved clean shutdown and quit prompts.

## [0.3.1006] - 2026-12-09

- **Faster OpenRouter batches**: Run up to 32 cloud requests in parallel with background jobs and automatic label collage lookahead.

## [0.3.1005] - 2026-11-21

- **Viewer improvements**: Added Project Stats popup, collage-first image view, and spotlight magnifier.

## [0.3.1004] - 2026-11-21

- **Viewer tab**: Browse saved run folders directly in the app.
- **Prompt Designer**: Create, edit, compare, and validate custom extraction prompts.
- **Results folder and controls**: Every run saves automatically to a results folder with optional output checkboxes, safe folder append, and an Engine Stop button.

## [0.3.1001] - 2026-11-21

- Updated app icon and switched to four-digit build versioning.

## [0.3.0] - 2026-11-21

- **NVIDIA GPU label detection**: Added optional GPU runtime for faster label detection on NVIDIA cards.
- Streamlined labels and tooltips throughout the interface.

## [0.2.0] - 2026-11-21

- **LeafMachine3 label detector**: Added automatic herbarium label detection and collage cropping (Core ML on macOS, ONNX on Linux and Windows).
- Opened the desktop window maximized by default.

## [0.1.0] - 2026-11-20

- Initial desktop release for macOS (Apple Silicon), Windows (64-bit), and Linux (AppImage) with built-in Setup, local llama.cpp engine, OpenRouter support, and automatic updates (including updater verification builds `0.1.1` and `0.1.2`).
