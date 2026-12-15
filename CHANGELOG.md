# Changelog

Major changes for each VoucherVisionLocal release.

## [0.3.1030] - 2026-12-14

- **Gemini through Vertex AI, billed to your own Google Cloud project**: The Keys tab has a new **Google Vertex AI** entry. Enter your Google Cloud project ID and **sign in with Google** from inside the app. The app downloads Google's sign-in tool for itself, so there is no key to copy and nothing to install by hand.
- **Redesigned Keys tab**: Services are listed on the left with a status dot (green check: working, orange: saved but not working, gray: not used), the form is in the middle, and step-by-step instructions with screenshots are on the right.

## [0.3.1029] - 2026-12-14

- **Gemini with your own key**: Gemini models can now run with a Google AI Studio key saved on the Keys tab. The **Direct** tab of the Models tab lists the models Google offers your key, with an estimated cost per 1,000 images. Reasoning strength and high image detail work for these models.
- **Price estimates on one line**: The estimated cost in the model tables now reads as one range, for example $10–$20.

## [0.3.1028] - 2026-12-14

- **Claude with your own key**: Claude models can now run with an Anthropic key saved on the Keys tab. The **Direct** tab of the Models tab lists the models Anthropic offers your key, with what each can do (reads images, strict JSON, reasoning), an estimated cost per 1,000 images, and retirement dates. Reasoning strength follows the levels each model has.

## [0.3.1027] - 2026-12-14

- **Models download to the Hugging Face location**: Until you choose a models folder, local models now download to the folder Hugging Face programs use on this computer, so a model downloaded by either is shared. Models you already downloaded are still found.
- **Include models from Hugging Face download location**: With a models folder chosen, a new checkbox on the Models tab also shows and uses models already in the Hugging Face location. When the two are on different disks, each gets its own size bar.

## [0.3.1026] - 2026-12-14

- **Setup page**: The first choice is now **Cloud** (run models using APIs: OpenRouter, Gemini, OpenAI, Anthropic).
- **Models tab**: The Download button for local models moved to the left of each row, matching the Add buttons of the OpenRouter and Direct tabs.

## [0.3.1025] - 2026-12-14

- **Faster OpenAI batches**: OpenAI models now run up to 32 requests at a time (it was 4). A **Parallel** control on the OpenAI card of the Models tab changes it, and batches on the VVL tab follow it.
- **Setup page**: Added a link to the Keys tab for using your own provider keys.

## [0.3.1024] - 2026-12-14

- **Direct models tab**: The Models tab has a third tab, **Direct**, for models you run with your own provider key. It lists the models OpenAI offers your key, newest first, with an estimated cost per 1,000 images and a retirement date where one is announced. Add the ones you want and they appear in the OCR and parsing pickers. Google Gemini and Anthropic Claude are shown as coming soon.
- **Settings for OpenAI models**: The reasoning, output length and image detail chips now work for OpenAI models.

## [0.3.1023] - 2026-12-14

- **OpenAI with your own key**: Models from OpenAI can now run with an OpenAI key saved on the Keys tab. The list of models comes from OpenAI itself, so new models appear without an app update.
- **VoucherVisionGO key removed**: The app no longer asks for a VoucherVisionGO key. Elevation lookups still work and need no key.

## [0.3.1022] - 2026-12-14

- **GPU meters recover**: The GPU meters in the header no longer stay blank for the rest of a session when the NVIDIA tool fails to answer during a hardware check, for example while a large model loads. The app now matches each card by its PCI address and checks the hardware again on its own.

## [0.3.1021] - 2026-12-14

- **Hints stay on top**: Hover hints are no longer hidden behind the tab bar, table headers or neighboring cards, and they stay inside the window.

## [0.3.1020] - 2026-12-14

- **Full-precision Qwen3-VL 32B**: Added two 66.7 GB builds to the Models tab: **Qwen3-VL 32B (F16)** and the reasoning edition **Qwen3-VL Thinking 32B (F16)**, which always thinks before it answers.
- **Qwen4**: Added **Qwen4 35B-A3B** in two builds: **Q8** (60.9 GB) and full-precision **BF16** (113.7 GB).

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
