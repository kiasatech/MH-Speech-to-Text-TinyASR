# TinyASR integration for MH-Speech-to-Text

This patch extends the existing MH-Speech-to-Text application. It does not create a second product or change the application ID / installation folder. The app version is advanced to 1.1.1 so the updated executable can be distinguished from the original 1.1.0 build.

## What changed

- Adds TinyASR as a third recognition engine alongside the existing Whisper/CTranslate2 and whisper.cpp paths.
- Adds a **TinyASR Persian** download/select card in Settings → Speech Model.
- Downloads the official `fa.tzf.gz` and `silero_vad.onnx.gz` files from the pinned `444b8ff` snapshot of the TelegramMessenger/TinyASR Hugging Face model repository and extracts them to the app's existing per-user model directory.
- Adds import support for a ZIP containing `fa.tzf` (or `.gz`) and `silero_vad.onnx` (or `.gz`).
- Calls the TinyASR C API through `ctypes`. The upstream crate is built as a Windows DLL by adding `cdylib` to its existing `rlib`/`staticlib` crate types; the upstream source itself is not modified in the build cache.
- Uses TinyASR's full-context file API on the audio pieces already produced by MH's current recording pipeline. The existing hotkey, microphone capture, Persian text cleanup, clipboard insertion, history and tray behavior remain in place. This first integration does not add a new live partial-transcript panel; it preserves MH's current interaction pattern.
- TinyASR runs on the CPU; the GPU selector is disabled while TinyASR is selected. Whisper remains available and can be selected again.

## Build and update

The Windows update script is `tools/update_installed.ps1`. It is designed to update the existing installation at `C:\Program Files\MH-Speech to Text`, create a full backup first, then replace the executable and `_internal` folder in place. It reuses the already-installed `whispercpp` DLLs so it does not rebuild the Vulkan backend.

Cloud build (recommended for this personal installation):

- Create a **public** GitHub repository and upload the extracted project files to its root.
- The included `.github/workflows/build.yml` uses a GitHub-hosted `windows-2022` runner.
- That runner supplies Visual Studio 2022 C++ Build Tools and the Windows SDK; the workflow activates MSVC, installs Rust stable, builds `tinyasr.dll`, rebuilds the existing Whisper/Vulkan engine, packages the app, and uploads an unsigned Inno Setup installer artifact.
- No Rust, Cargo, Visual Studio Build Tools, Vulkan SDK, or Git installation is required on the user's PC for the cloud build.

For a local build/update instead, Windows 10/11 x64, Python 3.12 x64, Git, Rust stable 1.87+, Visual Studio 2022 C++ Build Tools and Vulkan SDK are required. The local `tools/update_installed.ps1` script backs up and replaces the existing install only after a successful build.

**Important:** this patch has been syntax-checked and the TinyASR model download/decompression and ZIP-import paths have been tested with mock files in the development environment. The Rust DLL build and final PyInstaller replacement have not yet been executed on the user's Windows machine. Do not run the update script until the required build tools are confirmed and the original installation is closed. The backup folder is retained for rollback.

## Model and license

The default model remains the existing Whisper model. TinyASR is optional and is downloaded only when the user clicks its button. The official TinyASR repository documents Persian support and a model size of approximately 34.2 MiB for Persian; the model snapshot is pinned so it cannot silently drift to a different format. the native API expects mono float32 audio at 16 kHz and one language code per recognition. This adapter selects `fa`.

TinyASR and its model files are GPL-3.0-or-later; Silero VAD is MIT. The build process includes the upstream TinyASR license text in the generated `assets/NOTICE.txt`. This is intended for the user's private installation. Redistribution of the combined modified application must comply with the applicable GPL requirements.
