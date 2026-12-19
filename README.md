# Relay

Offline English ↔ Japanese subtitles and spoken mic tests for Windows x64. Relay transcribes the microphone and selected playback device separately. Each row shows the translation above the original words. The mic test plays the translated voice on your device only. Live meetings use captions and receive no synthesized audio from Relay.

## Use

1. Choose the same microphone and headphones as the meeting. Set **I speak** to your microphone language. The other language is assigned to meeting playback and to the voice you hear in the test.
2. Select **Test mic → Japanese** when speaking English, or **Test mic → English** when speaking Japanese. Speak one short sentence during the four-second countdown. Relay releases the mic, translates the clip, and reads the translation aloud on the selected output. The first test can take a while to load the models. Compare the two lines on screen. **Test original voice instead** runs a separate four-second recording check without translation.
3. Select **Start live translation** and wait for the overlay to finish loading. Speak naturally and pause briefly. Drag the header to move the overlay or resize it for long phrases. Close the overlay or select **Stop subtitles** to end capture.

Both audio sources stay on your computer. No transcripts or recordings are saved. Windows loopback includes every app on the chosen output. Use headphones, and remember that muting a meeting app does not mute Relay's separate microphone input.

If captions look wrong, compare the smaller original line with what was spoken. Check the source language and device first. A quiet room helps. Very short sounds may be ignored. For long, continuous speech, Relay looks for a breath after four seconds and splits at eight seconds at most. Use short natural phrases for the best context.

## Build and run

Use Windows x64, Rust MSVC, Visual Studio C++ Build Tools, a Windows SDK, WebView2 Runtime, Node.js 24 with npm and 64-bit Python 3.12. From the repository root run the following in PowerShell.

```powershell
cd desktop
py -3.12 setup_speech.py
npm ci
npm run desktop
```

For NVIDIA acceleration, use `py -3.12 setup_speech.py --cuda` instead of the default setup. This installs cuBLAS in the private environment. Whisper uses CUDA on compatible GPUs and falls back to CPU if GPU initialization fails. QuickMT uses CPU int8. The first startup can take longer while the models load.

Setup downloads about 1.3 GB of pinned model files plus Python packages. It verifies Hugging Face file hashes and creates a local Python environment under `speech/engine`. If upgrading, rerun setup with the same destination to install voice support. After setup, captions and voice replay work offline. English replay requires an English Windows desktop speech voice such as David or Zira.

To build an optimized app, run these commands from `desktop`.

```powershell
npm run build
cargo build --locked --release --manifest-path src-tauri/Cargo.toml
py -3.12 setup_speech.py --dest src-tauri/target/release/speech
```

Run `src-tauri/target/release/relay.exe`. Keep the speech directory and base Python installation in place. For a different PC or location, run setup again at the destination. Development builds also look for `desktop/speech`.

## Pipeline

Rust captures shared-mode WASAPI audio with CPAL, downmixes to mono and resamples to 16 kHz. An isolated Python process receives tagged 100 ms PCM packets through a private pipe. Each channel has its own Silero voice detector, context, and phrase buffer. The worker commits phrases after roughly 450 ms of silence and queues inference separately from capture. The UI receives the transcript and translation together to prevent mismatched lines.

- [Whisper Small](https://huggingface.co/Systran/faster-whisper-small) via [faster-whisper](https://github.com/SYSTRAN/faster-whisper) recognizes the configured language for each channel.
- [QuickMT English to Japanese](https://huggingface.co/quickmt/quickmt-en-ja) and [QuickMT Japanese to English](https://huggingface.co/quickmt/quickmt-ja-en) by QuickMT, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), are used unmodified with SentencePiece and CTranslate2. Model files are downloaded separately and excluded from Git.
- Japanese replay uses [pyopenjtalk-plus](https://github.com/tsukumijima/pyopenjtalk-plus) with the unmodified [Mei normal voice](https://github.com/tsukumijima/pyopenjtalk-plus/blob/master/pyopenjtalk/htsvoice/LICENSE_mei), released by the MMDAgent Project Team, © 2009–2013 Nagoya Institute of Technology, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). English replay uses Windows SAPI. Both voices render into memory and Rust plays the generated 16 kHz mono audio after recording stops.

## Test

From `desktop`, run `npm run build` before `cargo test --locked --manifest-path src-tauri/Cargo.toml` because Tauri embeds the frontend.

Optional device tests use `cargo test --manifest-path src-tauri/Cargo.toml TEST_NAME -- --ignored --nocapture`. The `enumerate_endpoints` test reports device counts, `playback_device` sends silence to the default output, and `check_hardware` opens both capture streams for two half-second runs.

The `translate_speech` integration test passes a short English speech sample through the native worker protocol with silence on the second channel. Set `RELAY_TEST_PCM` to a raw 16 kHz mono signed 16-bit little-endian PCM file. Optionally point `RELAY_TEST_MODELS` at a different speech directory. The test expects a nonempty transcript, Japanese characters and no captions from the silent channel.

The optional `translated_replay` test uses the same environment variables and an English sentence that fits in four seconds. It sends synthesized Japanese back through the worker to generate English speech, checks the two audio results, and verifies that silent input is rejected. It does not open the microphone or play sound.
