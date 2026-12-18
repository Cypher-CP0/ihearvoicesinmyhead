# Relay

Offline English and Japanese subtitles for Windows x64. The desktop app transcribes the microphone and playback device independently. Captions show the original spoken language. Translation and synthesized speech are still to come.

## Try it

1. Keep the `speech` folder beside `Relay.exe`. Open Relay and select the microphone and headphones your meeting uses.
2. Select **Test mic & replay**. Speak during the four-second countdown. Relay releases the microphone, plays your voice once through the selected output, then discards the clip. You can stop the test early.
3. Set **I speak** to your microphone language. The other language is assigned to meeting playback.
4. Select **Start live subtitles**. Wait until the overlay shows **Live subtitles** and speak. The two rows update independently. Drag the header to reposition the window. Press Escape in the overlay, close it, or click **Stop subtitles** to end capture.

The subtitle session does not play your microphone back. Both sources are processed locally. No transcripts or recordings are saved. Windows loopback includes every app playing through the selected output. Use headphones to avoid picking up the other speaker twice. Muting a meeting app does not mute Relay's separate microphone input.

If the mic test is silent, check Windows microphone access, hardware mute, output device and the volume mixer. Refresh the device list after changing headsets. If the other row stays empty, confirm the meeting uses the selected output and the other speaker is speaking the assigned language.

## Build from source

Use Windows x64 with the Rust MSVC toolchain, Visual Studio C++ Build Tools, Windows SDK, WebView2 Runtime, Node.js 24 with npm, and Python 3.10 or newer for the one-time speech setup.

```powershell
cd desktop
python setup_speech.py
npm ci
npm run desktop
```

Setup verifies SHA-256 checksums before extracting the Windows runtime from [Vosk 0.3.45](https://pypi.org/project/vosk/0.3.45/) and the [small English US 0.15 and Japanese 0.22 models](https://alphacephei.com/vosk/models). The downloads total about 105 MB. Local development builds also look in `desktop/speech`. These assets are excluded from Git.

For an optimized build, run these commands from `desktop` and copy the entire `speech` folder alongside the resulting `src-tauri/target/release/relay.exe`.

```powershell
npm run build
cargo build --locked --release --manifest-path src-tauri/Cargo.toml
```

## Verify

Build the frontend before running Rust tests because Tauri embeds those assets.

```powershell
npm run build
cargo test --locked --manifest-path src-tauri/Cargo.toml
```

Optional tests use `cargo test --manifest-path src-tauri/Cargo.toml TEST_NAME -- --ignored --nocapture`.

- `enumerate_endpoints` lists device counts.
- `playback_device` opens the default output with silence.
- `check_hardware` opens the microphone and playback streams twice for half a second.
- `recognize_speech` needs an English speech clip in `RELAY_TEST_PCM` (path to raw 16 kHz mono signed 16-bit little-endian PCM). It checks that the English stream produces multiple updates while the Japanese stream receives silence. Set `RELAY_TEST_MODELS` to use an alternate speech directory.

## Audio path

Rust captures shared-mode WASAPI input and loopback using CPAL. Each callback mixes to mono and converts to 16 kHz PCM. A bounded queue carries 100 ms frames to the speech worker. Two Vosk recognizers keep microphone and playback hypotheses separate. The overlay reads updated text, and the setup window reads levels. No audio samples cross into the webview.
