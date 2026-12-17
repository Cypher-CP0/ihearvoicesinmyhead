# Relay

A Windows companion for English and Japanese meetings. This first build checks the two audio sources we need for two-way subtitles and lets you position a sample caption window over another app.

## What works

- Pick a microphone and a playback device. Refresh the list after changing headsets.
- Check independent peak levels for your voice and everything playing on the selected output device. The Rust client uses CPAL's Windows WASAPI backend in shared mode.
- Swap English and Japanese to change the direction of the sample translations. Drag the sample window by its header and press Escape to close it.

**This build has no live transcription or translation.** The preview uses two fixed lines. The audio check runs locally and discards samples after measuring their peaks. No AWS account is needed.

## Run on Windows

Install a stable Rust MSVC toolchain, Visual Studio C++ Build Tools with a Windows SDK, WebView2 Runtime and Node.js 24 with npm. From the repository root, run the following in PowerShell.

```powershell
cd desktop
npm ci
npm run desktop
```

The desktop command builds the interface and starts the native app. A browser alone cannot access the native audio commands. For a standalone optimized executable, run the following from `desktop`.

```powershell
npm run build
cargo build --locked --release --manifest-path src-tauri/Cargo.toml
```

The executable is `desktop/src-tauri/target/release/relay.exe` with the default Cargo target directory.

## Check a meeting

1. Use headphones. Select the same Windows output that your meeting app uses. All sound on this output contributes to the meter, including notifications.
2. Choose **Start audio check**. Speak while the other participant is quiet, then listen while they speak. Confirm the expected meter moves each time.
3. Choose **Preview subtitles** to check placement. Swap languages and reopen the preview to see the opposite direction.
4. Choose **Stop audio check** to release both devices. If a device is unplugged, refresh the list and choose a new one.

Muting a meeting app does not mute the separate microphone check. Stop the check in Relay or close the main window.

## Test

From `desktop`, build the frontend before compiling the Rust tests because Tauri embeds the frontend assets.

```powershell
npm run build
cargo test --locked --manifest-path src-tauri/Cargo.toml
```

Two optional tests require a Windows audio session. The first only lists device counts. The second opens the default microphone and playback streams twice for half a second to check start, stop and restart.

```powershell
cargo test --manifest-path src-tauri/Cargo.toml enumerate_endpoints -- --ignored --nocapture
cargo test --manifest-path src-tauri/Cargo.toml check_hardware -- --ignored
```

## Next milestone

Stream each source separately to speech recognition, translate stable phrases, and replace sample subtitles with speaker-labeled captions. The Android client and translated voice playback are future work.
