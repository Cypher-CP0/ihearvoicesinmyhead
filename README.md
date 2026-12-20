# Relay

Offline English ↔ Japanese voice translation and subtitles for Windows x64. Relay translates both sides of a meeting on screen. It speaks only your microphone’s translation, using your own recent speech to approximate your voice. Expect a delay after each phrase and some differences in pitch, accent and expression.

## Use

1. Choose the same microphone and headphones as the meeting. Set **I speak** to your microphone language. The other language is assigned to meeting playback and to the voice you hear in the test.
2. Choose **Qwen3-TTS** under **Voice model** to try a spoken translation generated from your speech and its transcript. **OpenVoice** is the faster alternative. Relay remembers the model choice.
3. Select **Test mic → Japanese** when speaking English, or **Test mic → English** when speaking Japanese. Speak one short sentence during the four-second countdown. Relay releases the mic, translates the clip, and reads the translation aloud on the selected output. The first test can take a while to load the models. Compare the two lines on screen. **Test original voice instead** runs a separate four-second recording check without translation.
4. Next to the model selector, leave **Preview** selected to hear your translation on the device chosen for **Meeting playback**. Choose **Captions only** to disable spoken output. Mic tests always play locally on the meeting playback device.
5. Select **Start live translation**, wait for the overlay to load and speak a complete sentence. Pause briefly. Captions appear first and speech follows. In preview mode, Relay pauses incoming recognition during its own playback and for 400 ms afterward to limit echoes. Incoming speech during that interval may be missed. Drag the overlay header to move it. Close the overlay or select **Stop translation** to end capture and clear the voice match.

For Qwen, start with a clear three-second sentence in a quiet room. The first spoken phrase becomes the reference for this session. A longer phrase can replace a short greeting. Restart the session to try a different reference. Qwen takes longer than OpenVoice and can mispronounce words even when captions are correct. Preview a few sentences before routing audio to a call.

## Send only the translated voice into a meeting

Use a separate virtual audio device such as [VB-CABLE](https://vb-audio.com/Cable/). The driver is separate from Relay and requires Windows installation. Inform participants that your voice is translated and synthesized. Use only your own mic as a voice reference.

| Setting | Device |
| --- | --- |
| Relay microphone | Your physical mic |
| Relay meeting playback | Your headphones |
| Relay output beside **Voice model** | **Only to CABLE Input** |
| Meeting app microphone | **CABLE Output** |
| Meeting app speakers | Your headphones |

Start live translation. Relay sends translated mic phrases only to the cable. Leave Windows monitoring for the cable off. Test the meeting app microphone meter before joining. Incoming audio stays on your headphones and receives captions. The separate output keeps incoming recognition active during speech. A missing destination must be reselected and is never automatically redirected to headphones. Check this setting each time you open Relay, which starts in preview mode.

Relay processes both audio sources locally. A meeting app using the cable will transmit the translated audio to other participants. Relay saves no recordings, voice profiles or transcripts. Windows loopback includes every app on the chosen output. Use headphones, and remember that muting a meeting app does not mute Relay's separate microphone input.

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

For Qwen GPU acceleration, use `py -3.12 setup_speech.py --qwen-cuda`. This also enables Whisper acceleration, installs a separate CUDA 12 ONNX Runtime under `speech/qwen-cuda`, and downloads a 571 MB FP32 predictor. Setup builds local graphs in `stream-v1` for the predictor, speech generation and waveform decoding. Rerun this command when upgrading from an older GPU installation. Relay keeps the original models available for fallback. Start live translation before joining the call so the models have time to load.

Setup downloads about 2.7 GB of pinned model files plus Python packages. It verifies Hugging Face file hashes and creates a local Python environment under `speech/engine`. If upgrading, rerun setup with the same destination to install voice support. After setup, captions and voice replay work offline. OpenVoice English replay requires an English Windows desktop speech voice such as David or Zira.

To build an optimized app, run these commands from `desktop`.

```powershell
npm run build
cargo build --locked --release --manifest-path src-tauri/Cargo.toml
py -3.12 setup_speech.py --dest src-tauri/target/release/speech
```

Run `src-tauri/target/release/relay.exe`. Keep the speech directory and base Python installation in place. For a different PC or location, run setup again at the destination. Development builds also look for `desktop/speech`.

## Pipeline

Rust captures shared-mode WASAPI audio with CPAL, downmixes to mono and resamples to 16 kHz. An isolated Python process receives tagged 40 ms PCM packets through a private pipe. Each channel has its own Silero voice detector, context, and phrase buffer. The worker commits phrases after roughly 224 ms of silence (160 ms after three seconds of speech) and queues inference separately from capture. The UI receives the transcript and translation together to prevent mismatched lines.

- [Whisper Small](https://huggingface.co/Systran/faster-whisper-small) via [faster-whisper](https://github.com/SYSTRAN/faster-whisper) recognizes the configured language for each channel.
- [QuickMT English to Japanese](https://huggingface.co/quickmt/quickmt-en-ja) and [QuickMT Japanese to English](https://huggingface.co/quickmt/quickmt-ja-en) by QuickMT, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), are used unmodified with SentencePiece and CTranslate2. Model files are downloaded separately and excluded from Git.
- [Qwen3-TTS 0.6B Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) with [ONNX Community graphs](https://huggingface.co/onnx-community/Qwen3-TTS-12Hz-0.6B-Base) uses the English or Japanese mic clip and its Whisper transcript as an in-memory prompt. It generates 24 kHz speech in the target language. Relay resamples the result to 16 kHz for Windows playback. This is inference without fine-tuning. On a supported GPU, live playback starts with a short buffer and continues while Qwen generates the rest of the phrase. The decoder keeps a rolling two-second window and outputs only new samples. Mic replay still waits for a complete clip. Captions and voice both need a phrase boundary, so final-word latency depends on the pause, sentence length and hardware.
- For OpenVoice, Japanese speech uses [pyopenjtalk-plus](https://github.com/tsukumijima/pyopenjtalk-plus) with the unmodified [Mei normal voice](https://github.com/tsukumijima/pyopenjtalk-plus/blob/master/pyopenjtalk/htsvoice/LICENSE_mei), released by the MMDAgent Project Team, © 2009–2013 Nagoya Institute of Technology, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). English speech uses Windows SAPI. Both supply the pronunciation for voice conversion.
- [OpenVoice V2](https://github.com/myshell-ai/OpenVoice) via [Moonbox’s ONNX export](https://huggingface.co/moonbox-dev/OpenVoiceV2-ONNX) converts that speech to match the microphone. Setup verifies the two FP16 graph files (about 66 MB). The CPU worker averages up to four recent microphone embeddings in memory. Meeting audio never enters the reference set. Speech runs on a separate thread, and Rust plays 16 kHz mono clips in order. Bounded queues skip phrases with a warning when speech falls behind.

## Test

From `desktop`, run `npm run build` before `cargo test --locked --manifest-path src-tauri/Cargo.toml` because Tauri embeds the frontend.

Run `speech\engine\Scripts\python.exe -B test_stream.py` from the same directory to check short pauses, audio buffering and rolling decoder windows without a microphone or model weights.

Optional device tests use `cargo test --manifest-path src-tauri/Cargo.toml TEST_NAME -- --ignored --nocapture`. The `enumerate_endpoints` test reports device counts, `playback_device` sends silence to the default output in both replay and live modes, and `check_hardware` opens both capture streams for two half-second runs.

The `translate_speech` integration test passes a short English speech sample through the native worker protocol with silence on the second channel. Set `RELAY_TEST_PCM` to a raw 16 kHz mono signed 16-bit little-endian PCM file. Optionally point `RELAY_TEST_MODELS` at a different speech directory. The test expects a nonempty transcript, Japanese characters, non-silent translated audio following the caption, and no captions from the silent channel.

The `qwen_replay` and `qwen_live` integration tests use the same input to check for translated text and non-silent speech. The live test checks that captions precede audio, waits for generation to finish and prints the audio chunk count.

The optional `translated_replay` test uses the same environment variables and an English sentence that fits in four seconds. It sends synthesized Japanese back through the worker to generate English speech, checks the two audio results, and verifies that silent input is rejected. It does not open the microphone or play sound.
