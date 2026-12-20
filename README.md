# Relay

English ↔ Japanese voice translation and subtitles for Windows x64. Relay translates both sides of a meeting on screen. It speaks only your microphone’s translation, using your own recent speech to approximate your voice. Expect a delay after each phrase and some differences in pitch, accent and expression.

Relay runs offline by default. **Qwen3 + SAM local** sends text to a QuickMT Lambda function running in Docker on this PC for both mic tests and live sessions. See the [local demo setup](desktop/aws/README.md#local-demo-with-aws-sam-cli).

The separate **Qwen3 + AWS text** mode sends confirmed transcript text from both channels to your private AWS Lambda function during live sessions. Speech recognition, mic tests and voice synthesis remain local. Get participant consent before enabling it. See the [cloud deployment instructions](desktop/aws/README.md#private-lambda-translation).

## Use

1. Choose the same microphone and headphones as the meeting. Set **I speak** to your microphone language. The other language is assigned to meeting playback and to the voice you hear in the test.
2. Choose **Qwen3-TTS** under **Voice model** to try a spoken translation generated from your speech and its transcript. **OpenVoice** is the faster alternative. Relay remembers the model choice.
3. Select **Test mic → Japanese** when speaking English, or **Test mic → English** when speaking Japanese. Speak one short sentence during the four-second countdown. Relay releases the mic, translates the clip, and reads the translation aloud on the selected output. The first test can take a while to load the models. Compare the two lines on screen. **Test original voice instead** runs a separate four-second recording check without translation.
4. Next to the model selector, leave **Preview** selected to hear your translation on the device chosen for **Meeting playback**. Choose **Captions only** to disable spoken output. Mic tests always play locally on the meeting playback device.
5. Select **Start live translation**, wait for the overlay to load and speak naturally. Captions appear first and speech follows. In preview mode, Relay pauses incoming recognition during its own playback and for 400 ms afterward to limit echoes. Incoming speech during that interval may be missed. Drag the overlay header to move it. Close the overlay or select **Stop translation** to end capture and clear the voice match.

For Qwen, start with a clear three-second sentence in a quiet room. The first spoken phrase becomes the reference for this session. A longer phrase can replace a short greeting. Restart the session to try a different reference. Qwen takes longer than OpenVoice and can mispronounce words even when captions are correct. Preview a few sentences before routing audio to a call.

## Send only the translated voice into a meeting

Install [VB-CABLE for Windows](https://vb-audio.com/Cable/) separately and follow the vendor’s restart instructions. Keep your physical headphones and mic as the Windows defaults. Inform participants that your voice is translated and synthesized. Use only your own mic as a voice reference.

1. Choose **Meeting** in Relay. Select your physical microphone, your headphones, and your language. Relay finds the standard cable pair automatically and excludes the 16-channel endpoint.
2. Before joining, select **Check cable**. Relay plays two brief tones into CABLE Input and verifies them on CABLE Output. The tones are audible to any app already listening to that virtual microphone. **Test mic** is a separate local preview.
3. Select **Start meeting mode**, wait for the overlay to show live captions, then choose these devices explicitly in your meeting app.

| Setting | Device |
| --- | --- |
| Relay microphone | Your physical mic |
| Relay meeting playback | Your headphones |
| Relay translated speech | CABLE Input, selected automatically |
| Meet, Zoom or Teams microphone | **CABLE Output (VB-Audio Virtual Cable)** |
| Meet, Zoom or Teams speakers | The same headphones selected in Relay |

4. In the meeting lobby, say a short phrase. Check both Relay’s **Virtual mic** meter and the meeting app’s input meter. The Relay meter confirms audio at the Windows recording endpoint. Only the meeting app knows whether it selected that endpoint. Leave Windows monitoring for the cable off.
5. Incoming audio stays on your headphones with translated captions. Only translated microphone speech goes to the cable. Stop translation when the call ends. Each launch starts in local preview. If you unplug a device, stop, refresh and check the route again.

Relay processes both audio sources locally. In AWS text mode, transcripts can include other apps playing through the same output. A meeting app using the cable will transmit the translated audio to other participants. Relay saves no recordings, voice profiles or transcripts. Windows loopback includes every app on the chosen output. Use headphones, and remember that muting a meeting app does not mute Relay's separate microphone input.

If captions look wrong, compare the smaller original line with what was spoken. Check the source language and device first. A quiet room helps. Very short sounds may be ignored. During continuous speech, Relay looks for a clause boundary every few seconds. It keeps unfinished words for the next pass. Translations may lag if the target language takes longer to speak or your GPU is busy.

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

Setup downloads about 3.4 GB of pinned model files plus Python packages. It verifies Hugging Face file hashes and creates a local Python environment under `speech/engine`. If upgrading, rerun setup with the same destination to install voice support. After setup, captions and voice replay work offline. OpenVoice English replay requires an English Windows desktop speech voice such as David or Zira.

To build an optimized app, run these commands from `desktop`.

```powershell
npm run build
cargo build --locked --release --manifest-path src-tauri/Cargo.toml
py -3.12 setup_speech.py --dest src-tauri/target/release/speech
```

Run `src-tauri/target/release/relay.exe`. Keep the speech directory and base Python installation in place. For a different PC or location, run setup again at the destination. Development builds also look for `desktop/speech`.

## Pipeline

Rust captures shared-mode WASAPI audio with CPAL, downmixes to mono and resamples to 16 kHz. An isolated Python process receives tagged 40 ms PCM packets through a private pipe. Each channel has its own Silero voice detector, context, and phrase buffer. The worker waits for roughly 320 ms of silence to confirm a pause. During longer turns, the English mic checks for a complete clause after about 2.2 seconds, then every 2.6 seconds. Whisper checks after about 2.6 seconds, then every 3.6 seconds. If the first pass finds no complete clause, it retains the entire window. The unfinished audio and up to 1.6 seconds of context carry over to the next window. Relay matches words across the overlap to avoid repeating them. When using Lambda or SAM, the overlay shows the confirmed source text as soon as it goes to the translator. It clears the previous translation until the new result arrives. For the lowest latency on this PC, select **Qwen3-TTS** to run QuickMT directly.

- [Parakeet TDT 0.6B v2](https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8) recognizes the English microphone on CPU in an isolated [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) worker. The process receives audio over a local pipe and exits with the session. Rerun setup to enable this model on an existing installation.
- [Whisper Small](https://huggingface.co/Systran/faster-whisper-small) via [faster-whisper](https://github.com/SYSTRAN/faster-whisper) recognizes meeting playback and the Japanese microphone. It also handles English mic input if the Parakeet worker is unavailable.
- [QuickMT English to Japanese](https://huggingface.co/quickmt/quickmt-en-ja) and [QuickMT Japanese to English](https://huggingface.co/quickmt/quickmt-ja-en) by QuickMT, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), are used unmodified with SentencePiece and CTranslate2. Model files are downloaded separately and excluded from Git.
- [Qwen3-TTS 0.6B Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) with [ONNX Community graphs](https://huggingface.co/onnx-community/Qwen3-TTS-12Hz-0.6B-Base) uses the English or Japanese mic clip and its transcript as an in-memory prompt. It generates 24 kHz speech in the target language. Relay resamples the result to 16 kHz for Windows playback. This is inference without fine-tuning. On a supported GPU, live playback starts with a short buffer and continues while Qwen generates the rest of the phrase. The decoder keeps a rolling two-second window and outputs only new samples. Mic replay still waits for a complete clip. For continuous input, Relay divides long translations into shorter voice prompts and uses a faster timing example with the original speaker embedding. The speech queue holds up to ten pending translations. If it fills, further phrases are captioned only until space opens up.
- For OpenVoice, Japanese speech uses [pyopenjtalk-plus](https://github.com/tsukumijima/pyopenjtalk-plus) with the unmodified [Mei normal voice](https://github.com/tsukumijima/pyopenjtalk-plus/blob/master/pyopenjtalk/htsvoice/LICENSE_mei), released by the MMDAgent Project Team, © 2009–2013 Nagoya Institute of Technology, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). English speech uses Windows SAPI. Both supply the pronunciation for voice conversion.
- [OpenVoice V2](https://github.com/myshell-ai/OpenVoice) via [Moonbox’s ONNX export](https://huggingface.co/moonbox-dev/OpenVoiceV2-ONNX) converts that speech to match the microphone. Setup verifies the two FP16 graph files (about 66 MB). The CPU worker averages up to four recent microphone embeddings in memory. Meeting audio never enters the reference set. Speech runs on a separate thread, and Rust plays 16 kHz mono clips in order. Bounded queues skip phrases with a warning when speech falls behind.

## Test

From `desktop`, run `npm run build` before `cargo test --locked --manifest-path src-tauri/Cargo.toml` because Tauri embeds the frontend.

Run `speech\engine\Scripts\python.exe -B test_stream.py` from the same directory to check pauses, overlapping speech windows, voice prompt splitting and audio buffering without a microphone or model weights.

Optional device tests use `cargo test --manifest-path src-tauri/Cargo.toml TEST_NAME -- --ignored --nocapture`. The `enumerate_endpoints` test reports device counts, `playback_device` sends silence to the default output in both replay and live modes, and `check_hardware` opens both capture streams for two half-second runs.

The `translate_speech` integration test passes a short English speech sample through the native worker protocol with silence on the second channel. Set `RELAY_TEST_PCM` to a raw 16 kHz mono signed 16-bit little-endian PCM file. Optionally point `RELAY_TEST_MODELS` at a different speech directory. The test expects a nonempty transcript, Japanese characters, non-silent translated audio following the caption, and no captions from the silent channel.

The `qwen_replay` and `qwen_live` integration tests use the same input to check for translated text and non-silent speech. The live test checks that captions precede audio, waits for generation to finish and prints the audio chunk count.

The optional `translated_replay` test uses the same environment variables and an English sentence that fits in four seconds. It sends synthesized Japanese back through the worker to generate English speech, checks the two audio results, and verifies that silent input is rejected. It does not open the microphone or play sound.

Run `windows_cable` and `qwen_meeting` only **outside calls** with VB-CABLE installed. Both are ignored by default and send audio to the virtual mic. The first checks the tone sequence. The second uses the same models and PCM input as `qwen_live`, sends translated speech through the cable, then verifies incoming captioning without synthesized echo. These checks do not join a meeting.
