//! Windows worker process. Each session owns its child and private, bounded audio pipe.
use crate::pcm::{FRAME, Frame};
use crossbeam_channel::{Receiver, Sender, TryRecvError, bounded};
use serde::Deserialize;
use std::{
    io::{BufRead, BufReader, Write},
    os::windows::process::CommandExt,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant},
};

#[derive(Deserialize, Debug)]
#[serde(tag = "event", rename_all = "lowercase")]
pub enum Event {
    Ready,
    Recognized {
        source: usize,
        text: String,
    },
    Generating {
        active: bool,
    },
    Caption {
        source: usize,
        text: String,
        translation: String,
    },
    Replay(Replay),
    Voice {
        audio: Vec<i16>,
    },
    Warning {
        message: String,
    },
    Error {
        message: String,
    },
}

#[derive(Deserialize, Debug)]
pub struct Replay {
    pub text: String,
    pub translation: String,
    pub audio: Vec<i16>,
}

fn assets() -> Result<PathBuf, String> {
    let folder = std::env::current_exe()
        .map_err(|e| e.to_string())?
        .with_file_name("speech");
    if folder.join("engine").is_dir() {
        return Ok(folder);
    }
    #[cfg(debug_assertions)]
    {
        let dev = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("speech");
        if dev.is_dir() {
            return Ok(dev);
        }
    }
    Err("Speech files missing. Keep the speech folder beside Relay.exe.".into())
}

const STOPPED: &str =
    "The local speech engine stopped. Check the speech installation and restart subtitles.";
#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VoiceModel {
    Qwen,
    QwenAws,
    QwenSam,
    OpenVoice,
}

enum WorkerMode {
    Live,
    Captions,
    Replay(Vec<i16>),
}

pub struct Engine {
    process: Child,
    frames: Sender<(u8, Frame)>,
    events: Receiver<Event>,
}

impl Engine {
    pub fn start(
        japanese: bool,
        speak: bool,
        model: VoiceModel,
        stopped: impl Fn() -> bool,
    ) -> Result<Option<Self>, String> {
        let mode = if speak {
            WorkerMode::Live
        } else {
            WorkerMode::Captions
        };
        Self::launch(&assets()?, japanese, mode, model, stopped)
    }
    pub fn translate_clip(
        clip: Vec<i16>,
        japanese: bool,
        model: VoiceModel,
        stopped: impl Fn() -> bool,
    ) -> Result<Option<Replay>, String> {
        Self::replay(&assets()?, clip, japanese, model, stopped)
    }

    fn replay(
        folder: &Path,
        clip: Vec<i16>,
        japanese: bool,
        model: VoiceModel,
        stopped: impl Fn() -> bool,
    ) -> Result<Option<Replay>, String> {
        let Some(engine) =
            Self::launch(folder, japanese, WorkerMode::Replay(clip), model, &stopped)?
        else {
            return Ok(None);
        };
        let start = Instant::now();
        while !stopped() {
            if let Some(event) = engine.event()? {
                return match event {
                    Event::Replay(result) if !result.audio.is_empty() => Ok(Some(result)),
                    _ => Err("The speech engine returned no translated audio.".into()),
                };
            }
            if start.elapsed() > Duration::from_secs(180) {
                return Err("Translating the microphone test timed out.".into());
            }
            thread::sleep(Duration::from_millis(25));
        }
        Ok(None)
    }

    fn launch(
        folder: &Path,
        japanese: bool,
        mode: WorkerMode,
        model: VoiceModel,
        stopped: impl Fn() -> bool,
    ) -> Result<Option<Self>, String> {
        // Keep the worker embedded without hitting the Windows command line limit.
        // Only the fixed-length bundled source precedes the raw audio stream.
        let source = concat!(
            "PARAKEET_WORKER = r\"\"\"\n",
            include_str!("../../parakeet_worker.py"),
            "\n\"\"\"\n",
            include_str!("../../live_cuda.py"),
            "\n",
            include_str!("../../qwen_voice.py"),
            "\n",
            include_str!("../../quickmt.py"),
            "\n",
            include_str!("../../aws_client.py"),
            "\n",
            include_str!("../../engine.py")
        );
        let mut process = Command::new(folder.join(r"engine\Scripts\python.exe"))
            .args(["-I", "-B", "-u", "-c"])
            .arg(format!(
                "import sys; exec(sys.stdin.buffer.read({}))",
                source.len()
            ))
            .arg(folder)
            .arg(if japanese { "ja" } else { "en" })
            .arg(match &mode {
                WorkerMode::Replay(_) => "replay",
                WorkerMode::Live => "live",
                WorkerMode::Captions => "captions",
            })
            .arg(match model {
                VoiceModel::Qwen | VoiceModel::QwenAws | VoiceModel::QwenSam => "qwen",
                VoiceModel::OpenVoice => "openvoice",
            })
            .arg(match model {
                VoiceModel::QwenSam => "sam",
                VoiceModel::QwenAws if !matches!(mode, WorkerMode::Replay(_)) => "aws",
                _ => "local",
            })
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .creation_flags(0x08000000) // CREATE_NO_WINDOW
            .spawn()
            .map_err(|e| {
                format!("Cannot open the local speech engine. Run setup_speech.py. {e}")
            })?;
        let mut input = process.stdin.take().unwrap();
        let output = process.stdout.take().unwrap();
        let (frames, audio) = bounded::<(u8, Frame)>(60);
        let (tx, events) = bounded(32);
        let engine = Self {
            process,
            frames,
            events,
        };
        thread::spawn(move || {
            if input.write_all(source.as_bytes()).is_err() {
                return;
            }
            if let WorkerMode::Replay(clip) = mode {
                // Closing stdin ends the single utterance, including any final word.
                let bytes: Vec<_> = clip.into_iter().flat_map(i16::to_le_bytes).collect();
                let _ = input.write_all(&bytes);
                return;
            }
            let mut bytes = [0u8; 1 + FRAME * 2];
            while let Ok((tag, frame)) = audio.recv() {
                bytes[0] = tag;
                for (out, sample) in bytes[1..].chunks_exact_mut(2).zip(frame) {
                    out.copy_from_slice(&sample.to_le_bytes());
                }
                if input.write_all(&bytes).is_err() {
                    break;
                }
            }
        });
        thread::spawn(move || {
            for line in BufReader::new(output).lines().map_while(Result::ok) {
                let Ok(event) = serde_json::from_str::<Event>(&line) else {
                    break;
                };
                if tx.send(event).is_err() {
                    break;
                }
            }
        });
        let start = Instant::now();
        while !stopped() {
            if let Some(event) = engine.event()? {
                return match event {
                    Event::Ready => Ok(Some(engine)),
                    _ => Err("Unexpected response from the speech engine.".into()),
                };
            }
            if start.elapsed() > Duration::from_secs(180) {
                return Err("Speech model loading timed out.".into());
            }
            thread::sleep(Duration::from_millis(25));
        }
        Ok(None)
    }
    pub fn submit(&self, source: usize, frame: Frame) -> Result<(), String> {
        self.frames
            .try_send((source as u8, frame))
            .map_err(|_| "Audio stream blocked. Restart live subtitles.".into())
    }
    pub fn event(&self) -> Result<Option<Event>, String> {
        match self.events.try_recv() {
            Ok(Event::Error { message }) => Err(message),
            Ok(event) => Ok(Some(event)),
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => Err(STOPPED.into()),
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // Also interrupts a slow inference or startup so Stop never waits for a phrase.
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires local models, an English desktop voice and English PCM"]
    fn translated_replay() {
        let root = std::env::var_os("RELAY_TEST_MODELS")
            .map(PathBuf::from)
            .unwrap_or_else(|| assets().unwrap());
        let raw = std::fs::read(std::env::var("RELAY_TEST_PCM").unwrap()).unwrap();
        let mut clip: Vec<_> = raw
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();
        clip.resize(4 * crate::pcm::RATE as usize, 0);
        let ja = Engine::replay(&root, clip.clone(), false, VoiceModel::OpenVoice, || false)
            .unwrap()
            .unwrap();
        assert_ne!(ja.audio, clip);
        assert!(
            ja.translation
                .chars()
                .any(|c| matches!(c,'ぁ'..='ヿ'|'一'..='鿿'))
        );
        assert!(ja.audio.iter().any(|s| s.unsigned_abs() > 100));
        let en = Engine::replay(&root, ja.audio, true, VoiceModel::OpenVoice, || false)
            .unwrap()
            .unwrap();
        assert!(en.text.chars().any(|c| matches!(c,'ぁ'..='ヿ'|'一'..='鿿')));
        assert!(en.translation.chars().any(|c| c.is_ascii_alphabetic()));
        assert!(en.audio.iter().any(|s| s.unsigned_abs() > 100));
        let silence = Engine::replay(&root, vec![0; 64000], false, VoiceModel::OpenVoice, || {
            false
        })
        .unwrap_err();
        assert!(silence.contains("No speech detected"));
    }

    #[test]
    #[ignore = "requires Qwen3-TTS and a short English mic sample"]
    fn qwen_replay() {
        check_qwen_replay(VoiceModel::Qwen);
    }

    fn check_qwen_replay(model: VoiceModel) {
        let root = std::env::var_os("RELAY_TEST_MODELS")
            .map(PathBuf::from)
            .unwrap_or_else(|| assets().unwrap());
        let raw = std::fs::read(std::env::var("RELAY_TEST_PCM").unwrap()).unwrap();
        let mut clip: Vec<_> = raw
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();
        clip.resize(4 * crate::pcm::RATE as usize, 0);
        let result = Engine::replay(&root, clip.clone(), false, model, || false)
            .unwrap()
            .unwrap();
        assert!(!result.text.is_empty());
        assert!(
            result
                .translation
                .chars()
                .any(|c| matches!(c, 'ぁ'..='ヿ'|'一'..='鿿'))
        );
        assert_ne!(result.audio, clip);
        assert!(result.audio.iter().any(|s| s.unsigned_abs() > 100));
    }

    #[test]
    #[ignore = "requires installed models and an English 16 kHz PCM speech clip"]
    fn translate_speech() {
        check_live(VoiceModel::OpenVoice, false);
    }

    #[test]
    #[ignore = "requires installed Qwen models and an English 16 kHz PCM speech clip"]
    fn qwen_live() {
        check_live(VoiceModel::Qwen, false);
    }

    #[test]
    #[ignore = "requires SAM local on port 3001, Qwen models and an English PCM clip"]
    fn sam_live() {
        check_live(VoiceModel::QwenSam, false);
    }

    #[test]
    #[ignore = "requires SAM local on port 3001, Qwen models and an English PCM clip"]
    fn sam_replay() {
        check_qwen_replay(VoiceModel::QwenSam);
    }

    #[test]
    #[ignore = "sends translated test speech to VB-CABLE, run only outside calls"]
    fn qwen_meeting() {
        check_live(VoiceModel::Qwen, true);
    }

    fn check_live(model: VoiceModel, meeting: bool) {
        use crate::{audio, meeting::standard};
        let root = std::env::var_os("RELAY_TEST_MODELS")
            .map(PathBuf::from)
            .unwrap_or_else(|| assets().unwrap());
        let engine = Engine::launch(&root, false, WorkerMode::Live, model, || false)
            .unwrap()
            .unwrap();
        let raw = std::fs::read(std::env::var("RELAY_TEST_PCM").unwrap()).unwrap();
        let mut samples = vec![0; 8000];
        samples.extend(
            raw.chunks_exact(2)
                .map(|b| i16::from_le_bytes([b[0], b[1]])),
        );
        samples.extend([0; 16000]);
        for block in samples.chunks_exact(FRAME) {
            engine.submit(0, block.try_into().unwrap()).unwrap();
            engine.submit(1, [0; FRAME]).unwrap();
            thread::sleep(Duration::from_millis(16));
        }
        let start = Instant::now();
        let mut results = vec![];
        let mut cable = None;
        let mut returned = Vec::new();
        let mut sent = Vec::new();
        let mut chunks = 0;
        let mut audible = false;
        let mut complete = false;
        let mut recognized = None;
        while start.elapsed() < Duration::from_secs(90) {
            let event = engine.event().unwrap();
            if let Some(Event::Voice { ref audio }) = event {
                assert!(!results.is_empty(), "Speech arrived before the caption");
                assert!(!audio.is_empty());
                audible |= audio.iter().any(|s| s.unsigned_abs() > 100);
                if meeting {
                    let (_, player) = cable.get_or_insert_with(|| {
                        let devices = audio::devices().unwrap();
                        let send = devices
                            .outputs
                            .iter()
                            .find(|d| standard(&d.name, true))
                            .unwrap();
                        let receive = devices
                            .microphones
                            .iter()
                            .find(|d| standard(&d.name, false))
                            .unwrap();
                        crate::meeting::validate(&devices, &send.id, &receive.id).unwrap();
                        let input = audio::device(&receive.id, false).unwrap();
                        let output = audio::device(&send.id, true).unwrap();
                        (
                            audio::channel(&input, false, Default::default(), true).unwrap(),
                            audio::LivePlayer::open(&output, Default::default()).unwrap(),
                        )
                    });
                    sent.extend_from_slice(audio);
                    assert!(player.enqueue(audio.clone()));
                }
                chunks += 1;
            }
            if let Some((input, _)) = &cable {
                returned.extend(input.frames.try_iter());
            }
            if let Some(Event::Generating { active: false }) = event {
                complete = true;
                break;
            }
            if let Some(Event::Warning { ref message }) = event {
                panic!("{message}");
            }
            if let Some(Event::Recognized { source, ref text }) = event {
                assert_eq!(source, 0);
                recognized = Some(text.clone());
            }
            if let Some(Event::Caption {
                source,
                text,
                translation,
            }) = event
            {
                assert_eq!(source, 0);
                assert!(!text.is_empty());
                if matches!(model, VoiceModel::QwenSam) {
                    assert_eq!(recognized.take().as_ref(), Some(&text));
                }
                assert!(
                    translation
                        .chars()
                        .any(|c| matches!(c,'ぁ'..='ヿ'|'一'..='鿿'))
                );
                results.push((text, translation));
            }
            thread::sleep(Duration::from_millis(30));
        }
        assert!(!results.is_empty(), "No translations returned");
        assert!(
            complete && audible,
            "Missing or incomplete translated audio"
        );
        if matches!(model, VoiceModel::OpenVoice) {
            assert_eq!(chunks, 1, "Duplicate voice output");
        }
        println!("Received {chunks} audio chunk(s)");
        if let Some((input, player)) = cable {
            let deadline = Instant::now() + Duration::from_secs(20);
            while player.playing() {
                assert!(Instant::now() < deadline);
                returned.push(input.frames.recv_timeout(Duration::from_secs(2)).unwrap());
            }
            for _ in 0..10 {
                returned.push(input.frames.recv_timeout(Duration::from_secs(2)).unwrap());
            }
            drop(input);
            drop(player);
            // Compare the source and return using the same recognizer. Windows
            // resampling and device delays can change the start and end padding.
            let mut direct = vec![0i16; FRAME * 8];
            direct.extend(sent);
            direct.extend([0i16; FRAME * 20]);
            for frame in direct.chunks_exact(FRAME) {
                engine.submit(1, frame.try_into().unwrap()).unwrap();
                thread::sleep(Duration::from_millis(20));
            }
            let comparison = Instant::now();
            loop {
                assert!(comparison.elapsed() < Duration::from_secs(6));
                match engine.event().unwrap() {
                    Some(Event::Caption {
                        source: 1,
                        text,
                        translation,
                    }) => {
                        println!("Before cable {text} → {translation}");
                        break;
                    }
                    Some(Event::Generating { active: true } | Event::Voice { .. }) => {
                        panic!("Echo from incoming audio")
                    }
                    _ => thread::sleep(Duration::from_millis(20)),
                }
            }
            // Treat the returned audio as a remote speaker. It must be
            // captioned in English without generating an echo into the call.
            returned.extend([[0; FRAME]; 20]);
            for frame in returned {
                engine.submit(1, frame).unwrap();
                thread::sleep(Duration::from_millis(20));
            }
            let start = Instant::now();
            let mut received = false;
            while start.elapsed() < Duration::from_secs(8) {
                match engine.event().unwrap() {
                    Some(Event::Caption {
                        source: 1,
                        text,
                        translation,
                    }) => {
                        println!("Virtual mic transcript {text} → {translation}");
                        assert!(text.chars().any(|c| matches!(c,'ぁ'..='ヿ'|'一'..='鿿')));
                        assert!(translation.chars().any(|c| c.is_ascii_alphabetic()));
                        received = true;
                    }
                    Some(Event::Generating { active: true } | Event::Voice { .. }) => {
                        panic!("Echo from incoming audio")
                    }
                    _ => {}
                }
                if received && start.elapsed() > Duration::from_secs(2) {
                    break;
                }
                thread::sleep(Duration::from_millis(20));
            }
            assert!(
                received,
                "No translated speech returned by the virtual cable"
            );
        }
    }
}
