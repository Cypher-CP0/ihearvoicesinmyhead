use crate::{
    audio::{self, Meter},
    meeting,
    pcm::{FRAME, RATE},
    speech::{Engine, Event, VoiceModel},
};
use serde::{Deserialize, Serialize};
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

fn needs_silence(microphone: bool, idle: Duration) -> bool {
    // Bluetooth can deliver several 40 ms packets together. Inserting
    // silence between those bursts splits words and lengthens the input.
    // Quiet WASAPI loopback, however, can stop sending packets entirely.
    idle >= Duration::from_millis(if microphone { 160 } else { 55 })
}

#[derive(Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Captions,
    Translated,
    Original,
    Cable,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum VoiceRoute {
    Preview,
    Meeting { device: String, microphone: String },
    Output { device: String },
    Off,
}

impl VoiceRoute {
    fn destination<'a>(&'a self, meeting: &'a str) -> Result<Option<&'a str>, String> {
        match self {
            Self::Preview => Ok(Some(meeting)),
            Self::Output { device } | Self::Meeting { device, .. }
                if device == meeting || device.is_empty() =>
            {
                Err("Choose a voice output separate from meeting playback.".into())
            }
            Self::Output { device } | Self::Meeting { device, .. } => Ok(Some(device)),
            Self::Off => Ok(None),
        }
    }
}

#[derive(Clone, Serialize)]
pub struct Status {
    pub phase: &'static str,
    levels: [f32; 2],
    cable_db: Option<f32>,
    sam_local: bool,
    captions: [String; 2],
    translations: [String; 2],
    japanese: bool,
    seconds: u32,
    speaking: bool,
    generating: bool,
    warning: Option<String>,
    error: Option<String>,
}

struct Shared {
    stop: AtomicBool,
    meters: [Arc<Meter>; 2],
    cable_meter: Arc<Meter>,
    status: Mutex<Status>,
}

impl Shared {
    fn stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }
    fn phase(&self, name: &'static str) {
        self.status.lock().unwrap().phase = name;
    }

    fn run(
        &self,
        mic: String,
        output: String,
        mode: Mode,
        japanese: bool,
        voice: VoiceRoute,
        model: VoiceModel,
    ) -> Result<(), String> {
        if mode == Mode::Cable {
            let VoiceRoute::Meeting { device, microphone } = &voice else {
                return Err("Select the meeting route before checking the cable.".into());
            };
            return meeting::check(device, microphone, || self.stopped());
        }
        let devices = audio::devices()?;
        if devices.microphones.iter().any(|d| d.id == mic && d.cable)
            || devices.outputs.iter().any(|d| d.id == output && d.cable)
        {
            return Err("Select a physical microphone and headphones for local audio.".into());
        }
        if let VoiceRoute::Meeting { device, microphone } = &voice {
            meeting::validate(&devices, device, microphone)?;
        }
        let captions = mode == Mode::Captions;
        let destination = if captions {
            voice.destination(&output)?
        } else {
            None
        };
        let engine = if captions {
            Engine::start(japanese, destination.is_some(), model, || self.stopped())?
        } else {
            None
        };
        if self.stopped() {
            return Ok(());
        }
        let input = audio::device(&mic, false)?;
        let output = audio::device(&output, true)?;
        let local = audio::channel(&input, false, self.meters[0].clone(), true)
            .map_err(|e| format!("Microphone — {e}"))?;
        if let Some(engine) = engine {
            let other = audio::channel(&output, true, self.meters[1].clone(), true)
                .map_err(|e| format!("Playback — {e}"))?;
            // Measure the signal available to the call. Never send the return
            // channel into transcription, voice matching or local playback.
            let _monitor = if let VoiceRoute::Meeting { microphone, .. } = &voice {
                Some(
                    audio::channel(
                        &audio::device(microphone, false)?,
                        false,
                        self.cable_meter.clone(),
                        false,
                    )
                    .map_err(|e| format!("Cannot monitor CABLE Output. {e}"))?,
                )
            } else {
                None
            };
            let player = destination
                .map(|id| {
                    let device = audio::device(id, true)?;
                    audio::LivePlayer::open(&device, self.meters[1].clone())
                        .map_err(|e| format!("Voice output — {e}"))
                })
                .transpose()?;
            let preview = matches!(voice, VoiceRoute::Preview);
            let mut suppress_until = Instant::now();
            let mut speaking = false;
            self.phase("listening");
            let mut last = [Instant::now(); 2];
            let mut last_text = [Instant::now(); 2];
            while !self.stopped() {
                let playing = player.as_ref().is_some_and(audio::LivePlayer::playing);
                if speaking != playing {
                    speaking = playing;
                    self.status.lock().unwrap().speaking = playing;
                }
                if preview && playing {
                    // Drain headphone loopback but send silence during local monitoring.
                    // Leave the physical mic live and allow for Bluetooth's render delay.
                    suppress_until = Instant::now() + Duration::from_millis(400);
                }
                for (i, channel) in [&local, &other].iter().enumerate() {
                    let frame = match channel.frames.try_recv() {
                        Ok(frame) => frame,
                        Err(_) if needs_silence(i == 0, last[i].elapsed()) => [0; FRAME],
                        Err(_) => continue,
                    };
                    last[i] = Instant::now();
                    let muted = i == 1 && Instant::now() < suppress_until;
                    engine.submit(i, if muted { [0; FRAME] } else { frame })?;
                }
                while let Some(event) = engine.event()? {
                    match event {
                        Event::Recognized { source, text } if source < 2 => {
                            let mut state = self.status.lock().unwrap();
                            state.captions[source] = text;
                            state.translations[source].clear();
                            last_text[source] = Instant::now();
                        }
                        Event::Caption {
                            source,
                            text,
                            translation,
                        } if source < 2 => {
                            let mut state = self.status.lock().unwrap();
                            state.captions[source] = text;
                            state.translations[source] = translation;
                            last_text[source] = Instant::now();
                        }
                        Event::Generating { active } => {
                            self.status.lock().unwrap().generating = active;
                        }
                        Event::Voice { audio } => {
                            if let Some(player) = &player {
                                let accepted = player.enqueue(audio);
                                self.status.lock().unwrap().warning = (!accepted)
                                    .then(|| "Voice output busy. Skipped one phrase.".into());
                            }
                        }
                        Event::Warning { message } => {
                            self.status.lock().unwrap().warning = Some(message);
                        }
                        _ => {}
                    }
                }
                for (index, time) in last_text.iter_mut().enumerate() {
                    if time.elapsed() > Duration::from_secs(14) {
                        let mut state = self.status.lock().unwrap();
                        if index == 0 && (state.generating || state.speaking) {
                            *time = Instant::now();
                            continue;
                        }
                        state.captions[index].clear();
                        state.translations[index].clear();
                        *time = Instant::now();
                    }
                }
                thread::sleep(Duration::from_millis(4));
            }
            return Ok(());
        }

        let mut samples = Vec::with_capacity(4 * RATE as usize);
        self.phase("recording");
        let start = Instant::now();
        while samples.len() < 4 * RATE as usize {
            if self.stopped() {
                return Ok(());
            }
            if start.elapsed() > Duration::from_secs(7) {
                return Err("No microphone data. Check Windows microphone permissions.".into());
            }
            if let Ok(frame) = local.frames.recv_timeout(Duration::from_millis(40)) {
                samples.extend_from_slice(&frame);
                self.status.lock().unwrap().seconds = 4 - (samples.len() as u32 / RATE);
            }
        }
        drop(local);
        if self.stopped() {
            return Ok(());
        }
        if samples.iter().all(|s| s.unsigned_abs() < 32) {
            return Err("The microphone was silent. Check mute and try again.".into());
        }
        if mode == Mode::Translated {
            self.phase("translating");
            let Some(replay) = Engine::translate_clip(samples, japanese, model, || self.stopped())?
            else {
                return Ok(());
            };
            samples = replay.audio;
            let mut status = self.status.lock().unwrap();
            status.captions[0] = replay.text;
            status.translations[0] = replay.translation;
        }
        if self.stopped() {
            return Ok(());
        }
        let peak = samples.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
        // Limit gain on quiet inputs and leave headroom for headphones.
        let gain = (19000.0 / peak as f32).min(5.0);
        for s in &mut samples {
            *s = (*s as f32 * gain) as i16;
        }
        let timeout = Duration::from_secs_f64(samples.len() as f64 / RATE as f64 + 3.0);
        let (_stream, done) = audio::play(&output, samples, self.meters[1].clone())
            .map_err(|e| format!("Could not play the microphone test. {e}"))?;
        self.phase("playing");
        let start = Instant::now();
        while !self.stopped() {
            if done.recv_timeout(Duration::from_millis(40)).is_ok() {
                break;
            }
            if start.elapsed() > timeout {
                return Err("Playback stalled. Try another output device.".into());
            }
        }
        Ok(())
    }
}

pub struct Session {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl Session {
    pub fn start(
        mic: String,
        output: String,
        mode: Mode,
        japanese: bool,
        voice: VoiceRoute,
        model: VoiceModel,
    ) -> Result<Self, String> {
        let shared = Arc::new(Shared {
            stop: AtomicBool::new(false),
            meters: Default::default(),
            cable_meter: Default::default(),
            status: Mutex::new(Status {
                phase: "loading",
                levels: [-80.0; 2],
                cable_db: matches!(voice, VoiceRoute::Meeting { .. }).then_some(-80.0),
                sam_local: matches!(model, VoiceModel::QwenSam),
                captions: Default::default(),
                translations: Default::default(),
                japanese,
                seconds: 4,
                speaking: false,
                generating: false,
                warning: None,
                error: None,
            }),
        });
        let worker = shared.clone();
        let task = thread::Builder::new()
            .name("audio-session".into())
            .spawn(move || {
                let result = worker.run(mic, output, mode, japanese, voice, model);
                let mut status = worker.status.lock().unwrap();
                status.error = result.err();
                status.phase = "finished";
            })
            .map_err(|e| e.to_string())?;
        Ok(Self {
            shared,
            thread: Some(task),
        })
    }

    pub fn snapshot(&self) -> Result<Status, String> {
        let finished = self.thread.as_ref().is_some_and(|t| t.is_finished());
        let mut current = self
            .shared
            .status
            .lock()
            .map_err(|_| "Audio session interrupted.")?
            .clone();
        if let Some(e) = current.error {
            return Err(e);
        }
        if current.phase != "finished" && finished {
            return Err("Audio session stopped unexpectedly.".into());
        }
        for (i, meter) in self.shared.meters.iter().enumerate() {
            current.levels[i] = meter.take_db()?;
        }
        if current.cable_db.is_some() {
            current.cable_db = Some(self.shared.cable_meter.take_db()?);
        }
        Ok(current)
    }

    pub fn captions(&self) -> Result<Status, String> {
        self.shared
            .status
            .lock()
            .map(|s| s.clone())
            .map_err(|_| "Audio session interrupted.".into())
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        if let Some(task) = self.thread.take() {
            let _ = task.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn microphone_jitter_does_not_pad_continuous_speech() {
        assert!(!needs_silence(true, Duration::from_millis(90)));
        assert!(needs_silence(false, Duration::from_millis(90)));
        assert!(needs_silence(true, Duration::from_millis(160)));
    }

    #[test]
    fn voice_destination_never_falls_back_to_headphones() {
        assert_eq!(
            VoiceRoute::Preview.destination("phones").unwrap(),
            Some("phones")
        );
        assert_eq!(VoiceRoute::Off.destination("phones").unwrap(), None);
        let cable = VoiceRoute::Output {
            device: "cable".into(),
        };
        assert_eq!(cable.destination("phones").unwrap(), Some("cable"));
        assert!(cable.destination("cable").is_err());
        let meeting = VoiceRoute::Meeting {
            device: "send".into(),
            microphone: "receive".into(),
        };
        assert_eq!(meeting.destination("phones").unwrap(), Some("send"));
        assert!(meeting.destination("send").is_err());
    }
}
