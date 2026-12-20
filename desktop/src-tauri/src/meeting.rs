//! Verify the Windows recording endpoint the call uses, without opening a physical mic.
use crate::{
    audio::{self, Meter},
    pcm::{Frame, RATE},
};
use std::{
    f32::consts::TAU,
    sync::Arc,
    time::{Duration, Instant},
};

pub fn is_cable(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("vb-audio virtual cable")
        || matches!(
            base(name).as_str(),
            "cable input" | "cable output" | "cable in 16ch" | "cable in 16 ch"
        )
}

fn base(name: &str) -> String {
    name.split('(')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase()
}

pub fn standard(name: &str, playback: bool) -> bool {
    base(name)
        == if playback {
            "cable input"
        } else {
            "cable output"
        }
}

pub fn validate(devices: &audio::Devices, send: &str, receive: &str) -> Result<(), String> {
    if devices.outputs.iter().any(|d| d.default && d.cable) {
        return Err(
            "Choose headphones as the Windows default output and refresh before using the cable."
                .into(),
        );
    }
    if devices
        .outputs
        .iter()
        .any(|d| d.id == send && standard(&d.name, true))
        && devices
            .microphones
            .iter()
            .any(|d| d.id == receive && standard(&d.name, false))
        && send != receive
    {
        Ok(())
    } else {
        Err("VB-CABLE changed or disconnected. Refresh the devices and check the cable.".into())
    }
}

const LOW: f32 = 500.0;
const HIGH: f32 = 1000.0;

fn tones() -> Vec<i16> {
    [LOW, HIGH]
        .into_iter()
        .flat_map(|hz| {
            let size = RATE / 4;
            (0..size).map(move |i| {
                let fade = (i.min(size - i - 1) as f32 / 160.0).min(1.0);
                (fade * 3000.0 * (TAU * hz * i as f32 / RATE as f32).sin()) as i16
            })
        })
        .collect()
}

// Check energy at the expected frequency, independent of volume and phase.
fn matches_tone(samples: &Frame, hz: f32) -> bool {
    let (mut x, mut y, mut energy) = (0.0, 0.0, 0.0);
    for (i, &sample) in samples.iter().enumerate() {
        let v = sample as f32;
        let (s, c) = (TAU * hz * i as f32 / RATE as f32).sin_cos();
        x += s * v;
        y += c * v;
        energy += v * v;
    }
    let n = samples.len() as f32;
    energy > n * 32.0 * 32.0 && 2.0 * (x * x + y * y) > 0.75 * n * energy
}

#[derive(Default)]
struct Probe {
    low: usize,
    high: usize,
}

impl Probe {
    fn feed(&mut self, samples: &Frame) -> bool {
        if self.low < 2 {
            self.low = if matches_tone(samples, LOW) {
                self.low + 1
            } else {
                0
            };
        } else {
            self.high = if matches_tone(samples, HIGH) {
                self.high + 1
            } else {
                0
            };
        }
        self.high >= 2
    }
}

pub fn check(send: &str, receive: &str, stopped: impl Fn() -> bool) -> Result<(), String> {
    validate(&audio::devices()?, send, receive)?;
    let meter = Arc::new(Meter::default());
    let capture = audio::channel(&audio::device(receive, false)?, false, meter.clone(), true)?;
    let player = audio::LivePlayer::open(&audio::device(send, true)?, meter.clone())?;
    if !player.enqueue(tones()) {
        return Err("Unable to play the cable test.".into());
    }
    let mut probe = Probe::default();
    let start = Instant::now();
    while !stopped() && start.elapsed() < Duration::from_secs(3) {
        meter.take_db()?;
        if let Ok(frame) = capture.frames.recv_timeout(Duration::from_millis(50))
            && probe.feed(&frame)
        {
            return Ok(());
        }
    }
    Err("No test signal at CABLE Output. Check both cable volumes and restart Windows after installation.".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pcm::FRAME;

    #[test]
    fn prefer_standard_pair_and_exclude_multichannel_from_headphones() {
        assert!(standard("CABLE Input (VB-Audio Virtual Cable)", true));
        assert!(standard("CABLE Output (VB-Audio Virtual Cable)", false));
        assert!(!standard("CABLE Output", true));
        assert!(is_cable("CABLE In 16ch (VB-Audio Virtual Cable)"));
        assert!(!standard("CABLE In 16ch (VB-Audio Virtual Cable)", true));
        assert!(!is_cable("Headphones (USB Audio)"));
    }

    #[test]
    fn probe_rejects_silence_and_wrong_order() {
        let detected = |samples: &[i16]| {
            let mut probe = Probe::default();
            samples
                .chunks_exact(FRAME)
                .any(|frame| probe.feed(frame.try_into().unwrap()))
        };
        assert!(!detected(&[0; FRAME * 12]));
        let mut samples = tones();
        assert!(detected(&samples));
        samples.reverse();
        assert!(!detected(&samples));
    }

    #[test]
    #[ignore = "sends a short test signal through an installed VB-CABLE pair"]
    fn windows_cable() {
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
        check(&send.id, &receive.id, || false).unwrap();
    }
}
