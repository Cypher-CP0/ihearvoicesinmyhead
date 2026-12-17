use cpal::{
    Device, ErrorKind, FromSample, SampleFormat, SizedSample, Stream, StreamConfig,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};
use serde::Serialize;
use std::{
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU32, Ordering},
    },
    time::Duration,
};

#[derive(Serialize)]
pub struct Endpoint {
    id: String,
    name: String,
    default: bool,
}

#[derive(Serialize)]
pub struct Devices {
    microphones: Vec<Endpoint>,
    outputs: Vec<Endpoint>,
}

fn list(devices: impl Iterator<Item = Device>, default: Option<Device>) -> Vec<Endpoint> {
    let default = default.and_then(|d| d.id().ok());
    devices
        .filter_map(|d| {
            let id = d.id().ok()?;
            Some(Endpoint {
                name: d.description().ok()?.name().to_owned(),
                default: Some(&id) == default.as_ref(),
                id: id.to_string(),
            })
        })
        .collect()
}

pub fn devices() -> Result<Devices, String> {
    let host = cpal::default_host();
    Ok(Devices {
        microphones: list(
            host.input_devices().map_err(|e| e.to_string())?,
            host.default_input_device(),
        ),
        outputs: list(
            host.output_devices().map_err(|e| e.to_string())?,
            host.default_output_device(),
        ),
    })
}

// The real-time callback only publishes a peak. No sample buffers cross into the UI.
#[derive(Default)]
struct Meter {
    peak: AtomicU32,
    error: OnceLock<String>,
}

impl Meter {
    fn feed<T: SizedSample>(&self, samples: &[T])
    where
        f32: FromSample<T>,
    {
        let peak = samples
            .iter()
            .fold(0.0_f32, |peak, sample| {
                peak.max(sample.to_sample::<f32>().abs())
            })
            .min(1.0);
        // Positive, finite floats sort in bit order. Preserve short peaks between UI polls.
        self.peak.fetch_max(peak.to_bits(), Ordering::Relaxed);
    }

    fn take_db(&self) -> Result<f32, String> {
        if let Some(message) = self.error.get() {
            return Err(message.clone());
        }
        let amplitude = f32::from_bits(self.peak.swap(0, Ordering::Relaxed));
        Ok(20.0 * amplitude.max(0.0001).log10())
    }
}

struct Channel {
    _stream: Stream,
    meter: Arc<Meter>,
}

fn open<T: SizedSample>(device: &Device, config: StreamConfig) -> Result<Channel, String>
where
    f32: FromSample<T>,
{
    let meter = Arc::new(Meter::default());
    let input = meter.clone();
    let errors = meter.clone();
    let stream = device
        .build_input_stream(
            config,
            move |data: &[T], _| input.feed(data),
            move |err| {
                if !matches!(err.kind(), ErrorKind::Xrun | ErrorKind::RealtimeDenied) {
                    let _ = errors.error.set(err.to_string());
                }
            },
            Some(Duration::from_secs(4)),
        )
        .map_err(|e| e.to_string())?;
    stream.play().map_err(|e| e.to_string())?;
    Ok(Channel {
        _stream: stream,
        meter,
    })
}

fn channel(device: Device, playback: bool) -> Result<Channel, String> {
    // Opening a render endpoint as an input requests shared WASAPI loopback.
    let config = if playback {
        device.default_output_config()
    } else {
        device.default_input_config()
    }
    .map_err(|e| e.to_string())?;
    match config.sample_format() {
        SampleFormat::F32 => open::<f32>(&device, config.into()),
        SampleFormat::I16 => open::<i16>(&device, config.into()),
        SampleFormat::I24 => open::<cpal::I24>(&device, config.into()),
        SampleFormat::I32 => open::<i32>(&device, config.into()),
        SampleFormat::U16 => open::<u16>(&device, config.into()),
        other => Err(format!(
            "Unsupported audio format {other}. Try another device."
        )),
    }
}

pub struct Check {
    mic: Channel,
    playback: Channel,
}

impl Check {
    pub fn start(mic_id: &str, output_id: &str) -> Result<Self, String> {
        let host = cpal::default_host();
        let find = |d: &Device, id: &str| d.id().is_ok_and(|v| v.to_string() == id);
        let mic = host
            .input_devices()
            .map_err(|e| e.to_string())?
            .find(|d| find(d, mic_id))
            .ok_or("Microphone unavailable. Refresh devices.")?;
        let output = host
            .output_devices()
            .map_err(|e| e.to_string())?
            .find(|d| find(d, output_id))
            .ok_or("Playback unavailable. Refresh devices.")?;
        // If either channel fails, Rust drops any stream that already opened.
        Ok(Self {
            mic: channel(mic, false).map_err(|e| format!("Microphone — {e}"))?,
            playback: channel(output, true).map_err(|e| format!("Playback — {e}"))?,
        })
    }

    pub fn levels(&self) -> Result<[f32; 2], String> {
        Ok([
            self.mic
                .meter
                .take_db()
                .map_err(|e| format!("Microphone — {e}"))?,
            self.playback
                .meter
                .take_db()
                .map_err(|e| format!("Playback — {e}"))?,
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a Windows audio session"]
    fn enumerate_endpoints() {
        let found = devices().expect("Windows audio endpoint discovery failed");
        println!(
            "Inputs: {}, outputs: {}",
            found.microphones.len(),
            found.outputs.len()
        );
        assert!(
            found
                .microphones
                .iter()
                .chain(&found.outputs)
                .all(|d| !d.id.is_empty() && !d.name.is_empty())
        );
    }

    #[test]
    #[ignore = "opens the default microphone and playback device for one second"]
    fn check_hardware() {
        let found = devices().unwrap();
        let mic = found
            .microphones
            .iter()
            .find(|d| d.default)
            .expect("No default microphone");
        let playback = found
            .outputs
            .iter()
            .find(|d| d.default)
            .expect("No default playback device");
        for _ in 0..2 {
            let session = Check::start(&mic.id, &playback.id).unwrap();
            std::thread::sleep(Duration::from_millis(500));
            assert!(
                session
                    .levels()
                    .unwrap()
                    .iter()
                    .all(|db| (-80.0..=0.0).contains(db))
            );
        }
    }

    #[test]
    fn independent_peaks_survive_until_read_and_then_decay_to_silence() {
        let mic = Meter::default();
        let playback = Meter::default();
        mic.feed(&[-16384_i16, 1024]);
        mic.feed(&[0.001_f32]);
        playback.feed(&[0.0_f32, -0.25]);
        assert!((mic.take_db().unwrap() + 6.02).abs() < 0.01);
        assert_eq!(mic.take_db().unwrap(), -80.0);
        assert!((playback.take_db().unwrap() + 12.04).abs() < 0.01);
    }

    #[test]
    fn clipped_and_invalid_samples_cannot_break_the_meter() {
        let meter = Meter::default();
        meter.feed(&[f32::NAN, -2.0, 0.0]);
        assert_eq!(meter.take_db().unwrap(), 0.0);
        meter.feed(&[32768_u16]);
        assert_eq!(meter.take_db().unwrap(), -80.0);
    }

    #[test]
    fn device_errors_override_stale_peaks() {
        let meter = Meter::default();
        meter.feed(&[1.0_f32]);
        meter.error.set("disconnected".into()).unwrap();
        assert_eq!(meter.take_db().unwrap_err(), "disconnected");
    }
}
