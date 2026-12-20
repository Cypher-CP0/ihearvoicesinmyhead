use cpal::{
    Device, ErrorKind, FromSample, SampleFormat, SizedSample, Stream, StreamConfig,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};
use serde::Serialize;
use std::{
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU32, AtomicUsize, Ordering},
    },
    time::Duration,
};

#[derive(Serialize)]
pub struct Endpoint {
    pub id: String,
    pub name: String,
    pub cable: bool,
    standard: bool,
    pub default: bool,
}

#[derive(Serialize)]
pub struct Devices {
    pub microphones: Vec<Endpoint>,
    pub outputs: Vec<Endpoint>,
}

fn list(
    devices: impl Iterator<Item = Device>,
    default: Option<Device>,
    playback: bool,
) -> Vec<Endpoint> {
    let default = default.and_then(|d| d.id().ok());
    devices
        .filter_map(|d| {
            let id = d.id().ok()?;
            let name = d.description().ok()?.name().to_owned();
            Some(Endpoint {
                cable: crate::meeting::is_cable(&name),
                standard: crate::meeting::standard(&name, playback),
                name,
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
            false,
        ),
        outputs: list(
            host.output_devices().map_err(|e| e.to_string())?,
            host.default_output_device(),
            true,
        ),
    })
}

// The webview receives levels and text. PCM stays in the local audio pipeline.
#[derive(Default)]
pub struct Meter {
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

    pub fn take_db(&self) -> Result<f32, String> {
        if let Some(message) = self.error.get() {
            return Err(message.clone());
        }
        let amplitude = f32::from_bits(self.peak.swap(0, Ordering::Relaxed));
        Ok(20.0 * amplitude.max(0.0001).log10())
    }
}

use crate::pcm::{Frame, Framer, RATE};
use crossbeam_channel::{Receiver, Sender, bounded};

pub struct Channel {
    _stream: Stream,
    pub frames: Receiver<Frame>,
}

fn open<T: SizedSample>(
    device: &Device,
    config: StreamConfig,
    meter: Arc<Meter>,
    send: Option<Sender<Frame>>,
) -> Result<Stream, String>
where
    f32: FromSample<T>,
{
    let errors = meter.clone();
    let mut framer = send.map(|tx| Framer::new(config.channels, config.sample_rate, tx));
    let stream = device
        .build_input_stream(
            config,
            move |data: &[T], _| {
                meter.feed(data);
                if let Some(f) = &mut framer
                    && let Err(msg) = f.push(data)
                {
                    let _ = meter.error.set(msg.to_owned());
                }
            },
            move |err| report(&errors, err),
            Some(Duration::from_secs(4)),
        )
        .map_err(|e| e.to_string())?;
    stream.play().map_err(|e| e.to_string())?;
    Ok(stream)
}

fn report(meter: &Meter, err: cpal::Error) {
    if !matches!(err.kind(), ErrorKind::Xrun | ErrorKind::RealtimeDenied) {
        let _ = meter.error.set(err.to_string());
    }
}

pub fn device(id: &str, playback: bool) -> Result<Device, String> {
    cpal::default_host()
        .devices()
        .map_err(|e| e.to_string())?
        .find(|d| {
            d.id().is_ok_and(|v| v.to_string() == id)
                && if playback {
                    d.supports_output()
                } else {
                    d.supports_input()
                }
        })
        .ok_or_else(|| "Device disconnected. Refresh the device list.".into())
}

pub fn channel(
    device: &Device,
    playback: bool,
    meter: Arc<Meter>,
    capture: bool,
) -> Result<Channel, String> {
    // Opening a render endpoint as an input requests shared WASAPI loopback.
    let config = if playback {
        device.default_output_config()
    } else {
        device.default_input_config()
    }
    .map_err(|e| e.to_string())?;
    let (tx, rx) = bounded(38);
    let send = capture.then_some(tx);
    let stream = match config.sample_format() {
        SampleFormat::F32 => open::<f32>(device, config.into(), meter, send),
        SampleFormat::I16 => open::<i16>(device, config.into(), meter, send),
        SampleFormat::I24 => open::<cpal::I24>(device, config.into(), meter, send),
        SampleFormat::I32 => open::<i32>(device, config.into(), meter, send),
        SampleFormat::U16 => open::<u16>(device, config.into(), meter, send),
        other => Err(format!(
            "Unsupported audio format {other}. Try another device."
        )),
    }?;
    Ok(Channel {
        _stream: stream,
        frames: rx,
    })
}

// Use shared-mode output conversion. Repeat each mono sample on both stereo channels.
fn render(samples: &[i16], position: &mut usize, output: &mut [f32], channels: usize) {
    for frame in output.chunks_mut(channels) {
        let sample = samples.get(*position).copied().unwrap_or(0);
        frame.fill(sample as f32 / 32768.0);
        *position += 1;
    }
}

fn playback_config(device: &Device) -> Result<StreamConfig, String> {
    let channels = device
        .default_output_config()
        .map_err(|e| e.to_string())?
        .channels()
        .min(2);
    Ok(StreamConfig {
        channels,
        sample_rate: RATE,
        buffer_size: cpal::BufferSize::Default,
    })
}

// Keep a single output stream alive between phrases. The callback never waits for inference.
pub struct LivePlayer {
    _stream: Stream,
    queue: Sender<Vec<i16>>,
    pending: Arc<AtomicUsize>,
}

fn fill_live(
    mut out: &mut [f32],
    channels: usize,
    items: &Receiver<Vec<i16>>,
    count: &AtomicUsize,
    current: &mut Vec<i16>,
    position: &mut usize,
) {
    // A callback can cross a chunk boundary. Fill the remainder immediately.
    while !out.is_empty() {
        if current.is_empty() {
            let Ok(next) = items.try_recv() else {
                out.fill(0.0);
                break;
            };
            *current = next;
            *position = 0;
        }
        let n = out.len().min((current.len() - *position) * channels);
        render(current, position, &mut out[..n], channels);
        out = &mut out[n..];
        if *position >= current.len() {
            current.clear();
            count.fetch_sub(1, Ordering::Release);
        }
    }
}

impl LivePlayer {
    pub fn open(device: &Device, errors: Arc<Meter>) -> Result<Self, String> {
        let config = playback_config(device)?;
        let channels = config.channels as usize;
        let (queue, items) = bounded::<Vec<i16>>(10);
        let pending = Arc::new(AtomicUsize::new(0));
        let count = pending.clone();
        let mut current = Vec::new();
        let mut position = 0;
        let stream = device
            .build_output_stream(
                config,
                move |out: &mut [f32], _| {
                    fill_live(out, channels, &items, &count, &mut current, &mut position);
                },
                move |err| report(&errors, err),
                Some(Duration::from_secs(4)),
            )
            .map_err(|e| e.to_string())?;
        stream.play().map_err(|e| e.to_string())?;
        Ok(Self {
            _stream: stream,
            queue,
            pending,
        })
    }

    pub fn enqueue(&self, audio: Vec<i16>) -> bool {
        if audio.is_empty() {
            return false;
        }
        self.pending.fetch_add(1, Ordering::Release);
        if self.queue.try_send(audio).is_err() {
            self.pending.fetch_sub(1, Ordering::Release);
            return false;
        }
        true
    }

    pub fn playing(&self) -> bool {
        self.pending.load(Ordering::Acquire) != 0
    }
}

pub fn play(
    device: &Device,
    samples: Vec<i16>,
    meter: Arc<Meter>,
) -> Result<(Stream, Receiver<()>), String> {
    let errors = meter.clone();
    let mut position = 0;
    let mut done = false;
    let (tx, rx) = bounded(1);
    let config = playback_config(device)?;
    let channels = config.channels;
    let stream = device
        .build_output_stream(
            config,
            move |out: &mut [f32], _| {
                render(&samples, &mut position, out, channels as usize);
                meter.feed(out);
                // Leave a short silent tail so the last render buffer has time to play.
                if !done && position >= samples.len() + RATE as usize / 5 {
                    done = true;
                    let _ = tx.try_send(());
                }
            },
            move |err| report(&errors, err),
            Some(Duration::from_secs(4)),
        )
        .map_err(|e| e.to_string())?;
    stream.play().map_err(|e| e.to_string())?;
    Ok((stream, rx))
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
            let meters = [Arc::new(Meter::default()), Arc::new(Meter::default())];
            let _input = channel(
                &device(&mic.id, false).unwrap(),
                false,
                meters[0].clone(),
                true,
            )
            .unwrap();
            let _output = channel(
                &device(&playback.id, true).unwrap(),
                true,
                meters[1].clone(),
                true,
            )
            .unwrap();
            std::thread::sleep(Duration::from_millis(500));
            for m in meters {
                assert!((-80.0..=0.0).contains(&m.take_db().unwrap()))
            }
        }
    }

    #[test]
    fn replay_uses_both_channels_and_ends_in_silence() {
        let mut pos = 0;
        let mut buf = [0_f32; 6];
        render(&[16384, -8192], &mut pos, &mut buf, 2);
        assert_eq!(buf, [0.5, 0.5, -0.25, -0.25, 0.0, 0.0]);
    }

    #[test]
    #[ignore = "opens default playback with silent PCM"]
    fn playback_device() {
        let device = cpal::default_host().default_output_device().unwrap();
        let meter = Arc::new(Meter::default());
        let (_stream, done) = play(&device, vec![0; 1600], meter.clone()).unwrap();
        done.recv_timeout(Duration::from_secs(4)).unwrap();
        meter.take_db().unwrap();
        drop(_stream);
        let device = cpal::default_host().default_output_device().unwrap();
        let live = LivePlayer::open(&device, meter).unwrap();
        assert!(!live.enqueue(vec![]));
        assert!(live.enqueue(vec![0; 3200]));
        assert!(live.enqueue(vec![0; 1600]));
        assert!(live.playing());
        let start = std::time::Instant::now();
        while live.playing() {
            assert!(start.elapsed() < Duration::from_secs(4));
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    #[test]
    fn consecutive_chunks_have_no_silent_seam() {
        let (tx, rx) = bounded(2);
        tx.send(vec![16384; 2]).unwrap();
        tx.send(vec![-8192; 2]).unwrap();
        let count = AtomicUsize::new(2);
        let mut pcm = [0.0; 10];
        fill_live(&mut pcm, 2, &rx, &count, &mut vec![], &mut 0);
        assert_eq!(
            pcm,
            [0.5, 0.5, 0.5, 0.5, -0.25, -0.25, -0.25, -0.25, 0.0, 0.0]
        );
        assert_eq!(count.load(Ordering::Acquire), 0);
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
