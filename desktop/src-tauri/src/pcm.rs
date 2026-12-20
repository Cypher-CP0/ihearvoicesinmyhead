use cpal::{FromSample, SizedSample};
use crossbeam_channel::{Sender, TrySendError};

pub const RATE: u32 = 16000;
pub const FRAME: usize = 640;
pub type Frame = [i16; FRAME];

// Carry fractional time across callbacks. Each 16 kHz sample is the weighted
// mean over its time interval, even for 44.1 kHz input and multichannel devices.
pub struct Framer {
    channels: usize,
    rate: u32,
    remaining: u32,
    sum: f32,
    buf: Frame,
    used: usize,
    sender: Sender<Frame>,
}

impl Framer {
    pub fn new(channels: u16, rate: u32, sender: Sender<Frame>) -> Self {
        Self {
            channels: channels as usize,
            rate,
            remaining: rate,
            sum: 0.0,
            buf: [0; FRAME],
            used: 0,
            sender,
        }
    }
    pub fn push<T: SizedSample>(&mut self, data: &[T]) -> Result<(), &'static str>
    where
        f32: FromSample<T>,
    {
        for sample in data.chunks_exact(self.channels) {
            let mono =
                sample.iter().map(|x| x.to_sample::<f32>()).sum::<f32>() / self.channels as f32;
            let mut duration = RATE;
            while duration > 0 {
                let n = self.remaining.min(duration);
                self.sum += mono * n as f32;
                self.remaining -= n;
                duration -= n;
                if self.remaining == 0 {
                    self.buf[self.used] = (self.sum / self.rate as f32 * 32768.0).round() as i16;
                    self.sum = 0.0;
                    self.remaining = self.rate;
                    self.used += 1;
                    if self.used == FRAME {
                        self.used = 0;
                        match self.sender.try_send(self.buf) {
                            Err(TrySendError::Full(_)) => {
                                return Err("Audio processing fell behind. Restart the session.");
                            }
                            Err(TrySendError::Disconnected(_)) => return Ok(()),
                            Ok(()) => {}
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resampling_preserves_duration_and_downmixes_across_callbacks() {
        for rate in [8000, 16000, 44100, 48000, 96000] {
            let (tx, rx) = crossbeam_channel::bounded(RATE as usize / FRAME);
            let mut f = Framer::new(2, rate, tx);
            for packet in [0.75_f32, -0.25].repeat(rate as usize).chunks(286) {
                f.push(packet).unwrap()
            }
            assert_eq!(rx.len(), RATE as usize / FRAME);
            for frame in rx.try_iter() {
                assert!(frame.iter().all(|&s| s == 8192))
            }
        }
    }
    #[test]
    fn slow_consumer_cannot_block_capture() {
        let (tx, _rx) = crossbeam_channel::bounded(1);
        let mut f = Framer::new(1, RATE, tx);
        assert!(f.push(&[0_i16; FRAME * 2]).is_err());
    }
}
