use anyhow::{Context, Result};
use std::io::{BufRead, BufReader, Read};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread::{self, JoinHandle};

/// 20 ms chunks at 16 kHz mono f32 (320 samples = 1280 bytes) for ultra-responsive animation.
const FRAME_SAMPLES: usize = 320;
const SAMPLE_RATE_HZ: f32 = 16_000.0;

#[derive(Debug, Clone)]
pub struct AudioFrame {
    pub samples: Vec<f32>,
    pub rms: f32,
    pub bands: [f32; 3],
}

/// Captures 16 kHz mono f32 audio via PipeWire (`pw-record`) only while recording.
pub struct AudioCapture {
    child: Option<Child>,
    reader_thread: Option<JoinHandle<()>>,
    stderr_thread: Option<JoinHandle<()>>,
}

/// Fail loudly at startup if `pw-record` cannot be executed.
pub fn verify_available() -> Result<()> {
    let output = Command::new("pw-record")
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .context("`pw-record` is not installed or not in PATH (PipeWire audio capture required)")?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        anyhow::bail!("`pw-record --version` failed ({}): {}", output.status, stderr.trim());
    }
    Ok(())
}

impl AudioCapture {
    pub fn start() -> Result<(Self, Receiver<AudioFrame>)> {
        let mut child = Command::new("pw-record")
            .args([
                "--rate=16000",
                "--channels=1",
                "--format=f32",
                "--container=raw",
                "-P",
                "{ application.name = \"COSMIC Dictation\", media.name = \"Voice Dictation\" }",
                "-",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("Failed to spawn `pw-record` (is PipeWire installed?)")?;

        let stdout = child
            .stdout
            .take()
            .context("pw-record did not provide stdout")?;
        let stderr = child
            .stderr
            .take()
            .context("pw-record did not provide stderr")?;
        let (tx, rx) = mpsc::channel();

        let reader_thread = thread::Builder::new()
            .name("pw-audio-reader".into())
            .spawn(move || {
                read_pcm_loop(stdout, tx);
            })
            .context("Failed to spawn PipeWire reader thread")?;

        let stderr_thread = thread::Builder::new()
            .name("pw-audio-stderr".into())
            .spawn(move || {
                read_stderr_loop(stderr);
            })
            .context("Failed to spawn PipeWire stderr thread")?;

        Ok((
            Self {
                child: Some(child),
                reader_thread: Some(reader_thread),
                stderr_thread: Some(stderr_thread),
            },
            rx,
        ))
    }

    pub fn stop(mut self) {
        self.shutdown();
    }

    fn shutdown(&mut self) {
        if let Some(mut child) = self.child.take() {
            if let Err(e) = child.kill() {
                eprintln!("cosmic-dict: warning: pw-record kill failed: {e}");
            }
            if let Err(e) = child.wait() {
                eprintln!("cosmic-dict: warning: pw-record wait failed: {e}");
            }
        }
        if let Some(handle) = self.reader_thread.take() {
            if handle.join().is_err() {
                eprintln!("cosmic-dict: warning: pw-audio-reader thread panicked");
            }
        }
        if let Some(handle) = self.stderr_thread.take() {
            if handle.join().is_err() {
                eprintln!("cosmic-dict: warning: pw-audio-stderr thread panicked");
            }
        }
    }
}

impl Drop for AudioCapture {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Zero-allocation 3-band voice energy analyzer using two 1-pole IIR lowpass filters
/// (low < ~300 Hz, mid ~300..2200 Hz, high > ~2200 Hz).
pub struct BandAnalyzer {
    lp_low: f32,
    lp_mid: f32,
    alpha_low: f32,
    alpha_mid: f32,
}

impl BandAnalyzer {
    pub fn new(sample_rate: f32) -> Self {
        let alpha_for = |cutoff_hz: f32| -> f32 {
            let dt = 1.0 / sample_rate;
            let rc = 1.0 / (2.0 * std::f32::consts::PI * cutoff_hz);
            dt / (rc + dt)
        };
        Self {
            lp_low: 0.0,
            lp_mid: 0.0,
            alpha_low: alpha_for(300.0),
            alpha_mid: alpha_for(2200.0),
        }
    }

    pub fn analyze(&mut self, samples: &[f32]) -> (f32, [f32; 3]) {
        if samples.is_empty() {
            return (0.0, [0.0; 3]);
        }
        let mut sum_total = 0.0f32;
        let mut sum_low = 0.0f32;
        let mut sum_mid = 0.0f32;
        let mut sum_high = 0.0f32;

        for &x in samples {
            self.lp_low += self.alpha_low * (x - self.lp_low);
            self.lp_mid += self.alpha_mid * (x - self.lp_mid);

            let low = self.lp_low;
            let mid = self.lp_mid - self.lp_low;
            let high = x - self.lp_mid;

            sum_total += x * x;
            sum_low += low * low;
            sum_mid += mid * mid;
            sum_high += high * high;
        }

        let inv_n = 1.0 / samples.len() as f32;
        let rms = ((sum_total * inv_n).sqrt() * 4.5).clamp(0.0, 1.0);
        let b_low = ((sum_low * inv_n).sqrt() * 5.2).clamp(0.0, 1.0);
        let b_mid = ((sum_mid * inv_n).sqrt() * 6.0).clamp(0.0, 1.0);
        let b_high = ((sum_high * inv_n).sqrt() * 8.5).clamp(0.0, 1.0);
        (rms, [b_low, b_mid, b_high])
    }
}

fn read_pcm_loop<R: Read>(mut reader: R, tx: mpsc::Sender<AudioFrame>) {
    let chunk_bytes = FRAME_SAMPLES * std::mem::size_of::<f32>();
    let mut buf = vec![0u8; chunk_bytes];
    let mut leftover = Vec::with_capacity(4);
    let mut analyzer = BandAnalyzer::new(SAMPLE_RATE_HZ);

    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                leftover.extend_from_slice(&buf[..n]);
                let usable = (leftover.len() / 4) * 4;
                if usable == 0 {
                    continue;
                }
                let samples = pcm_bytes_to_f32(&leftover[..usable]);
                leftover.drain(..usable);
                let (rms, bands) = analyzer.analyze(&samples);
                if tx.send(AudioFrame { samples, rms, bands }).is_err() {
                    break;
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
}

fn read_stderr_loop<R: Read>(reader: R) {
    let mut buf_reader = BufReader::new(reader);
    let mut line = String::new();
    loop {
        line.clear();
        match buf_reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {
                let trimmed = line.trim();
                if !trimmed.is_empty() {
                    eprintln!("cosmic-dict: pw-record: {trimmed}");
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => {
                eprintln!("cosmic-dict: warning: pw-record stderr read failed: {e}");
                break;
            }
        }
    }
}

/// Convert raw little-endian f32 PCM bytes into sample floats. Trailing incomplete bytes (<4) are ignored.
pub fn pcm_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[cfg(test)]
impl AudioCapture {
    pub fn dummy() -> Self {
        Self {
            child: None,
            reader_thread: None,
            stderr_thread: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compute_rms(samples: &[f32]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let sum_sq: f32 = samples.iter().map(|&s| s * s).sum();
        let rms = (sum_sq / samples.len() as f32).sqrt();
        (rms * 4.5).clamp(0.0, 1.0)
    }

    #[test]
    fn pcm_decoding_handles_complete_and_partial_bytes() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&0.5f32.to_le_bytes());
        bytes.extend_from_slice(&(-0.25f32).to_le_bytes());
        bytes.extend_from_slice(&[0xAA, 0xBB]);

        let samples = pcm_bytes_to_f32(&bytes);
        assert_eq!(samples.len(), 2);
        assert!((samples[0] - 0.5).abs() < 1e-6);
        assert!((samples[1] + 0.25).abs() < 1e-6);
    }

    #[test]
    fn rms_handles_silence_and_signal() {
        assert_eq!(compute_rms(&[]), 0.0);
        assert_eq!(compute_rms(&[0.0; 160]), 0.0);

        let level = compute_rms(&[0.1; 160]);
        assert!((level - 0.45).abs() < 1e-5);

        let loud = compute_rms(&[1.0; 160]);
        assert_eq!(loud, 1.0);
    }

    #[test]
    fn band_analyzer_separates_low_and_high_frequencies() {
        let sine = |freq_hz: f32, len: usize| -> Vec<f32> {
            (0..len)
                .map(|i| {
                    let t = i as f32 / SAMPLE_RATE_HZ;
                    0.25 * (2.0 * std::f32::consts::PI * freq_hz * t).sin()
                })
                .collect()
        };

        let mut low_analyzer = BandAnalyzer::new(SAMPLE_RATE_HZ);
        let low_sig = sine(120.0, 1600);
        let (low_rms, low_bands) = low_analyzer.analyze(&low_sig);
        assert!(low_rms > 0.5);
        assert!(
            low_bands[0] > low_bands[2],
            "expected low band ({}) > high band ({}) for 120 Hz",
            low_bands[0],
            low_bands[2]
        );

        let mut high_analyzer = BandAnalyzer::new(SAMPLE_RATE_HZ);
        let high_sig = sine(5000.0, 1600);
        let (high_rms, high_bands) = high_analyzer.analyze(&high_sig);
        assert!(high_rms > 0.5);
        assert!(
            high_bands[2] > high_bands[0],
            "expected high band ({}) > low band ({}) for 5000 Hz",
            high_bands[2],
            high_bands[0]
        );
    }
}
