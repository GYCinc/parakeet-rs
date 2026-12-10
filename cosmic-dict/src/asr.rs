use anyhow::{Context, Result, bail};
use clap::ValueEnum;
use std::path::Path;

use crate::parakeet_c::ParakeetRedux;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Default)]
pub enum EngineKind {
    /// In-process `parakeet-redux-c` on CPU (`mmap` packed weights + `pk_stream` VAD pause-cut).
    #[default]
    #[value(name = "parakeet", alias = "parakeet-redux-c", alias = "tdt")]
    Parakeet,
    /// Built-in mock engine for UI/IPC/injector testing without model files.
    Mock,
}

impl std::fmt::Display for EngineKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EngineKind::Parakeet => f.write_str("Parakeet"),
            EngineKind::Mock => f.write_str("Mock"),
        }
    }
}

pub enum AsrEngine {
    Parakeet(ParakeetRedux),
    Mock {
        lang: String,
        live_samples: usize,
        live_chunks_emitted: usize,
    },
}

impl AsrEngine {
    pub fn load(
        kind: EngineKind,
        model_dir: Option<&Path>,
        lang: &str,
        threads: usize,
    ) -> Result<Self> {
        if threads == 0 {
            bail!("--threads must be >= 1");
        }
        match kind {
            EngineKind::Mock => Ok(Self::Mock {
                lang: lang.to_string(),
                live_samples: 0,
                live_chunks_emitted: 0,
            }),
            EngineKind::Parakeet => {
                let model_dir = model_dir.with_context(|| {
                    format!("--model <DIR> is required when --engine is {}", kind)
                })?;
                let engine = ParakeetRedux::load(model_dir, threads)?;
                Ok(Self::Parakeet(engine))
            }
        }
    }

    pub fn set_lang(&mut self, lang: &str) -> Result<()> {
        match self {
            // Parakeet Redux (parakeet-tdt-0.6b-v3) auto-detects EN/ES and 25 languages.
            Self::Parakeet(_) => Ok(()),
            Self::Mock { lang: current, .. } => {
                *current = lang.to_string();
                Ok(())
            }
        }
    }

    pub fn reset_live(&mut self) {
        match self {
            Self::Parakeet(engine) => engine.reset_stream(),
            Self::Mock {
                live_samples,
                live_chunks_emitted,
                ..
            } => {
                *live_samples = 0;
                *live_chunks_emitted = 0;
            }
        }
    }

    /// Feed a live audio chunk (16 kHz mono f32). Returns newly emitted incremental text if any.
    pub fn feed_live(&mut self, samples: &[f32]) -> Result<String> {
        match self {
            Self::Parakeet(engine) => engine.feed_stream(samples),
            Self::Mock {
                lang,
                live_samples,
                live_chunks_emitted,
            } => {
                *live_samples += samples.len();
                let threshold = (*live_chunks_emitted + 1) * 16_000;
                if *live_samples >= threshold {
                    *live_chunks_emitted += 1;
                    let text = mock_live_phrase(lang, *live_chunks_emitted);
                    Ok(text.to_string())
                } else {
                    Ok(String::new())
                }
            }
        }
    }

    /// Flush remaining buffered live audio and reset streaming state.
    pub fn finish_live(&mut self) -> Result<String> {
        match self {
            Self::Parakeet(engine) => engine.finish_stream(),
            Self::Mock {
                lang,
                live_samples,
                live_chunks_emitted,
            } => {
                let out = if *live_chunks_emitted == 0 && *live_samples > 0 {
                    mock_live_phrase(lang, 1).to_string()
                } else {
                    String::new()
                };
                *live_samples = 0;
                *live_chunks_emitted = 0;
                Ok(out)
            }
        }
    }

    /// Transcribe a complete utterance (16 kHz mono f32).
    pub fn transcribe_ptt(&mut self, audio: Vec<f32>) -> Result<String> {
        if audio.is_empty() {
            return Ok(String::new());
        }
        match self {
            Self::Parakeet(engine) => engine.transcribe(&audio),
            Self::Mock { lang, .. } => {
                let secs = audio.len() as f32 / 16_000.0;
                let text = if lang.starts_with("es") {
                    format!("¡Hola desde COSMIC! ({secs:.1}s)")
                } else if lang == "auto" {
                    format!("Hello COSMIC — ¡hola mundo! ({secs:.1}s)")
                } else {
                    format!("Hello from COSMIC dictation! ({secs:.1}s)")
                };
                Ok(text)
            }
        }
    }
}

fn mock_live_phrase(lang: &str, chunk_idx: usize) -> &'static str {
    if lang.starts_with("es") {
        if chunk_idx % 2 == 1 {
            "¡Hola desde "
        } else {
            "COSMIC! "
        }
    } else if chunk_idx % 2 == 1 {
        "Hello from "
    } else {
        "COSMIC! "
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mock_ptt_emits_english_and_spanish() {
        let mut engine = AsrEngine::load(EngineKind::Mock, None, "en-US", 4).unwrap();
        let text = engine.transcribe_ptt(vec![0.0; 16_000]).unwrap();
        assert!(text.contains("Hello from COSMIC"));

        engine.set_lang("es-US").unwrap();
        let es_text = engine.transcribe_ptt(vec![0.0; 8_000]).unwrap();
        assert!(es_text.contains("¡Hola desde COSMIC!"));
    }

    #[test]
    fn mock_live_emits_chunks_and_resets() {
        let mut engine = AsrEngine::load(EngineKind::Mock, None, "auto", 4).unwrap();
        engine.reset_live();
        assert_eq!(engine.feed_live(&vec![0.0; 8_000]).unwrap(), "");
        let chunk = engine.feed_live(&vec![0.0; 8_000]).unwrap();
        assert!(!chunk.is_empty());
        let tail = engine.finish_live().unwrap();
        assert_eq!(tail, "");

        // Short single chunk flushes on finish_live.
        assert_eq!(engine.feed_live(&vec![0.0; 3_200]).unwrap(), "");
        assert!(!engine.finish_live().unwrap().is_empty());
    }

    #[test]
    fn default_engine_is_parakeet() {
        assert_eq!(EngineKind::default(), EngineKind::Parakeet);
    }

    #[test]
    fn zero_threads_fails_loudly() {
        let err = AsrEngine::load(EngineKind::Mock, None, "auto", 0)
            .err()
            .expect("0 threads must fail loudly");
        assert!(err.to_string().contains("--threads must be >= 1"));
    }

    #[test]
    fn parakeet_engine_without_model_dir_fails_loudly() {
        let err = AsrEngine::load(EngineKind::Parakeet, None, "auto", 2)
            .err()
            .expect("missing model dir must fail loudly");
        assert!(err.to_string().contains("--model <DIR> is required"));
    }
}
