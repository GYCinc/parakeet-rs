use anyhow::{Context, Result, bail};
use clap::ValueEnum;
use parakeet_rs::{
    ExecutionConfig, ExecutionProvider, Nemotron, NemotronMode, ParakeetTDT, ParakeetUnified,
    ParakeetUnifiedHandle, Transcriber,
};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Default)]
pub enum EngineKind {
    /// Utterance-at-a-time Parakeet TDT (v3 / Ultra / Orukeet), auto EN+ES.
    #[default]
    Tdt,
    /// Cache-aware 560ms live streaming Nemotron 3.5 (40 langs, Tier-1 EN+ES).
    Nemotron,
    /// Offline + buffered streaming Parakeet/Nemotron Unified (25 langs).
    Unified,
    /// Built-in mock engine for UI/IPC/injector testing without model files.
    Mock,
}

impl std::fmt::Display for EngineKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EngineKind::Tdt => f.write_str("TDT"),
            EngineKind::Nemotron => f.write_str("Nemotron"),
            EngineKind::Unified => f.write_str("Unified"),
            EngineKind::Mock => f.write_str("Mock"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Default)]
pub enum BackendKind {
    /// ONNX Runtime on CPU (default: runs `parakeet-redux-onnx` MatMulNBits, INT8/INT4, and FP32 models).
    #[default]
    OrtCpu,
    /// Pure-Rust Burn Flex on CPU (FP32 .onnx exports, zero libonnxruntime.so needed).
    BurnCpu,
    /// Opt-in hardware Vulkan GPU via Burn/WGPU (FP32 .onnx exports; refuses llvmpipe/lavapipe).
    BurnWgpu,
}

pub enum AsrEngine {
    Tdt(ParakeetTDT),
    Nemotron {
        model: Nemotron,
    },
    Unified {
        model: ParakeetUnified,
        multilingual: bool,
    },
    Mock {
        lang: String,
        live_samples: usize,
        live_chunks_emitted: usize,
    },
}

impl AsrEngine {
    pub fn load(
        kind: EngineKind,
        backend: BackendKind,
        model_dir: Option<&Path>,
        lang: &str,
        threads: usize,
    ) -> Result<Self> {
        if threads == 0 {
            bail!("--threads must be >= 1");
        }
        if kind == EngineKind::Mock {
            return Ok(Self::Mock {
                lang: lang.to_string(),
                live_samples: 0,
                live_chunks_emitted: 0,
            });
        }

        let model_dir = model_dir.with_context(|| {
            format!("--model <DIR> is required when --engine is {}", kind)
        })?;
        if !model_dir.exists() {
            bail!(
                "Model directory does not exist: {}\nDownload Parakeet Redux with:\n  uvx --from huggingface-hub hf download eschmidbauer/parakeet-redux-onnx --local-dir {}",
                model_dir.display(),
                model_dir.display()
            );
        }

        if backend == BackendKind::BurnWgpu {
            crate::osd::verify_hardware_vulkan_gpu()?;
        }

        let exec_config = build_exec_config(backend, threads)?;

        match kind {
            EngineKind::Tdt => {
                let model = ParakeetTDT::from_pretrained(model_dir, Some(exec_config))
                    .map_err(|e| anyhow::anyhow!("Failed to load ParakeetTDT: {e}"))?;
                Ok(Self::Tdt(model))
            }
            EngineKind::Nemotron => {
                let mut model = Nemotron::from_pretrained(model_dir, Some(exec_config))
                    .map_err(|e| anyhow::anyhow!("Failed to load Nemotron: {e}"))?;
                if model.mode() == NemotronMode::Multilingual {
                    let mapped = map_nemotron_lang(lang);
                    model
                        .set_target_lang(mapped)
                        .map_err(|e| anyhow::anyhow!("Failed to set Nemotron language: {e}"))?;
                }
                Ok(Self::Nemotron { model })
            }
            EngineKind::Unified => {
                let handle = ParakeetUnifiedHandle::from_pretrained(model_dir, Some(exec_config))
                    .map_err(|e| anyhow::anyhow!("Failed to load ParakeetUnified: {e}"))?;
                let multilingual = handle.is_multilingual();
                let mut model = ParakeetUnified::from_shared(&handle)
                    .map_err(|e| anyhow::anyhow!("Failed to create Unified instance: {e}"))?;
                if multilingual {
                    let mapped = map_unified_lang(lang);
                    model
                        .set_target_lang(mapped)
                        .map_err(|e| anyhow::anyhow!("Failed to set Unified language: {e}"))?;
                }
                Ok(Self::Unified {
                    model,
                    multilingual,
                })
            }
            EngineKind::Mock => unreachable!(),
        }
    }

    pub fn set_lang(&mut self, lang: &str) -> Result<()> {
        match self {
            Self::Tdt(_) => Ok(()), // ParakeetTDT v3 auto-detects EN/ES.
            Self::Nemotron { model } => {
                if model.mode() == NemotronMode::Multilingual {
                    model
                        .set_target_lang(map_nemotron_lang(lang))
                        .map_err(|e| anyhow::anyhow!("{e}"))?;
                }
                Ok(())
            }
            Self::Unified {
                model,
                multilingual,
            } => {
                if *multilingual {
                    model
                        .set_target_lang(map_unified_lang(lang))
                        .map_err(|e| anyhow::anyhow!("{e}"))?;
                }
                Ok(())
            }
            Self::Mock { lang: current, .. } => {
                *current = lang.to_string();
                Ok(())
            }
        }
    }

    pub fn reset_live(&mut self) {
        match self {
            Self::Tdt(_) => {}
            Self::Nemotron { model } => model.reset(),
            Self::Unified { model, .. } => model.reset(),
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

    pub fn supports_true_streaming(&self) -> bool {
        matches!(
            self,
            Self::Nemotron { .. } | Self::Unified { .. } | Self::Mock { .. }
        )
    }

    /// Feed a live audio chunk (16 kHz mono f32). Returns newly emitted incremental text if any.
    pub fn feed_live(&mut self, samples: &[f32]) -> Result<String> {
        match self {
            Self::Tdt(_) => Ok(String::new()),
            Self::Nemotron { model } => model
                .transcribe_chunk(samples)
                .map_err(|e| anyhow::anyhow!("Nemotron chunk decode failed: {e}")),
            Self::Unified { model, .. } => model
                .transcribe_chunk(samples)
                .map_err(|e| anyhow::anyhow!("Unified chunk decode failed: {e}")),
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
    pub fn finish_live(&mut self, ptt_fallback_audio: Vec<f32>) -> Result<String> {
        match self {
            Self::Tdt(_) => self.transcribe_ptt(ptt_fallback_audio),
            Self::Nemotron { model } => {
                // Nemotron has no flush(), so feed one chunk of trailing silence to push out tail tokens.
                let pad = vec![0.0f32; model.chunk_samples()];
                let tail = model
                    .transcribe_chunk(&pad)
                    .map_err(|e| anyhow::anyhow!("Nemotron tail flush failed: {e}"))?;
                model.reset();
                Ok(tail)
            }
            Self::Unified { model, .. } => {
                let tail = model
                    .flush()
                    .map_err(|e| anyhow::anyhow!("Unified flush failed: {e}"))?;
                model.reset();
                Ok(tail)
            }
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
            Self::Tdt(model) => {
                let res = model
                    .transcribe_samples(audio, 16_000, 1, None)
                    .map_err(|e| anyhow::anyhow!("ParakeetTDT decode failed: {e}"))?;
                Ok(res.text.trim().to_string())
            }
            Self::Nemotron { model } => {
                let text = model
                    .transcribe_audio(&audio)
                    .map_err(|e| anyhow::anyhow!("Nemotron decode failed: {e}"))?;
                model.reset();
                Ok(text.trim().to_string())
            }
            Self::Unified { model, .. } => {
                let text = model
                    .transcribe_audio(audio, 16_000, 1)
                    .map_err(|e| anyhow::anyhow!("ParakeetUnified decode failed: {e}"))?;
                model.reset();
                Ok(text.trim().to_string())
            }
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

pub fn resolve_ort_dylib_candidates(exe_path: Option<&Path>, env_override: Option<&str>) -> Vec<PathBuf> {
    if let Some(path) = env_override {
        if !path.is_empty() {
            return vec![PathBuf::from(path)];
        }
    }
    let mut out = Vec::new();
    if let Some(dir) = exe_path.and_then(|p| p.parent()) {
        out.push(dir.join("libonnxruntime.so"));
    }
    out.push(PathBuf::from("libonnxruntime.so"));
    out
}

fn init_ort_environment() -> Result<parakeet_rs::ort::environment::Environment> {
    let env_override = std::env::var("ORT_DYLIB_PATH").ok();
    let exe_path = std::env::current_exe().ok();
    let candidates = resolve_ort_dylib_candidates(exe_path.as_deref(), env_override.as_deref());

    let selected = if candidates.len() > 1 && candidates[0].exists() {
        &candidates[0]
    } else {
        candidates.last().expect("at least one ORT dylib candidate")
    };

    let builder = parakeet_rs::ort::init_from(selected).map_err(|e| {
        anyhow::anyhow!(
            "Failed to load {} ({e}).\nPlace libonnxruntime.so next to cosmic-dict (RPATH $ORIGIN), install it in /usr/local/lib + ldconfig, set ORT_DYLIB_PATH, or use --backend burn-cpu.",
            selected.display()
        )
    })?;

    builder
        .with_name("cosmic-dict")
        .build()
        .map_err(|e| anyhow::anyhow!("Failed to initialize ONNX Runtime environment: {e}"))
}

fn build_exec_config(backend: BackendKind, threads: usize) -> Result<ExecutionConfig> {
    match backend {
        BackendKind::OrtCpu => {
            let env = init_ort_environment()?;
            Ok(ExecutionConfig::new()
                .with_environment(env)
                .with_execution_provider(ExecutionProvider::Cpu)
                .with_intra_threads(threads)
                .with_inter_threads(1))
        }
        BackendKind::BurnCpu => Ok(ExecutionConfig::new()
            .with_execution_provider(ExecutionProvider::BurnCpu)
            .with_intra_threads(threads)
            .with_inter_threads(1)),
        BackendKind::BurnWgpu => {
            Ok(ExecutionConfig::new().with_execution_provider(ExecutionProvider::BurnWgpu))
        }
    }
}

fn map_nemotron_lang(lang: &str) -> &str {
    match lang {
        "es" => "es-US",
        "en" => "en-US",
        other => other,
    }
}

fn map_unified_lang(lang: &str) -> &str {
    match lang {
        "es-US" | "es-MX" => "es",
        "en" => "en-US",
        other => other,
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
        let mut engine = AsrEngine::load(EngineKind::Mock, BackendKind::OrtCpu, None, "en-US", 4).unwrap();
        let text = engine.transcribe_ptt(vec![0.0; 16_000]).unwrap();
        assert!(text.contains("Hello from COSMIC"));

        engine.set_lang("es-US").unwrap();
        let es_text = engine.transcribe_ptt(vec![0.0; 8_000]).unwrap();
        assert!(es_text.contains("¡Hola desde COSMIC!"));
    }

    #[test]
    fn mock_live_emits_chunks_and_resets() {
        let mut engine = AsrEngine::load(EngineKind::Mock, BackendKind::OrtCpu, None, "auto", 4).unwrap();
        engine.reset_live();
        assert_eq!(engine.feed_live(&vec![0.0; 8_000]).unwrap(), "");
        let chunk = engine.feed_live(&vec![0.0; 8_000]).unwrap();
        assert!(!chunk.is_empty());
        let tail = engine.finish_live(Vec::new()).unwrap();
        assert_eq!(tail, "");

        // Short single chunk flushes on finish_live.
        assert_eq!(engine.feed_live(&vec![0.0; 3_200]).unwrap(), "");
        assert!(!engine.finish_live(Vec::new()).unwrap().is_empty());
    }

    #[test]
    fn language_mapping_normalizes_short_and_locale_codes() {
        assert_eq!(map_nemotron_lang("es"), "es-US");
        assert_eq!(map_nemotron_lang("en"), "en-US");
        assert_eq!(map_nemotron_lang("es-ES"), "es-ES");
        assert_eq!(map_unified_lang("es-US"), "es");
        assert_eq!(map_unified_lang("en"), "en-US");
        assert_eq!(map_unified_lang("auto"), "auto");
    }

    #[test]
    fn default_backend_is_ort_cpu() {
        assert_eq!(BackendKind::default(), BackendKind::OrtCpu);
    }

    #[test]
    fn zero_threads_fails_loudly() {
        let err = AsrEngine::load(EngineKind::Mock, BackendKind::OrtCpu, None, "auto", 0)
            .err()
            .expect("0 threads must fail loudly");
        assert!(err.to_string().contains("--threads must be >= 1"));
    }

    #[test]
    fn ort_dylib_candidates_respect_env_override_and_colocated_path() {
        let with_env = resolve_ort_dylib_candidates(
            Some(Path::new("/opt/bin/cosmic-dict")),
            Some("/custom/libonnxruntime.so"),
        );
        assert_eq!(with_env, vec![PathBuf::from("/custom/libonnxruntime.so")]);

        let without_env =
            resolve_ort_dylib_candidates(Some(Path::new("/opt/bin/cosmic-dict")), None);
        assert_eq!(
            without_env,
            vec![
                PathBuf::from("/opt/bin/libonnxruntime.so"),
                PathBuf::from("libonnxruntime.so"),
            ]
        );
    }

    #[test]
    fn missing_ort_dylib_returns_err_without_panicking() {
        let res = parakeet_rs::ort::init_from("/nonexistent/cosmic-dict/libonnxruntime.so");
        assert!(res.is_err(), "missing ORT dylib should return Err cleanly, not panic");
    }
}
