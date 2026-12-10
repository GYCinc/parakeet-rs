//! Static C FFI bindings and safe Rust wrapper for `parakeet-redux-c` (`pk.h`).
//!
//! Runs strictly in-process on CPU, `mmap`-ing pre-packed `.pkw` weights alongside
//! `parakeet-redux.bin` and driving `pk_stream` VAD pause-cut for live dictation.

use anyhow::{Context as _, Result, bail};
use std::ffi::{CStr, CString, c_int};
use std::fs::File;
use std::io::Read;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

/// Minimum 16 kHz mono samples required for log-mel features (`PK_MIN_FEATURE_SAMPLES` in `segment.h`).
pub const MIN_FEATURE_SAMPLES: usize = 320;
/// Encoder window length in seconds matching `PK_SEGMENT_SECONDS` and the packed `.pkw` cache.
pub const DEFAULT_WINDOW_SECONDS: f64 = 30.0;
/// Trailing silence duration (seconds) after speech that triggers a `pk_stream` VAD pause-cut.
pub const DEFAULT_PAUSE_SECONDS: f64 = 0.8;

const BIN_FILENAME: &str = "parakeet-redux.bin";
const PACKED_FILENAME: &str = "parakeet-redux.pkw";

mod ffi {
    #![allow(non_camel_case_types)]

    use std::ffi::{c_char, c_double, c_int};

    pub const PK_TS_NONE: c_int = 0;

    #[repr(C)]
    pub struct pk_word {
        pub word: *mut c_char,
        pub start: c_double,
        pub end: c_double,
    }

    #[repr(C)]
    pub struct pk_segment {
        pub text: *mut c_char,
        pub start: c_double,
        pub end: c_double,
        pub words: *mut pk_word,
        pub n_words: c_int,
    }

    #[repr(C)]
    pub struct pk_result {
        pub text: *mut c_char,
        pub duration: c_double,
        pub segments: *mut pk_segment,
        pub n_segments: c_int,
        pub start: c_double,
    }

    #[repr(C)]
    pub struct pk_model {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct pk_context {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct pk_stream {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct pk_options {
        pub fast: c_int,
        pub max_window_seconds: c_double,
        pub lock_in_memory: c_int,
        pub load_threads: c_int,
        pub packed_path: *const c_char,
    }

    unsafe extern "C" {
        pub fn pk_model_load(path: *const c_char, options: *const pk_options) -> *mut pk_model;
        pub fn pk_model_is_mapped(m: *const pk_model) -> c_int;
        pub fn pk_model_free(m: *mut pk_model);
        pub fn pk_model_backend(m: *const pk_model) -> *const c_char;
        pub fn pk_model_weight_bytes(m: *const pk_model) -> usize;

        pub fn pk_error_message() -> *const c_char;

        pub fn pk_context_new(threads: c_int) -> *mut pk_context;
        pub fn pk_context_free(c: *mut pk_context);

        pub fn pk_transcribe(
            c: *mut pk_context,
            m: *const pk_model,
            pcm: *const f32,
            n: c_int,
            timestamps: c_int,
        ) -> *mut pk_result;
        pub fn pk_result_free(r: *mut pk_result);

        pub fn pk_stream_new(
            c: *mut pk_context,
            m: *const pk_model,
            timestamps: c_int,
            window_seconds: c_double,
        ) -> *mut pk_stream;
        pub fn pk_stream_feed(s: *mut pk_stream, pcm: *const f32, n: c_int) -> c_int;
        pub fn pk_stream_finish(s: *mut pk_stream) -> c_int;
        pub fn pk_stream_set_pause(s: *mut pk_stream, seconds: c_double);
        pub fn pk_stream_take(s: *mut pk_stream) -> *mut pk_result;
        pub fn pk_stream_free(s: *mut pk_stream);
    }
}

/// Validated paths for `parakeet-redux.bin` and its `mmap`-able `parakeet-redux.pkw` cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelFiles {
    pub bin_path: PathBuf,
    pub packed_path: PathBuf,
}

fn check_readable_file(path: &Path, label: &str) -> Result<()> {
    let mut file = File::open(path)
        .with_context(|| format!("missing or unreadable {label}: {}", path.display()))?;
    let meta = file
        .metadata()
        .with_context(|| format!("failed to stat {label}: {}", path.display()))?;
    if !meta.is_file() {
        bail!("{label} is not a regular file: {}", path.display());
    }
    if meta.len() == 0 {
        bail!("{label} is empty: {}", path.display());
    }
    let mut probe = [0u8; 8];
    let n = file
        .read(&mut probe)
        .with_context(|| format!("failed reading {label}: {}", path.display()))?;
    if n == 0 {
        bail!("{label} returned EOF on header probe: {}", path.display());
    }
    Ok(())
}

/// Fail loudly if the model directory, `parakeet-redux.bin`, or `parakeet-redux.pkw` is
/// missing, not a regular file, empty, or unreadable.
pub fn resolve_and_validate_model_dir(model_dir: &Path) -> Result<ModelFiles> {
    let meta = std::fs::metadata(model_dir)
        .with_context(|| format!("model directory missing or unreadable: {}", model_dir.display()))?;
    if !meta.is_dir() {
        bail!("model path is not a directory: {}", model_dir.display());
    }

    let bin_path = model_dir.join(BIN_FILENAME);
    let packed_path = model_dir.join(PACKED_FILENAME);
    check_readable_file(&bin_path, BIN_FILENAME)?;
    check_readable_file(&packed_path, PACKED_FILENAME)?;

    Ok(ModelFiles {
        bin_path,
        packed_path,
    })
}

fn last_pk_error() -> String {
    unsafe {
        let ptr = ffi::pk_error_message();
        if ptr.is_null() {
            "unknown parakeet-redux-c error".to_string()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    }
}

unsafe fn take_result_text(ptr: *mut ffi::pk_result) -> String {
    let text = unsafe {
        let raw = &*ptr;
        if raw.text.is_null() {
            String::new()
        } else {
            CStr::from_ptr(raw.text)
                .to_string_lossy()
                .trim()
                .to_string()
        }
    };
    unsafe { ffi::pk_result_free(ptr) };
    text
}

struct Model {
    ptr: *mut ffi::pk_model,
}

// `pk.h`: "A pk_model is loaded once and is read only afterwards, so any number of
// threads may use it at the same time."
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

impl Model {
    fn load_mapped(bin_path: &Path, packed_path: &Path, threads: usize) -> Result<Self> {
        let c_bin = CString::new(bin_path.as_os_str().as_bytes())
            .with_context(|| format!("NUL byte in model path: {}", bin_path.display()))?;
        let c_packed = CString::new(packed_path.as_os_str().as_bytes())
            .with_context(|| format!("NUL byte in packed path: {}", packed_path.display()))?;
        let load_threads =
            c_int::try_from(threads).context("--threads exceeds C int range for pk_options")?;

        let opts = ffi::pk_options {
            fast: 0,
            max_window_seconds: DEFAULT_WINDOW_SECONDS,
            lock_in_memory: 0,
            load_threads,
            packed_path: c_packed.as_ptr(),
        };

        let ptr = unsafe { ffi::pk_model_load(c_bin.as_ptr(), &opts) };
        if ptr.is_null() {
            bail!(
                "pk_model_load failed for {} (packed {}): {}",
                bin_path.display(),
                packed_path.display(),
                last_pk_error()
            );
        }

        let model = Self { ptr };
        if !model.is_mapped() {
            bail!(
                "expected mmap-backed weights from {}, but pk_model_is_mapped() returned 0",
                packed_path.display()
            );
        }
        Ok(model)
    }

    fn is_mapped(&self) -> bool {
        unsafe { ffi::pk_model_is_mapped(self.ptr) != 0 }
    }

    fn backend(&self) -> String {
        unsafe {
            let ptr = ffi::pk_model_backend(self.ptr);
            if ptr.is_null() {
                "unknown".to_string()
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        }
    }

    fn weight_bytes(&self) -> usize {
        unsafe { ffi::pk_model_weight_bytes(self.ptr) }
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { ffi::pk_model_free(self.ptr) };
    }
}

struct PkContext {
    ptr: *mut ffi::pk_context,
}

// `pk_context` owns a pthread pool + heap scratch buffers with no thread-local affinity;
// moving it exclusively to the ASR worker thread is sound as long as it is never shared (!Sync).
unsafe impl Send for PkContext {}

impl PkContext {
    fn new(threads: usize) -> Result<Self> {
        let threads =
            c_int::try_from(threads).context("--threads exceeds C int range for pk_context_new")?;
        let ptr = unsafe { ffi::pk_context_new(threads) };
        if ptr.is_null() {
            bail!("pk_context_new({threads}) failed: {}", last_pk_error());
        }
        Ok(Self { ptr })
    }
}

impl Drop for PkContext {
    fn drop(&mut self) {
        unsafe { ffi::pk_context_free(self.ptr) };
    }
}

struct RawStream {
    ptr: *mut ffi::pk_stream,
}

unsafe impl Send for RawStream {}

impl Drop for RawStream {
    fn drop(&mut self) {
        unsafe { ffi::pk_stream_free(self.ptr) };
    }
}

/// Self-contained in-process `parakeet-redux-c` engine with `mmap` weights and `pk_stream` VAD.
pub struct ParakeetRedux {
    // Drop order is load-bearing (RFC 1857): `stream` references both `context` and `model`,
    // so `stream` MUST be declared first and dropped before `context` and `model`.
    stream: Option<RawStream>,
    context: PkContext,
    model: Model,
    window_seconds: f64,
    pause_seconds: f64,
    live_emitted_any: bool,
}

impl ParakeetRedux {
    pub fn load(model_dir: &Path, threads: usize) -> Result<Self> {
        if threads == 0 {
            bail!("--threads must be >= 1");
        }
        let files = resolve_and_validate_model_dir(model_dir)?;
        let model = Model::load_mapped(&files.bin_path, &files.packed_path, threads)?;
        let context = PkContext::new(threads)?;

        eprintln!(
            "cosmic-dict: loaded parakeet-redux-c (backend={}, mapped={}, weights={:.1} MiB, threads={threads})",
            model.backend(),
            model.is_mapped(),
            model.weight_bytes() as f64 / (1024.0 * 1024.0)
        );

        Ok(Self {
            stream: None,
            context,
            model,
            window_seconds: DEFAULT_WINDOW_SECONDS,
            pause_seconds: DEFAULT_PAUSE_SECONDS,
            live_emitted_any: false,
        })
    }

    pub fn reset_stream(&mut self) {
        self.stream = None;
        self.live_emitted_any = false;
    }

    fn ensure_stream(&mut self) -> Result<&mut RawStream> {
        if self.stream.is_none() {
            let ptr = unsafe {
                ffi::pk_stream_new(
                    self.context.ptr,
                    self.model.ptr,
                    ffi::PK_TS_NONE,
                    self.window_seconds,
                )
            };
            if ptr.is_null() {
                bail!("pk_stream_new failed: {}", last_pk_error());
            }
            unsafe { ffi::pk_stream_set_pause(ptr, self.pause_seconds) };
            self.stream = Some(RawStream { ptr });
        }
        Ok(self.stream.as_mut().expect("stream initialized"))
    }

    fn drain_ready_from(stream_ptr: *mut ffi::pk_stream, live_emitted_any: &mut bool) -> String {
        let mut out = String::new();
        loop {
            let res_ptr = unsafe { ffi::pk_stream_take(stream_ptr) };
            if res_ptr.is_null() {
                break;
            }
            let text = unsafe { take_result_text(res_ptr) };
            if !text.is_empty() {
                if *live_emitted_any {
                    out.push(' ');
                }
                out.push_str(&text);
                *live_emitted_any = true;
            }
        }
        out
    }

    /// Feed 16 kHz mono `f32` PCM samples into `pk_stream` and return any segments finalized by VAD pause-cut.
    pub fn feed_stream(&mut self, pcm_16k: &[f32]) -> Result<String> {
        if pcm_16k.is_empty() {
            return Ok(String::new());
        }
        let len = c_int::try_from(pcm_16k.len()).context("PCM chunk exceeds C int length")?;
        let stream_ptr = self.ensure_stream()?.ptr;
        let rc = unsafe { ffi::pk_stream_feed(stream_ptr, pcm_16k.as_ptr(), len) };
        if rc != 0 {
            self.stream = None;
            self.live_emitted_any = false;
            bail!("pk_stream_feed failed: {}", last_pk_error());
        }
        Ok(Self::drain_ready_from(stream_ptr, &mut self.live_emitted_any))
    }

    /// Flush remaining buffered audio in `pk_stream`, return finalized tail text, and release the stream.
    pub fn finish_stream(&mut self) -> Result<String> {
        let Some(stream) = self.stream.take() else {
            self.live_emitted_any = false;
            return Ok(String::new());
        };
        let rc = unsafe { ffi::pk_stream_finish(stream.ptr) };
        if rc != 0 {
            self.live_emitted_any = false;
            bail!("pk_stream_finish failed: {}", last_pk_error());
        }
        let out = Self::drain_ready_from(stream.ptr, &mut self.live_emitted_any);
        self.live_emitted_any = false;
        Ok(out)
    }

    /// Transcribe a complete 16 kHz mono `f32` utterance offline via `pk_transcribe`.
    pub fn transcribe(&mut self, pcm_16k: &[f32]) -> Result<String> {
        self.reset_stream();
        if pcm_16k.len() < MIN_FEATURE_SAMPLES {
            return Ok(String::new());
        }
        let len = c_int::try_from(pcm_16k.len()).context("audio buffer exceeds C int length")?;
        let res_ptr = unsafe {
            ffi::pk_transcribe(
                self.context.ptr,
                self.model.ptr,
                pcm_16k.as_ptr(),
                len,
                ffi::PK_TS_NONE,
            )
        };
        if res_ptr.is_null() {
            bail!("pk_transcribe failed: {}", last_pk_error());
        }
        Ok(unsafe { take_result_text(res_ptr) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEST_SEQ: AtomicUsize = AtomicUsize::new(0);

    fn temp_model_dir(name: &str) -> PathBuf {
        let n = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "cosmic-dict-pkc-{name}-{}-{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn missing_model_dir_fails_loud() {
        let dir = temp_model_dir("missing-dir");
        let err = ParakeetRedux::load(&dir, 2)
            .err()
            .expect("missing model directory must fail loudly");
        assert!(
            err.to_string().contains("model directory missing or unreadable"),
            "{err:#}"
        );
    }

    #[test]
    fn missing_bin_or_pkw_fails_loud() {
        let dir = temp_model_dir("missing-files");
        std::fs::create_dir_all(&dir).unwrap();

        // Missing both .bin and .pkw -> fails on .bin.
        let err = ParakeetRedux::load(&dir, 2)
            .err()
            .expect("missing .bin must fail loudly");
        assert!(err.to_string().contains("parakeet-redux.bin"), "{err:#}");

        // Present .bin but missing .pkw -> fails on .pkw (no silent fallback to heap unpack).
        std::fs::write(dir.join(BIN_FILENAME), b"PRDX-BIN-stub").unwrap();
        let err = ParakeetRedux::load(&dir, 2)
            .err()
            .expect("missing .pkw must fail loudly");
        assert!(err.to_string().contains("parakeet-redux.pkw"), "{err:#}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unreadable_bin_or_pkw_fails_loud() {
        use std::os::unix::fs::PermissionsExt;

        if unsafe { libc::geteuid() } == 0 {
            return;
        }
        let dir = temp_model_dir("unreadable");
        std::fs::create_dir_all(&dir).unwrap();
        let bin = dir.join(BIN_FILENAME);
        let pkw = dir.join(PACKED_FILENAME);
        std::fs::write(&bin, b"PRDX-BIN-stub").unwrap();
        std::fs::write(&pkw, b"PKWEIGHT-stub").unwrap();

        std::fs::set_permissions(&pkw, std::fs::Permissions::from_mode(0o000)).unwrap();
        let err = ParakeetRedux::load(&dir, 2)
            .err()
            .expect("unreadable .pkw must fail loudly");
        assert!(err.to_string().contains("parakeet-redux.pkw"), "{err:#}");
        std::fs::set_permissions(&pkw, std::fs::Permissions::from_mode(0o644)).unwrap();

        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o000)).unwrap();
        let err = ParakeetRedux::load(&dir, 2)
            .err()
            .expect("unreadable .bin must fail loudly");
        assert!(err.to_string().contains("parakeet-redux.bin"), "{err:#}");
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o644)).unwrap();

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_weights_fail_loud_via_c_error_trap() {
        let dir = temp_model_dir("corrupt");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(BIN_FILENAME), b"not-a-valid-bin-file").unwrap();
        std::fs::write(dir.join(PACKED_FILENAME), b"not-a-valid-pkw-file").unwrap();

        let err = ParakeetRedux::load(&dir, 2)
            .err()
            .expect("corrupt .bin/.pkw must fail loudly via pk_model_load");
        assert!(err.to_string().contains("pk_model_load failed"), "{err:#}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
