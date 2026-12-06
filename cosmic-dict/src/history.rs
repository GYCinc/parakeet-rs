//! RAM-backed (tmpfs `$XDG_RUNTIME_DIR`) always-save transcript history as JSONL.
//!
//! Every non-empty final transcript is appended before injection. The store lives on tmpfs
//! (`0700` dir, `0600` file, 50-entry cap) so it survives daemon restarts within a session but
//! is naturally wiped on reboot. Zero silent fallbacks: boot fails loud if the store is unwritable.

use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

/// Maximum number of entries retained in the JSONL file.
pub const DEFAULT_CAP: usize = 50;

/// Default RAM-backed history path: `$XDG_RUNTIME_DIR/cosmic-dict/history.jsonl`.
///
/// Fails loud (no silent `/tmp` fallback) when `XDG_RUNTIME_DIR` is unset/empty.
pub fn default_history_path() -> Result<PathBuf> {
    match std::env::var_os("XDG_RUNTIME_DIR") {
        Some(r) if !r.is_empty() => Ok(PathBuf::from(r).join("cosmic-dict").join("history.jsonl")),
        _ => Err(anyhow!(
            "XDG_RUNTIME_DIR is unset or empty — cannot use RAM-backed history; \
             pass --history <PATH> or --no-history"
        )),
    }
}

pub struct History {
    path: PathBuf,
    cap: usize,
}

impl History {
    pub fn new(path: PathBuf) -> Self {
        Self {
            path,
            cap: DEFAULT_CAP,
        }
    }

    /// Create the dir (`0700`) + file (`0600`) and test-write; fails loud at boot if unwritable.
    ///
    /// The parent is chmodded `0700` only when we created it (`!dir.is_dir()`) or when it is our
    /// dedicated `cosmic-dict` directory. A shared parent (e.g. `/tmp`, `$HOME`) passed via
    /// `--history <PATH>` is never blindly chmodded. Pre-existing files keep their own perms.
    pub fn open_checked(&self) -> Result<()> {
        let dir = self.path.parent().unwrap_or(Path::new("."));
        if !dir.is_dir() {
            let mut b = fs::DirBuilder::new();
            b.recursive(true).mode(0o700);
            b.create(dir)
                .with_context(|| format!("create history dir {}", dir.display()))?;
            fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
                .with_context(|| format!("chmod history dir {}", dir.display()))?;
        } else if dir.file_name().map(|n| n == "cosmic-dict").unwrap_or(false) {
            // Our dedicated dir (default layout) — keep it locked down even if it pre-existed.
            fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
                .with_context(|| format!("chmod history dir {}", dir.display()))?;
        }

        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .mode(0o600)
            .open(&self.path)
            .with_context(|| format!("open history file {}", self.path.display()))?;
        // Test-write so an unwritable store fails here, not mid-session. Only created files get
        // the `0o600` mode; a pre-existing file keeps its own permissions.
        f.write_all(b"")
            .and_then(|_| f.flush())
            .with_context(|| format!("history file not writable: {}", self.path.display()))?;
        Ok(())
    }

    /// Append one JSONL entry (`{"ts": <secs>, "text": "..."}`) and enforce the cap.
    pub fn append(&self, ts: u64, text: &str) -> Result<()> {
        let line = json!({ "ts": ts, "text": text }).to_string();
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .mode(0o600)
            .open(&self.path)
            .with_context(|| format!("append history {}", self.path.display()))?;
        writeln!(f, "{line}")?;
        f.flush()?;
        self.enforce_cap()
    }

    /// Trim the store to `cap` entries by writing the tail to a `0600` sibling temp file and
    /// atomically `rename`-ing it over `self.path` (never in-place truncate).
    fn enforce_cap(&self) -> Result<()> {
        let content = fs::read_to_string(&self.path).with_context(|| "read history for cap")?;
        let lines: Vec<&str> = content.lines().filter(|l| !l.trim().is_empty()).collect();
        if lines.len() <= self.cap {
            return Ok(());
        }
        let tail = lines[lines.len() - self.cap..].join("\n");

        let mut os = self.path.as_os_str().to_os_string();
        os.push(".tmp");
        let tmp = PathBuf::from(os);
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp)
            .with_context(|| format!("open history cap temp {}", tmp.display()))?;
        writeln!(f, "{tail}")?;
        f.flush().with_context(|| format!("flush history cap temp {}", tmp.display()))?;
        fs::rename(&tmp, &self.path)
            .with_context(|| format!("atomic replace history {}", self.path.display()))?;
        Ok(())
    }

    /// Last non-empty JSONL line, or `None` if the store is absent/empty.
    pub fn last_raw(&self) -> Result<Option<String>> {
        let content = match fs::read_to_string(&self.path) {
            Ok(c) => c,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        Ok(content
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .map(str::to_owned))
    }

    /// The raw UTF-8 `"text"` field of the last JSONL entry (JSON-unescaped), or `None` when the
    /// store is absent/empty or the last line carries no `"text"`.
    pub fn last_text(&self) -> Result<Option<String>> {
        match self.last_raw()? {
            Some(line) => match serde_json::from_str::<Value>(&line) {
                Ok(v) => Ok(v.get("text").and_then(|t| t.as_str()).map(str::to_owned)),
                Err(_) => Ok(None),
            },
            None => Ok(None),
        }
    }

    /// Truncate the store. Returns `Ok(())` without creating the file when the target is missing.
    pub fn wipe(&self) -> Result<()> {
        match fs::metadata(&self.path) {
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e.into()),
        }
        let mut f = OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(&self.path)
            .with_context(|| format!("open history for wipe {}", self.path.display()))?;
        f.write_all(b"")?;
        f.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_path(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("cosmic-dict-hist-{}", std::process::id()));
        let _ = fs::create_dir_all(&d);
        d.join(name)
    }

    fn mode(p: &Path) -> u32 {
        fs::metadata(p).unwrap().permissions().mode() & 0o777
    }

    #[test]
    fn open_checked_sets_0700_dir_and_0600_file_on_create() {
        // Parent is freshly created by open_checked (does not pre-exist) → locked down 0700.
        let parent = tmp_path("cosmic-dict-create");
        let _ = fs::remove_dir_all(&parent);
        assert!(!parent.exists());
        let p = parent.join("history.jsonl");
        let h = History::new(p.clone());
        h.open_checked().unwrap();
        assert_eq!(mode(&parent), 0o700, "created dir mode {:o}", mode(&parent));
        assert_eq!(mode(&p), 0o600, "file mode {:o}", mode(&p));
        let _ = fs::remove_file(&p);
        let _ = fs::remove_dir_all(&parent);
    }

    #[test]
    fn open_checked_never_chmods_shared_parent() {
        // Shared pre-existing parent (name != "cosmic-dict") must keep its own mode.
        let parent = tmp_path("shared-parent");
        let _ = fs::create_dir_all(&parent);
        fs::set_permissions(&parent, fs::Permissions::from_mode(0o755)).unwrap();
        let before = mode(&parent);
        assert_eq!(before, 0o755);
        let p = parent.join("nested").join("h.jsonl");
        let h = History::new(p.clone());
        h.open_checked().unwrap();
        assert_eq!(mode(&parent), before, "shared parent perms changed {:o}", mode(&parent));
        let _ = fs::remove_file(&p);
    }

    #[test]
    fn last_text_extracts_raw_utf8_with_quotes_and_newlines() {
        let p = tmp_path("text-test.jsonl");
        let _ = fs::remove_file(&p);
        let h = History::new(p.clone());
        h.open_checked().unwrap();
        h.append(1, "héllo \"quoted\"").unwrap();
        h.append(2, "línea uno\nlínea dos — ñ á ü").unwrap();
        let text = h.last_text().unwrap().expect("last text");
        assert_eq!(text, "línea uno\nlínea dos — ñ á ü", "got {text:?}");
        let raw = h.last_raw().unwrap().expect("last raw");
        assert!(raw.starts_with("{\"text\":\"línea uno\\nlínea dos"), "got {raw}");
        let _ = fs::remove_file(&p);
    }

    #[test]
    fn last_and_last_text_empty_or_missing() {
        let p = tmp_path("empty-test.jsonl");
        let _ = fs::remove_file(&p);
        let h = History::new(p.clone());
        assert_eq!(h.last_raw().unwrap(), None);
        assert_eq!(h.last_text().unwrap(), None);
        h.open_checked().unwrap();
        assert_eq!(h.last_text().unwrap(), None);
        let _ = fs::remove_file(&p);
    }

    #[test]
    fn append_caps_atomically_and_keeps_0600() {
        let p = tmp_path("cap-atomic.jsonl");
        let _ = fs::remove_file(&p);
        let h = History::new(p.clone());
        h.open_checked().unwrap();
        for i in 0..70u64 {
            h.append(i, &format!("entry-{i}")).unwrap();
        }
        let content = fs::read_to_string(&p).unwrap();
        let n = content.lines().filter(|l| !l.trim().is_empty()).count();
        assert_eq!(n, DEFAULT_CAP, "kept {n} entries");
        assert!(content.contains("entry-20"), "oldest kept missing");
        assert!(!content.contains("entry-0"), "oldest not trimmed");
        let file_mode = fs::metadata(&p).unwrap().permissions().mode() & 0o777;
        assert_eq!(file_mode, 0o600, "file mode {file_mode:o}");
        // No stray temp sibling left behind.
        assert!(!p.with_extension("jsonl.tmp").exists() && !PathBuf::from(format!("{}.tmp", p.display())).exists());
        let _ = fs::remove_file(&p);
    }

    #[test]
    fn wipe_on_missing_returns_ok_without_creating() {
        let p = tmp_path("wipe-missing.jsonl");
        let _ = fs::remove_file(&p);
        let h = History::new(p.clone());
        h.wipe().unwrap();
        assert!(!p.exists(), "wipe created a missing file");
    }
}