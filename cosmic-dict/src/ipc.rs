use anyhow::{Context, Result, bail};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, ErrorKind, Write};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum, Default)]
#[serde(rename_all = "lowercase")]
pub enum DictationMode {
    #[default]
    Ptt,
    Live,
}

impl std::fmt::Display for DictationMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DictationMode::Ptt => f.write_str("PTT"),
            DictationMode::Live => f.write_str("LIVE"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "cmd", content = "arg", rename_all = "snake_case")]
pub enum Command {
    Toggle,
    Start,
    Stop,
    SetLang(String),
    SetMode(DictationMode),
    SetWpm(u32),
    Status,
    /// Type the latest history entry into the focused window (fails loud when history is empty).
    TypeLast,
    Quit,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Response {
    Ok {
        state: String,
        mode: DictationMode,
        lang: String,
        message: String,
    },
    Err {
        error: String,
    },
}

/// Default per-user Unix socket path (`$XDG_RUNTIME_DIR/cosmic-dict.sock`).
///
/// Fails loud (no silent `/tmp` fallback) when `XDG_RUNTIME_DIR` is unset or empty.
pub fn default_socket_path() -> Result<PathBuf> {
    if let Ok(runtime_dir) = std::env::var("XDG_RUNTIME_DIR") {
        if !runtime_dir.is_empty() {
            return Ok(PathBuf::from(runtime_dir).join("cosmic-dict.sock"));
        }
    }
    bail!("XDG_RUNTIME_DIR is unset or empty — cannot determine default IPC socket path; pass --socket <PATH>")
}

/// Send a single newline-delimited JSON command to the running daemon and parse its response.
pub fn send_command(socket: &Path, cmd: &Command) -> Result<Response> {
    let mut stream = UnixStream::connect(socket)
        .with_context(|| format!("Failed to connect to cosmic-dict daemon at {}", socket.display()))?;
    let timeout = Some(Duration::from_secs(2));
    stream.set_read_timeout(timeout)?;
    stream.set_write_timeout(timeout)?;

    let mut payload = serde_json::to_string(cmd)?;
    payload.push('\n');
    stream.write_all(payload.as_bytes())?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    let n = reader.read_line(&mut line)?;
    if n == 0 {
        bail!("Daemon closed connection without a response");
    }
    let resp: Response = serde_json::from_str(line.trim_end())
        .with_context(|| format!("Invalid JSON response from daemon: {line:?}"))?;
    Ok(resp)
}

fn lock_path_for(socket: &Path) -> PathBuf {
    let mut os = socket.as_os_str().to_os_string();
    os.push(".lock");
    PathBuf::from(os)
}

fn try_flock_exclusive(file: &File) -> std::io::Result<bool> {
    let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if rc == 0 {
        return Ok(true);
    }
    let err = std::io::Error::last_os_error();
    match err.raw_os_error() {
        Some(libc::EWOULDBLOCK) => Ok(false),
        _ => Err(err),
    }
}

/// Exclusive `flock`-backed Unix socket listener guard.
///
/// The `.sock` file is unlinked automatically on `Drop` before the lock file is closed,
/// preventing stale sockets and race conditions between overlapping daemon startups.
pub struct SocketGuard {
    listener: UnixListener,
    socket_path: PathBuf,
    _lock_file: File,
}

impl SocketGuard {
    pub fn bind(socket: &Path, replace: bool) -> Result<Self> {
        if let Some(parent) = socket.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }

        let lock_path = lock_path_for(socket);
        let lock_file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .with_context(|| format!("Failed to open daemon lock file {}", lock_path.display()))?;

        if !try_flock_exclusive(&lock_file)? {
            if !replace {
                bail!("cosmic-dict daemon is already running at {}", socket.display());
            }
            // intentionally ignored: previous daemon may already be exiting; the flock retry loop below enforces shutdown
            let _ = send_command(socket, &Command::Quit);
            let mut acquired = false;
            for _ in 0..75 {
                std::thread::sleep(Duration::from_millis(20));
                if try_flock_exclusive(&lock_file)? {
                    acquired = true;
                    break;
                }
            }
            if !acquired {
                bail!(
                    "existing cosmic-dict daemon at {} did not exit after Quit",
                    socket.display()
                );
            }
        }

        if socket.exists() {
            std::fs::remove_file(socket).with_context(|| {
                format!("Failed to remove stale socket {}", socket.display())
            })?;
        }

        let listener = UnixListener::bind(socket)
            .with_context(|| format!("Failed to bind Unix socket {}", socket.display()))?;
        std::fs::set_permissions(socket, std::fs::Permissions::from_mode(0o600))
            .with_context(|| format!("Failed to set 0600 permissions on socket {}", socket.display()))?;
        listener
            .set_nonblocking(true)
            .context("Failed to set Unix socket listener nonblocking")?;

        Ok(Self {
            listener,
            socket_path: socket.to_path_buf(),
            _lock_file: lock_file,
        })
    }

    pub fn as_raw_fd(&self) -> RawFd {
        self.listener.as_raw_fd()
    }

    pub fn accept_nonblocking(&self) -> std::io::Result<Option<UnixStream>> {
        match self.listener.accept() {
            Ok((stream, _)) => Ok(Some(stream)),
            Err(e) if e.kind() == ErrorKind::WouldBlock => Ok(None),
            Err(e) => Err(e),
        }
    }
}

impl Drop for SocketGuard {
    fn drop(&mut self) {
        // intentionally ignored: Drop cannot return errors and the socket may already be unlinked
        let _ = std::fs::remove_file(&self.socket_path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEST_SEQ: AtomicUsize = AtomicUsize::new(0);

    fn temp_sock(name: &str) -> PathBuf {
        let n = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        PathBuf::from(format!("/tmp/cosmic-dict-{name}-{}-{n}.sock", std::process::id()))
    }

    fn serve_one(guard: &SocketGuard, message: &str) -> Command {
        loop {
            match guard.accept_nonblocking().unwrap() {
                Some(stream) => {
                    stream.set_nonblocking(false).unwrap();
                    let mut reader = BufReader::new(stream);
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    let cmd: Command = serde_json::from_str(line.trim()).unwrap();

                    let resp = Response::Ok {
                        state: "idle".into(),
                        mode: DictationMode::Live,
                        lang: "auto".into(),
                        message: message.into(),
                    };
                    let mut out = serde_json::to_string(&resp).unwrap();
                    out.push('\n');
                    let mut stream = reader.into_inner();
                    stream.write_all(out.as_bytes()).unwrap();
                    stream.flush().unwrap();
                    return cmd;
                }
                None => std::thread::sleep(Duration::from_millis(5)),
            }
        }
    }

    #[test]
    fn ipc_roundtrip_and_stale_socket_cleanup() {
        let sock = temp_sock("roundtrip");
        let lock = lock_path_for(&sock);
        std::fs::write(&sock, b"stale").unwrap();

        let guard = SocketGuard::bind(&sock, false).expect("bind should clean up stale file");
        let sock_clone = sock.clone();
        let client = std::thread::spawn(move || {
            send_command(&sock_clone, &Command::SetMode(DictationMode::Live)).unwrap()
        });

        let cmd = serve_one(&guard, "mode set to LIVE");
        assert_eq!(cmd, Command::SetMode(DictationMode::Live));

        match client.join().unwrap() {
            Response::Ok {
                state,
                mode,
                lang,
                message,
            } => {
                assert_eq!(state, "idle");
                assert_eq!(mode, DictationMode::Live);
                assert_eq!(lang, "auto");
                assert_eq!(message, "mode set to LIVE");
            }
            Response::Err { error } => panic!("unexpected error: {error}"),
        }

        drop(guard);
        assert!(!sock.exists(), "SocketGuard Drop must unlink socket");
        let _ = std::fs::remove_file(&lock);
    }

    #[test]
    fn type_last_ipc_parses_as_tag_only_verb() {
        // Wire form: a tag-only JSON object, exactly like Toggle/Status (no "arg" key).
        let wire = serde_json::to_string(&Command::TypeLast).unwrap();
        assert_eq!(wire, r#"{"cmd":"type_last"}"#);
        assert_eq!(serde_json::from_str::<Command>(&wire).unwrap(), Command::TypeLast);
        // The daemon's line reader trims, but a trailing newline must never break parsing.
        assert_eq!(
            serde_json::from_str::<Command>("{\"cmd\":\"type_last\"}\n").unwrap(),
            Command::TypeLast
        );

        // Full socket roundtrip through the real send_command path.
        let sock = temp_sock("typelast");
        let lock = lock_path_for(&sock);
        let guard = SocketGuard::bind(&sock, false).unwrap();
        let sock_clone = sock.clone();
        let client =
            std::thread::spawn(move || send_command(&sock_clone, &Command::TypeLast).unwrap());

        let cmd = serve_one(&guard, "typing last transcript");
        assert_eq!(cmd, Command::TypeLast);
        client.join().unwrap();

        drop(guard);
        assert!(!sock.exists(), "SocketGuard Drop must unlink socket");
        let _ = std::fs::remove_file(&lock);
    }

    #[test]
    fn socket_guard_rejects_second_daemon_when_no_replace() {
        let sock = temp_sock("noreplace");
        let lock = lock_path_for(&sock);

        let guard = SocketGuard::bind(&sock, false).unwrap();
        let err = SocketGuard::bind(&sock, false)
            .err()
            .expect("second bind without replace must fail loudly");
        assert!(err.to_string().contains("already running"));

        drop(guard);
        assert!(!sock.exists());
        let _ = std::fs::remove_file(&lock);
    }

    #[test]
    fn socket_guard_replaces_existing_daemon_cleanly() {
        let sock = temp_sock("replace");
        let lock = lock_path_for(&sock);

        let old_guard = SocketGuard::bind(&sock, false).unwrap();
        let old_server = std::thread::spawn(move || {
            let cmd = serve_one(&old_guard, "shutting down");
            assert_eq!(cmd, Command::Quit);
            drop(old_guard);
        });

        let new_guard = SocketGuard::bind(&sock, true)
            .expect("new daemon should replace existing daemon cleanly");
        old_server.join().unwrap();
        assert!(sock.exists());

        drop(new_guard);
        assert!(!sock.exists(), "new SocketGuard Drop must unlink socket");
        let _ = std::fs::remove_file(&lock);
    }

    #[test]
    fn socket_is_created_0600() {
        let sock = temp_sock("mode0600");
        let lock = lock_path_for(&sock);
        let guard = SocketGuard::bind(&sock, false).expect("bind should succeed");
        let mode = std::fs::metadata(&sock).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "socket permissions must be 0600, got {mode:o}");
        drop(guard);
        assert!(!sock.exists(), "SocketGuard Drop must unlink socket");
        let _ = std::fs::remove_file(&lock);
    }
}
