//! Newline-delimited JSON client for the `cosmic-dict` daemon IPC.
//!
//! Mirrors `cosmic-dict/src/ipc.rs` exactly: `{"cmd":"status"}`, `{"cmd":"set_lang","arg":"es-US"}`,
//! and responses tagged with `"status": "ok" | "err"`.

use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::time::Duration;

const IO_TIMEOUT: Duration = Duration::from_millis(500);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    #[default]
    Ptt,
    Live,
}

impl Mode {
    pub fn label(self) -> &'static str {
        match self {
            Mode::Ptt => "PTT",
            Mode::Live => "Live",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "cmd", content = "arg", rename_all = "snake_case")]
#[allow(dead_code)] // full protocol surface; the popup drives Toggle/SetMode/SetLang/SetWpm/TypeLast
pub enum Command {
    Toggle,
    Start,
    Stop,
    SetLang(String),
    SetMode(Mode),
    SetWpm(u32),
    Status,
    TypeLast,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
enum Response {
    Ok {
        state: String,
        mode: Mode,
        lang: String,
        message: String,
    },
    Err {
        error: String,
    },
}

#[derive(Debug, Clone)]
pub struct Status {
    pub state: String,
    pub mode: Mode,
    pub lang: String,
    #[allow(dead_code)]
    pub message: String,
}

impl Status {
    pub fn is_listening(&self) -> bool {
        self.state == "listening"
    }

    pub fn is_busy(&self) -> bool {
        self.state == "transcribing"
    }

    pub fn state_label(&self) -> &'static str {
        match self.state.as_str() {
            "listening" => "Listening",
            "transcribing" => "Transcribing",
            "flashing" => "Working",
            _ => "Idle",
        }
    }
}

/// Same resolution order as the daemon: `$XDG_RUNTIME_DIR`, then `/tmp`.
pub fn socket_path() -> PathBuf {
    if let Ok(runtime_dir) = std::env::var("XDG_RUNTIME_DIR") {
        if !runtime_dir.is_empty() {
            return PathBuf::from(runtime_dir).join("cosmic-dict.sock");
        }
    }
    if let Ok(user) = std::env::var("USER") {
        if !user.is_empty() {
            return PathBuf::from(format!("/tmp/cosmic-dict-{user}.sock"));
        }
    }
    PathBuf::from("/tmp/cosmic-dict.sock")
}

fn exchange(cmd: &Command) -> Result<Response, String> {
    let path = socket_path();
    let mut stream = UnixStream::connect(&path)
        .map_err(|e| format!("cosmic-dict daemon not reachable ({}): {e}", path.display()))?;
    let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(IO_TIMEOUT));

    let mut line = serde_json::to_string(cmd).map_err(|e| format!("encode: {e}"))?;
    line.push('\n');
    stream
        .write_all(line.as_bytes())
        .map_err(|e| format!("send: {e}"))?;
    stream.flush().map_err(|e| format!("send: {e}"))?;

    let mut reply = String::new();
    BufReader::new(stream)
        .read_line(&mut reply)
        .map_err(|e| format!("receive: {e}"))?;
    if reply.trim().is_empty() {
        return Err("daemon closed the socket without a reply".to_string());
    }
    serde_json::from_str(reply.trim_end()).map_err(|e| format!("decode: {e}"))
}

pub fn query(cmd: Command) -> Result<Status, String> {
    match exchange(&cmd)? {
        Response::Ok {
            state,
            mode,
            lang,
            message,
        } => Ok(Status {
            state,
            mode,
            lang,
            message,
        }),
        Response::Err { error } => Err(error),
    }
}

pub fn status() -> Result<Status, String> {
    query(Command::Status)
}
