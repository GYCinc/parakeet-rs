mod asr;
mod audio;
mod history;
mod inject;
mod ipc;
mod osd;
mod parakeet_c;
mod theme;

use anyhow::{Context, Result, anyhow, bail};
use clap::{Parser, Subcommand};
use std::io::{BufRead, BufReader, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::{Arc, mpsc as std_mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use asr::{AsrEngine, EngineKind};
use audio::AudioCapture;
use ipc::{Command as IpcCommand, DictationMode, Response as IpcResponse, SocketGuard};
use osd::{OsdAnchor, OsdView, OsdVisualState, WaylandHost};

#[derive(Parser, Debug)]
#[command(
    name = "cosmic-dict",
    version,
    about = "COSMIC Wayland dictation daemon & floating Cosmic Nebula Overlay OSD powered by parakeet-redux-c"
)]
struct Cli {
    /// Unix socket path for daemon/client communication.
    #[arg(long, global = true)]
    socket: Option<PathBuf>,

    /// Output JSON responses from CLI client subcommands.
    #[arg(long, global = true)]
    json: bool,

    #[command(subcommand)]
    command: Subcommands,
}

#[derive(Subcommand, Debug)]
enum Subcommands {
    /// Run the background dictation daemon (single Wayland + IPC + signal event loop).
    Daemon {
        #[arg(long, value_enum, default_value_t = EngineKind::Parakeet)]
        engine: EngineKind,

        /// Path to the model directory (defaults to $XDG_DATA_HOME/cosmic-dict/models/parakeet-redux-c).
        #[arg(long)]
        model: Option<PathBuf>,

        /// CPU threads for speech inference (default: min(available cores, 4)).
        #[arg(long, default_value_t = default_cpu_threads())]
        threads: usize,

        #[arg(long, value_enum, default_value_t = DictationMode::Ptt)]
        mode: DictationMode,

        /// Language code (e.g. auto, en-US, es-US, es-ES).
        #[arg(long, default_value = "auto")]
        lang: String,

        #[arg(long, value_enum, default_value_t = OsdAnchor::Bottom)]
        anchor: OsdAnchor,

        /// Minimum milliseconds after stopping before injecting text so shortcut modifiers release.
        #[arg(long, default_value_t = 180)]
        inject_delay_ms: u64,

        /// Typing speed in words per minute (0 = instant / max reliable speed).
        #[arg(long, default_value_t = 0)]
        wpm: u32,

        /// Refuse to start if another daemon is already running instead of replacing it.
        #[arg(long)]
        no_replace: bool,

        /// Color-harmony scheme for the OSD palette.
        #[arg(long, value_enum, default_value_t = theme::ColorScheme::Monochrome)]
        scheme: theme::ColorScheme,

        /// Override the OSD seed color from a hex literal, skipping live theme watching.
        #[arg(long)]
        accent: Option<String>,

        /// OSD nebula scale as a percentage of its base size (50..=300).
        #[arg(long, default_value_t = 100, value_parser = clap::value_parser!(u32).range(50..=300))]
        osd_scale: u32,

        /// OSD fade-in duration in milliseconds (30..=2000).
        #[arg(long, default_value_t = 190, value_parser = clap::value_parser!(u32).range(30..=2000))]
        fade_in_ms: u32,

        /// OSD fade-out duration in milliseconds (30..=2000).
        #[arg(long, default_value_t = 290, value_parser = clap::value_parser!(u32).range(30..=2000))]
        fade_out_ms: u32,

        /// Path to the RAM-backed history JSONL (default: $XDG_RUNTIME_DIR/cosmic-dict/history.jsonl).
        #[arg(long, value_name = "PATH")]
        history: Option<PathBuf>,

        /// Disable transcript history recording.
        #[arg(long)]
        no_history: bool,
    },
    /// Toggle recording on/off (ideal for COSMIC Settings -> Custom Shortcuts).
    Toggle,
    /// Start recording immediately.
    Start,
    /// Stop recording and transcribe/flush.
    Stop,
    /// Switch dictation mode (`ptt` or `live`).
    Mode {
        #[arg(value_enum)]
        mode: DictationMode,
    },
    /// Set target language (`auto`, `en-US`, `es-US`, `es-ES`, ...).
    Lang { lang: String },
    /// Set typing speed in words per minute (`0` = instant, e.g. `120` = smooth typing).
    Wpm { wpm: u32 },
    /// Query current daemon status.
    Status,
    /// Type the last saved transcript into the focused window (fails loud if history is empty).
    TypeLast,
    /// Stop the running daemon cleanly.
    Quit,
    /// Print the last saved transcript (history JSONL line).
    Last {
        #[arg(long, value_name = "PATH")]
        history: Option<PathBuf>,
    },
    /// Delete the transcript history file.
    WipeHistory {
        #[arg(long, value_name = "PATH")]
        history: Option<PathBuf>,
    },
}

enum AsrWork {
    SetLang {
        lang: String,
    },
    ResetLive,
    FeedLive {
        samples: Vec<f32>,
    },
    FinishLive,
    TranscribePtt {
        audio: Vec<f32>,
    },
    Shutdown,
}

enum AsrEvent {
    LangSet {
        lang: String,
        result: Result<(), String>,
    },
    LiveChunk(Result<String>),
    FinalText(Result<String>),
}

/// Non-blocking `eventfd` used to wake `poll()` cleanly whenever the ASR worker posts an event.
struct EventFd(OwnedFd);

impl EventFd {
    fn new() -> Result<Self> {
        let fd = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) };
        if fd < 0 {
            return Err(std::io::Error::last_os_error()).context("Failed to create eventfd");
        }
        Ok(Self(unsafe { OwnedFd::from_raw_fd(fd) }))
    }

    fn as_raw_fd(&self) -> RawFd {
        self.0.as_raw_fd()
    }

    fn notify(&self) {
        let val: u64 = 1;
        // intentionally ignored: EAGAIN on eventfd means counter is saturated and a wakeup is already pending
        let _ = unsafe {
            libc::write(
                self.0.as_raw_fd(),
                (&val as *const u64).cast(),
                std::mem::size_of::<u64>(),
            )
        };
    }

    fn drain(&self) {
        let mut val: u64 = 0;
        loop {
            let n = unsafe {
                libc::read(
                    self.0.as_raw_fd(),
                    (&mut val as *mut u64).cast(),
                    std::mem::size_of::<u64>(),
                )
            };
            if n <= 0 {
                break;
            }
        }
    }
}

/// `signalfd` catching `SIGINT`, `SIGTERM`, and `SIGHUP` inside the single `poll()` loop.
struct SignalFd(OwnedFd);

impl SignalFd {
    fn new() -> Result<Self> {
        let mut mask = unsafe { std::mem::zeroed::<libc::sigset_t>() };
        unsafe {
            libc::sigemptyset(&mut mask);
            libc::sigaddset(&mut mask, libc::SIGINT);
            libc::sigaddset(&mut mask, libc::SIGTERM);
            libc::sigaddset(&mut mask, libc::SIGHUP);
        }
        if unsafe { libc::pthread_sigmask(libc::SIG_BLOCK, &mask, std::ptr::null_mut()) } != 0 {
            return Err(std::io::Error::last_os_error()).context("Failed to block shutdown signals");
        }
        let fd = unsafe { libc::signalfd(-1, &mask, libc::SFD_NONBLOCK | libc::SFD_CLOEXEC) };
        if fd < 0 {
            return Err(std::io::Error::last_os_error()).context("Failed to open signalfd");
        }
        Ok(Self(unsafe { OwnedFd::from_raw_fd(fd) }))
    }

    fn as_raw_fd(&self) -> RawFd {
        self.0.as_raw_fd()
    }

    fn drain_signal(&self) -> Option<i32> {
        let mut info = unsafe { std::mem::zeroed::<libc::signalfd_siginfo>() };
        let sz = std::mem::size_of::<libc::signalfd_siginfo>();
        let n = unsafe {
            libc::read(
                self.0.as_raw_fd(),
                (&mut info as *mut libc::signalfd_siginfo).cast(),
                sz,
            )
        };
        if n == sz as isize {
            Some(info.ssi_signo as i32)
        } else {
            None
        }
    }
}

/// Dedicated blocking ASR inference worker thread that guarantees clean shutdown & join on `Drop`.
struct AsrWorker {
    work_tx: Option<std_mpsc::Sender<AsrWork>>,
    event_rx: std_mpsc::Receiver<AsrEvent>,
    event_fd: Arc<EventFd>,
    handle: Option<JoinHandle<()>>,
}

impl AsrWorker {
    fn spawn(mut engine: AsrEngine) -> Result<Self> {
        let (work_tx, work_rx) = std_mpsc::channel::<AsrWork>();
        let (event_tx, event_rx) = std_mpsc::channel::<AsrEvent>();
        let event_fd = Arc::new(EventFd::new()?);
        let worker_event_fd = Arc::clone(&event_fd);

        let handle = std::thread::Builder::new()
            .name("cosmic-dict-asr".into())
            .spawn(move || {
                while let Ok(work) = work_rx.recv() {
                    match work {
                        AsrWork::SetLang { lang } => {
                            let res = engine.set_lang(&lang).map_err(|e| e.to_string());
                            if event_tx
                                .send(AsrEvent::LangSet { lang, result: res })
                                .is_err()
                            {
                                break;
                            }
                            worker_event_fd.notify();
                        }
                        AsrWork::ResetLive => {
                            engine.reset_live();
                        }
                        AsrWork::FeedLive { samples } => {
                            let res = engine.feed_live(&samples);
                            if event_tx.send(AsrEvent::LiveChunk(res)).is_err() {
                                break;
                            }
                            worker_event_fd.notify();
                        }
                        AsrWork::FinishLive => {
                            let res = engine.finish_live();
                            if event_tx.send(AsrEvent::FinalText(res)).is_err() {
                                break;
                            }
                            worker_event_fd.notify();
                        }
                        AsrWork::TranscribePtt { audio } => {
                            let res = engine.transcribe_ptt(audio);
                            if event_tx.send(AsrEvent::FinalText(res)).is_err() {
                                break;
                            }
                            worker_event_fd.notify();
                        }
                        AsrWork::Shutdown => break,
                    }
                }
            })
            .context("Failed to spawn ASR worker thread")?;

        Ok(Self {
            work_tx: Some(work_tx),
            event_rx,
            event_fd,
            handle: Some(handle),
        })
    }

    fn event_raw_fd(&self) -> RawFd {
        self.event_fd.as_raw_fd()
    }

    fn drain_eventfd(&self) {
        self.event_fd.drain();
    }

    fn send(&self, work: AsrWork) -> Result<()> {
        self.work_tx
            .as_ref()
            .context("ASR worker is closed")?
            .send(work)
            .map_err(|_| anyhow::anyhow!("ASR worker exited unexpectedly"))
    }
}

impl Drop for AsrWorker {
    fn drop(&mut self) {
        if let Some(tx) = self.work_tx.take() {
            // intentionally ignored: worker thread may already have exited during Drop
            let _ = tx.send(AsrWork::Shutdown);
            drop(tx);
        }
        if let Some(handle) = self.handle.take() {
            if handle.join().is_err() {
                eprintln!("cosmic-dict: warning: ASR worker thread panicked during shutdown");
            }
        }
    }
}

/// Strictly mutually exclusive dictation lifecycle states.
enum SessionState {
    Idle,
    Listening {
        capture: AudioCapture,
        audio_rx: std_mpsc::Receiver<audio::AudioFrame>,
        ptt_buffer: Vec<f32>,
        emitted_live: bool,
        feed_live_drop_count: u64,
        rms: f32,
        bands: [f32; 3],
    },
    Transcribing {
        stopped_at: Instant,
        emitted_live: bool,
    },
    Flashing {
        deadline: Instant,
        is_error: bool,
    },
}

impl SessionState {
    fn as_str(&self) -> &'static str {
        match self {
            SessionState::Idle | SessionState::Flashing { .. } => "idle",
            SessionState::Listening { .. } => "listening",
            SessionState::Transcribing { .. } => "transcribing",
        }
    }
}

fn default_model_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("cosmic-dict/models/parakeet-redux-c");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.is_empty() {
            return PathBuf::from(home).join(".local/share/cosmic-dict/models/parakeet-redux-c");
        }
    }
    PathBuf::from(".local/share/cosmic-dict/models/parakeet-redux-c")
}

fn default_cpu_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().min(4))
        .unwrap_or(4)
}

struct DaemonArgs {
    engine: EngineKind,
    model: Option<PathBuf>,
    threads: usize,
    mode: DictationMode,
    lang: String,
    anchor: OsdAnchor,
    inject_delay_ms: u64,
    wpm: u32,
    no_replace: bool,
    scheme: theme::ColorScheme,
    accent: Option<String>,
    osd_scale: u32,
    fade_in_ms: u32,
    fade_out_ms: u32,
    history: Option<PathBuf>,
    no_history: bool,
    socket: PathBuf,
}

fn resolve_socket(cli_socket: Option<PathBuf>) -> Result<PathBuf> {
    match cli_socket {
        Some(p) => Ok(p),
        None => ipc::default_socket_path(),
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Subcommands::Daemon {
            engine,
            model,
            threads,
            mode,
            lang,
            anchor,
            inject_delay_ms,
            wpm,
            no_replace,
            scheme,
            accent,
            osd_scale,
            fade_in_ms,
            fade_out_ms,
            history,
            no_history,
        } => {
            let socket = resolve_socket(cli.socket)?;
            let model = match (engine, model) {
                (EngineKind::Mock, m) => m,
                (EngineKind::Parakeet, None) => Some(default_model_dir()),
                (EngineKind::Parakeet, Some(dir)) => Some(dir),
            };
            let args = DaemonArgs {
                engine,
                model,
                threads,
                mode,
                lang,
                anchor,
                inject_delay_ms,
                wpm,
                no_replace,
                scheme,
                accent,
                osd_scale,
                fade_in_ms,
                fade_out_ms,
                history,
                no_history,
                socket,
            };
            run_daemon(args)
        }
        Subcommands::Toggle => {
            send_cli_cmd(&resolve_socket(cli.socket)?, IpcCommand::Toggle, cli.json)
        }
        Subcommands::Start => {
            send_cli_cmd(&resolve_socket(cli.socket)?, IpcCommand::Start, cli.json)
        }
        Subcommands::Stop => {
            send_cli_cmd(&resolve_socket(cli.socket)?, IpcCommand::Stop, cli.json)
        }
        Subcommands::Mode { mode } => send_cli_cmd(
            &resolve_socket(cli.socket)?,
            IpcCommand::SetMode(mode),
            cli.json,
        ),
        Subcommands::Lang { lang } => send_cli_cmd(
            &resolve_socket(cli.socket)?,
            IpcCommand::SetLang(lang),
            cli.json,
        ),
        Subcommands::Wpm { wpm } => send_cli_cmd(
            &resolve_socket(cli.socket)?,
            IpcCommand::SetWpm(wpm),
            cli.json,
        ),
        Subcommands::Status => {
            send_cli_cmd(&resolve_socket(cli.socket)?, IpcCommand::Status, cli.json)
        }
        Subcommands::TypeLast => {
            send_cli_cmd(&resolve_socket(cli.socket)?, IpcCommand::TypeLast, cli.json)
        }
        Subcommands::Quit => {
            send_cli_cmd(&resolve_socket(cli.socket)?, IpcCommand::Quit, cli.json)
        }
        Subcommands::Last { history } => {
            let path = match history {
                Some(p) => p,
                None => history::default_history_path()?,
            };
            let h = history::History::new(path);
            let printed = if cli.json {
                h.last_raw()?
            } else {
                h.last_text()?
            };
            match printed {
                Some(line) => println!("{line}"),
                // Nothing on stdout so `cosmic-dict last | wl-copy` copies nothing, not a banner.
                None => return Err(anyhow!("no history recorded")),
            }
            Ok(())
        }
        Subcommands::WipeHistory { history } => {
            let path = match history {
                Some(p) => p,
                None => history::default_history_path()?,
            };
            history::History::new(path).wipe()?;
            println!("history wiped");
            Ok(())
        }
    }
}

fn send_cli_cmd(socket: &PathBuf, cmd: IpcCommand, json_out: bool) -> Result<()> {
    let resp = ipc::send_command(socket, &cmd)?;
    if json_out {
        println!("{}", serde_json::to_string(&resp)?);
    } else {
        match &resp {
            IpcResponse::Ok {
                state,
                mode,
                lang,
                message,
            } => {
                println!("[{state} | {mode} | {lang}] {message}");
            }
            IpcResponse::Err { error } => {
                eprintln!("error: {error}");
                std::process::exit(1);
            }
        }
    }
    Ok(())
}

const IPC_IO_TIMEOUT: Duration = Duration::from_millis(50);
const IPC_MAX_LINE_BYTES: usize = 4096;

#[derive(Debug, PartialEq, Eq)]
enum IpcReadError {
    Eof,
    TimedOut,
    TooLong,
    Io(String),
}

fn read_bounded_ipc_line<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
) -> std::result::Result<String, IpcReadError> {
    let mut buf = Vec::new();
    match reader
        .by_ref()
        .take((max_bytes + 1) as u64)
        .read_until(b'\n', &mut buf)
    {
        Ok(0) => Err(IpcReadError::Eof),
        Ok(_) => {
            if buf.len() > max_bytes {
                Err(IpcReadError::TooLong)
            } else {
                String::from_utf8(buf)
                    .map_err(|e| IpcReadError::Io(format!("invalid UTF-8: {e}")))
            }
        }
        Err(e)
            if matches!(
                e.kind(),
                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
            ) =>
        {
            Err(IpcReadError::TimedOut)
        }
        Err(e) => Err(IpcReadError::Io(e.to_string())),
    }
}

fn live_final_delivery<'a>(
    mode: DictationMode,
    emitted_live: bool,
    trimmed: &'a str,
) -> Option<&'a str> {
    if trimmed.is_empty() {
        return None;
    }
    match (mode, emitted_live) {
        (DictationMode::Live, true) => None,
        (DictationMode::Live, false) => Some(trimmed),
        (DictationMode::Ptt, _) => Some(trimmed),
    }
}

/// A deferred text injection waiting for its modifier-release delay (`inject_delay_ms`) to elapse.
///
/// Scheduled so the main loop never blocks on `sleep`; delivery happens on a later poll iteration
/// once `due` passes, after any shortcut modifiers have been released.
struct PendingInject {
    text: String,
    due: Instant,
    last: bool,
}

fn schedule_pending_inject(
    text: String,
    origin: Instant,
    inject_delay_ms: u64,
    now: Instant,
    last: bool,
) -> PendingInject {
    let target = origin + Duration::from_millis(inject_delay_ms);
    let due = if target > now { target } else { now };
    PendingInject { text, due, last }
}

enum PendingOutcome {
    Empty,
    NotDue,
    DroppedBusy { chars: usize, state: &'static str },
    Ready(PendingInject),
}

fn poll_pending_inject(
    pending_slot: &mut Option<PendingInject>,
    session: &SessionState,
    now: Instant,
) -> PendingOutcome {
    let Some(pending) = pending_slot.take() else {
        return PendingOutcome::Empty;
    };
    if !matches!(session, SessionState::Idle | SessionState::Flashing { .. }) {
        return PendingOutcome::DroppedBusy {
            chars: pending.text.chars().count(),
            state: session.as_str(),
        };
    }
    if now < pending.due {
        *pending_slot = Some(pending);
        return PendingOutcome::NotDue;
    }
    PendingOutcome::Ready(pending)
}

fn configure_ipc_stream(stream: &UnixStream) -> Result<()> {
    stream
        .set_nonblocking(false)
        .context("set_nonblocking(false)")?;
    stream
        .set_read_timeout(Some(IPC_IO_TIMEOUT))
        .context("set_read_timeout")?;
    stream
        .set_write_timeout(Some(IPC_IO_TIMEOUT))
        .context("set_write_timeout")?;
    Ok(())
}

struct DaemonCtx {
    session: SessionState,
    mode: DictationMode,
    lang: String,
    pending_lang: Option<String>,
    inject_delay_ms: u64,
    wpm: u32,
    history: Option<history::History>,
    pending_inject: Option<PendingInject>,
    running: bool,
}

impl DaemonCtx {
    fn osd_view(&self) -> OsdView {
        match &self.session {
            SessionState::Idle => OsdView {
                visual: OsdVisualState::Idle,
                mode: self.mode,
                rms: 0.0,
                bands: [0.0; 3],
            },
            SessionState::Listening { rms, bands, .. } => OsdView {
                visual: OsdVisualState::Listening,
                mode: self.mode,
                rms: *rms,
                bands: *bands,
            },
            SessionState::Transcribing { .. } => OsdView {
                visual: OsdVisualState::Transcribing,
                mode: self.mode,
                rms: 0.0,
                bands: [0.0; 3],
            },
            SessionState::Flashing { is_error, .. } => OsdView {
                visual: if *is_error {
                    OsdVisualState::FlashError
                } else {
                    OsdVisualState::Idle
                },
                mode: self.mode,
                rms: 0.0,
                bands: [0.0; 3],
            },
        }
    }

    fn needs_animation_tick(&self, wayland: &WaylandHost) -> bool {
        wayland.is_mapped()
            || !matches!(self.session, SessionState::Idle)
    }

    fn expire_flash_if_due(&mut self, now: Instant) {
        if let SessionState::Flashing { deadline, .. } = self.session {
            if now >= deadline {
                self.session = SessionState::Idle;
            }
        }
    }

    fn flash_error(&mut self, msg: &str) {
        eprintln!("cosmic-dict: {msg}");
        self.session = SessionState::Flashing {
            deadline: Instant::now() + Duration::from_millis(900),
            is_error: true,
        };
    }

    /// Deliver saved transcript text directly through the Wayland virtual keyboard.
    fn deliver(&mut self, wayland: &mut WaylandHost, text: &str, last: bool) {
        let chars = text.chars().count();
        let started = Instant::now();
        match wayland.type_text(text, self.wpm) {
            Ok(keymaps) => {
                let inject_ms = started.elapsed().as_millis();
                if last {
                    eprintln!(
                        "cosmic-dict: typed last transcript ({chars} chars, inject={inject_ms}ms, keymaps={keymaps})"
                    );
                } else {
                    eprintln!(
                        "cosmic-dict: typed {chars} chars (inject={inject_ms}ms, keymaps={keymaps})"
                    );
                }
            }
            Err(e) => self.flash_error(&format!("Virtual keyboard error: {e}")),
        }
    }

    fn response_ok(&self, message: impl Into<String>) -> IpcResponse {
        IpcResponse::Ok {
            state: self.session.as_str().to_string(),
            mode: self.mode,
            lang: self.lang.clone(),
            message: message.into(),
        }
    }

    fn handle_ipc_stream(&mut self, stream: UnixStream, worker: &AsrWorker) {
        if let Err(e) = configure_ipc_stream(&stream) {
            eprintln!("cosmic-dict: ipc stream setup failed: {e:#}");
            return;
        }

        let mut reader = BufReader::new(stream);
        let resp = match read_bounded_ipc_line(&mut reader, IPC_MAX_LINE_BYTES) {
            Ok(line) => match serde_json::from_str::<IpcCommand>(line.trim_end()) {
                Ok(cmd) => self.handle_ipc_command(cmd, worker),
                Err(e) => IpcResponse::Err {
                    error: format!("invalid command: {e}"),
                },
            },
            Err(IpcReadError::Eof) => return,
            Err(IpcReadError::TimedOut) => {
                eprintln!("cosmic-dict: ipc client read timed out; dropping connection");
                return;
            }
            Err(IpcReadError::TooLong) => IpcResponse::Err {
                error: format!("request exceeds {IPC_MAX_LINE_BYTES} byte limit"),
            },
            Err(IpcReadError::Io(e)) => {
                eprintln!("cosmic-dict: ipc read failed: {e}");
                return;
            }
        };

        match serde_json::to_string(&resp) {
            Ok(mut out) => {
                out.push('\n');
                let mut stream = reader.into_inner();
                if let Err(e) = stream.write_all(out.as_bytes()).and_then(|_| stream.flush()) {
                    eprintln!("cosmic-dict: ipc write failed: {e}");
                }
            }
            Err(e) => {
                eprintln!("cosmic-dict: ipc response serialize failed: {e}");
            }
        }
    }

    fn handle_ipc_command(&mut self, cmd: IpcCommand, worker: &AsrWorker) -> IpcResponse {
        match cmd {
            IpcCommand::Status => self.response_ok("ok"),
            IpcCommand::TypeLast => {
                if !matches!(self.session, SessionState::Idle | SessionState::Flashing { .. }) {
                    return IpcResponse::Err {
                        error: format!("cannot type last while state is {}", self.session.as_str()),
                    };
                }
                match self.last_transcript_for_typing() {
                    Ok(text) => {
                        let chars = text.chars().count();
                        let now = Instant::now();
                        self.pending_inject = Some(schedule_pending_inject(
                            text,
                            now,
                            self.inject_delay_ms,
                            now,
                            true,
                        ));
                        self.response_ok(format!("typing last transcript ({chars} chars)"))
                    }
                    Err(e) => IpcResponse::Err {
                        error: e.to_string(),
                    },
                }
            }
            IpcCommand::Quit => {
                self.running = false;
                self.response_ok("shutting down")
            }
            IpcCommand::SetMode(new_mode) => {
                if matches!(self.session, SessionState::Listening { .. }) {
                    return IpcResponse::Err {
                        error: "stop recording before switching mode".into(),
                    };
                }
                self.mode = new_mode;
                self.response_ok(format!("mode set to {}", new_mode))
            }
            IpcCommand::SetWpm(new_wpm) => {
                self.wpm = new_wpm;
                if new_wpm == 0 {
                    self.response_ok("typing speed set to instant")
                } else {
                    self.response_ok(format!("typing speed set to {new_wpm} WPM"))
                }
            }
            IpcCommand::SetLang(new_lang) => {
                if matches!(self.session, SessionState::Listening { .. }) {
                    return IpcResponse::Err {
                        error: "stop recording before switching language".into(),
                    };
                }
                if let Err(e) = worker.send(AsrWork::SetLang {
                    lang: new_lang.clone(),
                }) {
                    return IpcResponse::Err {
                        error: format!("ASR worker unavailable: {e}"),
                    };
                }
                self.pending_lang = Some(new_lang);
                self.response_ok("language change requested")
            }
            IpcCommand::Toggle => match self.session {
                SessionState::Idle | SessionState::Flashing { .. } => self.start_listening(worker),
                SessionState::Listening { .. } => self.stop_listening(worker),
                SessionState::Transcribing { .. } => IpcResponse::Err {
                    error: "transcription in progress".into(),
                },
            },
            IpcCommand::Start => match self.session {
                SessionState::Idle | SessionState::Flashing { .. } => self.start_listening(worker),
                _ => IpcResponse::Err {
                    error: format!("cannot start while state is {}", self.session.as_str()),
                },
            },
            IpcCommand::Stop => match self.session {
                SessionState::Listening { .. } => self.stop_listening(worker),
                _ => IpcResponse::Err {
                    error: format!("cannot stop while state is {}", self.session.as_str()),
                },
            },
        }
    }

    /// Text for `TypeLast`: the latest history entry, or a loud error that also flashes the OSD.
    fn last_transcript_for_typing(&mut self) -> Result<String> {
        let Some(hist) = self.history.as_ref() else {
            let msg = "history is disabled (--no-history); nothing to type";
            self.flash_error(msg);
            return Err(anyhow!(msg));
        };
        match hist.last_text() {
            Ok(Some(text)) if !text.trim().is_empty() => Ok(text),
            Ok(_) => {
                let msg = "no history recorded";
                self.flash_error(msg);
                Err(anyhow!(msg))
            }
            Err(e) => {
                let msg = format!("history read failed: {e:#}");
                self.flash_error(&msg);
                Err(anyhow!(msg))
            }
        }
    }

    /// Inject a pending transcript once its modifier-release delay has elapsed.
    /// Runs on the main loop so neither IPC nor ASR delivery ever sleeps the poll loop.
    fn run_pending_inject(&mut self, wayland: &mut WaylandHost) {
        match poll_pending_inject(&mut self.pending_inject, &self.session, Instant::now()) {
            PendingOutcome::Empty | PendingOutcome::NotDue => {}
            PendingOutcome::DroppedBusy { chars, state } => {
                eprintln!(
                    "cosmic-dict: dropping pending inject ({chars} chars): session is {state}"
                );
            }
            PendingOutcome::Ready(pending) => {
                self.deliver(wayland, &pending.text, pending.last);
            }
        }
    }

    fn start_listening(&mut self, worker: &AsrWorker) -> IpcResponse {
        match AudioCapture::start() {
            Ok((capture, audio_rx)) => {
                if self.mode == DictationMode::Live {
                    if let Err(e) = worker.send(AsrWork::ResetLive) {
                        capture.stop();
                        self.flash_error(&format!("ASR worker unavailable: {e}"));
                        return IpcResponse::Err {
                            error: format!("ASR worker unavailable: {e}"),
                        };
                    }
                }
                self.session = SessionState::Listening {
                    capture,
                    audio_rx,
                    ptt_buffer: Vec::new(),
                    emitted_live: false,
                    feed_live_drop_count: 0,
                    rms: 0.0,
                    bands: [0.0; 3],
                };
                self.response_ok("listening")
            }
            Err(e) => {
                self.flash_error(&format!("Mic error: {e}"));
                IpcResponse::Err {
                    error: e.to_string(),
                }
            }
        }
    }

    fn stop_listening(&mut self, worker: &AsrWorker) -> IpcResponse {
        self.drain_audio_frames(worker);

        let SessionState::Listening {
            capture,
            ptt_buffer,
            emitted_live,
            feed_live_drop_count,
            ..
        } = std::mem::replace(&mut self.session, SessionState::Idle)
        else {
            return IpcResponse::Err {
                error: "not listening".into(),
            };
        };

        capture.stop();
        if feed_live_drop_count > 1 {
            eprintln!(
                "cosmic-dict: dropped {feed_live_drop_count} live audio frames (ASR worker unavailable)"
            );
        }

        let send_res = match self.mode {
            DictationMode::Ptt => worker.send(AsrWork::TranscribePtt { audio: ptt_buffer }),
            DictationMode::Live => worker.send(AsrWork::FinishLive),
        };

        if send_res.is_err() {
            self.flash_error("ASR worker stopped");
            return IpcResponse::Err {
                error: "ASR worker stopped".into(),
            };
        }

        self.session = SessionState::Transcribing {
            stopped_at: Instant::now(),
            emitted_live,
        };
        self.response_ok("transcribing")
    }

    fn drain_audio_frames(&mut self, worker: &AsrWorker) {
        let SessionState::Listening {
            ref audio_rx,
            ref mut ptt_buffer,
            ref mut feed_live_drop_count,
            ref mut rms,
            ref mut bands,
            ..
        } = self.session
        else {
            return;
        };

        while let Ok(frame) = audio_rx.try_recv() {
            *rms = frame.rms;
            *bands = frame.bands;

            match self.mode {
                DictationMode::Ptt => ptt_buffer.extend_from_slice(&frame.samples),
                DictationMode::Live => {
                    if let Err(e) = worker.send(AsrWork::FeedLive {
                        samples: frame.samples,
                    }) {
                        *feed_live_drop_count += 1;
                        if *feed_live_drop_count == 1 {
                            eprintln!("cosmic-dict: failed to send live audio to ASR worker: {e}");
                        }
                    }
                }
            }
        }
    }

    fn handle_lang_set(&mut self, lang: String, result: std::result::Result<(), String>) {
        if self.pending_lang.as_deref() == Some(lang.as_str()) {
            self.pending_lang = None;
        }
        match result {
            Ok(()) => {
                self.lang = lang;
                eprintln!("cosmic-dict: language set to {}", self.lang);
            }
            Err(e) => {
                let msg = format!("Language switch to {lang} failed: {e}");
                if matches!(self.session, SessionState::Idle | SessionState::Flashing { .. }) {
                    self.flash_error(&msg);
                } else {
                    eprintln!("cosmic-dict: {msg}");
                }
            }
        }
    }

    fn handle_final_text(&mut self, result: Result<String>, now: Instant) {
        let SessionState::Transcribing {
            stopped_at,
            emitted_live,
        } = self.session
        else {
            eprintln!(
                "cosmic-dict: ignoring stray FinalText while state is {}",
                self.session.as_str()
            );
            return;
        };

        match result {
            Ok(text) => {
                self.session = SessionState::Idle;

                let trimmed = text.trim();
                if trimmed.is_empty() {
                    return;
                }
                // Slice 1C: always-save history, written before injection, no silent fallbacks.
                if let Some(hist) = &self.history {
                    let ts = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    if let Err(e) = hist.append(ts, trimmed) {
                        eprintln!("cosmic-dict: history write failed: {e:#}");
                    }
                }
                let Some(to_inject) = live_final_delivery(self.mode, emitted_live, trimmed) else {
                    return;
                };

                self.pending_inject = Some(schedule_pending_inject(
                    to_inject.to_string(),
                    stopped_at,
                    self.inject_delay_ms,
                    now,
                    false,
                ));
            }
            Err(e) => {
                self.flash_error(&format!("Decode error: {e}"));
            }
        }
    }

    fn drain_asr_events(&mut self, worker: &AsrWorker, wayland: &mut WaylandHost) {
        while let Ok(ev) = worker.event_rx.try_recv() {
            match ev {
                AsrEvent::LangSet { lang, result } => {
                    self.handle_lang_set(lang, result);
                }
                AsrEvent::LiveChunk(Ok(chunk)) => {
                    if chunk.is_empty() {
                        continue;
                    }
                    if let SessionState::Listening {
                        ref mut emitted_live,
                        ..
                    } = self.session
                    {
                        *emitted_live = true;
                    }
                    // Live chunks are short incremental pieces; they keep the instant path.
                    if let Err(e) = wayland.type_text(&chunk, self.wpm) {
                        self.flash_error(&format!("Virtual keyboard error: {e}"));
                    }
                }
                AsrEvent::LiveChunk(Err(e)) => {
                    eprintln!("cosmic-dict: live chunk error: {e}");
                }
                AsrEvent::FinalText(res) => {
                    self.handle_final_text(res, Instant::now());
                }
            }
        }
    }
}

/// Resolve the initial OSD palette + optional live-theme watcher, failing loud at boot.
fn resolve_palette_source(
    args: &DaemonArgs,
) -> Result<([[f32; 4]; 4], Option<theme::ThemeWatcher>)> {
    if args.scheme == theme::ColorScheme::Classic && args.accent.is_some() {
        bail!("--scheme classic cannot be combined with --accent");
    }
    match args.scheme {
        theme::ColorScheme::Classic => Ok((theme::CLASSIC_PALETTE, None)),
        scheme => match &args.accent {
            Some(hex) => {
                let seed = theme::hex_to_linear(hex)?;
                Ok((theme::build_palette(seed, scheme), None))
            }
            None => {
                let watcher = theme::ThemeWatcher::new(scheme)?;
                Ok((watcher.palette(), Some(watcher)))
            }
        },
    }
}

fn run_daemon(args: DaemonArgs) -> Result<()> {
    if args.threads == 0 {
        bail!("--threads must be >= 1");
    }

    // Fail loudly at startup before entering the event loop if signals, audio, Wayland globals,
    // or the ASR model are missing/invalid. SignalFd blocks SIGINT/SIGTERM/SIGHUP before any thread spawns.
    let signal_fd = SignalFd::new()?;
    audio::verify_available()?;
    let (initial_palette, mut theme_watcher) = resolve_palette_source(&args)?;
    let history = if args.no_history {
        None
    } else {
        let path = match args.history.clone() {
            Some(p) => p,
            None => history::default_history_path()?,
        };
        let h = history::History::new(path);
        h.open_checked()?; // fail loud at boot if the history store is unwritable
        Some(h)
    };
    let dims = osd::OsdDimensions::from_scale(args.osd_scale);
    let mut wayland = WaylandHost::connect(args.anchor, dims, args.fade_in_ms, args.fade_out_ms)?;
    wayland.set_palette(initial_palette);
    let asr_engine = AsrEngine::load(
        args.engine,
        args.model.as_deref(),
        &args.lang,
        args.threads,
    )?;
    let socket_guard = SocketGuard::bind(&args.socket, !args.no_replace)?;
    let asr_worker = AsrWorker::spawn(asr_engine)?;

    let mut daemon = DaemonCtx {
        session: SessionState::Idle,
        mode: args.mode,
        lang: args.lang,
        pending_lang: None,
        inject_delay_ms: args.inject_delay_ms,
        wpm: args.wpm,
        history,
        pending_inject: None,
        running: true,
    };

    let mut last_tick = Instant::now();

    while daemon.running {
        let now = Instant::now();
        let dt = now.duration_since(last_tick).as_secs_f32().clamp(0.004, 0.05);
        last_tick = now;

        daemon.expire_flash_if_due(now);
        daemon.run_pending_inject(&mut wayland);
        if matches!(daemon.session, SessionState::Listening { .. }) {
            daemon.drain_audio_frames(&asr_worker);
        }
        wayland.step_and_render(&daemon.osd_view(), dt)?;

        let guard = wayland.prepare_read()?;
        // A pending `type-last` injection must not let poll() sleep forever while idle and unmapped.
        let timeout_ms = if daemon.needs_animation_tick(&wayland)
            || daemon.pending_inject.is_some()
        {
            16
        } else {
            -1
        };

        // Optional live-theme watcher FD pinned to a stable fixed slot (index 4); skipped by poll() when absent.
        let theme_slot: Option<usize> = theme_watcher.as_ref().map(|_| 4);
        let mut fds = [
            libc::pollfd {
                fd: wayland.raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: socket_guard.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: signal_fd.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: asr_worker.event_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: theme_watcher.as_ref().map(|w| w.raw_fd()).unwrap_or(-1),
                events: if theme_slot.is_some() { libc::POLLIN } else { 0 },
                revents: 0,
            },
        ];

        let poll_rc = unsafe {
            libc::poll(
                fds.as_mut_ptr(),
                fds.len() as libc::nfds_t,
                timeout_ms,
            )
        };
        if poll_rc < 0 {
            drop(guard);
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err.into());
        }

        let wl_revents = fds[0].revents;
        if (wl_revents & libc::POLLIN) != 0 {
            match guard.read() {
                Ok(_) => {}
                Err(wayland_client::backend::WaylandError::Io(e))
                    if e.kind() == std::io::ErrorKind::WouldBlock => {}
                Err(e) => return Err(e.into()),
            }
        } else {
            drop(guard);
        }
        wayland.dispatch_pending()?;
        if (wl_revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL)) != 0 {
            bail!("Wayland display connection closed");
        }

        if (fds[2].revents & libc::POLLIN) != 0 {
            if signal_fd.drain_signal().is_some() {
                daemon.running = false;
                break;
            }
        }

        if (fds[1].revents & libc::POLLIN) != 0 {
            while let Some(stream) = socket_guard.accept_nonblocking()? {
                daemon.handle_ipc_stream(stream, &asr_worker);
                if !daemon.running {
                    break;
                }
            }
        }

        if (fds[3].revents & libc::POLLIN) != 0 {
            asr_worker.drain_eventfd();
            daemon.drain_asr_events(&asr_worker, &mut wayland);
        }

        if let Some(slot) = theme_slot
            && (fds[slot].revents & libc::POLLIN) != 0
        {
            if let Some(next_palette) = theme_watcher.as_mut().and_then(|w| w.on_readable()) {
                wayland.set_palette(next_palette);
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asr_worker_transcribes_and_joins_cleanly_on_drop() {
        let engine = AsrEngine::load(EngineKind::Mock, None, "en-US", 4).unwrap();
        let worker = AsrWorker::spawn(engine).unwrap();

        worker
            .send(AsrWork::TranscribePtt {
                audio: vec![0.0; 16_000],
            })
            .unwrap();

        let mut pfd = [libc::pollfd {
            fd: worker.event_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        }];
        let rc = unsafe { libc::poll(pfd.as_mut_ptr(), 1, 1000) };
        assert_eq!(rc, 1);
        assert_ne!(pfd[0].revents & libc::POLLIN, 0);

        worker.drain_eventfd();
        match worker.event_rx.try_recv().unwrap() {
            AsrEvent::FinalText(Ok(text)) => assert!(text.contains("Hello from COSMIC")),
            _ => panic!("expected FinalText(Ok(..))"),
        }

        drop(worker);
    }

    #[test]
    fn scheme_defaults_to_monochrome() {
        assert_eq!(theme::ColorScheme::default(), theme::ColorScheme::Monochrome);
    }

    #[test]
    fn fade_ms_out_of_range_or_zero_fails_loud() {
        assert!(Cli::try_parse_from(["cosmic-dict", "daemon", "--fade-in-ms", "0"]).is_err());
        assert!(Cli::try_parse_from(["cosmic-dict", "daemon", "--fade-in-ms", "29"]).is_err());
        assert!(Cli::try_parse_from(["cosmic-dict", "daemon", "--fade-in-ms", "30"]).is_ok());
        assert!(Cli::try_parse_from(["cosmic-dict", "daemon", "--fade-out-ms", "2001"]).is_err());
        assert!(Cli::try_parse_from(["cosmic-dict", "daemon", "--fade-out-ms", "290"]).is_ok());
    }

    #[test]
    fn osd_scale_out_of_range_fails_loud() {
        assert!(Cli::try_parse_from(["cosmic-dict", "daemon", "--osd-scale", "49"]).is_err());
        assert!(Cli::try_parse_from(["cosmic-dict", "daemon", "--osd-scale", "301"]).is_err());
        assert!(Cli::try_parse_from(["cosmic-dict", "daemon", "--osd-scale", "0"]).is_err());
        assert!(Cli::try_parse_from(["cosmic-dict", "daemon", "--osd-scale", "50"]).is_ok());
        assert!(Cli::try_parse_from(["cosmic-dict", "daemon", "--osd-scale", "100"]).is_ok());
        assert!(Cli::try_parse_from(["cosmic-dict", "daemon", "--osd-scale", "300"]).is_ok());
    }

    #[test]
    fn classic_with_accent_fails_loud_at_boot() {
        let args = DaemonArgs {
            engine: EngineKind::Mock,
            model: None,
            threads: 4,
            mode: DictationMode::Ptt,
            lang: "auto".into(),
            anchor: OsdAnchor::Bottom,
            inject_delay_ms: 0,
            wpm: 0,
            no_replace: false,
            scheme: theme::ColorScheme::Classic,
            accent: Some("#FF00AA".to_string()),
            osd_scale: 100,
            fade_in_ms: 190,
            fade_out_ms: 290,
            history: None,
            no_history: false,
            socket: PathBuf::from("/tmp/cosmic-dict-unused.sock"),
        };
        assert!(resolve_palette_source(&args).is_err());
    }

    #[test]
    fn session_state_transitions_and_flash_expiry() {
        let mut ctx = DaemonCtx {
            session: SessionState::Idle,
            mode: DictationMode::Ptt,
            lang: "auto".into(),
            pending_lang: None,
            inject_delay_ms: 0,
            wpm: 0,
            history: None,
            pending_inject: None,
            running: true,
        };

        assert_eq!(ctx.session.as_str(), "idle");
        assert_eq!(ctx.osd_view().visual, OsdVisualState::Idle);

        ctx.flash_error("test failure");
        assert_eq!(ctx.session.as_str(), "idle");
        assert_eq!(ctx.osd_view().visual, OsdVisualState::FlashError);

        ctx.expire_flash_if_due(Instant::now() + Duration::from_secs(2));
        assert!(matches!(ctx.session, SessionState::Idle));
        assert_eq!(ctx.osd_view().visual, OsdVisualState::Idle);
    }

    fn test_ctx(history: Option<history::History>) -> DaemonCtx {
        DaemonCtx {
            session: SessionState::Idle,
            mode: DictationMode::Ptt,
            lang: "auto".into(),
            pending_lang: None,
            inject_delay_ms: 0,
            wpm: 0,
            history,
            pending_inject: None,
            running: true,
        }
    }

    #[test]
    fn type_last_fails_loud_on_empty_or_disabled_history() {
        let worker = AsrWorker::spawn(
            AsrEngine::load(EngineKind::Mock, None, "en-US", 4).unwrap(),
        )
        .unwrap();
        let dir = std::env::temp_dir().join(format!("cosmic-dict-typelast-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("history.jsonl");

        // Store never written (file missing) → Err reply, error flash, nothing scheduled.
        let mut ctx = test_ctx(Some(history::History::new(path.clone())));
        let resp = ctx.handle_ipc_command(IpcCommand::TypeLast, &worker);
        assert!(
            matches!(resp, IpcResponse::Err { ref error } if error == "no history recorded"),
            "{resp:?}"
        );
        assert_eq!(ctx.osd_view().visual, OsdVisualState::FlashError);
        assert!(ctx.pending_inject.is_none());

        // Store created but empty → same loud failure.
        let h = history::History::new(path.clone());
        h.open_checked().unwrap();
        let mut ctx = test_ctx(Some(h));
        let resp = ctx.handle_ipc_command(IpcCommand::TypeLast, &worker);
        assert!(
            matches!(resp, IpcResponse::Err { ref error } if error == "no history recorded"),
            "{resp:?}"
        );
        assert_eq!(ctx.osd_view().visual, OsdVisualState::FlashError);
        assert!(ctx.pending_inject.is_none());

        // Daemon booted with --no-history → explicit error, nothing scheduled.
        let mut ctx = test_ctx(None);
        let resp = ctx.handle_ipc_command(IpcCommand::TypeLast, &worker);
        assert!(
            matches!(resp, IpcResponse::Err { ref error } if error.contains("history is disabled")),
            "{resp:?}"
        );
        assert!(ctx.pending_inject.is_none());

        // One entry → Ok reply and a pending injection carrying exactly that text.
        let h = history::History::new(path.clone());
        h.append(1, "hola mundo").unwrap();
        let mut ctx = test_ctx(Some(h));
        ctx.inject_delay_ms = 50;
        let resp = ctx.handle_ipc_command(IpcCommand::TypeLast, &worker);
        match resp {
            IpcResponse::Ok { message, .. } => {
                assert_eq!(message, "typing last transcript (10 chars)")
            }
            other => panic!("expected Ok reply, got {other:?}"),
        }
        let pending = ctx.pending_inject.as_ref().expect("pending injection scheduled");
        assert_eq!(pending.text, "hola mundo");

        drop(worker);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn default_model_dir_points_to_xdg_or_local_share() {
        let path = default_model_dir();
        assert!(path.ends_with("cosmic-dict/models/parakeet-redux-c"));
    }

    #[test]
    fn daemon_cli_rejects_removed_backend_flag_and_defaults_to_parakeet() {
        assert!(
            Cli::try_parse_from(["cosmic-dict", "daemon", "--backend"]).is_err(),
            "--backend flag must not exist"
        );
        let cli = Cli::try_parse_from([
            "cosmic-dict",
            "daemon",
            "--model",
            "/tmp/parakeet-redux-c",
            "--scheme",
            "triadic",
        ])
        .unwrap();
        match cli.command {
            Subcommands::Daemon {
                engine,
                model,
                scheme,
                ..
            } => {
                assert_eq!(engine, EngineKind::Parakeet);
                assert_eq!(model, Some(PathBuf::from("/tmp/parakeet-redux-c")));
                assert_eq!(scheme, theme::ColorScheme::Triadic);
            }
            other => panic!("expected Daemon command, got {other:?}"),
        }
    }

    fn listening_state() -> SessionState {
        let (_tx, rx) = std_mpsc::channel();
        SessionState::Listening {
            capture: AudioCapture::dummy(),
            audio_rx: rx,
            ptt_buffer: Vec::new(),
            emitted_live: false,
            feed_live_drop_count: 0,
            rms: 0.0,
            bands: [0.0; 3],
        }
    }

    #[test]
    fn type_last_refused_while_listening_or_transcribing() {
        let worker = AsrWorker::spawn(
            AsrEngine::load(EngineKind::Mock, None, "en-US", 4).unwrap(),
        )
        .unwrap();
        let dir =
            std::env::temp_dir().join(format!("cosmic-dict-typelast-busy-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let h = history::History::new(dir.join("history.jsonl"));
        h.open_checked().unwrap();
        h.append(1, "saved transcript").unwrap();

        let mut ctx = test_ctx(Some(h));
        ctx.session = listening_state();
        let resp = ctx.handle_ipc_command(IpcCommand::TypeLast, &worker);
        assert!(
            matches!(resp, IpcResponse::Err { ref error } if error.contains("listening")),
            "{resp:?}"
        );
        assert!(ctx.pending_inject.is_none());
        assert_eq!(ctx.session.as_str(), "listening");

        ctx.session = SessionState::Transcribing {
            stopped_at: Instant::now(),
            emitted_live: false,
        };
        let resp = ctx.handle_ipc_command(IpcCommand::TypeLast, &worker);
        assert!(
            matches!(resp, IpcResponse::Err { ref error } if error.contains("transcribing")),
            "{resp:?}"
        );
        assert!(ctx.pending_inject.is_none());
        assert_eq!(ctx.session.as_str(), "transcribing");

        // Defensive check inside run_pending_inject helper drops queued injection if session became busy.
        let now = Instant::now();
        let mut slot = Some(schedule_pending_inject(
            "stale".to_string(),
            now,
            0,
            now,
            true,
        ));
        assert!(matches!(
            poll_pending_inject(&mut slot, &ctx.session, now),
            PendingOutcome::DroppedBusy {
                chars: 5,
                state: "transcribing"
            }
        ));
        assert!(slot.is_none());

        drop(worker);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn live_final_delivery_never_repeats_emitted_chunks() {
        assert_eq!(
            live_final_delivery(DictationMode::Ptt, false, "hello world"),
            Some("hello world")
        );
        assert_eq!(
            live_final_delivery(DictationMode::Ptt, true, "hello world"),
            Some("hello world")
        );
        assert_eq!(
            live_final_delivery(DictationMode::Live, false, "hello world"),
            Some("hello world")
        );
        assert_eq!(
            live_final_delivery(DictationMode::Live, true, "hello world"),
            None
        );
        assert_eq!(live_final_delivery(DictationMode::Live, false, ""), None);
    }

    #[test]
    fn set_lang_refused_while_listening() {
        let worker = AsrWorker::spawn(
            AsrEngine::load(EngineKind::Mock, None, "en-US", 4).unwrap(),
        )
        .unwrap();
        let mut ctx = test_ctx(None);
        ctx.lang = "en-US".into();
        ctx.session = listening_state();

        let resp = ctx.handle_ipc_command(IpcCommand::SetLang("es-US".into()), &worker);
        assert!(
            matches!(resp, IpcResponse::Err { ref error } if error.contains("stop recording before switching language")),
            "{resp:?}"
        );
        assert_eq!(ctx.lang, "en-US");
        assert!(ctx.pending_lang.is_none());

        drop(worker);
    }

    #[test]
    fn lang_set_event_updates_lang() {
        let worker = AsrWorker::spawn(
            AsrEngine::load(EngineKind::Mock, None, "auto", 4).unwrap(),
        )
        .unwrap();
        let mut ctx = test_ctx(None);

        let resp = ctx.handle_ipc_command(IpcCommand::SetLang("es-US".into()), &worker);
        assert!(
            matches!(resp, IpcResponse::Ok { ref message, .. } if message == "language change requested"),
            "{resp:?}"
        );
        assert_eq!(ctx.lang, "auto");
        assert_eq!(ctx.pending_lang.as_deref(), Some("es-US"));

        let mut pfd = [libc::pollfd {
            fd: worker.event_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        }];
        let rc = unsafe { libc::poll(pfd.as_mut_ptr(), 1, 1000) };
        assert_eq!(rc, 1);
        worker.drain_eventfd();

        match worker.event_rx.try_recv().unwrap() {
            AsrEvent::LangSet { lang, result } => {
                assert_eq!(lang, "es-US");
                ctx.handle_lang_set(lang, result);
            }
            _ => panic!("expected AsrEvent::LangSet"),
        }
        assert_eq!(ctx.lang, "es-US");
        assert!(ctx.pending_lang.is_none());

        // Failure leaves self.lang unchanged and flashes an OSD error when idle.
        ctx.pending_lang = Some("fr-FR".into());
        ctx.handle_lang_set("fr-FR".into(), Err("unsupported".into()));
        assert_eq!(ctx.lang, "es-US");
        assert!(ctx.pending_lang.is_none());
        assert_eq!(ctx.osd_view().visual, OsdVisualState::FlashError);

        drop(worker);
    }

    #[test]
    fn ipc_line_cap_rejects_oversized_request() {
        let ok_payload = format!("{}\n", r#"{"cmd":"status"}"#);
        let mut ok_reader = BufReader::new(ok_payload.as_bytes());
        assert_eq!(
            read_bounded_ipc_line(&mut ok_reader, IPC_MAX_LINE_BYTES).unwrap(),
            ok_payload
        );

        let exact_payload = "a".repeat(IPC_MAX_LINE_BYTES - 1) + "\n";
        assert_eq!(exact_payload.len(), IPC_MAX_LINE_BYTES);
        let mut exact_reader = BufReader::new(exact_payload.as_bytes());
        assert_eq!(
            read_bounded_ipc_line(&mut exact_reader, IPC_MAX_LINE_BYTES).unwrap(),
            exact_payload
        );

        let oversized = "a".repeat(IPC_MAX_LINE_BYTES) + "\n";
        assert_eq!(oversized.len(), IPC_MAX_LINE_BYTES + 1);
        let mut over_reader = BufReader::new(oversized.as_bytes());
        assert_eq!(
            read_bounded_ipc_line(&mut over_reader, IPC_MAX_LINE_BYTES),
            Err(IpcReadError::TooLong)
        );

        let oversized_no_nl = "b".repeat(IPC_MAX_LINE_BYTES + 128);
        let mut over_no_nl_reader = BufReader::new(oversized_no_nl.as_bytes());
        assert_eq!(
            read_bounded_ipc_line(&mut over_no_nl_reader, IPC_MAX_LINE_BYTES),
            Err(IpcReadError::TooLong)
        );

        let mut empty_reader = BufReader::new(&[][..]);
        assert_eq!(
            read_bounded_ipc_line(&mut empty_reader, IPC_MAX_LINE_BYTES),
            Err(IpcReadError::Eof)
        );
    }

    #[test]
    fn final_text_ignored_outside_transcribing() {
        let dir =
            std::env::temp_dir().join(format!("cosmic-dict-stray-final-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let hist_path = dir.join("history.jsonl");
        let h = history::History::new(hist_path.clone());
        h.open_checked().unwrap();

        let mut ctx = test_ctx(Some(h));
        let now = Instant::now();

        // Idle -> ignored
        ctx.handle_final_text(Ok("stray idle".into()), now);
        assert!(matches!(ctx.session, SessionState::Idle));
        assert!(ctx.pending_inject.is_none());

        // Listening -> session preserved, no delivery, no history
        ctx.session = listening_state();
        ctx.handle_final_text(Ok("stray listening".into()), now);
        assert_eq!(ctx.session.as_str(), "listening");
        assert!(ctx.pending_inject.is_none());

        ctx.handle_final_text(Err(anyhow!("stray err")), now);
        assert_eq!(ctx.session.as_str(), "listening");
        assert!(ctx.pending_inject.is_none());

        // Flashing -> ignored
        ctx.session = SessionState::Flashing {
            deadline: now + Duration::from_secs(1),
            is_error: true,
        };
        ctx.handle_final_text(Ok("stray flashing".into()), now);
        assert_eq!(ctx.osd_view().visual, OsdVisualState::FlashError);
        assert!(ctx.pending_inject.is_none());

        let check = history::History::new(hist_path);
        assert_eq!(check.last_raw().unwrap(), None);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pending_delivery_respects_due_time() {
        let stopped_at = Instant::now();
        let before_due = stopped_at + Duration::from_millis(50);
        let at_due = stopped_at + Duration::from_millis(180);

        let mut slot = Some(schedule_pending_inject(
            "hello cosmic".to_string(),
            stopped_at,
            180,
            before_due,
            false,
        ));

        assert!(matches!(
            poll_pending_inject(&mut slot, &SessionState::Idle, before_due),
            PendingOutcome::NotDue
        ));
        assert!(slot.is_some(), "pending inject must remain queued until due");

        match poll_pending_inject(&mut slot, &SessionState::Idle, at_due) {
            PendingOutcome::Ready(pending) => {
                assert_eq!(pending.text, "hello cosmic");
                assert!(!pending.last);
            }
            _ => panic!("expected Ready once due time reached"),
        }
        assert!(slot.is_none());

        // When stop->decode already exceeded inject_delay_ms, due clamps to now (ready immediately).
        let later = stopped_at + Duration::from_millis(300);
        let mut immediate_slot = Some(schedule_pending_inject(
            "fast".to_string(),
            stopped_at,
            180,
            later,
            false,
        ));
        assert!(matches!(
            poll_pending_inject(&mut immediate_slot, &SessionState::Idle, later),
            PendingOutcome::Ready(_)
        ));
    }
}
