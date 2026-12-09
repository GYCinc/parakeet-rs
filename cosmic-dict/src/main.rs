mod asr;
mod audio;
mod clipboard;
mod focus;
mod inject;
mod ipc;
mod history;
mod osd;
mod theme;

use anyhow::{Context, Result, anyhow, bail};
use clap::{Parser, Subcommand};
use std::io::{BufRead, BufReader, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::{Arc, mpsc as std_mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use asr::{AsrEngine, BackendKind, EngineKind};
use audio::AudioCapture;
use focus::DeliveryTarget;
use ipc::{Command as IpcCommand, DictationMode, Response as IpcResponse, SocketGuard};
use osd::{OsdAnchor, OsdView, OsdVisualState, WaylandHost};

#[derive(Parser, Debug)]
#[command(
    name = "cosmic-dict",
    version,
    about = "COSMIC Wayland dictation daemon & floating Cosmic Nebula Overlay OSD powered by parakeet-rs"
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
        #[arg(long, value_enum, default_value_t = EngineKind::Tdt)]
        engine: EngineKind,

        #[arg(long, value_enum, default_value_t = BackendKind::OrtCpu)]
        backend: BackendKind,

        /// Path to the model directory (defaults to $XDG_DATA_HOME/cosmic-dict/models/parakeet-redux-onnx for tdt).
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
        reply: std_mpsc::SyncSender<Result<()>>,
    },
    ResetLive,
    FeedLive {
        samples: Vec<f32>,
    },
    FinishLive {
        ptt_fallback: Vec<f32>,
    },
    TranscribePtt {
        audio: Vec<f32>,
    },
    Shutdown,
}

enum AsrEvent {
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
    true_streaming: bool,
    handle: Option<JoinHandle<()>>,
}

impl AsrWorker {
    fn spawn(mut engine: AsrEngine) -> Result<Self> {
        let true_streaming = engine.supports_true_streaming();
        let (work_tx, work_rx) = std_mpsc::channel::<AsrWork>();
        let (event_tx, event_rx) = std_mpsc::channel::<AsrEvent>();
        let event_fd = Arc::new(EventFd::new()?);
        let worker_event_fd = Arc::clone(&event_fd);

        let handle = std::thread::Builder::new()
            .name("cosmic-dict-asr".into())
            .spawn(move || {
                while let Ok(work) = work_rx.recv() {
                    match work {
                        AsrWork::SetLang { lang, reply } => {
                            let _ = reply.send(engine.set_lang(&lang));
                        }
                        AsrWork::ResetLive => {
                            engine.reset_live();
                        }
                        AsrWork::FeedLive { samples } => {
                            let res = engine.feed_live(&samples);
                            let _ = event_tx.send(AsrEvent::LiveChunk(res));
                            worker_event_fd.notify();
                        }
                        AsrWork::FinishLive { ptt_fallback } => {
                            let res = engine.finish_live(ptt_fallback);
                            let _ = event_tx.send(AsrEvent::FinalText(res));
                            worker_event_fd.notify();
                        }
                        AsrWork::TranscribePtt { audio } => {
                            let res = engine.transcribe_ptt(audio);
                            let _ = event_tx.send(AsrEvent::FinalText(res));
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
            true_streaming,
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
            let _ = tx.send(AsrWork::Shutdown);
            drop(tx);
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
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

fn default_tdt_model_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("cosmic-dict/models/parakeet-redux-onnx");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.is_empty() {
            return PathBuf::from(home).join(".local/share/cosmic-dict/models/parakeet-redux-onnx");
        }
    }
    PathBuf::from(".local/share/cosmic-dict/models/parakeet-redux-onnx")
}

fn default_cpu_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().min(4))
        .unwrap_or(4)
}

struct DaemonArgs {
    engine: EngineKind,
    backend: BackendKind,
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

fn main() -> Result<()> {
    let cli = Cli::parse();
    let socket = cli.socket.unwrap_or_else(ipc::default_socket_path);

    match cli.command {
        Subcommands::Daemon {
            engine,
            backend,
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
            let model = match (engine, model) {
                (EngineKind::Mock, m) => m,
                (EngineKind::Tdt, None) => Some(default_tdt_model_dir()),
                (_, Some(dir)) => Some(dir),
                (_, None) => bail!("--model <DIR> is required when --engine is {engine}"),
            };
            let args = DaemonArgs {
                engine,
                backend,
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
        Subcommands::Toggle => send_cli_cmd(&socket, IpcCommand::Toggle, cli.json),
        Subcommands::Start => send_cli_cmd(&socket, IpcCommand::Start, cli.json),
        Subcommands::Stop => send_cli_cmd(&socket, IpcCommand::Stop, cli.json),
        Subcommands::Mode { mode } => send_cli_cmd(&socket, IpcCommand::SetMode(mode), cli.json),
        Subcommands::Lang { lang } => send_cli_cmd(&socket, IpcCommand::SetLang(lang), cli.json),
        Subcommands::Wpm { wpm } => send_cli_cmd(&socket, IpcCommand::SetWpm(wpm), cli.json),
        Subcommands::Status => send_cli_cmd(&socket, IpcCommand::Status, cli.json),
        Subcommands::TypeLast => send_cli_cmd(&socket, IpcCommand::TypeLast, cli.json),
        Subcommands::Quit => send_cli_cmd(&socket, IpcCommand::Quit, cli.json),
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

/// A `type-last` injection waiting for its modifier-release delay (`inject_delay_ms`) to elapse.
///
/// Scheduled from the IPC handler so the reply is sent immediately; the main loop performs the
/// actual `type_text` once `due` passes, after the shortcut's modifiers have been released.
struct PendingInject {
    text: String,
    due: Instant,
}

struct DaemonCtx {
    session: SessionState,
    mode: DictationMode,
    lang: String,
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

    /// Brief (~350 ms) visible pulse for "saved to history, nothing focused": the `FlashError`
    /// visual is the only non-`Idle` state `NebulaAnim::step` maps, so no shader changes are needed.
    fn flash_saved(&mut self) {
        self.session = SessionState::Flashing {
            deadline: Instant::now() + Duration::from_millis(350),
            is_error: true,
        };
    }

    /// Slice 1D: delivery-time routing for dictation transcripts and `type-last`.
    ///
    /// History was already written by the caller, so skipping is lossless. Focus is synced here
    /// (never at `start`): a roundtrip drains pending toplevel events, then the activated window's
    /// `app_id` selects the delivery mode.
    fn deliver(&mut self, wayland: &mut WaylandHost, text: &str, last: bool) {
        if let Err(e) = wayland.sync_focus() {
            self.flash_error(&format!("Wayland focus sync failed: {e}"));
            return;
        }
        let app_id = wayland.focused_app_id().map(str::to_owned);
        let target = DeliveryTarget::from_app_id(app_id.as_deref());
        let chars = text.chars().count();
        match target {
            DeliveryTarget::None => {
                eprintln!(
                    "cosmic-dict: skipped injection ({chars} chars, target=none — saved to history)"
                );
                self.flash_saved();
            }
            DeliveryTarget::Instant => {
                let inject_t0 = Instant::now();
                match wayland.type_text(text, self.wpm) {
                    Ok(keymaps) => {
                        let inject_ms = inject_t0.elapsed().as_millis();
                        let target_id = app_id.as_deref().unwrap_or("?");
                        if last {
                            eprintln!(
                                "cosmic-dict: typed last transcript ({chars} chars, inject={inject_ms}ms, keymaps={keymaps}, target={target_id}, mode={})",
                                target.mode()
                            );
                        } else {
                            eprintln!(
                                "cosmic-dict: typed {chars} chars (inject={inject_ms}ms, keymaps={keymaps}, target={target_id}, mode={})",
                                target.mode()
                            );
                        }
                    }
                    Err(e) => self.flash_error(&format!("Virtual keyboard error: {e}")),
                }
            }
            DeliveryTarget::Chromium => match wayland.paste_text(text) {
                Ok(stats) => {
                    let target_id = app_id.as_deref().unwrap_or("?");
                    if last {
                        eprintln!(
                            "cosmic-dict: pasted last transcript ({} chars, paste={}ms, target={target_id}, mode=paste, clipboard_restored={})",
                            stats.chars, stats.millis, stats.restored
                        );
                    } else {
                        eprintln!(
                            "cosmic-dict: pasted {} chars (paste={}ms, target={target_id}, mode=paste, clipboard_restored={})",
                            stats.chars, stats.millis, stats.restored
                        );
                    }
                }
                Err(e) => self.flash_error(&format!("Clipboard paste error: {e}")),
            },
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
        let _ = stream.set_nonblocking(false);
        let timeout = Some(Duration::from_millis(500));
        let _ = stream.set_read_timeout(timeout);
        let _ = stream.set_write_timeout(timeout);

        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            return;
        }
        let resp = match serde_json::from_str::<IpcCommand>(line.trim_end()) {
            Ok(cmd) => self.handle_ipc_command(cmd, worker),
            Err(e) => IpcResponse::Err {
                error: format!("invalid command: {e}"),
            },
        };
        if let Ok(mut out) = serde_json::to_string(&resp) {
            out.push('\n');
            let mut stream = reader.into_inner();
            let _ = stream.write_all(out.as_bytes());
            let _ = stream.flush();
        }
    }

    fn handle_ipc_command(&mut self, cmd: IpcCommand, worker: &AsrWorker) -> IpcResponse {
        match cmd {
            IpcCommand::Status => self.response_ok("ok"),
            IpcCommand::TypeLast => match self.last_transcript_for_typing() {
                Ok(text) => {
                    let chars = text.chars().count();
                    self.pending_inject = Some(PendingInject {
                        text,
                        due: Instant::now() + Duration::from_millis(self.inject_delay_ms),
                    });
                    self.response_ok(format!("typing last transcript ({chars} chars)"))
                }
                Err(e) => IpcResponse::Err {
                    error: e.to_string(),
                },
            },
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
                let (tx, rx) = std_mpsc::sync_channel(1);
                if worker
                    .send(AsrWork::SetLang {
                        lang: new_lang.clone(),
                        reply: tx,
                    })
                    .is_err()
                {
                    return IpcResponse::Err {
                        error: "ASR worker unavailable".into(),
                    };
                }
                match rx.recv_timeout(Duration::from_secs(2)) {
                    Ok(Ok(())) => {
                        self.lang = new_lang.clone();
                        self.response_ok(format!("language set to {new_lang}"))
                    }
                    Ok(Err(e)) => IpcResponse::Err {
                        error: e.to_string(),
                    },
                    Err(_) => IpcResponse::Err {
                        error: "ASR worker timed out setting language".into(),
                    },
                }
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

    /// Inject a pending `type-last` transcript once its modifier-release delay has elapsed.
    /// Runs on the main loop so the IPC reply is immediate and the CLI never blocks on typing.
    fn run_pending_inject(&mut self, wayland: &mut WaylandHost) {
        let Some(pending) = self.pending_inject.take() else {
            return;
        };
        if Instant::now() < pending.due {
            self.pending_inject = Some(pending); // not due yet — retry on the next tick
            return;
        }
        // Slice 1D: route by the toplevel that is focused at delivery time.
        self.deliver(wayland, &pending.text, true);
    }

    fn start_listening(&mut self, worker: &AsrWorker) -> IpcResponse {
        match AudioCapture::start() {
            Ok((capture, audio_rx)) => {
                if self.mode == DictationMode::Live {
                    let _ = worker.send(AsrWork::ResetLive);
                }
                self.session = SessionState::Listening {
                    capture,
                    audio_rx,
                    ptt_buffer: Vec::new(),
                    emitted_live: false,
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
            ..
        } = std::mem::replace(&mut self.session, SessionState::Idle)
        else {
            return IpcResponse::Err {
                error: "not listening".into(),
            };
        };

        capture.stop();

        let send_res = match self.mode {
            DictationMode::Ptt => worker.send(AsrWork::TranscribePtt { audio: ptt_buffer }),
            DictationMode::Live => worker.send(AsrWork::FinishLive {
                ptt_fallback: ptt_buffer,
            }),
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
                    if worker.true_streaming {
                        let _ = worker.send(AsrWork::FeedLive {
                            samples: frame.samples,
                        });
                    } else {
                        ptt_buffer.extend_from_slice(&frame.samples);
                    }
                }
            }
        }
    }

    fn drain_asr_events(&mut self, worker: &AsrWorker, wayland: &mut WaylandHost) {
        while let Ok(ev) = worker.event_rx.try_recv() {
            match ev {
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
                AsrEvent::FinalText(Ok(text)) => {
                    let (stopped_at, emitted_live) = match self.session {
                        SessionState::Transcribing {
                            stopped_at,
                            emitted_live,
                        } => (Some(stopped_at), emitted_live),
                        _ => (None, false),
                    };
                    self.session = SessionState::Idle;

                    let trimmed = text.trim();
                    if trimmed.is_empty() {
                        continue;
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
                    let to_inject = if self.mode == DictationMode::Live && emitted_live {
                        text.as_str()
                    } else {
                        trimmed
                    };

                    if let Some(stopped_at) = stopped_at {
                        let min_delay = Duration::from_millis(self.inject_delay_ms);
                        if let Some(remaining) = min_delay.checked_sub(stopped_at.elapsed()) {
                            std::thread::sleep(remaining);
                        }
                    }

                    // Slice 1D: delivery-time routing (focus synced here, never at `start`).
                    self.deliver(wayland, to_inject, false);
                }
                AsrEvent::FinalText(Err(e)) => {
                    self.flash_error(&format!("Decode error: {e}"));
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
    // Set before spawning any threads (Rayon / ORT / Wayland / ASR).
    unsafe {
        std::env::set_var("RAYON_NUM_THREADS", args.threads.to_string());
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
        args.backend,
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
        let engine = AsrEngine::load(EngineKind::Mock, BackendKind::OrtCpu, None, "en-US", 4).unwrap();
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
            backend: BackendKind::OrtCpu,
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
            AsrEngine::load(EngineKind::Mock, BackendKind::OrtCpu, None, "en-US", 4).unwrap(),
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
    fn default_tdt_model_dir_points_to_xdg_or_local_share() {
        let path = default_tdt_model_dir();
        assert!(path.ends_with("cosmic-dict/models/parakeet-redux-onnx"));
    }
}
