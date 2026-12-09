use crate::clipboard::{self, Clipboard, SourceEntry};
use crate::focus::FocusTracker;
use crate::inject::VirtualKeyboard;
use crate::ipc::DictationMode;
use anyhow::Context as _;
use bytemuck::{Pod, Zeroable};
use clap::ValueEnum;
use raw_window_handle::{
    RawDisplayHandle, RawWindowHandle, WaylandDisplayHandle, WaylandWindowHandle,
};
use std::future::Future;
use std::os::fd::{AsFd, AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::pin::pin;
use std::ptr::NonNull;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread::Thread;
use std::time::{Duration, Instant};
use wayland_client::backend::{ObjectId, ReadEventsGuard, WaylandError};
use wayland_client::globals::{GlobalList, GlobalListContents, registry_queue_init};
use wayland_client::protocol::wl_compositor::WlCompositor;
use wayland_client::protocol::wl_region::WlRegion;
use wayland_client::protocol::wl_registry::WlRegistry;
use wayland_client::protocol::wl_seat::WlSeat;
use wayland_client::protocol::wl_surface::WlSurface;
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle};
use cosmic_protocols::toplevel_info::v1::client::zcosmic_toplevel_handle_v1::{
    Event as CosmicToplevelEvent, ZcosmicToplevelHandleV1,
};
use cosmic_protocols::toplevel_info::v1::client::zcosmic_toplevel_info_v1::{
    Event as ToplevelInfoEvent, ZcosmicToplevelInfoV1,
};
use wayland_protocols::ext::foreign_toplevel_list::v1::client::ext_foreign_toplevel_handle_v1::{
    Event as ToplevelHandleEvent, ExtForeignToplevelHandleV1,
};
use wayland_protocols::ext::foreign_toplevel_list::v1::client::ext_foreign_toplevel_list_v1::{
    Event as ToplevelListEvent, ExtForeignToplevelListV1,
};
use wayland_protocols::ext::foreign_toplevel_list::v1::client::ext_foreign_toplevel_list_v1 as ext_foreign_toplevel_list_v1;
use wayland_protocols::ext::data_control::v1::client::ext_data_control_device_v1::{
    self, Event as DataControlDeviceEvent, ExtDataControlDeviceV1,
};
use wayland_protocols::ext::data_control::v1::client::ext_data_control_manager_v1::ExtDataControlManagerV1;
use wayland_protocols::ext::data_control::v1::client::ext_data_control_offer_v1::{
    Event as DataControlOfferEvent, ExtDataControlOfferV1,
};
use wayland_protocols::ext::data_control::v1::client::ext_data_control_source_v1::{
    Event as DataControlSourceEvent, ExtDataControlSourceV1,
};
use wayland_protocols_misc::zwp_virtual_keyboard_v1::client::{
    zwp_virtual_keyboard_manager_v1::ZwpVirtualKeyboardManagerV1,
    zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1,
};
use wayland_protocols_wlr::layer_shell::v1::client::{
    zwlr_layer_shell_v1::{Layer, ZwlrLayerShellV1},
    zwlr_layer_surface_v1::{self, Anchor, KeyboardInteractivity, ZwlrLayerSurfaceV1},
};

const BASE_LOGICAL_W: u32 = 570;
const BASE_LOGICAL_H: u32 = 210;
const BUFFER_SCALE: i32 = 2;

/// Single source of truth for OSD geometry, derived from `--osd-scale`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OsdDimensions {
    pub logical_w: u32,
    pub logical_h: u32,
    pub phys_w: u32,
    pub phys_h: u32,
}

impl OsdDimensions {
    /// Rounded scaling `(base * scale + 50) / 100`; both axes scale identically so aspect is preserved.
    pub fn from_scale(scale: u32) -> Self {
        let logical_w = (BASE_LOGICAL_W * scale + 50) / 100;
        let logical_h = (BASE_LOGICAL_H * scale + 50) / 100;
        let phys_w = logical_w * BUFFER_SCALE as u32;
        let phys_h = logical_h * BUFFER_SCALE as u32;
        Self {
            logical_w,
            logical_h,
            phys_w,
            phys_h,
        }
    }
}

const NEBULA_WGSL: &str = include_str!("cosmic_nebula.wgsl");

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Default)]
pub enum OsdAnchor {
    #[default]
    Bottom,
    Top,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OsdVisualState {
    Idle,
    Listening,
    Transcribing,
    FlashError,
}

#[derive(Debug, Clone, Copy)]
pub struct OsdView {
    pub visual: OsdVisualState,
    pub mode: DictationMode,
    pub rms: f32,
    pub bands: [f32; 3],
}

impl Default for OsdView {
    fn default() -> Self {
        Self {
            visual: OsdVisualState::Idle,
            mode: DictationMode::Ptt,
            rms: 0.0,
            bands: [0.0; 3],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct NebulaUniforms {
    pub resolution: [f32; 2],
    pub time: f32,
    pub opacity: f32,
    pub rms: f32,
    pub listen_blend: f32,
    pub error_blend: f32,
    pub mode_live: f32,
    pub bands: [f32; 4],
    pub palette: [[f32; 4]; 4],
}


#[derive(Debug, Clone)]
pub struct NebulaAnim {
    pub opacity: f32,
    pub time: f32,
    pub rms: f32,
    pub bands: [f32; 3],
    pub listen_blend: f32,
    pub error_blend: f32,
    pub mode_live: f32,
    pub palette: [[f32; 4]; 4],
    pub fade_in_secs: f32,
    pub fade_out_secs: f32,
}

impl Default for NebulaAnim {
    fn default() -> Self {
        Self {
            opacity: 0.0,
            time: 0.0,
            rms: 0.0,
            bands: [0.0; 3],
            listen_blend: 1.0,
            error_blend: 0.0,
            mode_live: 0.0,
            palette: crate::theme::CLASSIC_PALETTE,
            fade_in_secs: 0.19, // 190 ms default (base 160 ms + 30 ms)
            fade_out_secs: 0.29, // 290 ms default (base 260 ms + 30 ms)
        }
    }
}

impl NebulaAnim {
    /// Replace the cached linear-RGB palette. Call on boot and on theme changes only — not per frame.
    pub fn set_palette(&mut self, palette: [[f32; 4]; 4]) {
        self.palette = palette;
    }

    fn step(&mut self, view: &OsdView, dt: f32) {
        let active = view.visual != OsdVisualState::Idle;

        if active {
            self.opacity = (self.opacity + dt / self.fade_in_secs).min(1.0);
        } else {
            self.opacity = (self.opacity - dt / self.fade_out_secs).max(0.0);
        }

        let target_rms = match view.visual {
            OsdVisualState::Listening => view.rms.clamp(0.0, 1.0),
            OsdVisualState::Transcribing => 0.16,
            _ => 0.08,
        };
        let rms_rate = if target_rms > self.rms { 0.38 } else { 0.12 };
        self.rms += (target_rms - self.rms) * rms_rate;

        for i in 0..3 {
            let target_b = match view.visual {
                OsdVisualState::Listening => view.bands[i].clamp(0.0, 1.0),
                OsdVisualState::Transcribing => 0.15,
                _ => 0.06,
            };
            let rate = if target_b > self.bands[i] { 0.36 } else { 0.11 };
            self.bands[i] += (target_b - self.bands[i]) * rate;
        }

        let target_listen = match view.visual {
            OsdVisualState::Listening => 1.0,
            OsdVisualState::Transcribing => 0.0,
            _ => 0.35,
        };
        self.listen_blend += (target_listen - self.listen_blend) * 0.14;

        let target_err = if view.visual == OsdVisualState::FlashError {
            1.0
        } else {
            0.0
        };
        self.error_blend += (target_err - self.error_blend) * 0.22;

        let target_live = if view.mode == DictationMode::Live {
            1.0
        } else {
            0.0
        };
        self.mode_live += (target_live - self.mode_live) * 0.15;

        let speed = 1.6 + self.rms * 2.5 + (1.0 - self.listen_blend) * 1.1;
        self.time += dt * speed;
    }

    /// Reset animated state to idle while preserving the cached palette and fade timings.
    fn reset(&mut self) {
        self.opacity = 0.0;
        self.time = 0.0;
        self.rms = 0.0;
        self.bands = [0.0; 3];
        self.listen_blend = 1.0;
        self.error_blend = 0.0;
        self.mode_live = 0.0;
    }

    fn eased_opacity(&self) -> f32 {
        let t = self.opacity.clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    fn uniforms(&self, resolution: [f32; 2]) -> NebulaUniforms {
        NebulaUniforms {
            resolution,
            time: self.time,
            opacity: self.eased_opacity(),
            rms: self.rms,
            listen_blend: self.listen_blend,
            error_blend: self.error_blend,
            mode_live: self.mode_live,
            bands: [self.bands[0], self.bands[1], self.bands[2], 0.0],
            palette: self.palette,
        }
    }
}

struct ThreadWaker(Thread);

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

fn block_on_sync<F: Future>(fut: F) -> F::Output {
    let waker = Waker::from(Arc::new(ThreadWaker(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut fut = pin!(fut);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(out) => return out,
            Poll::Pending => std::thread::park(),
        }
    }
}

/// Strict typestate overlay: either unmapped (`Unmapped`) or a live permanently click-through surface.
pub enum OverlayState {
    Unmapped,
    Mapped(ClickThroughOverlay),
}

/// RAII teardown guard: destroys the layer-surface, then the underlying `wl_surface`, in safe
/// order on `Drop`. It is declared after `wgpu_surface` on [`ClickThroughOverlay`] so Rust's
/// field-drop order always tears down the wgpu surface before its Wayland backing object.
struct OverlaySurfaces {
    surface: WlSurface,
    layer_surface: ZwlrLayerSurfaceV1,
}

impl Drop for OverlaySurfaces {
    fn drop(&mut self) {
        self.layer_surface.destroy();
        self.surface.destroy();
    }
}

/// Permanently non-focusable (`KeyboardInteractivity::None`) click-through `wlr-layer-shell` overlay.
///
/// The type exposes no method to change keyboard interactivity after creation.
pub struct ClickThroughOverlay {
    // Field order matters: `wgpu_surface` must be dropped before the Wayland surfaces.
    wgpu_surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    surfaces: OverlaySurfaces,
}

/// Single Wayland connection owner driving both the `zwlr_layer_shell_v1` overlay and `zwp_virtual_keyboard_v1`.
pub struct WaylandHost {
    conn: Connection,
    queue: EventQueue<WaylandState>,
    wl_state: WaylandState,
    compositor: WlCompositor,
    layer_shell: ZwlrLayerShellV1,
    virtual_keyboard: VirtualKeyboard,
    anchor: OsdAnchor,
    gpu: GpuRenderer,
    dims: OsdDimensions,
    overlay: OverlayState,
    anim: NebulaAnim,
}

impl WaylandHost {
    /// Connect to Wayland and fail loudly if any required global (`zwlr_layer_shell_v1` v5,
    /// `zwp_virtual_keyboard_manager_v1` v1, `ext_foreign_toplevel_list_v1` v1,
    /// `zcosmic_toplevel_info_v1` v3) is absent.
    pub fn connect(
        anchor: OsdAnchor,
        dims: OsdDimensions,
        fade_in_ms: u32,
        fade_out_ms: u32,
    ) -> anyhow::Result<Self> {
        let conn = Connection::connect_to_env().context("Not connected to a Wayland display")?;
        let (globals, mut queue) = registry_queue_init::<WaylandState>(&conn)
            .context("Failed to initialize Wayland registry")?;
        let qh = queue.handle();
        let _ = &globals as &GlobalList;

        let compositor: WlCompositor = globals
            .bind(&qh, 4..=6, ())
            .context("Wayland compositor missing required wl_compositor (>= v4)")?;
        let seat: WlSeat = globals
            .bind(&qh, 1..=7, ())
            .context("Wayland compositor missing required wl_seat")?;
        let layer_shell: ZwlrLayerShellV1 = globals
            .bind(&qh, 5..=5, ())
            .context("Wayland compositor missing required zwlr_layer_shell_v1 v5")?;
        let vk_manager: ZwpVirtualKeyboardManagerV1 = globals
            .bind(&qh, 1..=1, ())
            .context("Wayland compositor missing required zwp_virtual_keyboard_manager_v1 v1")?;
        // Slice 1D: both toplevel globals are mandatory — no silent fallback to "no focus routing".
        let toplevel_list: ExtForeignToplevelListV1 = globals
            .bind(&qh, 1..=1, ())
            .context("Wayland compositor missing required ext_foreign_toplevel_list_v1 v1")?;
        let toplevel_info: ZcosmicToplevelInfoV1 = globals
            .bind(&qh, 3..=3, ())
            .context("Wayland compositor missing required zcosmic_toplevel_info_v1 v3")?;
        // Slice 1D-C: in-process clipboard control for atomic Chromium pastes — no wl-copy.
        let data_control: ExtDataControlManagerV1 = globals
            .bind(&qh, 1..=1, ())
            .context("Wayland compositor missing required ext_data_control_manager_v1 v1")?;
        let data_control_device = data_control.get_data_device(&seat, &qh, ());

        let virtual_keyboard = VirtualKeyboard::new(&vk_manager, &seat, &qh);
        let mut wl_state = WaylandState {
            configured: false,
            closed: false,
            toplevel_list_finished: false,
            data_control_finished: false,
            pending_serial: None,
            focus: FocusTracker::new(toplevel_list, toplevel_info),
            clipboard: Clipboard::new(data_control, data_control_device),
        };
        queue
            .roundtrip(&mut wl_state)
            .context("Initial Wayland roundtrip failed")?;
        // Boot sync #2: the first roundtrip delivered the initial `toplevel` handles and sent
        // `get_cosmic_toplevel`; this one receives their initial `state` + `done`.
        queue
            .roundtrip(&mut wl_state)
            .context("Initial toplevel focus sync failed")?;
        eprintln!(
            "cosmic-dict: focus tracker ready ({} toplevels)",
            wl_state.focus.tracked()
        );

        let gpu = GpuRenderer::new().context("Failed to initialize the OSD GPU renderer")?;

        let anim = NebulaAnim {
            fade_in_secs: fade_in_ms as f32 / 1000.0,
            fade_out_secs: fade_out_ms as f32 / 1000.0,
            ..NebulaAnim::default()
        };

        Ok(Self {
            conn,
            queue,
            wl_state,
            compositor,
            layer_shell,
            virtual_keyboard,
            anchor,
            gpu,
            dims,
            overlay: OverlayState::Unmapped,
            anim,
        })
    }

    pub fn raw_fd(&self) -> RawFd {
        self.conn.as_fd().as_raw_fd()
    }

    /// Replace the OSD's cached linear-RGB palette (from the event loop on theme change).
    pub fn set_palette(&mut self, palette: [[f32; 4]; 4]) {
        self.anim.set_palette(palette);
    }

    pub fn is_mapped(&self) -> bool {
        matches!(self.overlay, OverlayState::Mapped(_))
    }

    pub fn flush(&self) -> anyhow::Result<()> {
        match self.conn.flush() {
            Ok(()) => Ok(()),
            Err(WaylandError::Io(e)) if e.kind() == std::io::ErrorKind::WouldBlock => Ok(()),
            Err(e) => Err(e.into()),
        }
    }

    pub fn dispatch_pending(&mut self) -> anyhow::Result<()> {
        self.queue.dispatch_pending(&mut self.wl_state)?;
        if self.wl_state.toplevel_list_finished {
            anyhow::bail!("ext_foreign_toplevel_list_v1 finished; focus routing unavailable");
        }
        if self.wl_state.data_control_finished {
            anyhow::bail!("ext_data_control_device_v1 finished; clipboard paste unavailable");
        }
        if self.wl_state.closed {
            self.unmap_overlay();
        }
        Ok(())
    }

    pub fn prepare_read(&mut self) -> anyhow::Result<ReadEventsGuard> {
        loop {
            self.dispatch_pending()?;
            self.flush()?;
            if let Some(guard) = self.queue.prepare_read() {
                return Ok(guard);
            }
        }
    }

    pub fn type_text(&mut self, text: &str, wpm: u32) -> anyhow::Result<usize> {
        self.virtual_keyboard
            .type_text(&self.conn, &mut self.queue, &mut self.wl_state, text, wpm)
    }

    /// In-process `ext_data_control_v1` paste: snapshot -> stage our text -> Ctrl+V -> restore.
    ///
    /// Runs entirely on the poll thread; no subprocesses, no extra threads.
    pub fn paste_text(&mut self, text: &str) -> anyhow::Result<PasteStats> {
        let started = Instant::now();
        let chars = text.chars().count();

        // 1. Snapshot the previous selection (in-memory fast path when we already own it).
        let snapshot = self.snapshot_selection()?;

        // 2. Stage the transcript as our own selection (offer before set_selection).
        let staged_id = self.publish_selection(clipboard::stage_payload(text))?;
        self.wl_state.clipboard.staged_id = Some(staged_id);
        self.wl_state.clipboard.paste_served = false;

        // 3. Install the base keymap, then let the compositor settle the new selection so the
        //    focused client has ingested `wl_data_device.selection` before the chord arrives.
        self.virtual_keyboard
            .ensure_base_keymap(&self.conn, &mut self.queue, &mut self.wl_state)?;
        let settle = Instant::now() + clipboard::STAGE_SETTLE;
        while Instant::now() < settle {
            self.pump_once()?;
        }

        // 4. One Ctrl+V chord through the persistent base keymap. Arm the guard at the chord:
        //    reads that arrive inside `send_ctrl_v`'s own roundtrip are post-chord and must count,
        //    while everything dispatched before this point (set_selection, clipboard managers) is
        //    ignored.
        self.wl_state.clipboard.awaiting_paste_send = true;
        self.virtual_keyboard
            .send_ctrl_v(&self.conn, &mut self.queue, &mut self.wl_state)?;

        // 5. Serve the staged payload until the client has actually read it.
        let first = Instant::now() + clipboard::FIRST_SEND_TIMEOUT;
        while Instant::now() < first && !self.wl_state.clipboard.paste_served {
            self.pump_once()?;
        }
        let served = self.wl_state.clipboard.paste_served;
        if served {
            let grace = Instant::now() + clipboard::SEND_GRACE;
            while Instant::now() < grace {
                self.pump_once()?;
            }
        } else {
            eprintln!(
                "cosmic-dict: paste_served=false after {}ms; skipping clipboard restore to avoid overwriting unread transcript",
                clipboard::FIRST_SEND_TIMEOUT.as_millis()
            );
        }
        self.wl_state.clipboard.awaiting_paste_send = false;

        // 6. Restore the snapshot only when the client consumed the staged payload. Restoring
        //    an unread transcript would clobber the very text the paste was meant to deliver.
        let mut restored = false;
        if served {
            if snapshot.is_empty() {
                self.clear_selection()?;
            } else {
                self.publish_selection(snapshot)?;
                restored = true;
            }
        }

        Ok(PasteStats {
            chars,
            millis: started.elapsed().as_millis(),
            restored,
        })
    }

    /// One non-blocking poll-loop iteration used while a paste is in flight.
    fn pump_once(&mut self) -> anyhow::Result<()> {
        self.queue.dispatch_pending(&mut self.wl_state)?;
        self.flush()?;
        if let Some(guard) = self.queue.prepare_read() {
            let mut pfd = [libc::pollfd {
                fd: self.conn.as_fd().as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            }];
            // SAFETY: one valid pollfd; 10 ms keeps the serve loop responsive.
            let rc = unsafe { libc::poll(pfd.as_mut_ptr(), 1, 10) };
            if rc > 0 && (pfd[0].revents & libc::POLLIN) != 0 {
                match guard.read() {
                    Ok(_) => {}
                    Err(WaylandError::Io(e)) if e.kind() == std::io::ErrorKind::WouldBlock => {}
                    Err(e) => return Err(e.into()),
                }
            }
        } else {
            std::thread::sleep(Duration::from_millis(1));
        }
        Ok(())
    }

    /// Read the current selection's payloads into memory.
    fn snapshot_selection(&mut self) -> anyhow::Result<Vec<(String, Vec<u8>)>> {
        // Self-owned fast path is authoritative: when we hold the selection, the payload is
        // already in memory — `receive()`-ing from ourselves would deadlock this single thread.
        if let Some(payload) = self.wl_state.clipboard.owned_payload() {
            return Ok(payload.to_vec());
        }
        let offer = self
            .wl_state
            .clipboard
            .selection_offer
            .clone()
            .expect("selection offer checked above");
        let mimes = self.wl_state.clipboard.selection_mimes.clone();

        let mut out = Vec::new();
        for mime in mimes {
            if !clipboard::snapshot_mime_allowed(&mime, 0) {
                continue; // control / metadata types are never payloads
            }
            match self.read_offer(&offer, &mime) {
                Ok(Some(bytes)) => {
                    if !clipboard::snapshot_mime_allowed(&mime, bytes.len()) {
                        eprintln!(
                            "cosmic-dict: skipped oversized clipboard payload {mime} ({} bytes)",
                            bytes.len()
                        );
                        continue;
                    }
                    out.push((mime, bytes));
                }
                Ok(None) => {}
                Err(e) => eprintln!("cosmic-dict: clipboard snapshot {mime} failed: {e:#}"),
            }
        }
        Ok(out)
    }

    /// Bounded, non-blocking read of one MIME payload from an external offer.
    fn read_offer(
        &mut self,
        offer: &ExtDataControlOfferV1,
        mime: &str,
    ) -> anyhow::Result<Option<Vec<u8>>> {
        let mut fds = [0i32; 2];
        // SAFETY: two-element fd array; O_NONBLOCK keeps the poll loop responsive.
        if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_NONBLOCK | libc::O_CLOEXEC) } != 0 {
            return Err(std::io::Error::last_os_error()).context("pipe2 for clipboard read");
        }
        // SAFETY: both fds are freshly created and owned here.
        let read_fd = unsafe { OwnedFd::from_raw_fd(fds[0]) };
        let write_fd = unsafe { OwnedFd::from_raw_fd(fds[1]) };

        offer.receive(mime.to_string(), write_fd.as_fd());
        drop(write_fd); // our copy must close, otherwise EOF never arrives
        self.conn.flush()?;

        let raw = read_fd.as_raw_fd();
        let deadline = Instant::now() + clipboard::SNAPSHOT_READ_TIMEOUT;
        let mut out = Vec::new();
        loop {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let mut pfd = [libc::pollfd {
                fd: raw,
                events: libc::POLLIN,
                revents: 0,
            }];
            let ms = (deadline - now).as_millis().min(150).max(1) as i32;
            // SAFETY: one valid pollfd for the bounded wait.
            let rc = unsafe { libc::poll(pfd.as_mut_ptr(), 1, ms) };
            if rc <= 0 {
                continue;
            }
            let mut buf = [0u8; 8192];
            // SAFETY: buffer is valid for `buf.len()` bytes.
            let n = unsafe { libc::read(raw, buf.as_mut_ptr().cast(), buf.len()) };
            if n > 0 {
                out.extend_from_slice(&buf[..n as usize]);
                if out.len() > clipboard::MAX_SNAPSHOT_BYTES {
                    return Ok(Some(out)); // caller logs and drops it
                }
            } else if n == 0 {
                break; // EOF
            } else {
                let err = std::io::Error::last_os_error();
                match err.raw_os_error() {
                    #[allow(unreachable_patterns)] // EAGAIN == EWOULDBLOCK on Linux
                    Some(libc::EAGAIN) | Some(libc::EWOULDBLOCK) => {}
                    _ => break,
                }
            }
        }
        Ok((!out.is_empty()).then_some(out))
    }

    /// Publish a payload as our own selection: `offer()` every MIME before `set_selection`.
    fn publish_selection(&mut self, payload: Vec<(String, Vec<u8>)>) -> anyhow::Result<ObjectId> {
        let qh = self.queue.handle();
        // Fresh source per publish — never reuse one.
        let source = self.wl_state.clipboard.manager.create_data_source(&qh, ());
        for (mime, _) in &payload {
            source.offer(mime.clone());
        }
        let id = source.id();
        self.wl_state.clipboard.sources.insert(
            id.clone(),
            SourceEntry {
                source: source.clone(),
                payload,
            },
        );
        self.wl_state.clipboard.device.set_selection(Some(&source));
        self.wl_state.clipboard.owned_selection = Some(id.clone());
        self.flush()?;
        self.queue.roundtrip(&mut self.wl_state)?;
        if self.wl_state.data_control_finished {
            anyhow::bail!("ext_data_control_device_v1 finished; clipboard paste unavailable");
        }
        Ok(id)
    }

    /// Clear the selection when nothing was selected before the paste.
    fn clear_selection(&mut self) -> anyhow::Result<()> {
        self.wl_state.clipboard.device.set_selection(None);
        self.wl_state.clipboard.owned_selection = None;
        self.wl_state.clipboard.staged_id = None;
        self.wl_state.clipboard.awaiting_paste_send = false;
        self.flush()?;
        self.queue.roundtrip(&mut self.wl_state)?;
        Ok(())
    }

    /// Slice 1D: drain every pending Wayland event (flush + roundtrip) so `focused_app_id()`
    /// reflects the compositor's *current* activated toplevel. Delivery time only — never at `start`.
    pub fn sync_focus(&mut self) -> anyhow::Result<()> {
        self.queue.roundtrip(&mut self.wl_state)?;
        if self.wl_state.toplevel_list_finished {
            anyhow::bail!("ext_foreign_toplevel_list_v1 finished; focus routing unavailable");
        }
        if self.wl_state.data_control_finished {
            anyhow::bail!("ext_data_control_device_v1 finished; clipboard paste unavailable");
        }
        Ok(())
    }

    /// `app_id` of the activated toplevel, or `None` on an empty desktop.
    pub fn focused_app_id(&self) -> Option<&str> {
        self.wl_state.focus.focused_app_id()
    }

    pub fn step_and_render(&mut self, view: &OsdView, dt: f32) -> anyhow::Result<()> {
        self.dispatch_pending()?;

        let wants_visible = view.visual != OsdVisualState::Idle;
        if !wants_visible && self.anim.opacity <= 0.0 {
            self.unmap_overlay();
            self.anim.reset();
            return Ok(());
        }

        if matches!(self.overlay, OverlayState::Unmapped) {
            let qh = self.queue.handle();
            let created = ClickThroughOverlay::create(
                &self.conn,
                &mut self.queue,
                &qh,
                &mut self.wl_state,
                &self.compositor,
                &self.layer_shell,
                self.anchor,
                self.dims,
                &mut self.gpu,
            )?;
            self.overlay = OverlayState::Mapped(created);
        }

        self.anim.step(view, dt);

        if !wants_visible && self.anim.opacity <= 0.0 {
            self.unmap_overlay();
            self.anim.reset();
            return Ok(());
        }

        if let OverlayState::Mapped(ref mut ov) = self.overlay {
            ov.present(
                &self.conn,
                &mut self.queue,
                &mut self.wl_state,
                &mut self.gpu,
                &self.anim,
            )?;
            if self.wl_state.closed {
                self.unmap_overlay();
            }
        }

        Ok(())
    }

    fn unmap_overlay(&mut self) {
        if !matches!(self.overlay, OverlayState::Unmapped) {
            self.overlay = OverlayState::Unmapped;
            let _ = self.flush();
            let _ = self.queue.roundtrip(&mut self.wl_state);
        }
    }
}

impl Drop for WaylandHost {
    fn drop(&mut self) {
        self.overlay = OverlayState::Unmapped;
        let _ = self.flush();
    }
}

pub fn is_hardware_gpu_device_type(device_type: wgpu::DeviceType) -> bool {
    device_type != wgpu::DeviceType::Cpu
}

/// Fail loudly if `--backend burn-wgpu` is requested when Vulkan only exposes a software adapter
/// (refuses Mesa `llvmpipe`/`lavapipe`).
pub fn verify_hardware_vulkan_gpu() -> anyhow::Result<()> {
    let mut instance_desc = wgpu::InstanceDescriptor::new_without_display_handle();
    instance_desc.backends = wgpu::Backends::VULKAN;
    let instance = wgpu::Instance::new(instance_desc);

    let adapter = block_on_sync(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        ..Default::default()
    }))
    .map_err(|_| {
        anyhow::anyhow!(
            "No Vulkan GPU adapter found for --backend burn-wgpu; use --backend ort-cpu or --backend burn-cpu"
        )
    })?;

    let info = adapter.get_info();
    if !is_hardware_gpu_device_type(info.device_type) {
        anyhow::bail!(
            "Refusing --backend burn-wgpu on software Vulkan adapter '{}' ({:?}); use --backend ort-cpu or --backend burn-cpu",
            info.name,
            info.device_type
        );
    }
    Ok(())
}

struct GpuRenderer {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    shader: wgpu::ShaderModule,
    bind_group_layout: wgpu::BindGroupLayout,
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    pipeline_layout: wgpu::PipelineLayout,
    pipeline: Option<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
}

impl GpuRenderer {
    fn new() -> anyhow::Result<Self> {
        let mut instance_desc = wgpu::InstanceDescriptor::new_without_display_handle();
        instance_desc.backends = wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(instance_desc);

        let adapter = block_on_sync(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            ..Default::default()
        }))
        .context("No Vulkan adapter available for the OSD")?;

        if !is_hardware_gpu_device_type(adapter.get_info().device_type) {
            anyhow::bail!(
                "Refusing OSD on software Vulkan adapter '{}' ({:?}); a hardware GPU is required",
                adapter.get_info().name,
                adapter.get_info().device_type
            );
        }

        let (device, queue) = block_on_sync(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("cosmic-dict-osd-device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            trace: wgpu::Trace::Off,
        }))
        .context("Failed to create a GPU device for the OSD")?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cosmic-nebula-wgsl"),
            source: wgpu::ShaderSource::Wgsl(NEBULA_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nebula-uniform-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: Some(
                        wgpu::BufferSize::new(std::mem::size_of::<NebulaUniforms>() as u64)
                            .expect("NebulaUniforms has non-zero size"),
                    ),
                },
                count: None,
            }],
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nebula-uniform-buf"),
            size: std::mem::size_of::<NebulaUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nebula-uniform-bg"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nebula-pipeline-layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            shader,
            bind_group_layout,
            uniform_buffer,
            bind_group,
            pipeline_layout,
            pipeline: None,
        })
    }

    fn ensure_pipeline(&mut self, format: wgpu::TextureFormat) -> &wgpu::RenderPipeline {
        let needs_rebuild = match &self.pipeline {
            Some((fmt, _)) => *fmt != format,
            None => true,
        };
        if needs_rebuild {
            let _ = &self.bind_group_layout;
            let pipeline = self
                .device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("nebula-pipeline"),
                    layout: Some(&self.pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &self.shader,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        ..Default::default()
                    },
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &self.shader,
                        entry_point: Some("fs_main"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format,
                            blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
                });
            self.pipeline = Some((format, pipeline));
        }
        &self.pipeline.as_ref().expect("pipeline initialized").1
    }

    fn create_surface(
        &mut self,
        conn: &Connection,
        surface: &WlSurface,
        dims: OsdDimensions,
    ) -> anyhow::Result<(wgpu::Surface<'static>, wgpu::SurfaceConfiguration)> {
        let display_ptr = NonNull::new(conn.backend().display_ptr().cast())
            .ok_or_else(|| anyhow::anyhow!("failed to get Wayland display pointer"))?;
        let surface_ptr = NonNull::new(surface.id().as_ptr().cast())
            .ok_or_else(|| anyhow::anyhow!("failed to get Wayland surface pointer"))?;

        let raw_display_handle =
            RawDisplayHandle::Wayland(WaylandDisplayHandle::new(display_ptr));
        let raw_window_handle =
            RawWindowHandle::Wayland(WaylandWindowHandle::new(surface_ptr));

        let wgpu_surface = unsafe {
            self.instance
                .create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                    raw_display_handle: Some(raw_display_handle),
                    raw_window_handle,
                })
        }
        .map_err(|e| anyhow::anyhow!("failed to create wgpu surface: {e}"))?;

        let caps = wgpu_surface.get_capabilities(&self.adapter);
        let mut config = wgpu_surface
            .get_default_config(&self.adapter, dims.phys_w, dims.phys_h)
            .ok_or_else(|| anyhow::anyhow!("failed to get default surface configuration"))?;
        config.present_mode = wgpu::PresentMode::Fifo;
        config.alpha_mode = if caps
            .alpha_modes
            .contains(&wgpu::CompositeAlphaMode::PreMultiplied)
        {
            wgpu::CompositeAlphaMode::PreMultiplied
        } else if caps
            .alpha_modes
            .contains(&wgpu::CompositeAlphaMode::Inherit)
        {
            wgpu::CompositeAlphaMode::Inherit
        } else {
            wgpu::CompositeAlphaMode::Auto
        };

        self.ensure_pipeline(config.format);
        wgpu_surface.configure(&self.device, &config);
        Ok((wgpu_surface, config))
    }

    fn render_frame(
        &mut self,
        wgpu_surface: &wgpu::Surface<'_>,
        config: &wgpu::SurfaceConfiguration,
        uniforms: &NebulaUniforms,
    ) -> anyhow::Result<()> {
        self.queue
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(uniforms));

        let frame = match wgpu_surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f)
            | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                wgpu_surface.configure(&self.device, config);
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                anyhow::bail!("wgpu surface validation error");
            }
        };

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("nebula-encoder"),
            });

        {
            let pipeline = self.ensure_pipeline(config.format);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("nebula-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }

        self.queue.submit(Some(encoder.finish()));
        self.queue.present(frame);
        Ok(())
    }
}

struct WaylandState {
    configured: bool,
    /// `ZwlrLayerSurfaceV1::Closed` only — overlay unmap; reset by `ClickThroughOverlay::create`.
    closed: bool,
    /// `ext_foreign_toplevel_list_v1.finished` (or the cosmic info global retiring): focus routing
    /// is dead, so the loop fails loud instead of silently typing blind.
    toplevel_list_finished: bool,
    /// `ext_data_control_device_v1.finished`: the clipboard device is dead, so pastes must fail loud.
    data_control_finished: bool,
    pending_serial: Option<u32>,
    focus: FocusTracker,
    clipboard: Clipboard,
}

impl ClickThroughOverlay {
    #[allow(clippy::too_many_arguments)]
    fn create(
        conn: &Connection,
        queue: &mut EventQueue<WaylandState>,
        qh: &QueueHandle<WaylandState>,
        state: &mut WaylandState,
        compositor: &WlCompositor,
        layer_shell: &ZwlrLayerShellV1,
        anchor: OsdAnchor,
        dims: OsdDimensions,
        gpu: &mut GpuRenderer,
    ) -> anyhow::Result<Self> {
        state.configured = false;
        state.closed = false;
        state.pending_serial = None;

        let surface = compositor.create_surface(qh, ());
        surface.set_buffer_scale(BUFFER_SCALE);

        let wl_anchor = match anchor {
            OsdAnchor::Bottom => Anchor::Bottom,
            OsdAnchor::Top => Anchor::Top,
        };

        let layer_surface = layer_shell.get_layer_surface(
            &surface,
            None,
            Layer::Overlay,
            "cosmic-dict-osd".to_string(),
            qh,
            (),
        );
        layer_surface.set_size(dims.logical_w, dims.logical_h);
        layer_surface.set_anchor(wl_anchor);
        layer_surface.set_exclusive_zone(-1);
        layer_surface.set_margin(24, 0, 36, 0);
        // Permanently lock out keyboard focus from creation to avoid cosmic-comp focus traps.
        layer_surface.set_keyboard_interactivity(KeyboardInteractivity::None);
        surface.commit();

        while !state.configured && !state.closed {
            queue.blocking_dispatch(state)?;
        }
        if state.closed {
            layer_surface.destroy();
            surface.destroy();
            let _ = conn.flush();
            anyhow::bail!("compositor closed overlay before initial configure");
        }
        if let Some(serial) = state.pending_serial.take() {
            layer_surface.ack_configure(serial);
        }

        // Empty input region committed atomically after ack_configure: pointer clicks pass through.
        let empty_region = compositor.create_region(qh, ());
        surface.set_input_region(Some(&empty_region));
        empty_region.destroy();
        surface.commit();

        let (wgpu_surface, surface_config) = match gpu.create_surface(conn, &surface, dims) {
            Ok(v) => v,
            Err(e) => {
                layer_surface.destroy();
                surface.destroy();
                let _ = conn.flush();
                return Err(e);
            }
        };

        Ok(Self {
            wgpu_surface,
            surface_config,
            surfaces: OverlaySurfaces {
                surface,
                layer_surface,
            },
        })
    }

    fn present(
        &mut self,
        conn: &Connection,
        queue: &mut EventQueue<WaylandState>,
        state: &mut WaylandState,
        gpu: &mut GpuRenderer,
        anim: &NebulaAnim,
    ) -> anyhow::Result<()> {
        queue.dispatch_pending(state)?;
        if let Some(serial) = state.pending_serial.take() {
            self.surfaces.layer_surface.ack_configure(serial);
        }

        let resolution = [self.surface_config.width as f32, self.surface_config.height as f32];
        gpu.render_frame(&self.wgpu_surface, &self.surface_config, &anim.uniforms(resolution))?;
        match conn.flush() {
            Ok(()) => {}
            Err(WaylandError::Io(e)) if e.kind() == std::io::ErrorKind::WouldBlock => {}
            Err(e) => return Err(e.into()),
        }

        Ok(())
    }
}



impl Dispatch<WlRegistry, GlobalListContents> for WaylandState {
    fn event(
        _state: &mut Self,
        _proxy: &WlRegistry,
        _event: wayland_client::protocol::wl_registry::Event,
        _data: &GlobalListContents,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlCompositor, ()> for WaylandState {
    fn event(
        _state: &mut Self,
        _proxy: &WlCompositor,
        _event: <WlCompositor as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlSurface, ()> for WaylandState {
    fn event(
        _state: &mut Self,
        _proxy: &WlSurface,
        _event: <WlSurface as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlRegion, ()> for WaylandState {
    fn event(
        _state: &mut Self,
        _proxy: &WlRegion,
        _event: <WlRegion as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwlrLayerShellV1, ()> for WaylandState {
    fn event(
        _state: &mut Self,
        _proxy: &ZwlrLayerShellV1,
        _event: <ZwlrLayerShellV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwlrLayerSurfaceV1, ()> for WaylandState {
    fn event(
        state: &mut Self,
        _proxy: &ZwlrLayerSurfaceV1,
        event: zwlr_layer_surface_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwlr_layer_surface_v1::Event::Configure { serial, .. } => {
                state.pending_serial = Some(serial);
                state.configured = true;
            }
            zwlr_layer_surface_v1::Event::Closed => {
                state.closed = true;
            }
            _ => {}
        }
    }
}

impl Dispatch<WlSeat, ()> for WaylandState {
    fn event(
        _state: &mut Self,
        _proxy: &WlSeat,
        _event: <WlSeat as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwpVirtualKeyboardManagerV1, ()> for WaylandState {
    fn event(
        _state: &mut Self,
        _proxy: &ZwpVirtualKeyboardManagerV1,
        _event: <ZwpVirtualKeyboardManagerV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwpVirtualKeyboardV1, ()> for WaylandState {
    fn event(
        _state: &mut Self,
        _proxy: &ZwpVirtualKeyboardV1,
        _event: <ZwpVirtualKeyboardV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

// --- Slice 1D: passive toplevel focus tracking -----------------------------------------------

impl Dispatch<ExtForeignToplevelListV1, ()> for WaylandState {
    fn event(
        state: &mut Self,
        _proxy: &ExtForeignToplevelListV1,
        event: ToplevelListEvent,
        _data: &(),
        _conn: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        match event {
            ToplevelListEvent::Toplevel { toplevel } => state.focus.on_toplevel(&toplevel, qh),
            // Only sent after `stop` (which we never send) or when the compositor retires the
            // list: focus routing is dead, so fail loud instead of silently typing blind.
            ToplevelListEvent::Finished => state.toplevel_list_finished = true,
            _ => {}
        }
    }

    // `toplevel` is the ONLY server-created new_id here; its child data must be armed or the queue panics.
    wayland_client::event_created_child!(WaylandState, ExtForeignToplevelListV1, [
        ext_foreign_toplevel_list_v1::EVT_TOPLEVEL_OPCODE => (ExtForeignToplevelHandleV1, ()),
    ]);
}

impl Dispatch<ExtForeignToplevelHandleV1, ()> for WaylandState {
    fn event(
        state: &mut Self,
        proxy: &ExtForeignToplevelHandleV1,
        event: ToplevelHandleEvent,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            ToplevelHandleEvent::AppId { app_id } => state.focus.on_app_id(proxy, app_id),
            ToplevelHandleEvent::Done => state.focus.on_ext_done(proxy),
            // Strict destructor order: entry removed, cosmic handle destroyed FIRST, then ext.
            ToplevelHandleEvent::Closed => state.focus.on_closed(proxy),
            _ => {} // Title / Identifier: irrelevant to delivery routing.
        }
    }
}

impl Dispatch<ZcosmicToplevelInfoV1, ()> for WaylandState {
    fn event(
        state: &mut Self,
        _proxy: &ZcosmicToplevelInfoV1,
        event: ToplevelInfoEvent,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            // Commits every staged activation flag atomically.
            ToplevelInfoEvent::Done => state.focus.commit(),
            // Same flag: the server destroys the info global right after `finished`, so routing is
            // equally dead. `closed` stays reserved for the overlay.
            ToplevelInfoEvent::Finished => state.toplevel_list_finished = true,
            _ => {} // v1 `toplevel` (deprecated since 2) never reaches a v3 binding.
        }
    }
}

impl Dispatch<ZcosmicToplevelHandleV1, ObjectId> for WaylandState {
    fn event(
        state: &mut Self,
        _proxy: &ZcosmicToplevelHandleV1,
        event: CosmicToplevelEvent,
        ext_id: &ObjectId,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            // `state` is 4-byte LE u32 entries (2 == activated); the user data is the ext handle's id.
            CosmicToplevelEvent::State { state: raw } => state.focus.on_state(ext_id, &raw),
            _ => {} // output/workspace/geometry are `object` refs we never bind; v1/v2 events are deprecated.
        }
    }
}

// --- Slice 1D-C: in-process data-control clipboard -------------------------------------

impl Dispatch<ExtDataControlManagerV1, ()> for WaylandState {
    fn event(
        _state: &mut Self,
        _proxy: &ExtDataControlManagerV1,
        _event: <ExtDataControlManagerV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ExtDataControlDeviceV1, ()> for WaylandState {
    fn event(
        state: &mut Self,
        _proxy: &ExtDataControlDeviceV1,
        event: DataControlDeviceEvent,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            DataControlDeviceEvent::DataOffer { id } => {
                state.clipboard.pending_offers.insert(id.id(), Vec::new());
            }
            DataControlDeviceEvent::Selection { id } => {
                // Always drop the previous offer, even when the new selection is our own source
                // (data-control devices DO receive selection events for their own sources).
                if let Some(previous) = state.clipboard.selection_offer.take() {
                    previous.destroy();
                }
                state.clipboard.selection_mimes.clear();
                match id {
                    Some(offer) => {
                        state.clipboard.selection_mimes = state
                            .clipboard
                            .pending_offers
                            .remove(&offer.id())
                            .unwrap_or_default();
                        state.clipboard.selection_offer = Some(offer.clone());
                        // `owned_selection` stays authoritative; only `cancelled`, `selection(nil)`
                        // and our own `set_selection(None)` may clear it.
                    }
                    None => state.clipboard.owned_selection = None,
                }
            }
            DataControlDeviceEvent::PrimarySelection { id } => {
                // Primary selection never feeds clipboard state: drop the offer immediately.
                if let Some(offer) = id {
                    state.clipboard.pending_offers.remove(&offer.id());
                    offer.destroy();
                }
            }
            DataControlDeviceEvent::Finished => state.data_control_finished = true,
            _ => {}
        }
    }

    wayland_client::event_created_child!(WaylandState, ExtDataControlDeviceV1, [
        ext_data_control_device_v1::EVT_DATA_OFFER_OPCODE => (ExtDataControlOfferV1, ()),
    ]);
}

impl Dispatch<ExtDataControlOfferV1, ()> for WaylandState {
    fn event(
        state: &mut Self,
        proxy: &ExtDataControlOfferV1,
        event: DataControlOfferEvent,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let DataControlOfferEvent::Offer { mime_type } = event {
            state
                .clipboard
                .pending_offers
                .entry(proxy.id())
                .or_default()
                .push(mime_type);
        }
    }
}

impl Dispatch<ExtDataControlSourceV1, ()> for WaylandState {
    fn event(
        state: &mut Self,
        proxy: &ExtDataControlSourceV1,
        event: DataControlSourceEvent,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            DataControlSourceEvent::Send { mime_type, fd } => {
                // Answer every request — including pre-chord reads and the password hint.
                if let Some(entry) = state.clipboard.sources.get(&proxy.id())
                    && let Some(bytes) = entry.bytes_for(&mime_type)
                    && let Err(e) = clipboard::write_payload(&fd, bytes, Duration::from_millis(250))
                {
                    eprintln!("cosmic-dict: clipboard serve {mime_type} failed: {e:#}");
                }
                // Only a post-chord text read of the staged source proves the paste landed.
                if state.clipboard.awaiting_paste_send
                    && state.clipboard.staged_id.as_ref() == Some(&proxy.id())
                    && clipboard::is_paste_text_mime(&mime_type)
                {
                    state.clipboard.paste_served = true;
                }
                drop(fd); // close immediately so the reader sees EOF
            }
            DataControlSourceEvent::Cancelled => {
                if let Some(entry) = state.clipboard.sources.remove(&proxy.id()) {
                    entry.source.destroy();
                }
                if state.clipboard.owned_selection.as_ref() == Some(&proxy.id()) {
                    state.clipboard.owned_selection = None;
                }
                if state.clipboard.staged_id.as_ref() == Some(&proxy.id()) {
                    state.clipboard.staged_id = None;
                    state.clipboard.awaiting_paste_send = false;
                }
            }
            _ => {}
        }
    }
}

/// Result of one atomic clipboard paste.
pub struct PasteStats {
    pub chars: usize,
    pub millis: u128,
    pub restored: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_100_yields_base_dimensions() {
        let d = OsdDimensions::from_scale(100);
        assert_eq!((d.logical_w, d.logical_h), (570, 210));
        assert_eq!((d.phys_w, d.phys_h), (BUFFER_SCALE as u32 * 570, BUFFER_SCALE as u32 * 210));
    }

    #[test]
    fn scaling_preserves_aspect_and_stays_nonzero() {
        for scale in [50u32, 100, 150, 200, 300] {
            let d = OsdDimensions::from_scale(scale);
            assert!(d.logical_w > 0 && d.logical_h > 0, "scale {scale} must be nonzero");
            let ratio = d.logical_w as f64 / d.logical_h as f64;
            let base = 570.0 / 210.0;
            assert!((ratio - base).abs() < 0.05, "scale {scale} broke aspect: {ratio}");
            assert_eq!(d.phys_w, d.logical_w * BUFFER_SCALE as u32);
            assert_eq!(d.phys_h, d.logical_h * BUFFER_SCALE as u32);
        }
    }

    #[test]
    fn fade_in_reaches_one_after_fade_in_secs() {
        let mut anim = NebulaAnim {
            fade_in_secs: 0.5,
            ..Default::default()
        };
        let view = OsdView {
            visual: OsdVisualState::Listening,
            mode: DictationMode::Ptt,
            rms: 0.5,
            bands: [0.1, 0.1, 0.1],
        };
        anim.step(&view, 0.25);
        anim.step(&view, 0.25);
        assert_eq!(anim.opacity, 1.0);
    }

    #[test]
    fn fade_out_reaches_zero_after_fade_out_secs() {
        let mut anim = NebulaAnim {
            opacity: 1.0,
            fade_out_secs: 0.5,
            ..Default::default()
        };
        let idle = OsdView {
            visual: OsdVisualState::Idle,
            mode: DictationMode::Ptt,
            rms: 0.0,
            bands: [0.0, 0.0, 0.0],
        };
        anim.step(&idle, 0.5);
        assert_eq!(anim.opacity, 0.0);
    }

    #[test]
    fn smoothstep_endpoints_are_exact() {
        let mut a = NebulaAnim::default();
        a.opacity = 0.0;
        assert_eq!(a.eased_opacity(), 0.0);
        a.opacity = 1.0;
        assert_eq!(a.eased_opacity(), 1.0);
    }

    #[test]
    fn layer_shell_protocol_supports_v5() {
        assert!(ZwlrLayerShellV1::interface().version >= 5);
    }

    #[test]
    fn software_vulkan_device_type_is_rejected() {
        assert!(!is_hardware_gpu_device_type(wgpu::DeviceType::Cpu));
        assert!(is_hardware_gpu_device_type(wgpu::DeviceType::IntegratedGpu));
        assert!(is_hardware_gpu_device_type(wgpu::DeviceType::DiscreteGpu));
    }

    #[test]
    fn wgsl_shader_parses_and_validates_with_naga() {
        let module = naga::front::wgsl::parse_str(NEBULA_WGSL)
            .expect("cosmic_nebula.wgsl should parse cleanly");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator
            .validate(&module)
            .expect("cosmic_nebula.wgsl should pass naga validation");
    }

    #[test]
    fn nebula_uniforms_layout_is_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<NebulaUniforms>(), 112);
        assert_eq!(std::mem::size_of::<NebulaUniforms>() % 16, 0);
        assert_eq!(std::mem::offset_of!(NebulaUniforms, palette), 48);
    }

}
