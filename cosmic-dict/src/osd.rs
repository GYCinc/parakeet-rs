use crate::inject::VirtualKeyboard;
use crate::ipc::DictationMode;
use anyhow::Context as _;
use bytemuck::{Pod, Zeroable};
use clap::ValueEnum;
use raw_window_handle::{
    RawDisplayHandle, RawWindowHandle, WaylandDisplayHandle, WaylandWindowHandle,
};
use std::future::Future;
use std::os::fd::{AsFd, AsRawFd, RawFd};
use std::pin::pin;
use std::ptr::NonNull;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread::Thread;
use wayland_client::backend::{ReadEventsGuard, WaylandError};
use wayland_client::globals::{GlobalList, GlobalListContents, registry_queue_init};
use wayland_client::protocol::wl_callback::{self, WlCallback};
use wayland_client::protocol::wl_compositor::WlCompositor;
use wayland_client::protocol::wl_region::WlRegion;
use wayland_client::protocol::wl_registry::WlRegistry;
use wayland_client::protocol::wl_seat::WlSeat;
use wayland_client::protocol::wl_surface::WlSurface;
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle};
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
    /// Connect to Wayland and fail loudly if required globals (`zwlr_layer_shell_v1` v5 and
    /// `zwp_virtual_keyboard_manager_v1` v1) are absent.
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

        let virtual_keyboard = VirtualKeyboard::new(&vk_manager, &seat, &qh);
        let mut wl_state = WaylandState {
            configured: false,
            closed: false,
            pending_serial: None,
            frame_callback_pending: false,
        };
        queue
            .roundtrip(&mut wl_state)
            .context("Initial Wayland roundtrip failed")?;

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
            let qh = self.queue.handle();
            ov.present(
                &self.conn,
                &mut self.queue,
                &mut self.wl_state,
                &qh,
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
            self.wl_state.frame_callback_pending = false;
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
        // Lock vblank-synced presentation and a single in-flight frame.
        config.present_mode = wgpu::PresentMode::Fifo;
        config.desired_maximum_frame_latency = 1;
        // Premultiplied alpha is required for this overlay; fail loud at boot if unsupported.
        if caps
            .alpha_modes
            .contains(&wgpu::CompositeAlphaMode::PreMultiplied)
        {
            config.alpha_mode = wgpu::CompositeAlphaMode::PreMultiplied;
        } else {
            anyhow::bail!(
                "OSD surface does not support CompositeAlphaMode::PreMultiplied (required for correct Wayland overlay compositing)"
            );
        }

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
    closed: bool,
    pending_serial: Option<u32>,
    /// Non-zero while a `wl_surface.frame` callback is in flight; blocks the next present.
    frame_callback_pending: bool,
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
        state.frame_callback_pending = false;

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
        qh: &QueueHandle<WaylandState>,
        gpu: &mut GpuRenderer,
        anim: &NebulaAnim,
    ) -> anyhow::Result<()> {
        queue.dispatch_pending(state)?;
        if let Some(serial) = state.pending_serial.take() {
            self.surfaces.layer_surface.ack_configure(serial);
        }

        // Pace strictly to `wl_surface.frame`: never present a second frame while a callback is
        // in flight — the Done event clears `frame_callback_pending` in `Dispatch<WlCallback>`.
        if state.frame_callback_pending {
            return Ok(());
        }
        // Request the next frame callback before presenting, then produce the frame.
        self.surfaces.surface.frame(qh, ());
        state.frame_callback_pending = true;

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

impl Dispatch<WlCallback, ()> for WaylandState {
    fn event(
        state: &mut Self,
        _proxy: &WlCallback,
        event: <WlCallback as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if matches!(event, wl_callback::Event::Done { .. }) {
            // The compositor has presented the previous frame; we may present again.
            state.frame_callback_pending = false;
        }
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
