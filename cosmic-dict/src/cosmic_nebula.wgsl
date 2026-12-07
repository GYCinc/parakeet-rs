// Floating Cosmic Aurora / Nebula fragment shader for cosmic-dict.
// Outputs premultiplied RGBA with alpha strictly reaching 0.0 before every surface edge.

struct NebulaUniforms {
    resolution: vec2<f32>,
    time: f32,
    opacity: f32,
    rms: f32,
    listen_blend: f32,
    error_blend: f32,
    mode_live: f32,
    bands: vec4<f32>, // x = low (<300Hz), y = mid (300..2200Hz), z = high (>2200Hz), w = unused
    palette: array<vec4<f32>, 4>, // [core, body, halo, flare] in linear RGBA
};

@group(0) @binding(0)
var<uniform> u: NebulaUniforms;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    // Fullscreen triangle covering clip space [-1, 1] without any vertex buffer.
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = positions[vid];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    // Normalized [-1, 1] with +Y pointing up.
    out.uv = vec2<f32>(p.x, p.y);
    return out;
}

const PI: f32 = 3.14159265359;

fn hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(123.34, 456.21));
    let r = q + dot(q, q + 45.32);
    return fract(r.x * r.y);
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let s = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, s.x), mix(c, d, s.x), s.y);
}

fn fbm(p_in: vec2<f32>) -> f32 {
    var p = p_in;
    var v = 0.0;
    var amp = 0.52;
    for (var i = 0; i < 3; i++) {
        v += amp * value_noise(p);
        p = p * 2.07 + vec2<f32>(13.1, 7.7);
        amp *= 0.5;
    }
    return v;
}

fn wave_ribbon(
    x: f32,
    y: f32,
    taper: f32,
    energy: f32,
    amp: f32,
    thick: f32,
    freq1: f32,
    freq2: f32,
    speed1: f32,
    speed2: f32,
    phase: f32,
) -> vec2<f32> {
    let w = sin(x * PI * freq1 + u.time * speed1 + phase) * 0.64
          + cos(x * PI * freq2 + u.time * speed2 + phase * 1.63) * 0.36;
    let center_y = w * amp * (0.14 + 0.86 * energy) * taper;
    let dy = abs(y - center_y);

    let half_w = max(0.004, thick * (0.36 + 0.64 * energy) * taper);
    let body = exp(-(dy * dy) / (half_w * half_w * 0.72));
    let crest = exp(-abs(dy - half_w * 0.68) * (46.0 / max(0.35, taper)));
    return vec2<f32>(body, crest);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let uv = in.uv;

    // Smooth elliptical mask guaranteed to reach 0.0 well before surface borders.
    let ell = length(vec2<f32>(uv.x * 1.06, uv.y * 1.14));
    let edge_fade = smoothstep(0.95, 0.36, ell);
    if edge_fade <= 0.001 || u.opacity <= 0.001 {
        return vec4<f32>(0.0);
    }

    // Horizontal needle-tip envelope across [-0.84, 0.84].
    let span = clamp((uv.x + 0.84) / 1.68, 0.0, 1.0);
    let taper = pow(sin(span * PI), 2.15);

    let low = max(u.bands.x, u.rms * 0.65);
    let mid = max(u.bands.y, u.rms * 0.72);
    let high = max(u.bands.z, u.rms * 0.55);

    // 1. Domain-warped volumetric nebula cloud behind the wave ribbons.
    let flow = vec2<f32>(uv.x * 2.4 - u.time * 0.18, uv.y * 2.8 + sin(uv.x * 3.0 + u.time * 0.4) * 0.15);
    let cloud_n = fbm(flow + fbm(flow * 1.3 + u.time * 0.12) * 0.75);
    let cloud_shape = exp(-dot(vec2<f32>(uv.x * 1.35, uv.y * 2.65), vec2<f32>(uv.x * 1.35, uv.y * 2.65)) * 1.35);
    let cloud_density = cloud_shape * smoothstep(0.24, 0.82, cloud_n) * (0.34 + 0.55 * u.rms);

    // Palette slots bound to isolated visual layers:
    //   u.palette[0] core (bright nucleus), [1] body (aurora), [2] halo (outer spiral), [3] flare (voice flares).
    // Opposite hues are kept on separate bands; never mix()-averaged across one layer (anti-mud).
    let core = u.palette[0].rgb;
    let body = u.palette[1].rgb;
    let halo = u.palette[2].rgb;
    let flare = u.palette[3].rgb;

    // Body cloud: cool body meets warm halo through a spatial flank gradient (not a hue average).
    let flank_mix = smoothstep(0.15, 0.75, abs(uv.x));
    let cloud_col = mix(body, halo, flank_mix);
    var col = cloud_col * cloud_density * (0.72 + 0.34 * u.listen_blend);

    // 2. Five layered translucent flowing silk-aurora ribbons.
    let r0 = wave_ribbon(uv.x, uv.y, taper, low, 0.58, 0.16, 1.8, 3.2, 0.95, -1.35, 0.1);
    let r1 = wave_ribbon(uv.x, uv.y, taper, mix(low, mid, 0.4), 0.49, 0.12, 2.5, 4.3, -1.25, 1.65, 1.4);
    let r2 = wave_ribbon(uv.x, uv.y, taper, mid, 0.52, 0.115, 2.2, 4.0, 1.45, -1.80, 2.6);
    let r3 = wave_ribbon(uv.x, uv.y, taper, mix(mid, high, 0.35), 0.40, 0.085, 3.0, 5.1, -1.65, 2.05, 3.9);
    let r4 = wave_ribbon(uv.x, uv.y, taper, high, 0.28, 0.048, 3.7, 6.2, 2.05, -2.45, 5.2);

    // `listen_blend` shifts energy: calm core/body breathing when transcribing, hot flare emission when
    // listening. Layers stay distinct so additive highlights roll off smoothly (filmic compression below).
    let live_accent = vec3<f32>(1.0) + flare * (0.14 * u.mode_live);
    let body_energy = 0.62 + 0.38 * (1.0 - u.listen_blend);
    let flare_energy = 0.35 + 0.65 * u.listen_blend;

    col += body * (r0.x * 0.55 + r0.y * 0.28 + r1.x * 0.62 + r1.y * 0.34) * body_energy * live_accent;
    col += halo * (r2.x * 0.74 + r2.y * 0.44);
    col += flare * (r3.x * 0.78 + r3.y * 0.48 + r4.x * 0.85 + r4.y * 0.58) * flare_energy * live_accent;

    // 3. Horizontal tip-to-tip luminous spine filament (bright nucleus / core layer).
    // Core sits at uv.x == 0 and tapers into body toward the tips.
    let filament = exp(-abs(uv.y) * 58.0) * taper * (0.42 + 0.65 * u.rms);
    col += mix(body, core, 1.0 - abs(uv.x)) * filament * (0.85 + 0.45 * u.listen_blend);

    // 4. Fine vertical spectral light shafts inside the core.
    let shaft_grid = abs(sin(uv.x * 68.0 - u.time * 1.4));
    let shaft_mask = smoothstep(0.92, 1.0, shaft_grid);
    let shaft_h = 0.08 + 0.42 * taper * (0.25 + 0.75 * high);
    let shaft_y = exp(-abs(uv.y) / shaft_h);
    // Core/body light shafts inside the nucleus: adjacent hues only (never crossing gray midpoints).
    col += mix(core, body, 0.5 + 0.5 * sin(uv.x * 9.0)) * shaft_mask * shaft_y * taper * (0.20 + 0.48 * high);

    // 5. Twinkling procedural cosmic starlight dust motes.
    let star_uv = vec2<f32>(uv.x * 16.0, uv.y * 6.5);
    let cell = floor(star_uv);
    let local = fract(star_uv) - 0.5;
    let seed = hash21(cell);
    if seed > 0.76 {
        let jitter = (vec2<f32>(hash21(cell + 7.1), hash21(cell + 19.3)) - 0.5) * 0.55;
        let d = length(local - jitter);
        let twinkle = 0.35 + 0.65 * (0.5 + 0.5 * sin(u.time * 3.1 + seed * 42.0));
        let star = exp(-d * d * 48.0) * twinkle * taper * (0.45 + 0.65 * u.rms);
        // Voice-reactive starlight motes: crisp dual-tone via select() (no gray midpoints).
        col += select(core, flare, fract(seed * 13.7) > 0.5) * star * 1.15;
    }

    // Error tint override if a mic/model/injector error flashes briefly.
    let err_tint = vec3<f32>(1.0, 0.28, 0.24) * (cloud_density * 0.9 + r2.x * 0.8 + filament);
    col = mix(col, err_tint, u.error_blend);

    // Soft filmic highlight compression while preserving rich color saturation.
    col = col / (vec3<f32>(1.0) + col * 0.48);

    let luma = max(col.r, max(col.g, col.b));
    let alpha = clamp(max(luma * 1.12, cloud_density * 0.75) * edge_fade * u.opacity, 0.0, 1.0);
    // Strict premultiplied-alpha bounds for Wayland CompositeAlphaMode::PreMultiplied:
    //   - rgb and a each clamped into [0.0, 1.0], so no fragment ever emits rgb > alpha;
    //   - output is rgb * a, so when a == 0 the rgb channels are exactly 0 (fully transparent).
    let a = clamp(alpha, 0.0, 1.0);
    let rgb = clamp(col, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(rgb * a, a);
}
