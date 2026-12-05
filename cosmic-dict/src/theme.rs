//! Pure-Rust palette engine + live COSMIC theme watcher for the Cosmic Nebula OSD.
//!
//! Zero new crates: sRGB/Linear/OKLCH closed-form math (Ottosson's coefficients), accent-color
//! hex parsing, and `libc::inotify`) for live re-tinting inside the daemon's `poll()` loop.

use anyhow::{Context as _, Result, anyhow};
use clap::ValueEnum;
use std::ffi::CString;
use std::fs;
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};

use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};

/// Canonical "classic" teal/amber galaxy palette, luminance-ordered: `[core, body, halo, flare]`.
pub const CLASSIC_PALETTE: [[f32; 4]; 4] = [
    [0.18, 0.84, 0.90, 1.0], // core — aqua (highest luminance ~0.70)
    [0.06, 0.72, 0.68, 1.0], // body — teal (~0.58)
    [0.96, 0.34, 0.42, 1.0], // halo — coral (~0.48)
    [0.98, 0.60, 0.18, 1.0], // flare — amber
];

/// Color-harmony schemes selectable from the CLI (`--scheme`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Default)]
pub enum ColorScheme {
    /// Single hue, four tuned (L, C) stops. Default.
    #[default]
    Monochrome,
    /// Seed hue plus `-25°`, `+25°`, `+45°`.
    Analogous,
    /// Seed hue plus `±120°`.
    Triadic,
    /// Rectangular seed, `+60°`, `+180°`, `+240°`.
    Tetradic,
    /// The original verbatim [`CLASSIC_PALETTE`] (ignores the seed).
    Classic,
}

// ---------------------------------------------------------------------------
// sRGB <-> Linear (IEC 61966-2-1)
// ---------------------------------------------------------------------------

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[cfg(test)]
fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Strictly validate and parse `#RRGGBB` / `#RRGGBBAA` into sRGB bytes (alpha = 0xFF if absent).
pub fn parse_srgb_hex(hex: &str) -> Result<[u8; 4], String> {
    let s = hex.strip_prefix('#').ok_or("hex color must start with '#")?;
    if !s.is_ascii() {
        return Err("hex color must be ASCII".to_string());
    }
    if s.len() != 6 && s.len() != 8 {
        return Err(format!(
            "hex color must be #RRGGBB or #RRGGBBAA, got {} digits",
            s.len()
        ));
    }
    let byte = |i: usize| -> Result<u8, String> {
        u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).map_err(|e| format!("invalid hex digit: {e}"))
    };
    let mut out = [0u8; 4];
    for i in 0..3 {
        out[i] = byte(i)?;
    }
    out[3] = if s.len() == 8 { byte(3)? } else { 0xFF };
    Ok(out)
}

pub fn hex_to_linear(hex: &str) -> Result<[f32; 4]> {
    let b = parse_srgb_hex(hex).map_err(anyhow::Error::msg)?;
    Ok([
        srgb_to_linear(b[0] as f32 / 255.0),
        srgb_to_linear(b[1] as f32 / 255.0),
        srgb_to_linear(b[2] as f32 / 255.0),
        b[3] as f32 / 255.0,
    ])
}

// ---------------------------------------------------------------------------
// Linear RGB <-> OKLab (Ottosson's coefficients) <-> OKLCH
// ---------------------------------------------------------------------------

fn linear_to_oklab(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
    let m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
    let s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;

    let l_ = l.cbrt();
    let m_ = m.cbrt();
    let s_ = s.cbrt();

    (
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    )
}

fn oklab_to_linear(l: f32, a: f32, b: f32) -> [f32; 3] {
    let l_ = l + 0.3963377774 * a + 0.2158037573 * b;
    let m_ = l - 0.1055613458 * a - 0.0638541728 * b;
    let s_ = l - 0.0894841775 * a - 1.2914855480 * b;

    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;

    [
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    ]
}

fn linear_to_oklch(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let (l, a, b_) = linear_to_oklab(r, g, b);
    let c = (a * a + b_ * b_).sqrt();
    let h = b_.atan2(a);
    (l, c, h)
}

fn oklch_to_linear(l: f32, c: f32, h: f32) -> [f32; 3] {
    oklab_to_linear(l, c * h.cos(), c * h.sin())
}

fn in_gamut(v: [f32; 3]) -> bool {
    v[0] >= 0.0 && v[1] >= 0.0 && v[2] >= 0.0 && v[0] <= 1.0 && v[1] <= 1.0 && v[2] <= 1.0
}

/// Hue-preserving OKLCH gamut mapping: reduce chroma via binary search (never clip RGB) so the
/// exact `L` and `H` are retained for any out-of-gamut color (e.g. a saturated blue core).
fn oklch_to_linear_in_gamut(l: f32, c: f32, h: f32) -> [f32; 3] {
    let rgb = oklch_to_linear(l, c, h);
    if in_gamut(rgb) {
        return rgb;
    }
    let mut lo = 0.0f32;
    let mut hi = c;
    for _ in 0..12 {
        let mid = (lo + hi) * 0.5;
        if in_gamut(oklch_to_linear(l, mid, h)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    oklch_to_linear(l, lo, h)
}

// ---------------------------------------------------------------------------
// Palette construction
// ---------------------------------------------------------------------------

/// Expand a linear-RGBA seed into the 4-slot `[core, body, halo, flare]` palette.
///
/// Lightness is tuned per slot (`core > body > halo`, flare bright) across every scheme, with the
/// body anchor clamped to `[0.22, 0.88]` so the order can never invert even on `#000000`/`#FFFFFF`.
/// Neutral (gray) seeds stay fully achromatic (all chroma stops 0.0) to avoid hue-noise, and any
/// out-of-gamut slot is brought in gamut by chroma reduction that preserves its exact hue.
pub fn build_palette(seed: [f32; 4], scheme: ColorScheme) -> [[f32; 4]; 4] {
    if scheme == ColorScheme::Classic {
        return CLASSIC_PALETTE;
    }

    let (l0, c0, h0) = linear_to_oklch(seed[0], seed[1], seed[2]);
    let gray = c0 < 0.001;

    // Anchor body lightness so core > body > halo is unconditionally monotonic.
    let anchor = l0.clamp(0.22, 0.88);
    let hue = if gray { 0.0 } else { h0 };

    let to_rad = |deg: f32| deg * std::f32::consts::PI / 180.0;
    let hues: [f32; 4] = match scheme {
        ColorScheme::Monochrome => [hue, hue, hue, hue],
        ColorScheme::Analogous => [hue, hue - to_rad(25.0), hue + to_rad(25.0), hue + to_rad(45.0)],
        ColorScheme::Triadic => [
            hue,
            hue - to_rad(120.0),
            hue + to_rad(120.0),
            hue + to_rad(120.0),
        ],
        ColorScheme::Tetradic => [
            hue,
            hue + to_rad(60.0),
            hue + to_rad(180.0),
            hue + to_rad(240.0),
        ],
        ColorScheme::Classic => unreachable!(),
    };

    let l_stops = [
        (anchor + 0.10).min(0.98),
        anchor,
        (anchor - 0.16).max(0.02),
        (anchor + 0.08).min(0.98),
    ];
    let c_stops: [f32; 4] = if gray {
        [0.0; 4]
    } else {
        [
            (c0 + 0.02).clamp(0.0, 0.40),
            c0.clamp(0.0, 0.40),
            (c0 * 0.55).clamp(0.0, 0.40),
            (c0 * 1.20 + 0.02).clamp(0.0, 0.40),
        ]
    };

    let mut out = [[0f32; 4]; 4];
    for i in 0..4 {
        let [r, g, b] = oklch_to_linear_in_gamut(l_stops[i], c_stops[i], hues[i]);
        out[i] = [r, g, b, seed[3]];
    }
    out
}

// ---------------------------------------------------------------------------
// ThemeWatcher: live COSMIC accent via inotify in the single poll() loop
// ---------------------------------------------------------------------------

fn xdg_config_home() -> Option<PathBuf> {
    if let Some(x) = std::env::var_os("XDG_CONFIG_HOME") {
        if !x.is_empty() && Path::new(&x).is_absolute() {
            return Some(PathBuf::from(x));
        }
    }
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config"))
}

fn read_cosmic_file(user_root: &Path, rel: &str) -> Result<String> {
    let user = user_root.join(rel);
    if user.exists() {
        return fs::read_to_string(&user)
            .with_context(|| format!("failed to read {}", user.display()));
    }
    let sys = Path::new("/usr/share/cosmic").join(rel);
    fs::read_to_string(&sys).with_context(|| format!("failed to read {}", sys.display()))
}

fn parse_ron_base(ron: &str) -> Result<String> {
    for line in ron.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("base:") {
            return rest
                .split('"')
                .nth(1)
                .map(|s| s.to_string())
                .ok_or_else(|| anyhow!("malformed `base:` entry in accent file"));
        }
    }
    Err(anyhow!("accent file has no `base:` key"))
}

fn resolve_palette(user_root: &Path, scheme: ColorScheme) -> Result<[[f32; 4]; 4]> {
    let is_dark = match read_cosmic_file(user_root, "com.system76.CosmicTheme.Mode/v1/is_dark")?
        .trim()
    {
        "true" => true,
        "false" => false,
        other => return Err(anyhow!("unexpected is_dark value: {other:?}")),
    };
    let accent_rel = if is_dark {
        "com.system76.CosmicTheme.Dark/v2/accent"
    } else {
        "com.system76.CosmicTheme.Light/v2/accent"
    };
    let ron = read_cosmic_file(user_root, accent_rel)?;
    let base = parse_ron_base(&ron)?;
    let seed = hex_to_linear(&base)?;
    Ok(build_palette(seed, scheme))
}

/// Watches the three live-theme parent directories for atomic-rename-safe accent/mode changes.
pub struct ThemeWatcher {
    fd: OwnedFd,
    user_root: PathBuf,
    scheme: ColorScheme,
    palette: [[f32; 4]; 4],
}

impl ThemeWatcher {
    /// Set up inotify watches on the live theme dirs and resolve the initial palette.
    pub fn new(scheme: ColorScheme) -> Result<Self> {
        let raw = unsafe { libc::inotify_init1(libc::IN_NONBLOCK | libc::IN_CLOEXEC) };
        if raw < 0 {
            return Err(anyhow!(
                "inotify_init1 failed: {}",
                io::Error::last_os_error()
            ));
        }
        let fd = unsafe { OwnedFd::from_raw_fd(raw) };

        let user_root = xdg_config_home()
            .ok_or_else(|| anyhow!("neither XDG_CONFIG_HOME nor HOME is set"))?
            .join("cosmic");

        let mask = libc::IN_CLOSE_WRITE | libc::IN_MOVED_TO | libc::IN_CREATE;
        for rel in [
            "com.system76.CosmicTheme.Mode/v1",
            "com.system76.CosmicTheme.Dark/v2",
            "com.system76.CosmicTheme.Light/v2",
        ] {
            let dir = user_root.join(rel);
            fs::create_dir_all(&dir)
                .with_context(|| format!("failed to create theme dir {}", dir.display()))?;
            let c = CString::new(dir.as_os_str().as_encoded_bytes())
                .map_err(|e| anyhow!("invalid path {}: {e}", dir.display()))?;
            let wd = unsafe { libc::inotify_add_watch(fd.as_raw_fd(), c.as_ptr(), mask) };
            if wd < 0 {
                return Err(anyhow!(
                    "inotify_add_watch failed for {}: {}",
                    dir.display(),
                    io::Error::last_os_error()
                ));
            }
        }

        let palette = resolve_palette(&user_root, scheme)?;
        Ok(Self {
            fd,
            user_root,
            scheme,
            palette,
        })
    }

    pub fn raw_fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }

    pub fn palette(&self) -> [[f32; 4]; 4] {
        self.palette
    }

    /// Drain queued inotify events (retry on `EINTR`, stop on `EAGAIN`), re-resolve
    /// `is_dark` + `accent.base`, and return `Some(next_palette)` only when it changed.
    pub fn on_readable(&mut self) -> Option<[[f32; 4]; 4]> {
        let mut buf = [0u8; 4096];
        loop {
            let n = unsafe { libc::read(self.fd.as_raw_fd(), buf.as_mut_ptr().cast(), buf.len()) };
            if n < 0 {
                match io::Error::last_os_error().kind() {
                    ErrorKind::Interrupted => continue,
                    ErrorKind::WouldBlock => break,
                    _ => break,
                }
            }
            if n == 0 {
                break;
            }
        }

        match resolve_palette(&self.user_root, self.scheme) {
            Ok(next) if next != self.palette => {
                self.palette = next;
                Some(next)
            }
            Err(err) => {
                eprintln!("cosmic-dict: theme reload skipped: {err:#}");
                None
            }
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    fn ang_dist(a: f32, b: f32) -> f32 {
        let d = (a - b).abs() % std::f32::consts::TAU;
        d.min(std::f32::consts::TAU - d)
    }

    #[test]
    fn parses_valid_6_and_8_digit_hex() {
        assert_eq!(parse_srgb_hex("#CBA6F7").unwrap(), [0xCB, 0xA6, 0xF7, 0xFF]);
        assert_eq!(parse_srgb_hex("#CBA6F7FF").unwrap(), [0xCB, 0xA6, 0xF7, 0xFF]);
        assert_eq!(parse_srgb_hex("#00000000").unwrap(), [0, 0, 0, 0]);
    }

    #[test]
    fn rejects_malformed_hex() {
        for bad in [
            "CBA6F7", "#FFF", "#12345", "#GGGGGG", "#1234567", "#123456789", "#ÉÉÉÉÉÉ",
        ] {
            assert!(parse_srgb_hex(bad).is_err(), "should reject {bad}");
        }
    }

    #[test]
    fn extracts_ron_base_from_real_multiline_cosmic_layout() {
        let ron = "(\n    base: \"#CBA6F7FF\",\n    hover: \"#B598DEFF\",\n    pressed: \"#6E5D8FFF\",\n)";
        assert_eq!(parse_ron_base(ron).unwrap(), "#CBA6F7FF");
        assert!(parse_ron_base("hover: \"#B598DEFF\"").is_err());
        assert!(parse_ron_base("").is_err());
    }

    #[test]
    fn oklab_oklch_round_trip_preserves_linear_rgb() {
        for seed in [[0.2, 0.4, 0.6], [0.9, 0.1, 0.3], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]] {
            let (l, c, h) = linear_to_oklch(seed[0], seed[1], seed[2]);
            let out = oklch_to_linear(l, c, h);
            for i in 0..3 {
                assert!(close(out[i], seed[i]), "{seed:?} -> {out:?}");
                assert!(
                    out[i] >= -1e-4 && out[i] <= 1.0 + 1e-4,
                    "{seed:?} out of gamut bounds: {out:?}"
                );
            }
        }
    }

    #[test]
    fn linear_to_srgb_round_trips() {
        for c in [0.0, 0.04, 0.1, 0.5, 0.8, 1.0] {
            let back = linear_to_srgb(srgb_to_linear(c));
            assert!(close(back, c), "{c} -> {back}");
        }
    }

    #[test]
    fn all_schemes_produce_bounded_palettes() {
        for seed_hex in ["#CBA6F7FF", "#000000", "#FFFFFF", "#FF0000"] {
            let seed = hex_to_linear(seed_hex).unwrap();
            for scheme in [
                ColorScheme::Monochrome,
                ColorScheme::Analogous,
                ColorScheme::Triadic,
                ColorScheme::Tetradic,
                ColorScheme::Classic,
            ] {
                let p = build_palette(seed, scheme);
                for slot in p {
                    for ch in slot {
                        assert!(
                            ch.is_finite() && (0.0..=1.0).contains(&ch),
                            "{scheme:?} {seed_hex} channel {ch}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn monochrome_preserves_hue_and_orders_lightness() {
        let seed = hex_to_linear("#CBA6F7FF").unwrap();
        let p = build_palette(seed, ColorScheme::Monochrome);

        let hues: Vec<f32> = p[..4].iter().map(|s| linear_to_oklch(s[0], s[1], s[2]).2).collect();
        for h in &hues[1..] {
            assert!(ang_dist(*h, hues[0]) < 0.01, "hues should be equal: {hues:?}");
        }

        let ls: Vec<f32> = p[..4].iter().map(|s| linear_to_oklch(s[0], s[1], s[2]).0).collect();
        assert!(ls[0] > ls[1] && ls[1] > ls[2], "core>body>halo lightness: {ls:?}");
    }

    #[test]
    fn separates_distinct_hues_across_schemes() {
        let seed = hex_to_linear("#3A86FF").unwrap();
        let cases = [
            (ColorScheme::Analogous, 4usize),
            (ColorScheme::Triadic, 3),
            (ColorScheme::Tetradic, 4),
        ];
        for (scheme, expect) in cases {
            let p = build_palette(seed, scheme);
            let mut hues: Vec<f32> =
                p[..4].iter().map(|s| linear_to_oklch(s[0], s[1], s[2]).2).collect();
            hues.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mut distinct: Vec<f32> = Vec::new();
            for h in hues {
                if distinct.iter().all(|&l| ang_dist(l, h) > 0.01) {
                    distinct.push(h);
                }
            }
            assert!(
                distinct.len() >= expect,
                "{scheme:?} expected >= {expect} distinct hues, got {}",
                distinct.len()
            );
            let mut min_sep = f32::MAX;
            for i in 0..distinct.len() {
                for j in (i + 1)..distinct.len() {
                    min_sep = min_sep.min(ang_dist(distinct[i], distinct[j]));
                }
            }
            assert!(min_sep > 0.3, "{scheme:?} poor hue separation {min_sep}");
        }
    }

    #[test]
    fn classic_is_seed_independent() {
        for seed in [hex_to_linear("#000000").unwrap(), hex_to_linear("#FFFFFF").unwrap()] {
            assert_eq!(build_palette(seed, ColorScheme::Classic), CLASSIC_PALETTE);
        }
    }

    #[test]
    fn neutral_gray_seed_stays_achromatic() {
        for seed in [
            hex_to_linear("#808080").unwrap(),
            hex_to_linear("#000000").unwrap(),
            hex_to_linear("#FFFFFF").unwrap(),
        ] {
            for scheme in [
                ColorScheme::Monochrome,
                ColorScheme::Analogous,
                ColorScheme::Triadic,
                ColorScheme::Tetradic,
            ] {
                let p = build_palette(seed, scheme);
                for slot in p {
                    let (_, c, _) = linear_to_oklch(slot[0], slot[1], slot[2]);
                    assert!(c < 0.001, "gray seed must stay achromatic, got {c}");
                }
            }
        }
    }

    #[test]
    fn lightness_order_never_inverts_on_black_or_white() {
        for seed in [hex_to_linear("#000000").unwrap(), hex_to_linear("#FFFFFF").unwrap()] {
            let p = build_palette(seed, ColorScheme::Monochrome);
            let ls: Vec<f32> = p[..4].iter().map(|s| linear_to_oklch(s[0], s[1], s[2]).0).collect();
            assert!(ls[0] > ls[1] && ls[1] > ls[2], "black/white core>body>halo: {ls:?}");
        }
    }
}