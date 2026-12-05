use anyhow::{Context, Result};
use std::collections::{HashMap, HashSet};
use std::io::{Seek, Write};
use std::os::fd::AsFd;
use std::time::Duration;
use wayland_client::protocol::wl_keyboard::KeymapFormat;
use wayland_client::protocol::wl_seat::WlSeat;
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle};
use wayland_protocols_misc::zwp_virtual_keyboard_v1::client::{
    zwp_virtual_keyboard_manager_v1::ZwpVirtualKeyboardManagerV1,
    zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1,
};

/// Strictly inert Linux evdev keycodes `183..=194` (`KEY_F13..=KEY_F24`).
///
/// Restricted to these 12 to avoid the unassigned kernel codes `195..=199`, which Chromium/Ozone
/// drops when mapped to virtual-keyboard input. Avoids all system/hardware keys in `200..=248`
/// (`KEY_ALL_APPLICATIONS=204`, `KEY_SUSPEND=205`, `KEY_BRIGHTNESSDOWN/UP=224/225`,
/// `KEY_BLUETOOTH=237`, `KEY_WLAN=238`, `KEY_MICMUTE=248`) and intentionally excludes `249..=254`
/// because XKB keycodes (`evdev + 8` = `257..=262`) exceed the `255` XKB/XWayland 8-bit ceiling.
pub const SAFE_EVDEV_CODES: &[u32] = &[
    183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194,
];
pub const MAX_BATCH_UNIQUE_CHARS: usize = SAFE_EVDEV_CODES.len();

/// Convert target words-per-minute (`wpm == 0` means instant / max reliable speed)
/// into `(key_press_duration, key_release_duration)` assuming 5 characters per word.
pub fn wpm_to_key_timing(wpm: u32) -> (Duration, Duration) {
    if wpm == 0 {
        return (Duration::from_micros(1500), Duration::from_micros(1000));
    }
    let total_ms = ((12_000.0 / wpm as f64).round() as u64).max(2);
    let press_ms = (total_ms / 3).clamp(1, 15);
    let release_ms = total_ms.saturating_sub(press_ms).max(1);
    (
        Duration::from_millis(press_ms),
        Duration::from_millis(release_ms),
    )
}

/// Split `chars` into contiguous slices containing at most [`MAX_BATCH_UNIQUE_CHARS`] unique
/// keymap-mappable characters so every slice fits cleanly within `EVDEV_MIN..=EVDEV_MAX`.
pub fn split_unique_batches(chars: &[char]) -> Vec<&[char]> {
    let mut batches = Vec::new();
    let mut start = 0;

    while start < chars.len() {
        let mut end = start;
        let mut seen = HashSet::new();
        while end < chars.len() {
            let ch = chars[end];
            if ch != '\r' && char_to_xkb_keysym(ch).is_some() && !seen.contains(&ch) {
                if seen.len() >= MAX_BATCH_UNIQUE_CHARS {
                    break;
                }
                seen.insert(ch);
            }
            end += 1;
        }
        batches.push(&chars[start..end]);
        start = end;
    }

    batches
}

/// Canonical Wayland text injector bound solely to `zwp_virtual_keyboard_manager_v1` (v1).
pub struct VirtualKeyboard {
    vk: ZwpVirtualKeyboardV1,
    time_ms: u32,
}

impl VirtualKeyboard {
    pub fn new<S>(
        manager: &ZwpVirtualKeyboardManagerV1,
        seat: &WlSeat,
        qh: &QueueHandle<S>,
    ) -> Self
    where
        S: Dispatch<ZwpVirtualKeyboardV1, ()> + 'static,
    {
        debug_assert_eq!(ZwpVirtualKeyboardManagerV1::interface().version, 1);
        let vk = manager.create_virtual_keyboard(seat, qh, ());
        Self { vk, time_ms: 1 }
    }

    /// Type UTF-8 text into the currently focused Wayland client using strictly inert
    /// `KEY_F13..=KEY_F24` evdev codes (`183..=194`).
    pub fn type_text<S>(
        &mut self,
        _conn: &Connection,
        queue: &mut EventQueue<S>,
        state: &mut S,
        text: &str,
        wpm: u32,
    ) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }

        let (press_dur, release_dur) = wpm_to_key_timing(wpm);
        let press_ms = press_dur.as_millis().max(1) as u32;
        let release_ms = release_dur.as_millis().max(1) as u32;
        let chars: Vec<char> = text.chars().collect();

        // `zwp_virtual_keyboard_v1` forbids `modifiers`/`key` before a `keymap` is installed, and
        // cosmic-comp applies the fd-backed keymap asynchronously — so an immediate `modifiers`
        // request can still trip its `MODIFIERS_BEFORE_KEYMAP`. Because our custom keymap already maps
        // each key directly to its final keysym, no modifier request is needed at all: we send only
        // key -> key, preceded by a settle frame so the keymap is active before any key fires.
        for slice in split_unique_batches(&chars) {
            let (keymap_str, char_to_evdev) = build_unicode_xkb_keymap(slice);
            if char_to_evdev.is_empty() {
                continue;
            }
            send_xkb_keymap(&self.vk, &keymap_str)?;
            // Modifiers reset right after the keymap (dispatched in protocol order); the WHOLE batch
            // is flushed by the single roundtrip at the batch end — no per-key sleeps or flushes.
            self.vk.modifiers(0, 0, 0, 0);

            // Queue every press/release pair for the batch on the Wayland FIFO (instant, drop-free).
            for &ch in slice {
                if let Some(&keycode) = char_to_evdev.get(&ch) {
                    self.vk.key(self.time_ms, keycode, 1);
                    self.time_ms = self.time_ms.wrapping_add(press_ms);
                    self.vk.key(self.time_ms, keycode, 0);
                    self.time_ms = self.time_ms.wrapping_add(release_ms);
                }
            }

            // One roundtrip per batch flushes keymap + modifiers + all key pairs together.
            queue.roundtrip(state)?;

            // Throttle only for paced typing (wpm > 0); instant mode never sleeps per key.
            if wpm != 0 && !char_to_evdev.is_empty() {
                let count = char_to_evdev.len() as u32;
                std::thread::sleep(press_dur.saturating_mul(count));
                std::thread::sleep(release_dur.saturating_mul(count));
            }
        }

        Ok(())
    }
}

impl Drop for VirtualKeyboard {
    fn drop(&mut self) {
        // No modifier request (a fresh keymap implies cleared modifiers, and we never set any);
        // destroying the object also tears down its modifier state.
        self.vk.destroy();
    }
}

/// xkb_v1 keymaps are NUL-terminated text; libxkbcommon's parser reads to the first NUL byte, so
/// omitting the trailing NUL makes cosmic-comp reject the keymap (leaving the vk with no keymap,
/// which then trips `error 0` on the next modifiers/key request).
fn nul_terminated(keymap: &str) -> Vec<u8> {
    let mut bytes = keymap.as_bytes().to_vec();
    bytes.push(0u8);
    bytes
}

fn send_xkb_keymap(vk: &ZwpVirtualKeyboardV1, keymap: &str) -> Result<()> {
    let bytes = nul_terminated(keymap);
    let path = std::env::temp_dir().join(format!("cosmic-dict-xkb-{}.map", std::process::id()));
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&path)
        .context("Failed to create temporary XKB keymap file")?;
    let _ = std::fs::remove_file(&path);
    file.write_all(&bytes)?;
    file.flush()?;
    file.rewind()?;

    vk.keymap(KeymapFormat::XkbV1.into(), file.as_fd(), bytes.len() as u32);
    Ok(())
}

/// Build an XKB v1 keymap mapping each unique character in `chars`
/// (ASCII + Spanish/Unicode such as `áéíóúñü¿¡`) strictly to inert evdev slots (`183..=194`).
pub fn build_unicode_xkb_keymap(chars: &[char]) -> (String, HashMap<char, u32>) {
    let mut char_to_evdev = HashMap::new();
    let mut entries = Vec::new();
    let mut slot_idx = 0usize;

    for &ch in chars {
        if ch == '\r' || char_to_evdev.contains_key(&ch) {
            continue;
        }
        let Some(keysym) = char_to_xkb_keysym(ch) else {
            continue;
        };
        let evdev = *SAFE_EVDEV_CODES
            .get(slot_idx)
            .expect("batch exceeded MAX_BATCH_UNIQUE_CHARS");
        slot_idx += 1;
        char_to_evdev.insert(ch, evdev);
        // XKB keycodes are evdev keycode + 8 (191..=207, strictly <= 255).
        entries.push((evdev + 8, keysym));
    }

    let mut out = String::new();
    out.push_str("xkb_keymap {\n");
    out.push_str("  xkb_keycodes \"(unnamed)\" {\n");
    out.push_str("    minimum = 8;\n    maximum = 255;\n");
    for (idx, &(xkb_code, _)) in entries.iter().enumerate() {
        out.push_str(&format!("    <K{idx:03}> = {xkb_code};\n"));
    }
    out.push_str("  };\n");
    // XKB grammar: `include "complete"` inside braces takes NO trailing semicolon — a stray `;`
    // (before the closing `}`) makes both xkbcomp and libxkbcommon reject the whole keymap.
    out.push_str("  xkb_types \"(unnamed)\" { include \"complete\" };\n");
    out.push_str("  xkb_compatibility \"(unnamed)\" { include \"complete\" };\n");
    out.push_str("  xkb_symbols \"(unnamed)\" {\n");
    for (idx, (_, keysym)) in entries.iter().enumerate() {
        out.push_str(&format!("    key <K{idx:03}> {{ [ {keysym} ] }};\n"));
    }
    out.push_str("  };\n");
    out.push_str("};\n");

    (out, char_to_evdev)
}

fn char_to_xkb_keysym(ch: char) -> Option<String> {
    let named = match ch {
        '\n' => Some("Return"),
        '\t' => Some("Tab"),
        ' ' => Some("space"),
        '!' => Some("exclam"),
        '"' => Some("quotedbl"),
        '#' => Some("numbersign"),
        '$' => Some("dollar"),
        '%' => Some("percent"),
        '&' => Some("ampersand"),
        '\'' => Some("apostrophe"),
        '(' => Some("parenleft"),
        ')' => Some("parenright"),
        '*' => Some("asterisk"),
        '+' => Some("plus"),
        ',' => Some("comma"),
        '-' => Some("minus"),
        '.' => Some("period"),
        '/' => Some("slash"),
        ':' => Some("colon"),
        ';' => Some("semicolon"),
        '<' => Some("less"),
        '=' => Some("equal"),
        '>' => Some("greater"),
        '?' => Some("question"),
        '@' => Some("at"),
        '[' => Some("bracketleft"),
        '\\' => Some("backslash"),
        ']' => Some("bracketright"),
        '^' => Some("asciicircum"),
        '_' => Some("underscore"),
        '`' => Some("grave"),
        '{' => Some("braceleft"),
        '|' => Some("bar"),
        '}' => Some("braceright"),
        '~' => Some("asciitilde"),
        _ => None,
    };
    if let Some(sym) = named {
        return Some(sym.to_string());
    }
    if ch.is_ascii_alphanumeric() {
        return Some(ch.to_string());
    }
    if ch.is_control() {
        return None;
    }
    Some(format!("U{:04X}", ch as u32))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xkb_keymap_handles_english_spanish_and_whitespace() {
        // "Hola, ¡ñáéíóúü¿!\n" exceeds the 12-slot SAFE_EVDEV_CODES, so route it through
        // `split_unique_batches` and assert across every batch.
        let chars: Vec<char> = "Hola, ¡ñáéíóúü¿!\n".chars().collect();
        let batches = split_unique_batches(&chars);
        assert!(batches.len() >= 2);

        let mut all = String::new();
        let mut mapped = 0usize;
        for batch in &batches {
            let (keymap, map) = build_unicode_xkb_keymap(batch);
            mapped += map.len();
            all.push_str(&keymap);
            assert!(keymap.contains("xkb_keymap"));
            assert!(keymap.contains("minimum = 8;"));
            assert!(keymap.contains("maximum = 255;"));
            assert!(keymap.contains("include \"complete\" }"));
            for &ev in map.values() {
                assert!((183..=194).contains(&ev), "evdev {ev} out of 183..=194");
                assert!(ev + 8 <= 255, "XKB keycode {} exceeds 255", ev + 8);
            }
        }
        let unique: std::collections::HashSet<char> = chars.iter().copied().collect();
        assert_eq!(mapped, unique.len(), "every unique char mapped across batches");

        for needle in [
            "[ H ]", "[ comma ]", "[ exclam ]", "[ space ]", "[ Return ]", "[ U00F1 ]",
            "[ U00A1 ]", "[ U00BF ]", "[ U00E1 ]",
        ] {
            assert!(all.contains(needle), "missing keysym {needle}");
        }

        // The first unique char 'H' lives in batches[0] and maps to the first evdev slot, 183.
        let (_, first_map) = build_unicode_xkb_keymap(batches[0]);
        assert_eq!(first_map.get(&'H').copied(), Some(183));
    }

    #[test]
    fn xkb_keymap_nul_terminated_and_valid_grammar() {
        // "Hello, world! 123" has 13 unique chars > the 12-slot SAFE_EVDEV_CODES, so verify per batch.
        let chars: Vec<char> = "Hello, world! 123".chars().collect();
        let batches = split_unique_batches(&chars);
        assert!(!batches.is_empty());

        let mut seen = std::collections::HashSet::new();
        for batch in &batches {
            let (keymap, map) = build_unicode_xkb_keymap(batch);
            assert!(!map.is_empty());
            for &ev in map.values() {
                assert!((183..=194).contains(&ev), "evdev {ev} out of 183..=194");
            }
            seen.extend(map.keys().copied());

            // XKB grammar: `include "complete"` inside braces carries NO trailing semicolon.
            assert!(keymap.contains("include \"complete\" }"), "keymap:\n{keymap}");
            assert!(!keymap.contains("include \"complete\";"), "stray semicolon in:\n{keymap}");

            // xkb_v1 payload is NUL-terminated (text bytes + 1, last byte == 0) for libxkbcommon.
            let payload = nul_terminated(&keymap);
            assert_eq!(payload.len(), keymap.as_bytes().len() + 1);
            assert_eq!(*payload.last().unwrap(), 0);
        }
        assert_eq!(seen.len(), 13, "all 13 unique chars mapped across batches");
    }

    #[test]
    fn xkb_keymap_deduplicates_repeated_characters() {
        let chars: Vec<char> = "aaaaaa".chars().collect();
        let (_, map) = build_unicode_xkb_keymap(&chars);
        assert_eq!(map.len(), 1);
        assert_eq!(map.get(&'a').copied(), Some(183));
    }

    #[test]
    fn batches_enforce_inert_evdev_slots_only() {
        // 60 unique characters exceeds MAX_BATCH_UNIQUE_CHARS (12) and splits into five batches of 12.
        let sample: Vec<char> = ('!'..='\\').collect();
        assert_eq!(sample.len(), 60);

        let batches = split_unique_batches(&sample);
        assert_eq!(batches.len(), 5);
        for (i, b) in batches.iter().enumerate() {
            assert_eq!(b.len(), 12, "batch {i}");
        }

        for batch in batches {
            let (_, map) = build_unicode_xkb_keymap(batch);
            for &ev in map.values() {
                assert!(SAFE_EVDEV_CODES.contains(&ev));
                assert!(!(200..=248).contains(&ev), "evdev {ev} touches hardware/system range");
                assert!(ev + 8 <= 255, "XKB keycode {} exceeds 255", ev + 8);
            }
        }
    }

    #[test]
    fn wpm_to_key_timing_scales_correctly() {
        assert_eq!(
            wpm_to_key_timing(0),
            (Duration::from_micros(1500), Duration::from_micros(1000))
        );
        let (p120, r120) = wpm_to_key_timing(120);
        assert_eq!(p120 + r120, Duration::from_millis(100));

        let (p60, r60) = wpm_to_key_timing(60);
        assert_eq!(p60 + r60, Duration::from_millis(200));

        let (p240, r240) = wpm_to_key_timing(240);
        assert_eq!(p240 + r240, Duration::from_millis(50));
    }

    #[test]
    fn virtual_keyboard_protocol_version_is_v1() {
        assert_eq!(ZwpVirtualKeyboardManagerV1::interface().version, 1);
    }
}
