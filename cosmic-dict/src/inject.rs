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

/// Real `CLOCK_MONOTONIC` time in milliseconds — the clock compositors stamp input events with.
/// `assert!` (not a silent `0`) because `CLOCK_MONOTONIC` cannot fail on Linux.
pub fn monotonic_ms() -> u32 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: pointer to an initialized `timespec`; `CLOCK_MONOTONIC` is always valid on Linux.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    assert!(
        rc == 0,
        "clock_gettime(CLOCK_MONOTONIC) failed: {}",
        std::io::Error::last_os_error()
    );
    ((ts.tv_sec as u64 * 1000) + (ts.tv_nsec as u64 / 1_000_000)) as u32
}

/// Non-decreasing clamp for consecutive event timestamps: never move backward; a `u32` wrap
/// (~49.7 days, the Wayland timestamp rollover) starts a new epoch instead of freezing the clock.
pub const fn next_event_time(last: u32, now: u32) -> u32 {
    if now >= last || last.wrapping_sub(now) > u32::MAX / 2 {
        now
    } else {
        last
    }
}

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

/// Which keymap is currently installed on the compositor for this virtual keyboard.
#[derive(Debug, Clone, Copy, PartialEq)]
enum ActiveKeymap {
    None,
    Base,
    Dynamic,
}

/// Canonical Wayland text injector bound solely to `zwp_virtual_keyboard_manager_v1` (v1).
pub struct VirtualKeyboard {
    vk: ZwpVirtualKeyboardV1,
    /// Last `CLOCK_MONOTONIC` ms stamped on a key event; timestamps never move backward.
    last_time_ms: u32,
    base_keymap: String,
    base_table: HashMap<char, (u32, bool)>,
    active_keymap: ActiveKeymap,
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
        let (base_keymap, base_table) = build_base_xkb_keymap();
        Self {
            vk,
            last_time_ms: 0,
            base_keymap,
            base_table,
            active_keymap: ActiveKeymap::None,
        }
    }

    /// Real `CLOCK_MONOTONIC` timestamp for the next key event; never moves backward.
    fn tick(&mut self) -> u32 {
        self.last_time_ms = next_event_time(self.last_time_ms, monotonic_ms());
        self.last_time_ms
    }

    /// Type UTF-8 text into the currently focused Wayland client. English/Spanish take the Fast path
    /// through the persistent Base keymap (one upload, then zero reloads); exotic Unicode falls back
    /// to the per-batch Dynamic keymap.
    pub fn type_text<S>(
        &mut self,
        conn: &Connection,
        queue: &mut EventQueue<S>,
        state: &mut S,
        text: &str,
        wpm: u32,
    ) -> Result<usize> {
        if text.is_empty() {
            return Ok(0);
        }

        let (press_dur, release_dur) = wpm_to_key_timing(wpm);
        let chars: Vec<char> = text.chars().collect();

        if chars.iter().all(|c| self.base_table.contains_key(c)) {
            self.type_base(conn, queue, state, &chars, press_dur, release_dur, wpm)
        } else {
            self.type_dynamic(conn, queue, state, &chars, press_dur, release_dur, wpm)
        }
    }

    /// Upload the persistent base keymap unless it is already installed.
    ///
    /// Called before every paste chord so the first Chromium dictation after boot never trips
    /// `error 0: modifiers sent before keymap` on the compositor side.
    pub fn ensure_base_keymap<S>(
        &mut self,
        conn: &Connection,
        queue: &mut EventQueue<S>,
        state: &mut S,
    ) -> Result<()>
    where
        S: Dispatch<ZwpVirtualKeyboardV1, ()> + 'static,
    {
        if self.active_keymap != ActiveKeymap::Base {
            send_xkb_keymap(&self.vk, &self.base_keymap)?;
            conn.flush()?;
            queue.roundtrip(state)?;
            self.active_keymap = ActiveKeymap::Base;
        }
        Ok(())
    }

    /// Send exactly one `Ctrl+V` chord (4 key events) using real `CLOCK_MONOTONIC` timestamps.
    pub fn send_ctrl_v<S>(
        &mut self,
        conn: &Connection,
        queue: &mut EventQueue<S>,
        state: &mut S,
    ) -> Result<()>
    where
        S: Dispatch<ZwpVirtualKeyboardV1, ()> + 'static,
    {
        // evdev KEY_LEFTCTRL = 29, KEY_V = 47; wl_keyboard modifier bit for Ctrl is 4.
        const KEY_LEFTCTRL: u32 = 29;
        const KEY_V: u32 = 47;
        const CTRL_DEPRESSED: u32 = 4;

        self.vk.modifiers(0, 0, 0, 0);
        let ctrl_down = self.tick();
        self.vk.key(ctrl_down, KEY_LEFTCTRL, 1);
        self.vk.modifiers(CTRL_DEPRESSED, 0, 0, 0);
        let v_down = self.tick();
        self.vk.key(v_down, KEY_V, 1);
        let v_up = self.tick();
        self.vk.key(v_up, KEY_V, 0);
        let ctrl_up = self.tick();
        self.vk.key(ctrl_up, KEY_LEFTCTRL, 0);
        self.vk.modifiers(0, 0, 0, 0);
        conn.flush()?;
        queue.roundtrip(state)?;
        Ok(())
    }

    /// Fast path: upload the persistent Base keymap once, then drive printable-ASCII / Spanish text
    /// through it with only shift-modifier toggles + key events — zero keymap reloads per utterance.
    fn type_base<S>(
        &mut self,
        conn: &Connection,
        queue: &mut EventQueue<S>,
        state: &mut S,
        chars: &[char],
        press_dur: Duration,
        release_dur: Duration,
        wpm: u32,
    ) -> Result<usize> {
        let mut keymaps_sent = 0usize;
        if self.active_keymap != ActiveKeymap::Base {
            send_xkb_keymap(&self.vk, &self.base_keymap)?;
            queue.roundtrip(state)?;
            self.active_keymap = ActiveKeymap::Base;
            keymaps_sent = 1;
        }

        self.vk.modifiers(0, 0, 0, 0);
        let mut shift_down = false;
        let mut written: usize = 0;

        for &ch in chars {
            let Some(&(evdev, shifted)) = self.base_table.get(&ch) else {
                continue;
            };
            if shifted != shift_down {
                self.vk.modifiers(if shifted { 1 } else { 0 }, 0, 0, 0);
                shift_down = shifted;
            }
            let pressed_at = self.tick();
            self.vk.key(pressed_at, evdev, 1);

            if wpm == 0 {
                let released_at = self.tick();
                self.vk.key(released_at, evdev, 0);
                written += 1;
                // Flush the FIFO every 32 keys so 1,000+ char bursts never back up the send buffer.
                if written % 32 == 0 {
                    conn.flush()?;
                }
            } else {
                conn.flush()?;
                std::thread::sleep(press_dur);
                let released_at = self.tick();
                self.vk.key(released_at, evdev, 0);
                conn.flush()?;
                std::thread::sleep(release_dur);
            }
        }

        self.vk.modifiers(0, 0, 0, 0);
        queue.roundtrip(state)?;
        Ok(keymaps_sent)
    }

    /// Exotic-Unicode path: keep the existing per-batch keymap map (183..=194), mark the active
    /// keymap as Dynamic so the next English/Spanish utterance cleanly reinstalls Base, and apply
    /// the same instant-vs-paced pacing.
    fn type_dynamic<S>(
        &mut self,
        conn: &Connection,
        queue: &mut EventQueue<S>,
        state: &mut S,
        chars: &[char],
        press_dur: Duration,
        release_dur: Duration,
        wpm: u32,
    ) -> Result<usize> {
        self.active_keymap = ActiveKeymap::Dynamic;
        let mut keymaps_sent = 0usize;
        for slice in split_unique_batches(chars) {
            let (keymap_str, char_to_evdev) = build_unicode_xkb_keymap(slice);
            if char_to_evdev.is_empty() {
                continue;
            }
            send_xkb_keymap(&self.vk, &keymap_str)?;
            keymaps_sent += 1;
            self.vk.modifiers(0, 0, 0, 0);

            for &ch in slice {
                if let Some(&keycode) = char_to_evdev.get(&ch) {
                    let pressed_at = self.tick();
                    self.vk.key(pressed_at, keycode, 1);
                    if wpm == 0 {
                        let released_at = self.tick();
                        self.vk.key(released_at, keycode, 0);
                    } else {
                        conn.flush()?;
                        std::thread::sleep(press_dur);
                        let released_at = self.tick();
                        self.vk.key(released_at, keycode, 0);
                        conn.flush()?;
                        std::thread::sleep(release_dur);
                    }
                }
            }

            queue.roundtrip(state)?;
        }
        Ok(keymaps_sent)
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

/// Build the single persistent US-QWERTY XKB keymap covering every printable ASCII char, `\n`,
/// `\t`, and the 16 Spanish characters, returning a `char -> (evdev, shifted)` lookup table.
///
/// One keymap installs `<LFSH>` (evdev 42+8 = 50) with `modifier_map Shift { <LFSH> }`, so sending
/// `vk.modifiers(1, 0, 0, 0)` cleanly selects Level 2 (shifted symbols / upper case).
fn build_base_xkb_keymap() -> (String, HashMap<char, (u32, bool)>) {
    const ASCII: &[(u32, char, char)] = &[
        (2, '1', '!'), (3, '2', '@'), (4, '3', '#'), (5, '4', '$'), (6, '5', '%'),
        (7, '6', '^'), (8, '7', '&'), (9, '8', '*'), (10, '9', '('), (11, '0', ')'),
        (12, '-', '_'), (13, '=', '+'),
        (16, 'q', 'Q'), (17, 'w', 'W'), (18, 'e', 'E'), (19, 'r', 'R'), (20, 't', 'T'),
        (21, 'y', 'Y'), (22, 'u', 'U'), (23, 'i', 'I'), (24, 'o', 'O'), (25, 'p', 'P'),
        (26, '[', '{'), (27, ']', '}'),
        (30, 'a', 'A'), (31, 's', 'S'), (32, 'd', 'D'), (33, 'f', 'F'), (34, 'g', 'G'),
        (35, 'h', 'H'), (36, 'j', 'J'), (37, 'k', 'K'), (38, 'l', 'L'),
        (39, ';', ':'), (40, '\'', '"'), (41, '`', '~'), (43, '\\', '|'),
        (44, 'z', 'Z'), (45, 'x', 'X'), (46, 'c', 'C'), (47, 'v', 'V'), (48, 'b', 'B'),
        (49, 'n', 'N'), (50, 'm', 'M'), (51, ',', '<'), (52, '.', '>'), (53, '/', '?'),
        (57, ' ', ' '),
    ];
    // Spanish: evdev KEY_F13..=KEY_F20 (183..=190), browser-safe, two-level [lower, upper].
    const SPANISH: &[(u32, char, char)] = &[
        (183, 'á', 'Á'), (184, 'é', 'É'), (185, 'í', 'Í'), (186, 'ó', 'Ó'),
        (187, 'ú', 'Ú'), (188, 'ü', 'Ü'), (189, 'ñ', 'Ñ'), (190, '¡', '¿'),
    ];

    let keysym = |ch: char| char_to_xkb_keysym(ch).unwrap_or_else(|| ch.to_string());

    let mut table: HashMap<char, (u32, bool)> = HashMap::new();
    let mut keys: Vec<(String, u32, String, String, bool)> = Vec::new();

    // Left Shift so `vk.modifiers(1, 0, 0, 0)` selects Level 2. xkb code = evdev 42 + 8 = 50.
    keys.push(("LFSH".into(), 50u32, "Shift_L".into(), "Shift_L".into(), false));
    // Left Control for the `Ctrl+V` paste chord. xkb code = evdev 29 + 8 = 37.
    keys.push(("LCTL".into(), 37u32, "Control_L".into(), "Control_L".into(), false));

    let mut idx = 0usize;
    for &(ev, lo, hi) in ASCII {
        let name = format!("K{idx:03}");
        idx += 1;
        table.insert(lo, (ev, false));
        if hi != lo {
            table.insert(hi, (ev, true));
        }
        keys.push((name, ev + 8, keysym(lo), keysym(hi), hi != lo));
    }

    table.insert('\t', (15, false));
    keys.push(("TAB".into(), 15u32 + 8, "Tab".into(), "Tab".into(), false));
    table.insert('\n', (28, false));
    keys.push(("RTRN".into(), 28u32 + 8, "Return".into(), "Return".into(), false));

    for (i, &(ev, lo, hi)) in SPANISH.iter().enumerate() {
        let name = format!("F{}", 13 + i);
        table.insert(lo, (ev, false));
        table.insert(hi, (ev, true));
        keys.push((name, ev + 8, keysym(lo), keysym(hi), true));
    }

    let mut out = String::from("xkb_keymap {\n");
    out.push_str("  xkb_keycodes \"(unnamed)\" {\n    minimum = 8;\n    maximum = 255;\n");
    for (name, code, _, _, _) in &keys {
        out.push_str(&format!("    <{name}> = {code};\n"));
    }
    out.push_str("  };\n");
    out.push_str("  xkb_types \"(unnamed)\" { include \"complete\" };\n");
    out.push_str("  xkb_compatibility \"(unnamed)\" { include \"complete\" };\n");
    out.push_str("  xkb_symbols \"(unnamed)\" {\n");
    for (name, _, lo, hi, two) in &keys {
        if *two {
            out.push_str(&format!(
                "    key <{name}> {{ type = \"TWO_LEVEL\", [ {lo}, {hi} ] }};\n"
            ));
        } else {
            out.push_str(&format!("    key <{name}> {{ [ {lo} ] }};\n"));
        }
    }
    out.push_str("    modifier_map Shift { <LFSH> };\n");
    out.push_str("    modifier_map Control { <LCTL> };\n");
    out.push_str("  };\n};\n");

    (out, table)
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
    fn monotonic_clock_helper_is_nonzero_and_nondecreasing() {
        let a = monotonic_ms();
        let b = monotonic_ms();
        assert!(a > 0, "CLOCK_MONOTONIC ms must be non-zero");
        assert!(b >= a, "clock went backward: {a} -> {b}");
        assert_eq!(next_event_time(a, b), b);
        assert_eq!(next_event_time(100, 100), 100);
        assert_eq!(next_event_time(100, 99), 100, "must never move backward");
        assert_eq!(next_event_time(u32::MAX - 1, 5), 5, "u32 wrap starts a new epoch");
    }

    #[test]
    fn virtual_keyboard_protocol_version_is_v1() {
        assert_eq!(ZwpVirtualKeyboardManagerV1::interface().version, 1);
    }

    #[test]
    fn base_table_covers_all_printables_and_spanish() {
        let (_, table) = build_base_xkb_keymap();

        for b in 0x20u32..=0x7E {
            let ch = char::from_u32(b).unwrap();
            assert!(table.contains_key(&ch), "missing printable {ch:?}");
        }
        for ch in ['\n', '\t'] {
            assert!(table.contains_key(&ch), "missing {ch:?}");
        }
        for ch in ['á', 'Á', 'é', 'É', 'í', 'Í', 'ó', 'Ó', 'ú', 'Ú', 'ü', 'Ü', 'ñ', 'Ñ', '¡', '¿'] {
            assert!(table.contains_key(&ch), "missing Spanish {ch:?}");
        }

        // Valid evdev codes and no same-(evdev, shifted) assignment by two different characters.
        let mut seen: std::collections::HashMap<(u32, bool), char> = std::collections::HashMap::new();
        for (&ch, &(ev, shifted)) in &table {
            assert!(ev + 8 <= 255, "{ch:?} evdev {ev} + 8 > 255");
            let pair = (ev, shifted);
            assert!(
                !seen.contains_key(&pair),
                "ambiguous {pair:?} mapped by both {} and {ch:?}",
                seen.get(&pair).copied().unwrap_or('?')
            );
            seen.insert(pair, ch);
        }
    }

    #[test]
    fn base_keymap_grammar_nul_and_modifier_map() {
        let (keymap, _) = build_base_xkb_keymap();
        assert!(keymap.contains("include \"complete\" }"), "keymap:\n{keymap}");
        assert!(!keymap.contains("include \"complete\";"), "stray semicolon:\n{keymap}");
        assert!(keymap.contains("modifier_map Shift { <LFSH> };"), "no modifier_map:\n{keymap}");
        assert!(keymap.contains("<LFSH> = 50;"), "LFSH missing/wrong:\n{keymap}");
        assert!(keymap.contains("<LCTL> = 37;"), "LCTL missing/wrong:\n{keymap}");
        assert!(keymap.contains("Control_L"), "Control_L keysym missing:\n{keymap}");
        assert!(
            keymap.contains("modifier_map Control { <LCTL> };"),
            "no Control modifier_map:\n{keymap}"
        );

        let payload = nul_terminated(&keymap);
        assert_eq!(payload.len(), keymap.as_bytes().len() + 1);
        assert_eq!(*payload.last().unwrap(), 0);
    }

    #[test]
    fn dump_base_keymap_for_xkbcomp_validation() {
        // Writes /tmp/base_test.xkb only when DUMP_BASE_XKB=1 is set (manual xkbcomp gate).
        if std::env::var("DUMP_BASE_XKB").as_deref() != Ok("1") {
            return;
        }
        let (keymap, _) = build_base_xkb_keymap();
        std::fs::write("/tmp/base_test.xkb", &keymap).expect("write /tmp/base_test.xkb");
    }
}
