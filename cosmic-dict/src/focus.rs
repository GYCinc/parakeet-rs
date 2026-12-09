//! Slice 1D — passive delivery-time toplevel focus tracking + the pure delivery-target classifier.
//!
//! Binds BOTH `ext_foreign_toplevel_list_v1` (v1) and `zcosmic_toplevel_info_v1` (v3) at boot and
//! follows the exact v2/v3 protocol split: `app_id` / `done` / `closed` are read from the ext
//! handle, `state` (4-byte little-endian `u32` entries, `2 == activated`) is read from the cosmic
//! handle, and `zcosmic_toplevel_info_v1.done` commits every staged activation flag atomically.
//!
//! Focus is NEVER captured at `start`: `focused_app_id()` is only read at delivery time, so the
//! user stays free to browse and click between windows while speaking.

use std::collections::HashMap;

use cosmic_protocols::toplevel_info::v1::client::zcosmic_toplevel_handle_v1::ZcosmicToplevelHandleV1;
use cosmic_protocols::toplevel_info::v1::client::zcosmic_toplevel_info_v1::ZcosmicToplevelInfoV1;
use wayland_client::backend::ObjectId;
use wayland_client::{Dispatch, Proxy, QueueHandle};
use wayland_protocols::ext::foreign_toplevel_list::v1::client::ext_foreign_toplevel_handle_v1::ExtForeignToplevelHandleV1;
use wayland_protocols::ext::foreign_toplevel_list::v1::client::ext_foreign_toplevel_list_v1::ExtForeignToplevelListV1;

/// `zcosmic_toplevel_handle_v1.state` entry meaning "activated" (`<entry name="activated" value="2"/>`).
pub const STATE_ACTIVATED: u32 = 2;

/// Where a finished transcript is delivered, decided at delivery time from the activated toplevel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeliveryTarget {
    /// No activated toplevel (empty desktop) — skip injection; the transcript is already in history.
    None,
    /// Chromium-based browsers — burst-paced delivery at `wpm == 0` (25 chars, then a 16 ms yield).
    Chromium,
    /// Everything else (COSMIC Terminal, native apps) — zero-sleep instant burst.
    Instant,
}

impl DeliveryTarget {
    /// Case-insensitive substring match on the Chromium family; `None` → `None`; everything else → `Instant`.
    pub fn from_app_id(app_id: Option<&str>) -> Self {
        const CHROMIUM_FAMILY: [&str; 6] = ["chrome", "chromium", "brave", "vivaldi", "edge", "opera"];
        let Some(app_id) = app_id else {
            return Self::None;
        };
        let lower = app_id.to_ascii_lowercase();
        if CHROMIUM_FAMILY.iter().any(|needle| lower.contains(needle)) {
            Self::Chromium
        } else {
            Self::Instant
        }
    }

    /// Telemetry label for the `"cosmic-dict: typed ..."` line.
    pub fn mode(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Chromium => "chromium",
            Self::Instant => "instant",
        }
    }
}

/// Decode a `zcosmic_toplevel_handle_v1.state` array: native-endian `u32` entries, `2 == activated`.
pub fn is_activated(state: &[u8]) -> bool {
    state
        .chunks_exact(4)
        .map(|b| u32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
        .any(|s| s == STATE_ACTIVATED)
}

/// One tracked toplevel. `app_id` / `activated` are the committed values; `pending_*` are staged
/// until the matching `done` event commits them atomically.
struct Toplevel {
    ext: ExtForeignToplevelHandleV1,
    cosmic: Option<ZcosmicToplevelHandleV1>,
    app_id: Option<String>,
    pending_app_id: Option<String>,
    activated: bool,
    pending_activated: Option<bool>,
}

/// Passive toplevel tracker living inside `WaylandState`; driven entirely by the poll loop.
///
/// The `ext_foreign_toplevel_list_v1` proxy is intentionally not stored: the bound object lives as
/// long as the connection (dropping a wayland-client proxy sends no request), and the list's only
/// inputs (`toplevel` / `finished`) arrive through `Dispatch`, which needs no handle.
pub struct FocusTracker {
    info: ZcosmicToplevelInfoV1,
    toplevels: HashMap<ObjectId, Toplevel>,
}

impl FocusTracker {
    pub fn new(_list: ExtForeignToplevelListV1, info: ZcosmicToplevelInfoV1) -> Self {
        Self {
            info,
            toplevels: HashMap::new(),
        }
    }

    /// `ext_foreign_toplevel_list_v1.toplevel`: track the handle and request its cosmic extension,
    /// passing the ext handle's `ObjectId` as the cosmic handle's user data (no reverse lookup table).
    pub fn on_toplevel<S>(&mut self, ext: &ExtForeignToplevelHandleV1, qh: &QueueHandle<S>)
    where
        S: Dispatch<ZcosmicToplevelHandleV1, ObjectId> + 'static,
    {
        let cosmic = self.info.get_cosmic_toplevel(ext, qh, ext.id());
        self.toplevels.insert(
            ext.id(),
            Toplevel {
                ext: ext.clone(),
                cosmic: Some(cosmic),
                app_id: None,
                pending_app_id: None,
                activated: false,
                pending_activated: None,
            },
        );
    }

    /// Stage `ext_foreign_toplevel_handle_v1.app_id`; committed on the handle's `done`.
    pub fn on_app_id(&mut self, ext: &ExtForeignToplevelHandleV1, app_id: String) {
        if let Some(t) = self.toplevels.get_mut(&ext.id()) {
            t.pending_app_id = Some(app_id);
        }
    }

    /// Commit the staged `app_id` on `ext_foreign_toplevel_handle_v1.done`.
    pub fn on_ext_done(&mut self, ext: &ExtForeignToplevelHandleV1) {
        if let Some(t) = self.toplevels.get_mut(&ext.id()) {
            if let Some(app_id) = t.pending_app_id.take() {
                t.app_id = Some(app_id);
            }
        }
    }

    /// Stage `zcosmic_toplevel_handle_v1.state` for the ext handle carried as the cosmic handle's
    /// user data; committed on `zcosmic_toplevel_info_v1.done`.
    pub fn on_state(&mut self, ext_id: &ObjectId, state: &[u8]) {
        if let Some(t) = self.toplevels.get_mut(ext_id) {
            t.pending_activated = Some(is_activated(state));
        }
    }

    /// `zcosmic_toplevel_info_v1.done`: commit every staged activation flag atomically.
    pub fn commit(&mut self) {
        for t in self.toplevels.values_mut() {
            if let Some(activated) = t.pending_activated.take() {
                t.activated = activated;
            }
        }
    }

    /// `ext_foreign_toplevel_handle_v1.closed`: remove the entry, destroy the cosmic handle FIRST,
    /// then the ext handle — zero handles leak.
    pub fn on_closed(&mut self, ext: &ExtForeignToplevelHandleV1) {
        if let Some(t) = self.toplevels.remove(&ext.id()) {
            if let Some(cosmic) = t.cosmic {
                cosmic.destroy();
            }
            t.ext.destroy();
        }
    }

    /// `app_id` of the currently activated toplevel, or `None` when no window is activated.
    pub fn focused_app_id(&self) -> Option<&str> {
        self.toplevels
            .values()
            .find(|t| t.activated && t.app_id.is_some())
            .and_then(|t| t.app_id.as_deref())
    }

    /// Number of live tracked toplevels (diagnostics / tests).
    pub fn tracked(&self) -> usize {
        self.toplevels.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delivery_target_from_app_id() {
        assert_eq!(DeliveryTarget::from_app_id(None), DeliveryTarget::None);
        assert_eq!(
            DeliveryTarget::from_app_id(Some("com.system76.CosmicTerm")),
            DeliveryTarget::Instant
        );
        assert_eq!(DeliveryTarget::from_app_id(Some("google-chrome")), DeliveryTarget::Chromium);
        assert_eq!(DeliveryTarget::from_app_id(Some("chromium-browser")), DeliveryTarget::Chromium);
        assert_eq!(DeliveryTarget::from_app_id(Some("Brave-browser")), DeliveryTarget::Chromium);
        assert_eq!(DeliveryTarget::from_app_id(Some("vivaldi-stable")), DeliveryTarget::Chromium);
        // Case-insensitive substring match; empty / unrelated ids fall through to Instant.
        assert_eq!(DeliveryTarget::from_app_id(Some("Microsoft-Edge")), DeliveryTarget::Chromium);
        assert_eq!(DeliveryTarget::from_app_id(Some("opera")), DeliveryTarget::Chromium);
        assert_eq!(DeliveryTarget::from_app_id(Some("org.mozilla.firefox")), DeliveryTarget::Instant);
        assert_eq!(DeliveryTarget::from_app_id(Some("")), DeliveryTarget::Instant);
    }

    #[test]
    fn state_array_decodes_activated_flag() {
        // 4-byte little-endian u32 entries; 2 == activated.
        assert!(is_activated(&[2, 0, 0, 0]));
        assert!(is_activated(&[3, 0, 0, 0, 2, 0, 0, 0]));
        assert!(is_activated(&[0, 0, 0, 0, 1, 0, 0, 0, 4, 0, 0, 0, 2, 0, 0, 0]));
        assert!(!is_activated(&[0, 0, 0, 0]));
        assert!(!is_activated(&[0, 0, 0, 0, 3, 0, 0, 0]));
        assert!(!is_activated(&[]));
        assert!(!is_activated(&[2, 0, 0]), "trailing partial word is ignored");
    }
}
