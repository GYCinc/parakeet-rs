//! In-process `ext_data_control_v1` clipboard: snapshot -> stage -> Ctrl+V -> restore.
//!
//! Chromium never sees a keystroke stream: the transcript is staged as our own selection, one
//! `Ctrl+V` chord is sent, and the previous selection is republished from an in-memory snapshot.
//! Everything runs on the existing single `libc::poll()` thread — no `wl-copy`/`wl-paste`
//! subprocesses, no extra threads.

use std::collections::HashMap;
use std::os::fd::{AsRawFd, OwnedFd};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use wayland_client::backend::ObjectId;
use wayland_protocols::ext::data_control::v1::client::ext_data_control_device_v1::ExtDataControlDeviceV1;
use wayland_protocols::ext::data_control::v1::client::ext_data_control_manager_v1::ExtDataControlManagerV1;
use wayland_protocols::ext::data_control::v1::client::ext_data_control_offer_v1::ExtDataControlOfferV1;
use wayland_protocols::ext::data_control::v1::client::ext_data_control_source_v1::ExtDataControlSourceV1;

/// Hard cap for any snapshot payload; larger offers are skipped with a warning.
pub const MAX_SNAPSHOT_BYTES: usize = 16 * 1024 * 1024;
/// Bounded read budget per MIME type while snapshotting an external selection.
pub const SNAPSHOT_READ_TIMEOUT: Duration = Duration::from_millis(150);
/// Let the compositor settle the newly published selection before the chord is sent, so the
/// focused client has ingested `wl_data_device.selection` before `Ctrl+V` arrives.
pub const STAGE_SETTLE: Duration = Duration::from_millis(35);
/// How long we wait for the first `send` after the paste chord.
pub const FIRST_SEND_TIMEOUT: Duration = Duration::from_millis(1200);
/// Grace window for any follow-up MIME read after the first `send`.
pub const SEND_GRACE: Duration = Duration::from_millis(80);

/// Control/metadata MIME types are never payloads.
pub fn is_control_mime(mime: &str) -> bool {
    const CONTROL: [&str; 5] = ["TARGETS", "TIMESTAMP", "MULTIPLE", "SAVE_TARGETS", "DELETE"];
    CONTROL.iter().any(|c| c.eq_ignore_ascii_case(mime))
}

/// Whether a snapshot may read this MIME type at this size.
pub fn snapshot_mime_allowed(mime: &str, len: usize) -> bool {
    !is_control_mime(mime) && len <= MAX_SNAPSHOT_BYTES
}

/// The only MIME types that count as proof the paste chord was consumed.
pub const PASTE_TEXT_MIMES: [&str; 3] = ["text/plain;charset=utf-8", "text/plain", "UTF8_STRING"];

/// Whether this MIME type is a paste-text read (never the KDE hint or metadata).
pub fn is_paste_text_mime(mime: &str) -> bool {
    PASTE_TEXT_MIMES.iter().any(|m| *m == mime)
}

/// Payload published while the paste chord is in flight. The KDE hint is empty on purpose so
/// clipboard managers can recognise and ignore the transient swap.
pub fn stage_payload(text: &str) -> Vec<(String, Vec<u8>)> {
    let bytes = text.as_bytes().to_vec();
    vec![
        ("text/plain;charset=utf-8".to_string(), bytes.clone()),
        ("text/plain".to_string(), bytes.clone()),
        ("UTF8_STRING".to_string(), bytes),
        ("x-kde-passwordManagerHint".to_string(), Vec::new()),
    ]
}

/// One live source we created: kept alive until the compositor reports `cancelled`.
pub struct SourceEntry {
    pub source: ExtDataControlSourceV1,
    pub payload: Vec<(String, Vec<u8>)>,
}

/// Exact-MIME lookup over a payload map.
pub fn payload_bytes<'a>(payload: &'a [(String, Vec<u8>)], mime: &str) -> Option<&'a [u8]> {
    payload
        .iter()
        .find(|(m, _)| m == mime)
        .map(|(_, b)| b.as_slice())
}

impl SourceEntry {
    pub fn bytes_for(&self, mime: &str) -> Option<&[u8]> {
        payload_bytes(&self.payload, mime)
    }
}

/// Clipboard state owned by `WaylandState`.
pub struct Clipboard {
    /// Kept here so every paste creates a fresh `ExtDataControlSourceV1`.
    pub manager: ExtDataControlManagerV1,
    pub device: ExtDataControlDeviceV1,
    /// The offer currently attached to the selection (possibly one for our own source).
    pub selection_offer: Option<ExtDataControlOfferV1>,
    pub selection_mimes: Vec<String>,
    /// Offers announced but not yet attached to a `selection` event.
    pub pending_offers: HashMap<ObjectId, Vec<String>>,
    /// Every live source we created, destroyed on `cancelled`.
    pub sources: HashMap<ObjectId, SourceEntry>,
    /// Authoritative: the source id we published as the selection. Cleared only by `cancelled`
    /// for that id, by `selection(nil)`, or by our own `set_selection(None)`.
    pub owned_selection: Option<ObjectId>,
    /// The source staged for the in-flight paste.
    pub staged_id: Option<ObjectId>,
    /// Set immediately after the `Ctrl+V` chord is sent.
    pub awaiting_paste_send: bool,
    /// True only for a post-chord text read from `staged_id`.
    pub paste_served: bool,
}

impl Clipboard {
    pub fn new(manager: ExtDataControlManagerV1, device: ExtDataControlDeviceV1) -> Self {
        Self {
            manager,
            device,
            selection_offer: None,
            selection_mimes: Vec::new(),
            pending_offers: HashMap::new(),
            sources: HashMap::new(),
            owned_selection: None,
            staged_id: None,
            awaiting_paste_send: false,
            paste_served: false,
        }
    }

    /// In-memory payload of the selection we currently own (self-owned fast path).
    pub fn owned_payload(&self) -> Option<&[(String, Vec<u8>)]> {
        let id = self.owned_selection.as_ref()?;
        self.sources.get(id).map(|e| e.payload.as_slice())
    }
}

/// Write `bytes` into a clipboard pipe with a bounded wait, closing cleanly on `EPIPE`.
///
/// Rust's runtime ignores `SIGPIPE`, so a reader that closed early surfaces as `EPIPE` here.
pub fn write_payload(fd: &OwnedFd, bytes: &[u8], timeout: Duration) -> Result<()> {
    let raw = fd.as_raw_fd();
    let mut off = 0usize;
    let deadline = Instant::now() + timeout;

    while off < bytes.len() {
        // SAFETY: `raw` is a live fd owned by `fd`; the slice is valid for `len` bytes.
        let n = unsafe { libc::write(raw, bytes[off..].as_ptr().cast(), bytes.len() - off) };
        if n > 0 {
            off += n as usize;
            continue;
        }
        let err = std::io::Error::last_os_error();
        match err.raw_os_error() {
            // Reader is gone; nothing else to serve for this payload.
            Some(libc::EPIPE) => return Ok(()),
            #[allow(unreachable_patterns)] // EAGAIN == EWOULDBLOCK on Linux
            Some(libc::EAGAIN) | Some(libc::EWOULDBLOCK) => {
                if Instant::now() >= deadline {
                    return Err(anyhow!("clipboard write timed out after {off}/{}", bytes.len()));
                }
                let mut pfd = [libc::pollfd {
                    fd: raw,
                    events: libc::POLLOUT,
                    revents: 0,
                }];
                // SAFETY: one valid pollfd for the duration of the call.
                unsafe { libc::poll(pfd.as_mut_ptr(), 1, 20) };
            }
            _ => return Err(err).context("clipboard write failed"),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clipboard_mime_filter_skips_control_types_and_enforces_cap() {
        for control in ["TARGETS", "timestamp", "Multiple", "SAVE_TARGETS", "delete"] {
            assert!(is_control_mime(control), "{control} must be treated as control");
            assert!(!snapshot_mime_allowed(control, 1), "{control} must be skipped");
        }
        for payload in [
            "text/plain",
            "text/plain;charset=utf-8",
            "UTF8_STRING",
            "text/html",
            "image/png",
        ] {
            assert!(!is_control_mime(payload), "{payload} is a payload type");
            assert!(snapshot_mime_allowed(payload, 1));
        }
        assert!(snapshot_mime_allowed("text/plain", MAX_SNAPSHOT_BYTES));
        assert!(!snapshot_mime_allowed("text/plain", MAX_SNAPSHOT_BYTES + 1));
        assert!(!snapshot_mime_allowed("image/png", MAX_SNAPSHOT_BYTES + 1));
        assert_eq!(MAX_SNAPSHOT_BYTES, 16 * 1024 * 1024);
    }

    #[test]
    fn staged_payload_offers_text_mimes_and_empty_hint() {
        let payload = stage_payload("hola ñ");
        let mimes: Vec<&str> = payload.iter().map(|(m, _)| m.as_str()).collect();
        assert_eq!(
            mimes,
            vec![
                "text/plain;charset=utf-8",
                "text/plain",
                "UTF8_STRING",
                "x-kde-passwordManagerHint"
            ]
        );
        for (mime, bytes) in &payload {
            if mime == "x-kde-passwordManagerHint" {
                assert!(bytes.is_empty(), "hint must be empty");
            } else {
                assert_eq!(bytes, "hola ñ".as_bytes());
            }
        }
    }

    #[test]
    fn only_text_mimes_prove_the_paste_was_served() {
        for mime in PASTE_TEXT_MIMES {
            assert!(is_paste_text_mime(mime), "{mime} must count as a paste read");
        }
        for mime in [
            "x-kde-passwordManagerHint",
            "TARGETS",
            "TIMESTAMP",
            "text/html",
            "image/png",
            "",
        ] {
            assert!(!is_paste_text_mime(mime), "{mime} must not prove a paste");
        }
    }

    #[test]
    fn payload_lookup_is_mime_exact() {
        let payload = stage_payload("abc");
        assert_eq!(payload_bytes(&payload, "UTF8_STRING"), Some("abc".as_bytes()));
        assert_eq!(payload_bytes(&payload, "text/plain"), Some("abc".as_bytes()));
        assert_eq!(payload_bytes(&payload, "text/html"), None);
        assert_eq!(payload_bytes(&payload, "TARGETS"), None);
    }
}
