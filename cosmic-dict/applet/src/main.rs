//! `cosmidic` — COSMIC panel applet for the cosmic-dict dictation daemon.
//!
//! Thin client only: the daemon owns the model, the OSD and the hotkey. This process reads the
//! daemon's Unix socket once a second and forwards button presses back.

mod app;
mod client;

fn main() -> cosmic::iced::Result {
    cosmic::applet::run::<app::AppModel>(())
}
