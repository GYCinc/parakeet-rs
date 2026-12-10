use crate::client::{self, Command, Mode, Status};
use cosmic::iced::futures::{self, SinkExt};
use cosmic::iced::platform_specific::shell::wayland::commands::popup::{destroy_popup, get_popup};
use cosmic::iced::{window::Id, Limits, Subscription};
use cosmic::prelude::*;
use cosmic::widget;

#[derive(Default)]
pub struct AppModel {
    core: cosmic::Core,
    popup: Option<Id>,
    status: Option<Status>,
    error: Option<String>,
    wpm: u32,
}

#[derive(Debug, Clone)]
pub enum Message {
    TogglePopup,
    PopupClosed(Id),
    Refresh(Result<Status, String>),
    Run(Command),
    SetWpm(u32),
}

impl cosmic::Application for AppModel {
    type Executor = cosmic::executor::Default;
    type Flags = ();
    type Message = Message;

    const APP_ID: &'static str = "io.github.hayron.cosmidic";

    fn core(&self) -> &cosmic::Core {
        &self.core
    }

    fn core_mut(&mut self) -> &mut cosmic::Core {
        &mut self.core
    }

    fn init(
        core: cosmic::Core,
        _flags: Self::Flags,
    ) -> (Self, Task<cosmic::Action<Self::Message>>) {
        (
            Self {
                core,
                ..Default::default()
            },
            Task::none(),
        )
    }

    fn on_close_requested(&self, id: Id) -> Option<Message> {
        Some(Message::PopupClosed(id))
    }

    fn view(&self) -> Element<'_, Self::Message> {
        self.core
            .applet
            .icon_button(self.icon_name())
            .on_press(Message::TogglePopup)
            .into()
    }

    fn view_window(&self, _id: Id) -> Element<'_, Self::Message> {
        let status = self.status.as_ref();
        let listening = status.map(Status::is_listening).unwrap_or(false);
        let busy = status.map(Status::is_busy).unwrap_or(false);

        let state_line = match status {
            Some(s) => format!("{} · {} · {}", s.state_label(), s.mode.label(), s.lang),
            None => "daemon not reachable".to_string(),
        };

        let mut list = widget::list_column();
        list = list.add(widget::text("Cosmidic"));
        list = list.add(widget::text(state_line));

        let toggle_label = if listening { "Stop" } else { "Start" };
        list = list.add(widget::settings::item(
            "Dictation",
            widget::button::suggested(toggle_label).on_press_maybe(
                (!busy).then_some(Message::Run(Command::Toggle)),
            ),
        ));

        let mode = status.map(|s| s.mode).unwrap_or_default();
        list = list.add(widget::settings::item(
            "Mode",
            widget::row::with_children(vec![
                mode_button("Push-to-talk", Mode::Ptt, mode),
                mode_button("Live", Mode::Live, mode),
            ])
            .spacing(8),
        ));

        let lang = status.map(|s| s.lang.clone()).unwrap_or_default();
        list = list.add(widget::settings::item(
            "Language",
            widget::row::with_children(vec![
                lang_button("Auto", "auto", &lang),
                lang_button("EN", "en-US", &lang),
                lang_button("ES", "es-US", &lang),
            ])
            .spacing(8),
        ));

        list = list.add(widget::settings::item(
            "Speed",
            widget::row::with_children(vec![
                widget::button::text("−")
                    .on_press(Message::SetWpm(self.wpm.saturating_sub(20)))
                    .into(),
                widget::text(format!("{} WPM", self.wpm)).into(),
                widget::button::text("+")
                    .on_press(Message::SetWpm((self.wpm + 20).min(600)))
                    .into(),
            ])
            .spacing(8)
            .align_y(cosmic::iced::Alignment::Center),
        ));

        list = list.add(widget::button::text("Type last transcript").on_press_maybe(
            (!busy).then_some(Message::Run(Command::TypeLast)),
        ));

        if let Some(err) = &self.error {
            list = list.add(widget::text(err.clone()));
        }

        self.core.applet.popup_container(list).into()
    }

    fn subscription(&self) -> Subscription<Self::Message> {
        Subscription::run(|| {
            cosmic::iced::stream::channel(
                4,
                |mut tx: futures::channel::mpsc::Sender<Message>| async move {
                    loop {
                        let reply = tokio::task::spawn_blocking(client::status)
                            .await
                            .unwrap_or_else(|e| Err(format!("worker join: {e}")));
                        if tx.send(Message::Refresh(reply)).await.is_err() {
                            break;
                        }
                        tokio::time::sleep(std::time::Duration::from_millis(1000)).await;
                    }
                },
            )
        })
    }

    fn update(&mut self, message: Self::Message) -> Task<cosmic::Action<Self::Message>> {
        match message {
            Message::TogglePopup => {
                return if let Some(p) = self.popup.take() {
                    destroy_popup(p)
                } else {
                    let new_id = Id::unique();
                    self.popup.replace(new_id);
                    let mut popup_settings = self.core.applet.get_popup_settings(
                        self.core.main_window_id().unwrap(),
                        new_id,
                        None,
                        None,
                        None,
                    );
                    popup_settings.positioner.size_limits = Limits::NONE
                        .max_width(380.0)
                        .min_width(320.0)
                        .min_height(220.0)
                        .max_height(720.0);
                    get_popup(popup_settings)
                };
            }
            Message::PopupClosed(id) => {
                if self.popup.as_ref() == Some(&id) {
                    self.popup = None;
                }
            }
            Message::Refresh(Ok(status)) => {
                self.error = None;
                self.status = Some(status);
            }
            Message::Refresh(Err(error)) => {
                self.error = Some(error);
                self.status = None;
            }
            Message::Run(cmd) => {
                return Task::perform(
                    async move {
                        tokio::task::spawn_blocking(move || client::query(cmd))
                            .await
                            .unwrap_or_else(|e| Err(format!("worker join: {e}")))
                    },
                    Message::Refresh,
                )
                .map(cosmic::Action::App);
            }
            Message::SetWpm(wpm) => {
                self.wpm = wpm;
                return Task::perform(
                    async move {
                        tokio::task::spawn_blocking(move || client::query(Command::SetWpm(wpm)))
                            .await
                            .unwrap_or_else(|e| Err(format!("worker join: {e}")))
                    },
                    Message::Refresh,
                )
                .map(cosmic::Action::App);
            }
        }
        Task::none()
    }

    fn style(&self) -> Option<cosmic::iced::theme::Style> {
        Some(cosmic::applet::style())
    }
}

impl AppModel {
    /// Panel glyph reflects the daemon state; icon-only, matching COSMIC's icon-first panel.
    fn icon_name(&self) -> &'static str {
        match self.status.as_ref().map(|s| s.state.as_str()) {
            Some("listening") => "media-record-symbolic",
            Some("transcribing") => "emblem-synchronizing-symbolic",
            _ => "audio-input-microphone-symbolic",
        }
    }
}

fn mode_button(label: &'static str, value: Mode, current: Mode) -> Element<'static, Message> {
    let message = Message::Run(Command::SetMode(value));
    if value == current {
        widget::button::suggested(label).on_press(message).into()
    } else {
        widget::button::text(label).on_press(message).into()
    }
}

fn lang_button(label: &'static str, value: &'static str, current: &str) -> Element<'static, Message> {
    let message = Message::Run(Command::SetLang(value.to_string()));
    if value == current {
        widget::button::suggested(label).on_press(message).into()
    } else {
        widget::button::text(label).on_press(message).into()
    }
}
