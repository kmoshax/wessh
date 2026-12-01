//! Desktop UI (egui), styled after Material Design 3. Talks to the live worker only through
//! [`LiveSession`] and to the offline (photo / video) worker only through [`JobRunner`].
//!
//! - [`theme`]: HCT colour scheme, type scale, tokens and the egui style mapping.
//! - [`components`]: reusable MD3 widgets.
//! - [`screens`]: the Live / Image / Video destinations, and the first-run onboarding shown
//!   instead of them until everything is installed.

mod capture;
mod components;
mod file_picker;
mod icons;
mod model_tools;
mod screens;
mod task;
mod theme;
mod tools;
mod updater;

use crate::cli::Options;
use crate::install;
use crate::jobs::JobRunner;
use crate::live::{EngineOptions, LiveSession, Phase, Snapshot};
use components::navigation::{RAIL_WIDTH, TOP_APP_BAR_HEIGHT};
use components::{Chip, IconButton, drop_overlay, navigation_rail, top_app_bar};
use eframe::egui::{self, CentralPanel, Context, Key, Margin, Panel};
use file_picker::{IMAGE_EXTENSIONS, has_extension};
use screens::onboarding::{EngineProgress, Next, Onboarding};
use screens::{ImageScreen, LiveScreen, Screen, VideoScreen};
use std::path::PathBuf;
use std::time::{Duration, Instant};
use task::Task;
use theme::{Brightness, ThemeConfig, spacing};

const INITIAL_WINDOW: [f32; 2] = [1320.0, 840.0];
const MIN_WINDOW: [f32; 2] = [560.0, 480.0];
/// Content width from which the settings sheet docks beside the preview
/// (MD3 "expanded" window class starts at 840 dp).
const EXPANDED_BREAKPOINT: f32 = 840.0;
const APP_NAME: &str = "wessh";

/// Open the desktop app.
pub fn run(options: Options) -> anyhow::Result<()> {
    let mut native = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size(INITIAL_WINDOW)
            .with_min_inner_size(MIN_WINDOW)
            .with_title(APP_NAME)
            .with_app_id("wessh")
            .with_icon(window_icon()),
        ..Default::default()
    };
    native.glow_options.vsync = false;
    eframe::run_native(APP_NAME, native, Box::new(move |cc| Ok(Box::new(Shell::new(&cc.egui_ctx, options)))))
        .map_err(|e| anyhow::anyhow!("{e}"))
}

/// The window: onboarding until everything is installed, then the app. The engine (and so the
/// models) starts loading as soon as everything is installed, while onboarding shows its last page.
struct Shell {
    options: Options,
    onboarding: Option<Box<Onboarding>>,
    /// The engine's workers, started before the app opens.
    engine: Option<Engine>,
    /// The machine looked at again after the GPU runtime failed, at most once a run.
    redetect: Option<Task<anyhow::Result<install::Host>>>,
    /// Onboarding is installing a runtime this process can't switch to: restart when it is done.
    relaunch: bool,
    app: Option<Box<App>>,
    theme: ThemeConfig,
    /// Design review capture, while onboarding shows (the app takes it over afterwards).
    capture: Option<capture::Capture>,
    updater: updater::Updater,
}

impl Shell {
    fn new(ctx: &Context, options: Options) -> Self {
        let dev = capture::DevOptions::from_env();
        let brightness = if dev.light { Brightness::Light } else { Brightness::Dark };
        let theme = ThemeConfig { brightness, ..ThemeConfig::default() };
        theme::install_fonts(ctx);
        theme::apply(ctx, theme);
        let onboarding = Onboarding::check(ctx, &options, dev.onboarding).map(Box::new);
        let updater = updater::Updater::new(ctx);
        let mut shell =
            Self { options, onboarding, engine: None, redetect: None, relaunch: false, app: None, theme, capture: None, updater };
        if shell.onboarding.is_some() {
            shell.capture = dev.capture;
        } else {
            shell.open_app(ctx);
        }
        shell
    }

    /// When the installed GPU runtime failed and inference fell back to the CPU, look at the
    /// machine again (once): a new GPU or driver may want another runtime, which onboarding then
    /// installs, without the user having to run `wessh setup`.
    fn recover_gpu(&mut self, ctx: &Context) {
        let Some(app) = &self.app else { return };
        if self.redetect.is_none() && app.session.snapshot().gpu_failure.is_some() {
            let device = self.options.device;
            let mut task = Task::default();
            task.spawn(ctx, move || install::Host::for_device(device));
            self.redetect = Some(task);
        }
        let Some(Ok(host)) = self.redetect.as_mut().and_then(Task::poll) else { return };
        if let Some(onboarding) = Onboarding::for_host(ctx, &self.options, host) {
            (self.app, self.engine, self.relaunch) = (None, None, true);
            self.onboarding = Some(Box::new(onboarding));
        }
    }

    /// Show the app, on the engine started during onboarding (or now).
    fn open_app(&mut self, ctx: &Context) {
        self.onboarding = None;
        let Engine { session, jobs, .. } = self.engine.take().unwrap_or_else(|| Engine::start(ctx, &self.options));
        self.app = Some(Box::new(App::new(ctx, session, jobs, self.theme)));
    }
}

/// Start this program again with the same arguments, and close this window.
fn relaunch(ctx: &Context) {
    let started = std::env::current_exe().and_then(|exe| std::process::Command::new(exe).args(std::env::args_os().skip(1)).spawn());
    if started.is_ok() {
        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
    }
}

/// The live session and the job worker, each initialising inference on its own thread.
struct Engine {
    session: LiveSession,
    jobs: JobRunner,
    started: Instant,
    /// How long the live session took to get ready.
    loaded_in: Option<Duration>,
}

impl Engine {
    fn start(ctx: &Context, options: &Options) -> Self {
        let engine = EngineOptions { runtime: options.ort.clone(), device: options.device };
        let repaint = ctx.clone();
        let session = LiveSession::spawn(engine.clone(), options.settings(), move || repaint.request_repaint());
        let repaint = ctx.clone();
        let jobs = JobRunner::spawn(engine, move || repaint.request_repaint());
        Self { session, jobs, started: Instant::now(), loaded_in: None }
    }

    fn progress(&mut self) -> EngineProgress {
        let phase = self.session.snapshot().phase;
        let failure = match phase {
            Phase::Failed(error) => Some(error),
            Phase::Loading => None,
            Phase::Ready | Phase::Live => {
                self.loaded_in.get_or_insert_with(|| self.started.elapsed());
                None
            }
        };
        EngineProgress { elapsed: self.loaded_in.unwrap_or_else(|| self.started.elapsed()), ready: self.loaded_in.is_some(), failure }
    }
}

impl eframe::App for Shell {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = &ui.ctx().clone();
        if let Some(onboarding) = &mut self.onboarding {
            // After a GPU runtime failed, this process can't load its replacement: it restarts instead.
            if onboarding.is_done() && self.engine.is_none() && !self.relaunch {
                self.engine = Some(Engine::start(ctx, &self.options));
            }
            let progress = self.engine.as_mut().map(Engine::progress);
            if onboarding.ui(ui, progress.as_ref()) == Next::OpenApp {
                if self.relaunch {
                    relaunch(ctx);
                } else {
                    self.open_app(ctx);
                }
            } else if let Some(capture) = &mut self.capture {
                capture.update(ctx, &Phase::Ready);
            }
            egui::Area::new(egui::Id::unique("onboarding-updates"))
                .anchor(egui::Align2::RIGHT_TOP, [-24.0, 24.0])
                .show(ctx, |ui| self.updater.button(ui));
        } else if let Some(app) = &mut self.app {
            app.update(ui, frame, &mut self.updater);
            self.recover_gpu(ctx);
        }
        let busy = self.app.as_ref().is_some_and(|app| app.jobs.is_busy());
        if self.updater.ui(ctx, busy) {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }
}

struct App {
    session: LiveSession,
    jobs: JobRunner,
    theme: ThemeConfig,
    screen: Screen,
    live: LiveScreen,
    image: ImageScreen,
    video: VideoScreen,
    capture: Option<capture::Capture>,
}

impl App {
    fn new(ctx: &Context, session: LiveSession, jobs: JobRunner, theme: ThemeConfig) -> Self {
        let dev = capture::DevOptions::from_env();
        let mut app = Self {
            session,
            jobs,
            theme,
            screen: dev.screen,
            live: LiveScreen::default(),
            image: ImageScreen::default(),
            video: VideoScreen::default(),
            capture: dev.capture,
        };
        if let Some(source) = dev.source {
            app.live.request_source(ctx, &app.session, &Snapshot::default(), source);
        }
        if let Some(target) = dev.target {
            app.open_target(ctx, target);
        }
        if let Some(output) = dev.output {
            app.video.set_output(&output);
        }
        if dev.loopback_missing {
            app.live.pretend_loopback_missing();
        }
        if dev.render {
            app.video.render_when_ready();
        }
        app
    }

    fn toggle_brightness(&mut self, ctx: &Context) {
        self.theme.brightness = self.theme.brightness.toggled();
        theme::apply(ctx, self.theme);
    }

    /// Give a photo or video to the screen that works on it.
    fn open_target(&mut self, ctx: &Context, path: PathBuf) {
        match self.screen {
            Screen::Video => self.video.set_target(ctx, path),
            Screen::Image | Screen::Live => self.image.set_target(ctx, path),
        }
    }

    /// Live: dropped photos become the source face. Image / Video: dropped files become the
    /// target, except photos dropped on the Video screen, which become the source face.
    fn handle_drops(&mut self, ctx: &Context, snapshot: &Snapshot) {
        let dropped = ctx.input(|i| i.raw.dropped_files.first().map(|f| f.path().to_path_buf()));
        let Some(path) = dropped else { return };
        match self.screen {
            Screen::Image => self.image.set_target(ctx, path),
            Screen::Video if !has_extension(&path, &IMAGE_EXTENSIONS) => self.video.set_target(ctx, path),
            Screen::Live | Screen::Video => self.live.request_source(ctx, &self.session, snapshot, path),
        }
    }

    /// What the drop overlay promises on the current screen.
    fn drop_copy(&self) -> (&'static str, &'static str) {
        match self.screen {
            Screen::Live => ("Drop to use this face", "The photo becomes the source face"),
            Screen::Image => ("Drop to swap this photo", "The source face is put into it"),
            Screen::Video => ("Drop a video to render", "Or a photo to use as the source face"),
        }
    }

    /// Space starts/stops the camera unless a widget has keyboard focus.
    fn handle_shortcuts(&self, ctx: &Context, snapshot: &Snapshot) {
        let space = ctx.input(|i| i.key_pressed(Key::Space));
        if space && ctx.memory(|m| m.focused().is_none()) && self.screen == Screen::Live {
            self.live.toggle_live(&self.session, snapshot);
        }
    }

    fn app_bar(&mut self, root_ui: &mut egui::Ui, snapshot: &Snapshot, expanded: bool, updater: &mut updater::Updater) {
        let ctx = &root_ui.ctx().clone();
        let colors = theme::colors(ctx);
        let frame = egui::Frame::new().fill(colors.surface);
        Panel::top("app-bar").exact_size(TOP_APP_BAR_HEIGHT).frame(frame).show_separator_line(false).show(root_ui, |ui| {
            let mut toggle_theme = false;
            let mut toggle_sheet = false;
            top_app_bar(ui, APP_NAME, |ui| {
                ui.spacing_mut().item_spacing.x = spacing::SM;
                updater.button(ui);
                let (icon, tip) = if colors.is_dark() { (icons::LIGHT_MODE, "Light theme") } else { (icons::DARK_MODE, "Dark theme") };
                toggle_theme = ui.add(IconButton::new(icon, tip)).clicked();
                if !expanded {
                    toggle_sheet = ui.add(IconButton::new(icons::TUNE, "Settings")).clicked();
                }
                backend_chip(ui, snapshot);
            });
            if toggle_theme {
                self.toggle_brightness(ctx);
            }
            if toggle_sheet {
                self.live.toggle_sheet();
            }
        });
    }

    fn rail(&mut self, root_ui: &mut egui::Ui) {
        let ctx = &root_ui.ctx().clone();
        let colors = theme::colors(ctx);
        let frame = egui::Frame::new().fill(colors.surface);
        Panel::left("rail").exact_size(RAIL_WIDTH).resizable(false).frame(frame).show_separator_line(false).show(root_ui, |ui| {
            navigation_rail(ui, &mut self.screen, &Screen::DESTINATIONS);
        });
    }
}

/// Inference backend readout; tonal while loading, primary once ready.
fn backend_chip(ui: &mut egui::Ui, snapshot: &Snapshot) {
    let (label, icon) = match (&snapshot.phase, &snapshot.gpu_failure) {
        (Phase::Loading, _) => ("Loading…".to_owned(), icons::HOURGLASS_TOP),
        (Phase::Failed(_), _) => ("Unavailable".to_owned(), icons::WARNING),
        (Phase::Ready | Phase::Live, Some(_)) => (format!("{} · GPU unavailable", snapshot.backend), icons::WARNING),
        (Phase::Ready | Phase::Live, None) => (snapshot.backend.clone(), icons::MEMORY),
    };
    let hover = snapshot.gpu_failure.as_deref().unwrap_or("Inference backend");
    if !label.is_empty() {
        ui.add(Chip::status(&label, false).icon(icon)).on_hover_text(hover);
    }
}

impl App {
    fn update(&mut self, root_ui: &mut egui::Ui, _frame: &mut eframe::Frame, updater: &mut updater::Updater) {
        let ctx = &root_ui.ctx().clone();
        let snapshot = self.session.snapshot();
        self.handle_drops(ctx, &snapshot);
        self.live.sync(ctx, &self.session, &snapshot);
        self.handle_shortcuts(ctx, &snapshot);

        let expanded = ctx.content_rect().width() - RAIL_WIDTH >= EXPANDED_BREAKPOINT;
        self.app_bar(root_ui, &snapshot, expanded, updater);
        self.rail(root_ui);
        let colors = theme::colors(ctx);
        let margin = Margin { left: 0, right: spacing::XL as i8, top: 0, bottom: spacing::XL as i8 };
        CentralPanel::default().frame(egui::Frame::new().fill(colors.surface).inner_margin(margin)).show(root_ui, |ui| {
            let (session, jobs) = (&self.session, &self.jobs);
            match self.screen {
                Screen::Live => self.live.ui(ui, session, &snapshot, expanded),
                Screen::Image => {
                    self.live.show(ui, session, &snapshot, expanded, true, |ui, rect, frame| self.image.ui(ui, rect, frame, jobs));
                }
                Screen::Video => {
                    self.live.show(ui, session, &snapshot, expanded, true, |ui, rect, frame| self.video.ui(ui, rect, frame, jobs));
                }
            }
        });

        let hovering = ctx.input(|i| !i.raw.hovered_files.is_empty());
        let (title, body) = self.drop_copy();
        drop_overlay(ctx, ctx.content_rect(), title, body, hovering);
        if let Some(capture) = &mut self.capture {
            capture.update(ctx, &snapshot.phase);
        }
    }
}

/// The app icon for the title bar, taskbar and window switcher.
fn window_icon() -> egui::IconData {
    let image = image::load_from_memory_with_format(include_bytes!("../../assets/icon/wessh-256.png"), image::ImageFormat::Png)
        .expect("the embedded icon is a valid PNG")
        .into_rgba8();
    egui::IconData { width: image.width(), height: image.height(), rgba: image.into_raw() }
}
