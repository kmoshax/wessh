use super::processor;
use crate::cli::{CameraArgs, Options};
use anyhow::{Context, Result, bail};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, SyncSender, TrySendError};
use std::time::{Duration, Instant};
use wessh_core::{Frame, Settings, Stats};
use wessh_media::{Camera, FrameSink, LatestFrame, OutputTarget};

pub fn run(options: &Options, source: &[PathBuf], camera: &CameraArgs, out: Option<&str>) -> Result<()> {
    if Camera::needs_ffmpeg(&camera.camera) || out.is_some_and(|t| OutputTarget::parse(t).needs_ffmpeg()) {
        super::setup::ensure_ffmpeg()?;
    }
    let mut processor = processor(options, source)?;
    let settings = Settings { mirror: camera.mirror, ..options.settings() };
    let mailbox = Arc::new(LatestFrame::default());
    let mut camera_capture = Camera::start(&camera.config(), mailbox.clone())?;
    let output = out.map(|t| Output::start(OutputTarget::parse(t), camera, mailbox.clone())).transpose()?;

    eprintln!("running — Ctrl+C to stop");
    // A network stream may not have started yet (an SRT listener waits for its sender) and its
    // sender may leave and come back, so wait for it for as long as it takes, like a server.
    let network = wessh_media::is_network_source(&camera.camera);
    let mut waiting_for_stream = network;
    if waiting_for_stream {
        eprintln!("waiting for {} …", camera.camera);
    }
    let (mut seen, mut window, mut frames, mut total) = (0, Instant::now(), 0u32, Stats::default());
    let (mut window_seen, mut latency) = (0, 0.0f32);
    loop {
        let Some(mut frame) = mailbox.take_newer(&mut seen, Duration::from_secs(2)) else {
            let failure = camera_capture.failure();
            if waiting_for_stream && failure.is_none() {
                continue;
            }
            if !network {
                bail!("{}", failure.unwrap_or_else(|| "the camera stopped delivering frames".to_owned()));
            }
            eprintln!("\nstream disconnected; waiting for {} …", camera.camera);
            drop(camera_capture);
            camera_capture = Camera::start(&camera.config(), mailbox.clone())?;
            waiting_for_stream = true;
            continue;
        };
        if waiting_for_stream {
            eprintln!("stream connected");
            waiting_for_stream = false;
        }
        total += processor.process(&mut frame, &settings, true)?;
        latency += frame.captured.map_or(0.0, |captured| captured.elapsed().as_secs_f32() * 1000.0);
        match &output {
            Some(output) => output.send(frame)?,
            None => mailbox.recycle(frame),
        }
        frames += 1;
        if window.elapsed() >= Duration::from_secs(1) {
            let seconds = window.elapsed().as_secs_f32();
            let (fps, camera_fps) = (frames as f32 / seconds, (seen - window_seen) as f32 / seconds);
            let latency_ms = latency / frames as f32;
            eprint!("\r{fps:.1} fps (camera {camera_fps:.1}) | latency {latency_ms:.1} ms | {}   ", total / frames as f32);
            (window, frames, total, window_seen, latency) = (Instant::now(), 0, Stats::default(), seen, 0.0);
        }
    }
}

/// Writes processed frames on its own thread, so an output that blocks (an SRT listener waits
/// for its viewer to connect) never holds up capture and processing. A frame that is ready
/// while the previous one is still being written is dropped, as the camera mailbox does.
struct Output {
    frames: SyncSender<Frame>,
    failure: Receiver<anyhow::Error>,
    mailbox: Arc<LatestFrame>,
}

impl Output {
    fn start(target: OutputTarget, camera: &CameraArgs, mailbox: Arc<LatestFrame>) -> Result<Self> {
        let (width, height, fps) = (camera.width, camera.height, camera.fps);
        let mut sink = FrameSink::live(&target, width, height, fps)?;
        let (frames, pending) = std::sync::mpsc::sync_channel::<Frame>(1);
        let (report, failure) = std::sync::mpsc::channel();
        let recycle = mailbox.clone();
        std::thread::Builder::new().name("output".into()).spawn(move || {
            for frame in pending {
                let written = sink.write(&frame);
                recycle.recycle(frame);
                let Err(error) = written else { continue };
                // A stream's viewer may leave and come back; a virtual camera failing is final.
                if !target.needs_ffmpeg() {
                    let _ = report.send(anyhow::Error::from(error).context("writing to the output failed"));
                    return;
                }
                eprintln!("\nviewer disconnected ({error}); waiting for a new one on {}", target.as_str());
                match FrameSink::live(&target, width, height, fps) {
                    Ok(reopened) => sink = reopened,
                    Err(error) => {
                        let _ = report.send(anyhow::Error::from(error).context("reopening the output failed"));
                        return;
                    }
                }
            }
        })?;
        Ok(Self { frames, failure, mailbox })
    }

    /// Hands `frame` to the output thread, or drops it if that thread is still busy.
    fn send(&self, frame: Frame) -> Result<()> {
        if let Ok(error) = self.failure.try_recv() {
            return Err(error);
        }
        match self.frames.try_send(frame) {
            Ok(()) => Ok(()),
            Err(TrySendError::Full(frame)) => {
                self.mailbox.recycle(frame);
                Ok(())
            }
            Err(TrySendError::Disconnected(frame)) => {
                self.mailbox.recycle(frame);
                Err(self.failure.try_recv().unwrap_or_else(|_| anyhow::anyhow!("the output stopped"))).context("live output")
            }
        }
    }
}
