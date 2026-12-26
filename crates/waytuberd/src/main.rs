mod homecoming;
mod microphone;
mod mirror;
mod service;

use anyhow::{Context, Result};
use clap::Parser;
use service::{DaemonController, WaytuberDbus};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::mpsc;
use tracing_subscriber::EnvFilter;
use waytuber_core::{AppPaths, DBUS_OBJECT_PATH, DBUS_SERVICE_NAME, WaytuberConfig};

#[derive(Parser, Debug)]
#[command(
    name = "waytuberd",
    version,
    about = "Wayland-first VTuber virtual camera background daemon"
)]
struct Args {
    #[arg(long, help = "Override config file path")]
    config: Option<PathBuf>,

    #[arg(long, help = "Override initial model to load (path, id, or builtin://...)")]
    model: Option<String>,

    #[arg(long, help = "Start with virtual camera disabled")]
    no_camera: bool,

    #[arg(long, help = "Disable PipeWire mic lip-sync on startup")]
    no_mic: bool,

    #[arg(long, help = "Do not auto-bind XDG GlobalShortcuts on startup")]
    no_shortcuts: bool,

    #[arg(long, help = "Always render frames even when no app is reading the virtual camera")]
    always_render: bool,
}

const CALL_NICE: i32 = -11;

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("waytuberd=info,waytuber_pipewire=info,waytuber_render=info,waytuber_portals=info")),
        )
        .init();
    if let Err(refused) = rustix::process::setpriority_process(None, CALL_NICE) {
        tracing::info!("no head start over other programs: {refused}");
    }
    let report = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |panic| {
        report(panic);
        std::process::abort();
    }));
    serve()
}

#[tokio::main]
async fn serve() -> Result<()> {
    let args = Args::parse();
    let mut paths = AppPaths::discover()?;
    if let Some(cfg_path) = args.config {
        paths.config_file = cfg_path;
    }
    paths.ensure_dirs()?;

    let mut config = WaytuberConfig::load(&paths.config_file).unwrap_or_else(|err| {
        tracing::warn!("failed loading config, using defaults: {err:#}");
        WaytuberConfig::default()
    });
    if let Some(model) = args.model {
        config.default_model = model;
    }
    if args.no_camera {
        config.camera.auto_start = false;
    }
    if args.no_mic {
        config.tracking.mic_enabled = false;
    }
    if args.no_shortcuts {
        config.global_shortcuts_enabled = false;
    }
    if args.always_render {
        config.camera.lazy_render = false;
    }

    let (shutdown_tx, mut shutdown_rx) = mpsc::unbounded_channel::<()>();
    let (_present, gone) = std::sync::mpsc::channel();
    std::thread::Builder::new().name("waytuber-memory".into()).spawn(move || homecoming::watch(gone))?;
    let (event_tx, mut event_rx) = mpsc::unbounded_channel::<waytuber_core::DaemonEvent>();

    let controller = Arc::new(DaemonController::start(paths, config, event_tx, shutdown_tx).await?);

    let dbus_iface = WaytuberDbus::new(controller.clone());
    let conn = zbus::connection::Builder::session()
        .name(DBUS_SERVICE_NAME)
        .serve_at(DBUS_OBJECT_PATH, dbus_iface)
        .build()
        .await
        .with_context(|| format!("starting D-Bus server {DBUS_SERVICE_NAME} at {DBUS_OBJECT_PATH}"))?;

    tracing::info!(
        service = DBUS_SERVICE_NAME,
        path = DBUS_OBJECT_PATH,
        "waytuberd ready on Wayland session bus"
    );

    let object_server = conn.object_server().clone();
    let signal_task = tokio::spawn(async move {
        while let Some(ev) = event_rx.recv().await {
            if let Ok(iface_ref) = object_server.interface::<_, WaytuberDbus>(DBUS_OBJECT_PATH).await {
                if let Ok(json) = serde_json::to_string(&ev) {
                    let _ = WaytuberDbus::event(iface_ref.signal_emitter(), &json).await;
                }
            }
        }
    });

    let hotplug_ctrl = controller.clone();
    let hotplug_task = tokio::spawn(async move {
        let mut tick = tokio::time::interval(std::time::Duration::from_secs(2));
        loop {
            tick.tick().await;
            hotplug_ctrl.try_hotplug_camera().await;
        }
    });

    tokio::select! {
        _ = tokio::signal::ctrl_c() => {
            tracing::info!("received SIGINT, shutting down waytuberd");
        }
        _ = wait_sigterm() => {
            tracing::info!("received SIGTERM, shutting down waytuberd");
        }
        _ = shutdown_rx.recv() => {
            tracing::info!("received D-Bus Shutdown request");
        }
    }

    hotplug_task.abort();
    signal_task.abort();
    controller.shutdown().await;
    Ok(())
}

async fn wait_sigterm() {
    #[cfg(unix)]
    {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    }
    #[cfg(not(unix))]
    {
        std::future::pending::<()>().await;
    }
}
