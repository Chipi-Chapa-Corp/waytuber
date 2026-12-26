use anyhow::{Context, Result, anyhow};
use clap::{CommandFactory, Parser, Subcommand, ValueEnum};
use clap_complete::{Shell, generate};
use futures_util::StreamExt;
use std::fs;
use std::path::PathBuf;
use waytuber_core::{DBUS_OBJECT_PATH, DBUS_SERVICE_NAME, DaemonStatus, ModelEntry};
use zbus::proxy;

#[proxy(
    interface = "io.github.waytuber.Daemon",
    default_service = "io.github.waytuber.Daemon",
    default_path = "/io/github/waytuber/Daemon"
)]
trait WaytuberDaemon {
    fn get_status(&self) -> zbus::Result<String>;
    fn list_models(&self) -> zbus::Result<String>;
    fn load_model(&self, spec: &str) -> zbus::Result<String>;
    fn pick_model(&self) -> zbus::Result<String>;
    fn set_camera_enabled(&self, enabled: bool) -> zbus::Result<String>;
    fn toggle_camera(&self) -> zbus::Result<String>;
    fn configure_camera(
        &self,
        width: u32,
        height: u32,
        fps: u32,
        background: &str,
        lazy_render: bool,
    ) -> zbus::Result<String>;
    fn set_expression(&self, name: &str, weight: f64, exclusive: bool) -> zbus::Result<String>;
    fn cycle_expression(&self) -> zbus::Result<String>;
    #[allow(clippy::too_many_arguments)]
    fn set_pose(
        &self,
        yaw_deg: f64,
        pitch_deg: f64,
        roll_deg: f64,
        zoom: f64,
        offset_x: f64,
        offset_y: f64,
        look_x: f64,
        look_y: f64,
        frozen: bool,
    ) -> zbus::Result<String>;
    fn reset_pose(&self) -> zbus::Result<String>;
    #[allow(clippy::too_many_arguments)]
    fn configure_tracking(
        &self,
        mic_enabled: bool,
        mic_threshold: f64,
        mic_gain: f64,
        vmc_enabled: bool,
        vmc_port: u16,
        camera_portal_enabled: bool,
        idle_enabled: bool,
    ) -> zbus::Result<String>;
    fn set_tracking_camera(&self, device: &str) -> zbus::Result<String>;
    fn set_objects(&self, props: bool, camera_cutouts: bool) -> zbus::Result<String>;
    fn set_debug_overlay(&self, enabled: bool) -> zbus::Result<String>;
    fn recalibrate(&self) -> zbus::Result<String>;
    fn set_notifications_enabled(&self, enabled: bool) -> zbus::Result<bool>;
    fn snapshot(&self, path: &str) -> zbus::Result<String>;
    fn bind_global_shortcuts(&self) -> zbus::Result<String>;
    fn request_background(&self, autostart: bool) -> zbus::Result<bool>;
    fn shutdown(&self) -> zbus::Result<()>;

    #[zbus(signal)]
    fn event(&self, event_json: &str) -> zbus::Result<()>;
}

#[derive(Parser, Debug)]
#[command(
    name = "waytuber",
    version,
    about = "Wayland-first VTuber virtual camera CLI (PipeWire + XDG Desktop Portals)"
)]
struct Cli {
    #[arg(long, global = true, help = "Output machine-readable JSON (for Waybar/Quickshell/GNOME)")]
    json: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    #[command(about = "Show daemon, virtual camera, model, and tracking status")]
    Status,

    #[command(about = "Stream live JSON events from waytuberd (ideal for Waybar/Quickshell/Eww)")]
    Watch {
        #[arg(long, help = "Emit initial full status snapshot before streaming events")]
        initial: bool,
    },

    #[command(about = "Control the PipeWire virtual camera")]
    Camera {
        #[command(subcommand)]
        action: CameraAction,
    },

    #[command(about = "Manage and load VTuber models (VRM, glTF, PNGTuber, built-in)")]
    Model {
        #[command(subcommand)]
        action: ModelAction,
    },

    #[command(about = "Control facial expressions and blendshapes")]
    Expression {
        #[command(subcommand)]
        action: ExpressionAction,
    },

    #[command(about = "Adjust avatar head pose, zoom, framing, or freeze")]
    Pose {
        #[arg(long, allow_hyphen_values = true)]
        yaw: Option<f32>,
        #[arg(long, allow_hyphen_values = true)]
        pitch: Option<f32>,
        #[arg(long, allow_hyphen_values = true)]
        roll: Option<f32>,
        #[arg(long)]
        zoom: Option<f32>,
        #[arg(long, allow_hyphen_values = true)]
        offset_x: Option<f32>,
        #[arg(long, allow_hyphen_values = true)]
        offset_y: Option<f32>,
        #[arg(long, allow_hyphen_values = true)]
        look_x: Option<f32>,
        #[arg(long, allow_hyphen_values = true)]
        look_y: Option<f32>,
        #[arg(long)]
        freeze: Option<bool>,
        #[arg(long)]
        reset: bool,
    },

    #[command(about = "Configure tracking inputs (PipeWire mic lip-sync, VMC/OSC UDP, Camera portal, idle)")]
    Tracking {
        #[command(subcommand)]
        action: TrackingAction,
    },

    #[command(about = "Capture the current rendered avatar frame to a PNG image")]
    Snapshot {
        #[arg(default_value = "waytuber-snapshot.png")]
        output: PathBuf,
    },

    #[command(about = "Inspect and use XDG Desktop Portals (FileChooser, GlobalShortcuts, Background, Notifications)")]
    Portal {
        #[command(subcommand)]
        action: PortalAction,
    },

    #[command(about = "Manage waytuberd lifecycle and Silverblue Quadlet/systemd units")]
    Daemon {
        #[command(subcommand)]
        action: DaemonAction,
    },

    #[command(about = "Generate shell completions")]
    Completions {
        #[arg(value_enum)]
        shell: CompletionShell,
    },
}

#[derive(Subcommand, Debug)]
enum CameraAction {
    On,
    Off,
    Toggle,
    Status,
    Config {
        #[arg(long)]
        width: Option<u32>,
        #[arg(long)]
        height: Option<u32>,
        #[arg(long)]
        fps: Option<u32>,
        #[arg(long, help = "Background color (#RRGGBB, #RRGGBBAA, studio, chroma, transparent)")]
        background: Option<String>,
        #[arg(long, help = "Pause rendering when no app reads the camera")]
        lazy_render: Option<bool>,
    },
}

#[derive(Subcommand, Debug)]
enum ModelAction {
    List,
    Load { spec: String },
    Pick,
    Info,
}

#[derive(Subcommand, Debug)]
enum ExpressionAction {
    List,
    Set {
        name: String,
        #[arg(long, default_value_t = 1.0)]
        weight: f32,
        #[arg(long, help = "Blend on top of active expressions instead of replacing them")]
        blend: bool,
    },
    Cycle,
    Reset,
}

#[derive(Subcommand, Debug)]
enum TrackingAction {
    Status,
    Mic {
        #[arg(value_enum)]
        state: ToggleState,
        #[arg(long)]
        threshold: Option<f32>,
        #[arg(long)]
        gain: Option<f32>,
    },
    Vmc {
        #[arg(value_enum)]
        state: ToggleState,
        #[arg(long)]
        port: Option<u16>,
    },
    Camera {
        #[arg(value_enum)]
        state: ToggleState,
        #[arg(long, help = "Preferred physical camera name, description, serial, or 'auto'")]
        device: Option<String>,
    },
    Debug {
        #[arg(value_enum)]
        state: ToggleState,
    },
    #[command(about = "Let the avatar hold and wear what you do")]
    Objects {
        #[arg(value_enum, help = "3D props for mugs, bottles, phones, headphones and alike")]
        props: ToggleState,
        #[arg(long, value_enum, default_value = "off", help = "Show other held things as real camera pixels")]
        camera_cutouts: ToggleState,
    },
    Calibrate,
    Idle {
        #[arg(value_enum)]
        state: ToggleState,
    },
}

#[derive(Subcommand, Debug)]
enum PortalAction {
    Status,
    BindShortcuts,
    Notifications {
        #[arg(value_enum)]
        state: ToggleState,
    },
    Background {
        #[arg(long)]
        autostart: bool,
    },
}

#[derive(Subcommand, Debug)]
enum DaemonAction {
    Stop,
    InstallSystemd {
        #[arg(long, help = "Path to waytuberd binary or container wrapper")]
        exec: Option<String>,
    },
    InstallQuadlet {
        #[arg(long, default_value = "localhost/waytuber:latest")]
        image: String,
    },
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum ToggleState {
    On,
    Off,
}

impl ToggleState {
    fn as_bool(self) -> bool {
        matches!(self, Self::On)
    }
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum CompletionShell {
    Bash,
    Zsh,
    Fish,
}

async fn connect_daemon() -> Result<WaytuberDaemonProxy<'static>> {
    let conn = zbus::Connection::session()
        .await
        .context("connecting to D-Bus session bus (is DBUS_SESSION_BUS_ADDRESS set?)")?;
    let proxy = WaytuberDaemonProxy::builder(&conn)
        .destination(DBUS_SERVICE_NAME)
        .path(DBUS_OBJECT_PATH)
        .build()
        .await
        .context("building waytuberd D-Bus proxy")?;
    Ok(proxy)
}

async fn fetch_status(proxy: &WaytuberDaemonProxy<'_>) -> Result<DaemonStatus> {
    let raw = proxy
        .get_status()
        .await
        .context("could not reach waytuberd on session D-Bus (start waytuberd first)")?;
    serde_json::from_str(&raw).context("decoding DaemonStatus JSON")
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Completions { shell } => {
            let mut cmd = Cli::command();
            let s = match shell {
                CompletionShell::Bash => Shell::Bash,
                CompletionShell::Zsh => Shell::Zsh,
                CompletionShell::Fish => Shell::Fish,
            };
            generate(s, &mut cmd, "waytuber", &mut std::io::stdout());
            return Ok(());
        }
        Commands::Daemon {
            action: DaemonAction::InstallSystemd { exec },
        } => {
            install_systemd_unit(exec.as_deref())?;
            return Ok(());
        }
        Commands::Daemon {
            action: DaemonAction::InstallQuadlet { image },
        } => {
            install_quadlet_unit(&image)?;
            return Ok(());
        }
        _ => {}
    }

    let proxy = connect_daemon().await?;

    match cli.command {
        Commands::Status => {
            let st = fetch_status(&proxy).await?;
            print_status(&st, cli.json)?;
        }
        Commands::Watch { initial } => {
            if initial {
                let st = fetch_status(&proxy).await?;
                println!("{}", serde_json::to_string(&st)?);
            }
            let mut stream = proxy.receive_event().await?;
            while let Some(sig) = stream.next().await {
                if let Ok(args) = sig.args() {
                    println!("{}", args.event_json);
                }
            }
        }
        Commands::Camera { action } => match action {
            CameraAction::On => {
                let raw = proxy.set_camera_enabled(true).await?;
                let st: DaemonStatus = serde_json::from_str(&raw)?;
                print_status(&st, cli.json)?;
            }
            CameraAction::Off => {
                let raw = proxy.set_camera_enabled(false).await?;
                let st: DaemonStatus = serde_json::from_str(&raw)?;
                print_status(&st, cli.json)?;
            }
            CameraAction::Toggle => {
                let raw = proxy.toggle_camera().await?;
                let st: DaemonStatus = serde_json::from_str(&raw)?;
                print_status(&st, cli.json)?;
            }
            CameraAction::Status => {
                let st = fetch_status(&proxy).await?;
                if cli.json {
                    println!(
                        "{}",
                        serde_json::json!({
                            "enabled": st.camera_enabled,
                            "streaming": st.camera_streaming,
                            "pipewire_node_id": st.pipewire_node_id,
                            "config": st.camera_config,
                            "actual_fps": st.actual_fps,
                        })
                    );
                } else {
                    println!(
                        "Camera: {} ({}) | PipeWire node: {:?} | {}x{}@{} | bg {}",
                        if st.camera_enabled { "ON" } else { "OFF" },
                        if st.camera_streaming { "streaming" } else { "idle" },
                        st.pipewire_node_id,
                        st.camera_config.width,
                        st.camera_config.height,
                        st.camera_config.fps,
                        st.camera_config.background,
                    );
                }
            }
            CameraAction::Config {
                width,
                height,
                fps,
                background,
                lazy_render,
            } => {
                let cur = fetch_status(&proxy).await?;
                let bg = background.unwrap_or_else(|| cur.camera_config.background.to_hex());
                let raw = proxy
                    .configure_camera(
                        width.unwrap_or(cur.camera_config.width),
                        height.unwrap_or(cur.camera_config.height),
                        fps.unwrap_or(cur.camera_config.fps),
                        &bg,
                        lazy_render.unwrap_or(cur.camera_config.lazy_render),
                    )
                    .await?;
                let st: DaemonStatus = serde_json::from_str(&raw)?;
                print_status(&st, cli.json)?;
            }
        },
        Commands::Model { action } => match action {
            ModelAction::List => {
                let raw = proxy.list_models().await?;
                let models: Vec<ModelEntry> = serde_json::from_str(&raw)?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&models)?);
                } else {
                    for m in models {
                        println!("{:<22} [{:<8}] {} ({})", m.id, m.kind, m.name, m.source);
                    }
                }
            }
            ModelAction::Load { spec } => {
                let resolved = if PathBuf::from(&spec).exists() {
                    fs::canonicalize(&spec)
                        .unwrap_or_else(|_| PathBuf::from(&spec))
                        .to_string_lossy()
                        .into_owned()
                } else {
                    spec
                };
                let raw = proxy.load_model(&resolved).await?;
                let m: ModelEntry = serde_json::from_str(&raw)?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&m)?);
                } else {
                    println!("Loaded model: {} [{}] ({})", m.name, m.kind, m.source);
                    if !m.expressions.is_empty() {
                        println!("Expressions:  {}", m.expressions.join(", "));
                    }
                }
            }
            ModelAction::Pick => {
                let raw = proxy.pick_model().await?;
                let picked: Option<ModelEntry> = serde_json::from_str(&raw)?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&picked)?);
                } else if let Some(m) = picked {
                    println!("Picked & loaded: {} [{}]", m.name, m.kind);
                } else {
                    println!("File selection cancelled.");
                }
            }
            ModelAction::Info => {
                let st = fetch_status(&proxy).await?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&st.active_model)?);
                } else {
                    let m = &st.active_model;
                    println!("Name:        {}", m.name);
                    println!("ID:          {}", m.id);
                    println!("Kind:        {}", m.kind);
                    println!("Source:      {}", m.source);
                    println!("Renderer:    {}", st.renderer_backend);
                    println!("Expressions: {}", m.expressions.join(", "));
                    if !m.bones.is_empty() {
                        println!("Bones:       {}", m.bones.join(", "));
                    }
                }
            }
        },
        Commands::Expression { action } => match action {
            ExpressionAction::List => {
                let st = fetch_status(&proxy).await?;
                if cli.json {
                    println!(
                        "{}",
                        serde_json::json!({
                            "active": st.active_expression,
                            "weights": st.expression_weights,
                            "available": st.active_model.expressions,
                        })
                    );
                } else {
                    println!("Active:    {}", st.active_expression);
                    println!("Available: {}", st.active_model.expressions.join(", "));
                }
            }
            ExpressionAction::Set {
                name,
                weight,
                blend,
            } => {
                let raw = proxy.set_expression(&name, weight as f64, !blend).await?;
                let st: DaemonStatus = serde_json::from_str(&raw)?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&st.expression_weights)?);
                } else {
                    println!("Expression set: {}", st.active_expression);
                }
            }
            ExpressionAction::Cycle => {
                let raw = proxy.cycle_expression().await?;
                let st: DaemonStatus = serde_json::from_str(&raw)?;
                if cli.json {
                    println!(
                        "{}",
                        serde_json::json!({ "active": st.active_expression })
                    );
                } else {
                    println!("Expression: {}", st.active_expression);
                }
            }
            ExpressionAction::Reset => {
                let raw = proxy.set_expression("neutral", 0.0, true).await?;
                let st: DaemonStatus = serde_json::from_str(&raw)?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&st.expression_weights)?);
                } else {
                    println!("Expressions reset to neutral.");
                }
            }
        },
        Commands::Pose {
            yaw,
            pitch,
            roll,
            zoom,
            offset_x,
            offset_y,
            look_x,
            look_y,
            freeze,
            reset,
        } => {
            let raw = if reset {
                proxy.reset_pose().await?
            } else {
                let cur = fetch_status(&proxy).await?.pose;
                proxy
                    .set_pose(
                        yaw.unwrap_or(cur.yaw_deg) as f64,
                        pitch.unwrap_or(cur.pitch_deg) as f64,
                        roll.unwrap_or(cur.roll_deg) as f64,
                        zoom.unwrap_or(cur.zoom) as f64,
                        offset_x.unwrap_or(cur.offset_x) as f64,
                        offset_y.unwrap_or(cur.offset_y) as f64,
                        look_x.unwrap_or(cur.look_x) as f64,
                        look_y.unwrap_or(cur.look_y) as f64,
                        freeze.unwrap_or(cur.frozen),
                    )
                    .await?
            };
            let st: DaemonStatus = serde_json::from_str(&raw)?;
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&st.pose)?);
            } else {
                println!(
                    "Pose: yaw={:.1}° pitch={:.1}° roll={:.1}° zoom={:.2} offset=({:.2},{:.2}) frozen={}",
                    st.pose.yaw_deg,
                    st.pose.pitch_deg,
                    st.pose.roll_deg,
                    st.pose.zoom,
                    st.pose.offset_x,
                    st.pose.offset_y,
                    st.pose.frozen
                );
            }
        }
        Commands::Tracking { action } => match action {
            TrackingAction::Status => {
                let st = fetch_status(&proxy).await?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&st.tracking)?);
                } else {
                    let t = &st.tracking;
                    println!(
                        "Mic lip-sync:  {} (connected={}, rms={:.4}, talking={})",
                        on_off(t.config.mic_enabled),
                        t.mic_connected,
                        t.mic_level,
                        t.talking
                    );
                    println!(
                        "VMC/OSC UDP:   {} (port={}, listening={}, packets={})",
                        on_off(t.config.vmc_enabled),
                        t.config.vmc_port,
                        t.vmc_listening,
                        t.vmc_packets_received
                    );
                    println!(
                        "Camera portal: {} (active={})",
                        on_off(t.config.camera_portal_enabled),
                        t.camera_portal_active
                    );
                    println!("Idle animator: {}", on_off(t.config.idle_enabled));
                }
            }
            TrackingAction::Mic {
                state,
                threshold,
                gain,
            } => {
                let mut cfg = fetch_status(&proxy).await?.tracking.config;
                cfg.mic_enabled = state.as_bool();
                if let Some(th) = threshold {
                    cfg.mic_threshold = th;
                }
                if let Some(g) = gain {
                    cfg.mic_gain = g;
                }
                let raw = proxy
                    .configure_tracking(
                        cfg.mic_enabled,
                        cfg.mic_threshold as f64,
                        cfg.mic_gain as f64,
                        cfg.vmc_enabled,
                        cfg.vmc_port,
                        cfg.camera_portal_enabled,
                        cfg.idle_enabled,
                    )
                    .await?;
                let st: DaemonStatus = serde_json::from_str(&raw)?;
                print_status(&st, cli.json)?;
            }
            TrackingAction::Vmc { state, port } => {
                let mut cfg = fetch_status(&proxy).await?.tracking.config;
                cfg.vmc_enabled = state.as_bool();
                if let Some(p) = port {
                    cfg.vmc_port = p;
                }
                let raw = proxy
                    .configure_tracking(
                        cfg.mic_enabled,
                        cfg.mic_threshold as f64,
                        cfg.mic_gain as f64,
                        cfg.vmc_enabled,
                        cfg.vmc_port,
                        cfg.camera_portal_enabled,
                        cfg.idle_enabled,
                    )
                    .await?;
                let st: DaemonStatus = serde_json::from_str(&raw)?;
                print_status(&st, cli.json)?;
            }
            TrackingAction::Camera { state, device } => {
                if let Some(dev) = device {
                    let _ = proxy.set_tracking_camera(&dev).await?;
                }
                let mut cfg = fetch_status(&proxy).await?.tracking.config;
                cfg.camera_portal_enabled = state.as_bool();
                let raw = proxy
                    .configure_tracking(
                        cfg.mic_enabled,
                        cfg.mic_threshold as f64,
                        cfg.mic_gain as f64,
                        cfg.vmc_enabled,
                        cfg.vmc_port,
                        cfg.camera_portal_enabled,
                        cfg.idle_enabled,
                    )
                    .await?;
                let st: DaemonStatus = serde_json::from_str(&raw)?;
                print_status(&st, cli.json)?;
            }
            TrackingAction::Debug { state } => {
                let raw = proxy.set_debug_overlay(state.as_bool()).await?;
                let st: DaemonStatus = serde_json::from_str(&raw)?;
                print_status(&st, cli.json)?;
            }
            TrackingAction::Objects { props, camera_cutouts } => {
                let raw = proxy.set_objects(props.as_bool(), camera_cutouts.as_bool()).await?;
                let st: DaemonStatus = serde_json::from_str(&raw)?;
                print_status(&st, cli.json)?;
            }
            TrackingAction::Calibrate => {
                let raw = proxy.recalibrate().await?;
                let st: DaemonStatus = serde_json::from_str(&raw)?;
                print_status(&st, cli.json)?;
            }
            TrackingAction::Idle { state } => {
                let mut cfg = fetch_status(&proxy).await?.tracking.config;
                cfg.idle_enabled = state.as_bool();
                let raw = proxy
                    .configure_tracking(
                        cfg.mic_enabled,
                        cfg.mic_threshold as f64,
                        cfg.mic_gain as f64,
                        cfg.vmc_enabled,
                        cfg.vmc_port,
                        cfg.camera_portal_enabled,
                        cfg.idle_enabled,
                    )
                    .await?;
                let st: DaemonStatus = serde_json::from_str(&raw)?;
                print_status(&st, cli.json)?;
            }
        },
        Commands::Snapshot { output } => {
            let abs = if output.is_absolute() {
                output
            } else {
                std::env::current_dir()?.join(output)
            };
            let saved = proxy.snapshot(&abs.to_string_lossy()).await?;
            if cli.json {
                println!("{}", serde_json::json!({ "saved": saved }));
            } else {
                println!("Saved snapshot to {saved}");
            }
        }
        Commands::Portal { action } => match action {
            PortalAction::Status => {
                let st = fetch_status(&proxy).await?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&st.portals)?);
                } else {
                    let p = &st.portals;
                    println!("FileChooser:     {}", p.file_chooser);
                    println!("GlobalShortcuts: {}", p.global_shortcuts);
                    println!("Camera:          {} (present={})", p.camera, p.camera_present);
                    println!("Notification:    {}", p.notification);
                    println!("Background:      {}", p.background);
                    println!("Settings:        {} (accent={:?})", p.settings, p.accent_color);
                    if !p.bound_shortcuts.is_empty() {
                        println!("Bound shortcuts: {}", p.bound_shortcuts.join(", "));
                    }
                }
            }
            PortalAction::BindShortcuts => {
                let raw = proxy.bind_global_shortcuts().await?;
                let bound: Vec<String> = serde_json::from_str(&raw)?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&bound)?);
                } else {
                    println!("Bound XDG GlobalShortcuts:");
                    for s in bound {
                        println!("  - {s}");
                    }
                }
            }
            PortalAction::Notifications { state } => {
                let enabled = proxy.set_notifications_enabled(state.as_bool()).await?;
                if cli.json {
                    println!("{}", serde_json::json!({ "notifications_enabled": enabled }));
                } else {
                    println!("Portal notifications: {}", on_off(enabled));
                }
            }
            PortalAction::Background { autostart } => {
                let granted = proxy.request_background(autostart).await?;
                if cli.json {
                    println!("{}", serde_json::json!({ "autostart": granted }));
                } else {
                    println!("Background portal granted (autostart={granted})");
                }
            }
        },
        Commands::Daemon { action } => match action {
            DaemonAction::Stop => {
                proxy.shutdown().await?;
                if cli.json {
                    println!("{}", serde_json::json!({ "stopped": true }));
                } else {
                    println!("Requested waytuberd shutdown.");
                }
            }
            DaemonAction::InstallSystemd { .. } | DaemonAction::InstallQuadlet { .. } => {
                unreachable!()
            }
        },
        Commands::Completions { .. } => unreachable!(),
    }

    Ok(())
}

fn on_off(v: bool) -> &'static str {
    if v { "on" } else { "off" }
}

fn print_status(st: &DaemonStatus, json: bool) -> Result<()> {
    if json {
        println!("{}", serde_json::to_string_pretty(st)?);
        return Ok(());
    }
    println!("Waytuber v{} (D-Bus: {})", st.version, DBUS_SERVICE_NAME);
    println!(
        "  Camera:     {} ({}) | node={:?} | {}x{}@{} | bg {}",
        on_off(st.camera_enabled),
        if st.camera_streaming { "streaming" } else { "standby" },
        st.pipewire_node_id,
        st.camera_config.width,
        st.camera_config.height,
        st.camera_config.fps,
        st.camera_config.background,
    );
    println!(
        "  Model:      {} [{}] ({})",
        st.active_model.name, st.active_model.kind, st.renderer_backend
    );
    println!("  Expression: {}", st.active_expression);
    println!(
        "  Tracking:   mic={} (rms={:.3}) | vmc={}:{} (pkts={}) | cam_portal={} | idle={} | objects={}",
        on_off(st.tracking.config.mic_enabled),
        st.tracking.mic_level,
        on_off(st.tracking.config.vmc_enabled),
        st.tracking.config.vmc_port,
        st.tracking.vmc_packets_received,
        on_off(st.tracking.config.camera_portal_enabled),
        on_off(st.tracking.config.idle_enabled),
        match (st.tracking.config.objects.props, st.tracking.objects_ready) {
            (true, false) => "no weights, see Objects in the README",
            (props, _) => on_off(props),
        },
    );
    println!(
        "  Render:     {:.1} fps ({} frames)",
        st.actual_fps, st.frames_rendered
    );
    Ok(())
}

fn install_systemd_unit(exec: Option<&str>) -> Result<()> {
    let home = std::env::var("HOME").map_err(|_| anyhow!("HOME is not set"))?;
    let unit_dir = PathBuf::from(&home).join(".config/systemd/user");
    fs::create_dir_all(&unit_dir)?;
    let exec_start = exec
        .map(String::from)
        .unwrap_or_else(|| format!("{home}/.local/bin/waytuberd"));
    let unit = format!(
        "[Unit]\n\
Description=Waytuber Wayland-first VTuber virtual camera daemon\n\
PartOf=graphical-session.target\n\
After=graphical-session.target pipewire.service wireplumber.service xdg-desktop-portal.service\n\
\n\
[Service]\n\
Type=simple\n\
ExecStart={exec_start}\n\
Restart=on-failure\n\
RestartSec=2\n\
\n\
[Install]\n\
WantedBy=graphical-session.target\n"
    );
    let path = unit_dir.join("waytuberd.service");
    fs::write(&path, unit)?;
    println!("Installed systemd user unit: {}", path.display());
    println!("Enable & start with:");
    println!("  systemctl --user daemon-reload && systemctl --user enable --now waytuberd.service");
    Ok(())
}

fn install_quadlet_unit(image: &str) -> Result<()> {
    let home = std::env::var("HOME").map_err(|_| anyhow!("HOME is not set"))?;
    let quadlet_dir = PathBuf::from(&home).join(".config/containers/systemd");
    fs::create_dir_all(&quadlet_dir)?;
    let unit = format!(
        "[Unit]\n\
Description=Waytuber virtual camera daemon (rootless Silverblue container)\n\
After=graphical-session.target pipewire.service wireplumber.service xdg-desktop-portal.service\n\
\n\
[Container]\n\
ContainerName=waytuberd\n\
Image={image}\n\
Exec=/usr/local/bin/waytuberd\n\
Network=host\n\
UserNS=keep-id\n\
SecurityLabelDisable=true\n\
AddDevice=/dev/dri:/dev/dri\n\
Environment=XDG_RUNTIME_DIR=%t\n\
Environment=DBUS_SESSION_BUS_ADDRESS=unix:path=%t/bus\n\
Environment=PIPEWIRE_RUNTIME_DIR=%t\n\
Volume=%t/pipewire-0:%t/pipewire-0\n\
Volume=%t/bus:%t/bus\n\
Volume=%h:%h\n\
\n\
[Service]\n\
Restart=on-failure\n\
RestartSec=2\n\
\n\
[Install]\n\
WantedBy=default.target\n"
    );
    let path = quadlet_dir.join("waytuberd.container");
    fs::write(&path, unit)?;
    println!("Installed Silverblue Podman Quadlet: {}", path.display());
    println!("Enable & start with:");
    println!("  systemctl --user daemon-reload && systemctl --user start waytuberd.service");
    Ok(())
}
