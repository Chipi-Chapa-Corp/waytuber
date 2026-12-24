use anyhow::{Context, Result, anyhow};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use tokio::sync::{Mutex, mpsc};
use waytuber_core::{
    AppPaths, CalibrationState, CameraConfig, ColorRgba, DaemonEvent, DaemonStatus, ModelEntry,
    PortalCapabilities, PoseOverride, TrackingConfig, TrackingStatus, TrainingState,
    WaytuberConfig, discover_models, resolve_model_spec,
};
use waytuber_pipewire::{
    FrameExchange, MicMeter, MicMonitorHandle, PortalCameraHandle, PortalCameraTelemetry,
    VirtualCameraHandle,
};
use waytuber_portals::{
    SHORTCUT_CYCLE_EXPRESSION, SHORTCUT_RESET_POSE, SHORTCUT_TOGGLE_CAMERA, SHORTCUT_TOGGLE_MIC,
};
use waytuber_render::RenderEngine;
use waytuber_tracking::{
    CalibrationProfile, ExternalTrackingInput, PersonalModels, RecordedDataset, TrackingCombiner,
    TrainingCaptureSession, VmcReceiver, VmcState, spawn_training_job,
};
use zbus::fdo;
use zbus::interface;
use zbus::object_server::SignalEmitter;

enum CalibrationCommand {
    Start,
    Next,
    Back,
    Skip,
    Cancel,
    Reset,
}

enum TrainingCommand {
    StartCapture,
    SetRecording(bool),
    Next,
    Back,
    Redo,
    CancelCapture,
    ExtractDataset {
        reply: std::sync::mpsc::Sender<RecordedDataset>,
    },
    ApplyTrainedModels(PersonalModels),
    ResetModels,
}

enum RenderCommand {
    LoadModel {
        entry: ModelEntry,
        reply: std::sync::mpsc::Sender<Result<(ModelEntry, String)>>,
    },
    Snapshot {
        path: PathBuf,
        reply: std::sync::mpsc::Sender<Result<String>>,
    },
    Calibration {
        action: CalibrationCommand,
        reply: std::sync::mpsc::Sender<CalibrationState>,
    },
    Training {
        action: TrainingCommand,
        reply: std::sync::mpsc::Sender<TrainingState>,
    },
    Recalibrate,
    Shutdown,
}

struct SharedRenderState {
    camera_config: CameraConfig,
    tracking_config: TrackingConfig,
    pose: PoseOverride,
    manual_expressions: BTreeMap<String, f32>,
    camera_enabled: bool,
    camera_streaming: bool,
    calibration_active: bool,
    training_capture_active: bool,
}

struct RenderMetrics {
    fps_bits: AtomicU32,
    frames_rendered: AtomicU64,
    talking: AtomicBool,
    calibrated: AtomicBool,
    eyes_model_loaded: AtomicBool,
    tongue_model_loaded: AtomicBool,
}

impl RenderMetrics {
    fn new() -> Self {
        Self {
            fps_bits: AtomicU32::new(0.0f32.to_bits()),
            frames_rendered: AtomicU64::new(0),
            talking: AtomicBool::new(false),
            calibrated: AtomicBool::new(false),
            eyes_model_loaded: AtomicBool::new(false),
            tongue_model_loaded: AtomicBool::new(false),
        }
    }
}

struct DaemonInner {
    paths: AppPaths,
    config: WaytuberConfig,
    active_model: ModelEntry,
    active_expression: String,
    expression_weights: BTreeMap<String, f32>,
    renderer_backend: String,
    portals: PortalCapabilities,
    camera: Option<VirtualCameraHandle>,
    mic: Option<MicMonitorHandle>,
    vmc: Option<VmcReceiver>,
    portal_cam: Option<PortalCameraHandle>,
}

pub struct DaemonController {
    inner: Mutex<DaemonInner>,
    render_state: Arc<StdMutex<SharedRenderState>>,
    render_tx: std::sync::mpsc::Sender<RenderCommand>,
    render_thread: StdMutex<Option<JoinHandle<()>>>,
    exchange: Arc<FrameExchange>,
    mic_meter: Arc<MicMeter>,
    vmc_state: VmcState,
    portal_cam_telemetry: Arc<PortalCameraTelemetry>,
    metrics: Arc<RenderMetrics>,
    calibration_state: Arc<StdMutex<CalibrationState>>,
    training_state: Arc<StdMutex<TrainingState>>,
    training_cancel: Arc<AtomicBool>,
    event_tx: mpsc::UnboundedSender<DaemonEvent>,
    shutdown_tx: mpsc::UnboundedSender<()>,
}

impl DaemonController {
    pub async fn start(
        paths: AppPaths,
        config: WaytuberConfig,
        event_tx: mpsc::UnboundedSender<DaemonEvent>,
        shutdown_tx: mpsc::UnboundedSender<()>,
    ) -> Result<Self> {
        let portals = waytuber_portals::probe_capabilities().await;
        tracing::info!(?portals, "probed XDG desktop portals");

        let search_dirs = Self::build_search_dirs(&paths, &config);
        let initial_entry = resolve_model_spec(&config.default_model, &search_dirs)
            .or_else(|err| {
                tracing::warn!("configured default_model unavailable ({err}); loading first available model");
                discover_models(&search_dirs)
                    .into_iter()
                    .next()
                    .ok_or_else(|| anyhow!("no VTuber models found; install a .vrm/.glb/.png into {}", paths.models_dir.display()))
            })?;

        let exchange = Arc::new(FrameExchange::new(config.camera.width, config.camera.height));
        let mic_meter = Arc::new(MicMeter::new());
        let vmc_state = VmcState::new();
        let portal_cam_telemetry = Arc::new(PortalCameraTelemetry::new());
        portal_cam_telemetry.set_debug_enabled(config.tracking.debug_overlay);
        let metrics = Arc::new(RenderMetrics::new());
        let calibration_state = Arc::new(StdMutex::new(CalibrationState::default()));
        let training_state = Arc::new(StdMutex::new(TrainingState::default()));
        let training_cancel = Arc::new(AtomicBool::new(false));

        let render_state = Arc::new(StdMutex::new(SharedRenderState {
            camera_config: config.camera.clone(),
            tracking_config: config.tracking.clone(),
            pose: config.pose.clone(),
            manual_expressions: BTreeMap::new(),
            camera_enabled: config.camera.auto_start,
            camera_streaming: false,
            calibration_active: false,
            training_capture_active: false,
        }));

        let (render_tx, render_rx) = std::sync::mpsc::channel::<RenderCommand>();
        let render_thread = spawn_render_thread(
            config.camera.width,
            config.camera.height,
            paths.calibration_file.clone(),
            paths.tracking_models_dir.clone(),
            paths.dataset_dir.clone(),
            render_state.clone(),
            render_rx,
            exchange.clone(),
            mic_meter.clone(),
            vmc_state.clone(),
            portal_cam_telemetry.clone(),
            metrics.clone(),
            calibration_state.clone(),
            training_state.clone(),
        )?;

        let (reply_tx, reply_rx) = std::sync::mpsc::channel();
        render_tx
            .send(RenderCommand::LoadModel {
                entry: initial_entry.clone(),
                reply: reply_tx,
            })
            .map_err(|_| anyhow!("render thread exited during startup"))?;
        let (active_model, renderer_backend) = reply_rx
            .recv()
            .context("waiting for initial model load")??;

        let camera = if config.camera.auto_start {
            match VirtualCameraHandle::start(config.camera.clone(), exchange.clone()) {
                Ok(cam) => Some(cam),
                Err(err) => {
                    tracing::error!("could not start PipeWire virtual camera: {err:#}");
                    None
                }
            }
        } else {
            None
        };

        let mic = if config.tracking.mic_enabled {
            match MicMonitorHandle::start(mic_meter.clone()) {
                Ok(m) => Some(m),
                Err(err) => {
                    tracing::warn!("could not start PipeWire mic lip-sync monitor: {err:#}");
                    None
                }
            }
        } else {
            None
        };

        let vmc = if config.tracking.vmc_enabled {
            match VmcReceiver::spawn(config.tracking.vmc_port, vmc_state.clone()).await {
                Ok(v) => Some(v),
                Err(err) => {
                    tracing::warn!("could not bind VMC UDP port {}: {err:#}", config.tracking.vmc_port);
                    None
                }
            }
        } else {
            None
        };

        let portal_cam = if config.tracking.camera_portal_enabled {
            match waytuber_portals::open_camera_pipewire_fd().await {
                Ok(fd) => match PortalCameraHandle::start_from_portal_fd(
                    fd,
                    portal_cam_telemetry.clone(),
                    config.tracking.camera_device.clone(),
                ) {
                    Ok(h) => Some(h),
                    Err(err) => {
                        tracing::warn!("could not start portal camera tracker: {err:#}");
                        None
                    }
                },
                Err(err) => {
                    tracing::warn!("could not open Camera portal on startup: {err:#}");
                    None
                }
            }
        } else {
            None
        };

        let controller = Self {
            inner: Mutex::new(DaemonInner {
                paths,
                config,
                active_model,
                active_expression: "neutral".to_string(),
                expression_weights: BTreeMap::new(),
                renderer_backend,
                portals,
                camera,
                mic,
                vmc,
                portal_cam,
            }),
            render_state,
            render_tx,
            render_thread: StdMutex::new(Some(render_thread)),
            exchange,
            mic_meter,
            vmc_state,
            portal_cam_telemetry,
            metrics,
            calibration_state,
            training_state,
            training_cancel,
            event_tx,
            shutdown_tx,
        };

        Ok(controller)
    }

    fn build_search_dirs(paths: &AppPaths, config: &WaytuberConfig) -> Vec<PathBuf> {
        let mut dirs = vec![paths.models_dir.clone()];
        dirs.extend(config.extra_model_dirs.iter().cloned());
        dirs
    }

    fn sync_render_flags(&self, inner: &DaemonInner) {
        if let Ok(mut rs) = self.render_state.lock() {
            rs.camera_config = inner.config.camera.clone();
            rs.tracking_config = inner.config.tracking.clone();
            rs.pose = inner.config.pose.clone();
            rs.manual_expressions = inner.expression_weights.clone();
            rs.camera_enabled = inner.camera.is_some();
            rs.camera_streaming = inner.camera.as_ref().is_some_and(|c| c.is_streaming());
        }
    }

    fn build_status_locked(&self, inner: &DaemonInner) -> DaemonStatus {
        let camera_enabled = inner.camera.is_some();
        let camera_streaming = inner.camera.as_ref().is_some_and(|c| c.is_streaming());
        let pipewire_node_id = inner.camera.as_ref().and_then(|c| c.node_id());
        let vmc_snap = self.vmc_state.snapshot();

        self.sync_render_flags(inner);

        DaemonStatus {
            running: true,
            version: env!("CARGO_PKG_VERSION").to_string(),
            camera_enabled,
            camera_streaming,
            pipewire_node_id,
            camera_config: inner.config.camera.clone(),
            active_model: inner.active_model.clone(),
            active_expression: inner.active_expression.clone(),
            expression_weights: inner.expression_weights.clone(),
            pose: inner.config.pose.clone(),
            tracking: TrackingStatus {
                config: inner.config.tracking.clone(),
                mic_connected: self.mic_meter.is_connected(),
                mic_level: self.mic_meter.rms(),
                vmc_listening: self.vmc_state.is_listening(),
                vmc_packets_received: vmc_snap.packets_received,
                camera_portal_active: self.portal_cam_telemetry.is_active(),
                face_detected: self.portal_cam_telemetry.face_detected(),
                active_camera_device: self.portal_cam_telemetry.active_device(),
                calibrated: self.metrics.calibrated.load(Ordering::Relaxed),
                eyes_model_loaded: self.metrics.eyes_model_loaded.load(Ordering::Relaxed),
                tongue_model_loaded: self.metrics.tongue_model_loaded.load(Ordering::Relaxed),
                talking: self.metrics.talking.load(Ordering::Relaxed),
            },
            portals: inner.portals.clone(),
            renderer_backend: inner.renderer_backend.clone(),
            actual_fps: f32::from_bits(self.metrics.fps_bits.load(Ordering::Relaxed)),
            frames_rendered: self.metrics.frames_rendered.load(Ordering::Relaxed),
            notifications_enabled: inner.config.notifications_enabled,
        }
    }

    async fn maybe_notify(&self, enabled: bool, id: &str, title: &str, body: &str) {
        if !enabled {
            return;
        }
        let id = id.to_string();
        let title = title.to_string();
        let body = body.to_string();
        tokio::spawn(async move {
            if let Err(err) = waytuber_portals::send_notification(&id, &title, &body).await {
                tracing::debug!("portal notification skipped: {err:#}");
            }
        });
    }

    pub async fn status(&self) -> DaemonStatus {
        let mut inner = self.inner.lock().await;
        let streaming = inner.camera.as_ref().is_some_and(|c| c.is_streaming());
        if let Ok(mut rs) = self.render_state.lock() {
            rs.camera_streaming = streaming;
        }
        if inner.portals.camera {
            inner.portals.camera_present =
                waytuber_portals::probe_capabilities().await.camera_present;
        }
        self.build_status_locked(&inner)
    }

    pub async fn list_models(&self) -> Vec<ModelEntry> {
        let inner = self.inner.lock().await;
        let dirs = Self::build_search_dirs(&inner.paths, &inner.config);
        discover_models(&dirs)
    }

    pub async fn load_model(&self, spec: &str) -> Result<ModelEntry> {
        let mut inner = self.inner.lock().await;
        let dirs = Self::build_search_dirs(&inner.paths, &inner.config);
        let entry = resolve_model_spec(spec, &dirs)?;

        let (reply_tx, reply_rx) = std::sync::mpsc::channel();
        self.render_tx
            .send(RenderCommand::LoadModel {
                entry,
                reply: reply_tx,
            })
            .map_err(|_| anyhow!("render thread disconnected"))?;
        let (loaded, backend_label) = tokio::task::spawn_blocking(move || reply_rx.recv())
            .await
            .context("joining model load")?
            .context("receiving model load result")??;

        inner.active_model = loaded.clone();
        inner.renderer_backend = backend_label;
        inner.config.default_model = loaded.source.clone();
        let _ = inner.config.save(&inner.paths.config_file);
        let notify = inner.config.notifications_enabled;
        drop(inner);

        let _ = self.event_tx.send(DaemonEvent::ModelChanged {
            model: loaded.clone(),
        });
        self.maybe_notify(
            notify,
            "waytuber-model",
            "Waytuber Model Loaded",
            &format!("Active avatar: {} ({})", loaded.name, loaded.kind),
        )
        .await;
        Ok(loaded)
    }

    pub async fn pick_model_via_portal(&self) -> Result<Option<ModelEntry>> {
        let picked = waytuber_portals::pick_model_file().await?;
        let Some(path) = picked else {
            return Ok(None);
        };
        let loaded = self.load_model(&path.to_string_lossy()).await?;
        Ok(Some(loaded))
    }

    pub async fn set_camera_enabled(&self, enabled: bool) -> Result<DaemonStatus> {
        let mut inner = self.inner.lock().await;
        if enabled && inner.camera.is_none() {
            let cam = VirtualCameraHandle::start(inner.config.camera.clone(), self.exchange.clone())?;
            inner.camera = Some(cam);
        } else if !enabled {
            if let Some(cam) = inner.camera.take() {
                cam.stop();
            }
        }
        let status = self.build_status_locked(&inner);
        let notify = inner.config.notifications_enabled;
        drop(inner);

        let _ = self.event_tx.send(DaemonEvent::CameraChanged {
            enabled: status.camera_enabled,
            streaming: status.camera_streaming,
            pipewire_node_id: status.pipewire_node_id,
        });
        self.maybe_notify(
            notify,
            "waytuber-camera",
            "Waytuber Virtual Camera",
            if status.camera_enabled {
                "Virtual camera enabled on PipeWire"
            } else {
                "Virtual camera disabled"
            },
        )
        .await;
        Ok(status)
    }

    pub async fn toggle_camera(&self) -> Result<DaemonStatus> {
        let currently_enabled = {
            let inner = self.inner.lock().await;
            inner.camera.is_some()
        };
        self.set_camera_enabled(!currently_enabled).await
    }

    pub async fn configure_camera(
        &self,
        width: u32,
        height: u32,
        fps: u32,
        background: &str,
        lazy_render: bool,
    ) -> Result<DaemonStatus> {
        let bg = ColorRgba::from_str(background)?;
        let mut inner = self.inner.lock().await;
        let needs_restart = inner.camera.is_some()
            && (inner.config.camera.width != width
                || inner.config.camera.height != height
                || inner.config.camera.fps != fps);

        inner.config.camera.width = width.clamp(160, 3840);
        inner.config.camera.height = height.clamp(120, 2160);
        inner.config.camera.fps = fps.clamp(5, 120);
        inner.config.camera.background = bg;
        inner.config.camera.lazy_render = lazy_render;
        let _ = inner.config.save(&inner.paths.config_file);

        if needs_restart {
            if let Some(cam) = inner.camera.take() {
                cam.stop();
            }
            inner.camera = Some(VirtualCameraHandle::start(
                inner.config.camera.clone(),
                self.exchange.clone(),
            )?);
        }

        let status = self.build_status_locked(&inner);
        let _ = self.event_tx.send(DaemonEvent::CameraChanged {
            enabled: status.camera_enabled,
            streaming: status.camera_streaming,
            pipewire_node_id: status.pipewire_node_id,
        });
        Ok(status)
    }

    pub async fn set_expression(
        &self,
        name: &str,
        weight: f32,
        exclusive: bool,
    ) -> Result<DaemonStatus> {
        let mut inner = self.inner.lock().await;
        let norm = name.trim().to_ascii_lowercase();
        let w = weight.clamp(0.0, 1.0);
        if norm == "neutral" || norm == "reset" {
            inner.expression_weights.clear();
            inner.active_expression = "neutral".to_string();
        } else {
            if exclusive {
                inner.expression_weights.clear();
            }
            if w <= 0.001 {
                inner.expression_weights.remove(&norm);
                inner.active_expression = inner
                    .expression_weights
                    .iter()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(k, _)| k.clone())
                    .unwrap_or_else(|| "neutral".to_string());
            } else {
                inner.expression_weights.insert(norm.clone(), w);
                inner.active_expression = norm;
            }
        }
        let status = self.build_status_locked(&inner);
        let _ = self.event_tx.send(DaemonEvent::ExpressionChanged {
            active: status.active_expression.clone(),
            weights: status.expression_weights.clone(),
        });
        Ok(status)
    }

    pub async fn cycle_expression(&self) -> Result<DaemonStatus> {
        let next = {
            let inner = self.inner.lock().await;
            let list = &inner.active_model.expressions;
            if list.is_empty() {
                "neutral".to_string()
            } else {
                let idx = list
                    .iter()
                    .position(|e| e == &inner.active_expression)
                    .map(|i| (i + 1) % list.len())
                    .unwrap_or(0);
                list[idx].clone()
            }
        };
        self.set_expression(&next, 1.0, true).await
    }

    pub async fn set_pose(&self, pose: PoseOverride) -> Result<DaemonStatus> {
        let mut inner = self.inner.lock().await;
        inner.config.pose = pose.clone();
        let _ = inner.config.save(&inner.paths.config_file);
        let status = self.build_status_locked(&inner);
        let _ = self.event_tx.send(DaemonEvent::PoseChanged { pose });
        Ok(status)
    }

    pub async fn configure_tracking(&self, cfg: TrackingConfig) -> Result<DaemonStatus> {
        let mut inner = self.inner.lock().await;

        if cfg.mic_enabled && inner.mic.is_none() {
            inner.mic = Some(MicMonitorHandle::start(self.mic_meter.clone())?);
        } else if !cfg.mic_enabled {
            if let Some(m) = inner.mic.take() {
                m.stop();
            }
        }

        let vmc_port_changed = inner.vmc.as_ref().is_some_and(|v| v.port() != cfg.vmc_port);
        if (!cfg.vmc_enabled || vmc_port_changed) && inner.vmc.is_some() {
            if let Some(v) = inner.vmc.take() {
                v.stop();
            }
        }
        if cfg.vmc_enabled && inner.vmc.is_none() {
            inner.vmc = Some(VmcReceiver::spawn(cfg.vmc_port, self.vmc_state.clone()).await?);
        }

        let device_changed = inner.config.tracking.camera_device != cfg.camera_device;
        if (!cfg.camera_portal_enabled || device_changed) && inner.portal_cam.is_some() {
            if let Some(pc) = inner.portal_cam.take() {
                pc.stop();
            }
        }
        if cfg.camera_portal_enabled && inner.portal_cam.is_none() {
            let fd = waytuber_portals::open_camera_pipewire_fd().await?;
            inner.portal_cam = Some(PortalCameraHandle::start_from_portal_fd(
                fd,
                self.portal_cam_telemetry.clone(),
                cfg.camera_device.clone(),
            )?);
        }

        self.portal_cam_telemetry.set_debug_enabled(cfg.debug_overlay);
        inner.config.tracking = cfg;
        let _ = inner.config.save(&inner.paths.config_file);
        let status = self.build_status_locked(&inner);
        let _ = self.event_tx.send(DaemonEvent::TrackingChanged {
            tracking: status.tracking.clone(),
        });
        Ok(status)
    }

    pub async fn set_tracking_camera(&self, device: &str) -> Result<DaemonStatus> {
        let mut cfg = self.inner.lock().await.config.tracking.clone();
        let trimmed = device.trim();
        cfg.camera_device = if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
            None
        } else {
            Some(trimmed.to_string())
        };
        self.configure_tracking(cfg).await
    }

    pub async fn set_debug_overlay(&self, enabled: bool) -> Result<DaemonStatus> {
        let mut inner = self.inner.lock().await;
        inner.config.tracking.debug_overlay = enabled;
        self.portal_cam_telemetry.set_debug_enabled(enabled);
        let _ = inner.config.save(&inner.paths.config_file);
        let status = self.build_status_locked(&inner);
        let _ = self.event_tx.send(DaemonEvent::TrackingChanged {
            tracking: status.tracking.clone(),
        });
        Ok(status)
    }

    pub async fn recalibrate(&self) -> Result<DaemonStatus> {
        let _ = self.render_tx.send(RenderCommand::Recalibrate);
        self.set_pose(PoseOverride::default()).await
    }

    async fn send_calibration_cmd(&self, action: CalibrationCommand) -> Result<CalibrationState> {
        let (reply_tx, reply_rx) = std::sync::mpsc::channel();
        self.render_tx
            .send(RenderCommand::Calibration {
                action,
                reply: reply_tx,
            })
            .map_err(|_| anyhow!("render thread disconnected"))?;
        tokio::task::spawn_blocking(move || reply_rx.recv())
            .await
            .context("joining calibration command")?
            .context("receiving calibration state")
    }

    pub async fn start_calibration(&self) -> Result<CalibrationState> {
        let (need_camera, need_face, track_cfg) = {
            let inner = self.inner.lock().await;
            (
                inner.camera.is_none(),
                !inner.config.tracking.camera_portal_enabled,
                inner.config.tracking.clone(),
            )
        };
        if need_camera {
            let _ = self.set_camera_enabled(true).await;
        }
        if need_face {
            let mut next_cfg = track_cfg;
            next_cfg.camera_portal_enabled = true;
            let _ = self.configure_tracking(next_cfg).await;
        }
        if let Ok(mut rs) = self.render_state.lock() {
            rs.calibration_active = true;
        }
        self.portal_cam_telemetry.set_debug_enabled(true);
        self.send_calibration_cmd(CalibrationCommand::Start).await
    }

    pub async fn calibration_next(&self) -> Result<CalibrationState> {
        let st = self.send_calibration_cmd(CalibrationCommand::Next).await?;
        if !st.active {
            self.finish_calibration_flags().await;
        }
        Ok(st)
    }

    pub async fn calibration_back(&self) -> Result<CalibrationState> {
        self.send_calibration_cmd(CalibrationCommand::Back).await
    }

    pub async fn calibration_skip(&self) -> Result<CalibrationState> {
        let st = self.send_calibration_cmd(CalibrationCommand::Skip).await?;
        if !st.active {
            self.finish_calibration_flags().await;
        }
        Ok(st)
    }

    pub async fn cancel_calibration(&self) -> Result<CalibrationState> {
        let st = self.send_calibration_cmd(CalibrationCommand::Cancel).await?;
        self.finish_calibration_flags().await;
        Ok(st)
    }

    pub async fn reset_calibration(&self) -> Result<CalibrationState> {
        let st = self.send_calibration_cmd(CalibrationCommand::Reset).await?;
        self.finish_calibration_flags().await;
        Ok(st)
    }

    pub fn calibration_state(&self) -> CalibrationState {
        self.calibration_state
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    async fn finish_calibration_flags(&self) {
        let debug_overlay = self.inner.lock().await.config.tracking.debug_overlay;
        let still_training = if let Ok(mut rs) = self.render_state.lock() {
            rs.calibration_active = false;
            rs.training_capture_active
        } else {
            false
        };
        self.portal_cam_telemetry
            .set_debug_enabled(debug_overlay || still_training);
    }

    async fn send_training_cmd(&self, action: TrainingCommand) -> Result<TrainingState> {
        let (reply_tx, reply_rx) = std::sync::mpsc::channel();
        self.render_tx
            .send(RenderCommand::Training {
                action,
                reply: reply_tx,
            })
            .map_err(|_| anyhow!("render thread disconnected"))?;
        tokio::task::spawn_blocking(move || reply_rx.recv())
            .await
            .context("joining training command")?
            .context("receiving training state")
    }

    pub async fn start_training_capture(&self) -> Result<TrainingState> {
        let (need_camera, need_face, track_cfg) = {
            let inner = self.inner.lock().await;
            (
                inner.camera.is_none(),
                !inner.config.tracking.camera_portal_enabled,
                inner.config.tracking.clone(),
            )
        };
        if need_camera {
            let _ = self.set_camera_enabled(true).await;
        }
        if need_face {
            let mut next_cfg = track_cfg;
            next_cfg.camera_portal_enabled = true;
            let _ = self.configure_tracking(next_cfg).await;
        }
        if let Ok(mut rs) = self.render_state.lock() {
            rs.training_capture_active = true;
        }
        self.portal_cam_telemetry.set_debug_enabled(true);
        self.portal_cam_telemetry.set_frame_capture_enabled(true);
        self.send_training_cmd(TrainingCommand::StartCapture).await
    }

    pub async fn training_set_recording(&self, recording: bool) -> Result<TrainingState> {
        self.send_training_cmd(TrainingCommand::SetRecording(recording))
            .await
    }

    pub async fn training_next(&self) -> Result<TrainingState> {
        self.send_training_cmd(TrainingCommand::Next).await
    }

    pub async fn training_back(&self) -> Result<TrainingState> {
        self.send_training_cmd(TrainingCommand::Back).await
    }

    pub async fn training_redo(&self) -> Result<TrainingState> {
        self.send_training_cmd(TrainingCommand::Redo).await
    }

    pub async fn start_training_run(&self) -> Result<TrainingState> {
        let (dataset_tx, dataset_rx) = std::sync::mpsc::channel();
        let _ = self
            .send_training_cmd(TrainingCommand::ExtractDataset { reply: dataset_tx })
            .await?;
        let dataset = tokio::task::spawn_blocking(move || dataset_rx.recv())
            .await
            .context("joining dataset extract")?
            .context("receiving dataset")?;
        if dataset.samples.len() < 24 {
            return Err(anyhow!(
                "record at least a few emotes before training (have {} samples)",
                dataset.samples.len()
            ));
        }

        let (tracking_dir, dataset_dir, debug_pref) = {
            let inner = self.inner.lock().await;
            (
                inner.paths.tracking_models_dir.clone(),
                inner.paths.dataset_dir.clone(),
                inner.config.tracking.debug_overlay,
            )
        };
        let _ = dataset.save(&dataset_dir);

        if let Ok(mut rs) = self.render_state.lock() {
            rs.training_capture_active = false;
        }
        self.portal_cam_telemetry.set_debug_enabled(debug_pref);

        self.training_cancel.store(false, Ordering::Relaxed);
        if let Ok(mut st) = self.training_state.lock() {
            st.phase = "training".to_string();
            st.recording = false;
            st.active_model_stage = "Preparing dataset…".to_string();
            st.progress = 0.02;
            st.epoch = 0;
            st.total_epochs = 28;
            st.error = None;
        }

        let render_tx = self.render_tx.clone();
        let state_out = self.training_state.clone();
        let cancel = self.training_cancel.clone();
        spawn_training_job(dataset, tracking_dir, state_out, cancel, move |res| {
            if let Ok(models) = res {
                let (reply_tx, _reply_rx) = std::sync::mpsc::channel();
                let _ = render_tx.send(RenderCommand::Training {
                    action: TrainingCommand::ApplyTrainedModels(models),
                    reply: reply_tx,
                });
            }
        });

        Ok(self.training_state())
    }

    pub async fn cancel_training(&self) -> Result<TrainingState> {
        self.training_cancel.store(true, Ordering::Relaxed);
        let debug_pref = self.inner.lock().await.config.tracking.debug_overlay;
        if let Ok(mut rs) = self.render_state.lock() {
            rs.training_capture_active = false;
        }
        self.portal_cam_telemetry.set_debug_enabled(debug_pref);
        self.send_training_cmd(TrainingCommand::CancelCapture).await
    }

    pub async fn reset_trained_models(&self) -> Result<TrainingState> {
        self.training_cancel.store(true, Ordering::Relaxed);
        self.send_training_cmd(TrainingCommand::ResetModels).await
    }

    pub fn training_state(&self) -> TrainingState {
        self.training_state
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    pub async fn try_hotplug_camera(&self) {
        let (want, preferred) = {
            let mut inner = self.inner.lock().await;
            if !inner.config.tracking.camera_portal_enabled {
                return;
            }
            if let Some(pc) = &inner.portal_cam {
                if !pc.is_finished() {
                    return;
                }
                if let Some(dead) = inner.portal_cam.take() {
                    dead.stop();
                }
            }
            (true, inner.config.tracking.camera_device.clone())
        };
        if !want {
            return;
        }
        if !waytuber_portals::probe_capabilities().await.camera_present {
            return;
        }
        let Ok(fd) = waytuber_portals::open_camera_pipewire_fd().await else {
            return;
        };
        let mut inner = self.inner.lock().await;
        if !inner.config.tracking.camera_portal_enabled || inner.portal_cam.is_some() {
            return;
        }
        match PortalCameraHandle::start_from_portal_fd(
            fd,
            self.portal_cam_telemetry.clone(),
            preferred,
        ) {
            Ok(h) => {
                tracing::info!("hot-plugged physical camera into face tracker");
                inner.portal_cam = Some(h);
                let status = self.build_status_locked(&inner);
                let _ = self.event_tx.send(DaemonEvent::TrackingChanged {
                    tracking: status.tracking,
                });
            }
            Err(err) => {
                tracing::debug!("hotplug camera attach failed: {err:#}");
            }
        }
    }

    pub async fn set_notifications_enabled(&self, enabled: bool) -> bool {
        let mut inner = self.inner.lock().await;
        inner.config.notifications_enabled = enabled;
        let _ = inner.config.save(&inner.paths.config_file);
        enabled
    }

    pub async fn snapshot(&self, path: PathBuf) -> Result<String> {
        let (reply_tx, reply_rx) = std::sync::mpsc::channel();
        self.render_tx
            .send(RenderCommand::Snapshot {
                path,
                reply: reply_tx,
            })
            .map_err(|_| anyhow!("render thread disconnected"))?;
        let saved = tokio::task::spawn_blocking(move || reply_rx.recv())
            .await
            .context("joining snapshot")?
            .context("receiving snapshot result")??;
        Ok(saved)
    }

    pub async fn bind_global_shortcuts(self: &Arc<Self>) -> Result<Vec<String>> {
        let (sc_tx, mut sc_rx) = mpsc::unbounded_channel::<String>();
        let bound = waytuber_portals::spawn_global_shortcuts(sc_tx).await?;
        {
            let mut inner = self.inner.lock().await;
            inner.portals.bound_shortcuts = bound.clone();
        }
        let ctrl = self.clone();
        tokio::spawn(async move {
            while let Some(id) = sc_rx.recv().await {
                let _ = ctrl.event_tx.send(DaemonEvent::ShortcutTriggered {
                    shortcut_id: id.clone(),
                });
                let res = match id.as_str() {
                    SHORTCUT_TOGGLE_CAMERA => ctrl.toggle_camera().await.map(|_| ()),
                    SHORTCUT_CYCLE_EXPRESSION => ctrl.cycle_expression().await.map(|_| ()),
                    SHORTCUT_RESET_POSE => ctrl.set_pose(PoseOverride::default()).await.map(|_| ()),
                    SHORTCUT_TOGGLE_MIC => {
                        let mut cfg = ctrl.inner.lock().await.config.tracking.clone();
                        cfg.mic_enabled = !cfg.mic_enabled;
                        ctrl.configure_tracking(cfg).await.map(|_| ())
                    }
                    _ => Ok(()),
                };
                if let Err(err) = res {
                    tracing::warn!(shortcut = %id, "shortcut action failed: {err:#}");
                }
            }
        });
        Ok(bound)
    }

    pub fn request_shutdown(&self) {
        let _ = self.shutdown_tx.send(());
    }

    pub async fn shutdown(&self) {
        let mut inner = self.inner.lock().await;
        if let Some(cam) = inner.camera.take() {
            cam.stop();
        }
        if let Some(mic) = inner.mic.take() {
            mic.stop();
        }
        if let Some(vmc) = inner.vmc.take() {
            vmc.stop();
        }
        if let Some(pc) = inner.portal_cam.take() {
            pc.stop();
        }
        drop(inner);

        let _ = self.render_tx.send(RenderCommand::Shutdown);
        if let Ok(mut guard) = self.render_thread.lock() {
            if let Some(handle) = guard.take() {
                let _ = handle.join();
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_render_thread(
    init_w: u32,
    init_h: u32,
    calibration_file: PathBuf,
    tracking_models_dir: PathBuf,
    dataset_dir: PathBuf,
    shared: Arc<StdMutex<SharedRenderState>>,
    rx: std::sync::mpsc::Receiver<RenderCommand>,
    exchange: Arc<FrameExchange>,
    mic_meter: Arc<MicMeter>,
    vmc_state: VmcState,
    portal_telemetry: Arc<PortalCameraTelemetry>,
    metrics: Arc<RenderMetrics>,
    calibration_state: Arc<StdMutex<CalibrationState>>,
    training_state: Arc<StdMutex<TrainingState>>,
) -> Result<JoinHandle<()>> {
    let handle = thread::Builder::new()
        .name("waytuber-render".to_string())
        .spawn(move || {
            let mut engine = RenderEngine::new(init_w, init_h);
            let mut combiner = TrackingCombiner::new();
            match CalibrationProfile::load(&calibration_file) {
                Ok(profile) => {
                    metrics
                        .calibrated
                        .store(profile.calibrated, Ordering::Relaxed);
                    combiner.set_profile(profile);
                }
                Err(err) => {
                    tracing::warn!("could not load calibration profile: {err:#}");
                }
            }
            if let Ok(mut cs) = calibration_state.lock() {
                *cs = combiner.calibration_state();
            }

            let mut personal_models = PersonalModels::load(&tracking_models_dir);
            metrics
                .eyes_model_loaded
                .store(personal_models.eyes.is_some(), Ordering::Relaxed);
            metrics
                .tongue_model_loaded
                .store(personal_models.tongue.is_some(), Ordering::Relaxed);
            portal_telemetry.set_frame_capture_enabled(personal_models.has_any());

            let initial_dataset = RecordedDataset::load(&dataset_dir).unwrap_or_default();
            let mut training_capture = TrainingCaptureSession::new(initial_dataset);
            if let Ok(mut ts) = training_state.lock() {
                *ts = training_capture.build_state(&personal_models, None);
            }

            let start = Instant::now();
            let mut last_tick = Instant::now();
            let mut fps_window_start = Instant::now();
            let mut fps_window_frames = 0u32;
            let mut rendered_initial = false;

            let handle_calibration = |action: CalibrationCommand,
                                      combiner: &mut TrackingCombiner,
                                      calibration_file: &PathBuf,
                                      shared: &Arc<StdMutex<SharedRenderState>>,
                                      portal_telemetry: &Arc<PortalCameraTelemetry>,
                                      metrics: &Arc<RenderMetrics>,
                                      calibration_state: &Arc<StdMutex<CalibrationState>>|
             -> CalibrationState {
                let (state, saved) = match action {
                    CalibrationCommand::Start => (combiner.start_calibration(), None),
                    CalibrationCommand::Next => combiner.calibration_next(),
                    CalibrationCommand::Back => (combiner.calibration_back(), None),
                    CalibrationCommand::Skip => combiner.calibration_skip(),
                    CalibrationCommand::Cancel => (combiner.cancel_calibration(), None),
                    CalibrationCommand::Reset => {
                        let _ = std::fs::remove_file(calibration_file);
                        metrics.calibrated.store(false, Ordering::Relaxed);
                        (combiner.reset_calibration(), None)
                    }
                };
                if let Some(profile) = saved {
                    if let Err(err) = profile.save(calibration_file) {
                        tracing::error!("failed to save calibration profile: {err:#}");
                    } else {
                        tracing::info!(path = %calibration_file.display(), "saved personal calibration profile");
                    }
                    metrics.calibrated.store(true, Ordering::Relaxed);
                }
                if !state.active {
                    let debug_pref = if let Ok(mut guard) = shared.lock() {
                        guard.calibration_active = false;
                        guard.tracking_config.debug_overlay || guard.training_capture_active
                    } else {
                        false
                    };
                    portal_telemetry.set_debug_enabled(debug_pref);
                }
                if let Ok(mut cs) = calibration_state.lock() {
                    *cs = state.clone();
                }
                state
            };

            let handle_training = |action: TrainingCommand,
                                   capture: &mut TrainingCaptureSession,
                                   models: &mut PersonalModels,
                                   tracking_models_dir: &PathBuf,
                                   dataset_dir: &PathBuf,
                                   shared: &Arc<StdMutex<SharedRenderState>>,
                                   portal_telemetry: &Arc<PortalCameraTelemetry>,
                                   metrics: &Arc<RenderMetrics>,
                                   training_state: &Arc<StdMutex<TrainingState>>|
             -> TrainingState {
                match action {
                    TrainingCommand::StartCapture => {
                        capture.start();
                        portal_telemetry.set_frame_capture_enabled(true);
                    }
                    TrainingCommand::SetRecording(rec) => {
                        capture.set_recording(rec);
                    }
                    TrainingCommand::Next => {
                        capture.next();
                    }
                    TrainingCommand::Back => {
                        capture.back();
                    }
                    TrainingCommand::Redo => {
                        capture.redo_current();
                        let _ = capture.dataset.save(dataset_dir);
                    }
                    TrainingCommand::CancelCapture => {
                        capture.active = false;
                        capture.recording = false;
                        let _ = capture.dataset.save(dataset_dir);
                        portal_telemetry.set_frame_capture_enabled(models.has_any());
                    }
                    TrainingCommand::ExtractDataset { reply } => {
                        capture.active = false;
                        capture.recording = false;
                        let _ = reply.send(capture.dataset.clone());
                    }
                    TrainingCommand::ApplyTrainedModels(new_models) => {
                        *models = new_models;
                        metrics
                            .eyes_model_loaded
                            .store(models.eyes.is_some(), Ordering::Relaxed);
                        metrics
                            .tongue_model_loaded
                            .store(models.tongue.is_some(), Ordering::Relaxed);
                        portal_telemetry.set_frame_capture_enabled(models.has_any());
                        tracing::info!(
                            eyes = models.eyes.is_some(),
                            tongue = models.tongue.is_some(),
                            "hot-reloaded personal neural tracking models"
                        );
                        if let Ok(mut ts) = training_state.lock() {
                            ts.trained_models = models.summaries();
                            return ts.clone();
                        }
                    }
                    TrainingCommand::ResetModels => {
                        capture.active = false;
                        capture.recording = false;
                        capture.dataset.samples.clear();
                        let _ = std::fs::remove_file(dataset_dir.join("dataset.json"));
                        let _ = std::fs::remove_file(tracking_models_dir.join("eyes.onnx"));
                        let _ = std::fs::remove_file(tracking_models_dir.join("eyes.wtm.json"));
                        let _ = std::fs::remove_file(tracking_models_dir.join("tongue.onnx"));
                        let _ = std::fs::remove_file(tracking_models_dir.join("tongue.wtm.json"));
                        *models = PersonalModels::default();
                        metrics.eyes_model_loaded.store(false, Ordering::Relaxed);
                        metrics.tongue_model_loaded.store(false, Ordering::Relaxed);
                        if let Ok(mut guard) = shared.lock() {
                            guard.training_capture_active = false;
                        }
                        portal_telemetry.set_frame_capture_enabled(false);
                    }
                }
                let st = capture.build_state(models, None);
                if let Ok(mut ts) = training_state.lock() {
                    if ts.phase != "training" {
                        *ts = st.clone();
                    }
                }
                st
            };

            loop {
                while let Ok(cmd) = rx.try_recv() {
                    match cmd {
                        RenderCommand::LoadModel { entry, reply } => {
                            let res = engine
                                .load_model(&entry)
                                .map(|info| (info, engine.backend_label()));
                            rendered_initial = false;
                            let _ = reply.send(res);
                        }
                        RenderCommand::Snapshot { path, reply } => {
                            let res = render_once(
                                &mut engine,
                                &mut combiner,
                                &mut training_capture,
                                &personal_models,
                                &calibration_file,
                                &dataset_dir,
                                &shared,
                                &exchange,
                                &mic_meter,
                                &vmc_state,
                                &portal_telemetry,
                                &metrics,
                                &calibration_state,
                                &training_state,
                                start.elapsed().as_secs_f32(),
                                1.0 / 30.0,
                            )
                            .and_then(|_| {
                                engine.last_frame().save_png(&path)?;
                                Ok(path.to_string_lossy().into_owned())
                            });
                            let _ = reply.send(res);
                        }
                        RenderCommand::Calibration { action, reply } => {
                            let st = handle_calibration(
                                action,
                                &mut combiner,
                                &calibration_file,
                                &shared,
                                &portal_telemetry,
                                &metrics,
                                &calibration_state,
                            );
                            let _ = reply.send(st);
                        }
                        RenderCommand::Training { action, reply } => {
                            let st = handle_training(
                                action,
                                &mut training_capture,
                                &mut personal_models,
                                &tracking_models_dir,
                                &dataset_dir,
                                &shared,
                                &portal_telemetry,
                                &metrics,
                                &training_state,
                            );
                            let _ = reply.send(st);
                        }
                        RenderCommand::Recalibrate => {
                            combiner.recalibrate();
                        }
                        RenderCommand::Shutdown => return,
                    }
                }

                let (should_render, fps) = {
                    let guard = shared.lock().expect("render state lock");
                    let active = guard.calibration_active
                        || guard.training_capture_active
                        || (guard.camera_enabled
                            && (guard.camera_streaming || !guard.camera_config.lazy_render));
                    (active || !rendered_initial, guard.camera_config.fps.clamp(5, 120))
                };

                if !should_render {
                    metrics.fps_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
                    match rx.recv_timeout(Duration::from_millis(30)) {
                        Ok(cmd) => match cmd {
                            RenderCommand::LoadModel { entry, reply } => {
                                let res = engine
                                    .load_model(&entry)
                                    .map(|info| (info, engine.backend_label()));
                                rendered_initial = false;
                                let _ = reply.send(res);
                            }
                            RenderCommand::Snapshot { path, reply } => {
                                let res = render_once(
                                    &mut engine,
                                    &mut combiner,
                                    &mut training_capture,
                                    &personal_models,
                                    &calibration_file,
                                    &dataset_dir,
                                    &shared,
                                    &exchange,
                                    &mic_meter,
                                    &vmc_state,
                                    &portal_telemetry,
                                    &metrics,
                                    &calibration_state,
                                    &training_state,
                                    start.elapsed().as_secs_f32(),
                                    1.0 / 30.0,
                                )
                                .and_then(|_| {
                                    engine.last_frame().save_png(&path)?;
                                    Ok(path.to_string_lossy().into_owned())
                                });
                                let _ = reply.send(res);
                            }
                            RenderCommand::Calibration { action, reply } => {
                                let st = handle_calibration(
                                    action,
                                    &mut combiner,
                                    &calibration_file,
                                    &shared,
                                    &portal_telemetry,
                                    &metrics,
                                    &calibration_state,
                                );
                                let _ = reply.send(st);
                            }
                            RenderCommand::Training { action, reply } => {
                                let st = handle_training(
                                    action,
                                    &mut training_capture,
                                    &mut personal_models,
                                    &tracking_models_dir,
                                    &dataset_dir,
                                    &shared,
                                    &portal_telemetry,
                                    &metrics,
                                    &training_state,
                                );
                                let _ = reply.send(st);
                            }
                            RenderCommand::Recalibrate => {
                                combiner.recalibrate();
                            }
                            RenderCommand::Shutdown => return,
                        },
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return,
                    }
                    continue;
                }

                let frame_start = Instant::now();
                let dt = frame_start
                    .duration_since(last_tick)
                    .as_secs_f32()
                    .clamp(0.001, 0.1);
                last_tick = frame_start;

                if let Err(err) = render_once(
                    &mut engine,
                    &mut combiner,
                    &mut training_capture,
                    &personal_models,
                    &calibration_file,
                    &dataset_dir,
                    &shared,
                    &exchange,
                    &mic_meter,
                    &vmc_state,
                    &portal_telemetry,
                    &metrics,
                    &calibration_state,
                    &training_state,
                    start.elapsed().as_secs_f32(),
                    dt,
                ) {
                    tracing::error!("frame render error: {err:#}");
                } else {
                    rendered_initial = true;
                    fps_window_frames += 1;
                    metrics.frames_rendered.fetch_add(1, Ordering::Relaxed);
                }

                let window_elapsed = fps_window_start.elapsed().as_secs_f32();
                if window_elapsed >= 1.0 {
                    let fps_val = fps_window_frames as f32 / window_elapsed;
                    metrics
                        .fps_bits
                        .store(fps_val.to_bits(), Ordering::Relaxed);
                    fps_window_frames = 0;
                    fps_window_start = Instant::now();
                }

                let target_frame_dur = Duration::from_nanos(1_000_000_000u64 / fps as u64);
                let elapsed = frame_start.elapsed();
                if elapsed < target_frame_dur {
                    thread::sleep(target_frame_dur - elapsed);
                }
            }
        })?;
    Ok(handle)
}

#[allow(clippy::too_many_arguments)]
fn render_once(
    engine: &mut RenderEngine,
    combiner: &mut TrackingCombiner,
    training_capture: &mut TrainingCaptureSession,
    personal_models: &PersonalModels,
    calibration_file: &PathBuf,
    dataset_dir: &PathBuf,
    shared: &Arc<StdMutex<SharedRenderState>>,
    exchange: &Arc<FrameExchange>,
    mic_meter: &Arc<MicMeter>,
    vmc_state: &VmcState,
    portal_telemetry: &Arc<PortalCameraTelemetry>,
    metrics: &Arc<RenderMetrics>,
    calibration_state: &Arc<StdMutex<CalibrationState>>,
    training_state: &Arc<StdMutex<TrainingState>>,
    time_sec: f32,
    dt: f32,
) -> Result<()> {
    let (cam_cfg, track_cfg, pose, manual_expressions, cal_active, train_cap_active) = {
        let guard = shared.lock().expect("render state lock");
        (
            guard.camera_config.clone(),
            guard.tracking_config.clone(),
            guard.pose.clone(),
            guard.manual_expressions.clone(),
            guard.calibration_active,
            guard.training_capture_active,
        )
    };

    let show_debug = track_cfg.debug_overlay || cal_active || train_cap_active;
    let mut face_sample = portal_telemetry.sample();
    let latest_frame = if show_debug || train_cap_active || personal_models.has_any() {
        portal_telemetry.latest_frame()
    } else {
        None
    };

    if training_capture.active {
        let emote_completed = training_capture.tick(dt, latest_frame.as_deref(), &face_sample);
        if emote_completed {
            let _ = training_capture.dataset.save(dataset_dir);
        }
        if let Ok(mut ts) = training_state.lock() {
            if ts.phase != "training" {
                *ts = training_capture.build_state(personal_models, None);
            }
        }
    } else if personal_models.has_any() {
        if let Some(ref frame) = latest_frame {
            personal_models.apply_to_sample(frame, &mut face_sample);
        }
    }

    if combiner.is_calibrating() {
        if let Some(saved_profile) = combiner.tick_calibration(dt, &face_sample) {
            if let Err(err) = saved_profile.save(calibration_file) {
                tracing::error!("failed to save calibration profile: {err:#}");
            } else {
                tracing::info!(path = %calibration_file.display(), "saved personal calibration profile");
            }
            metrics.calibrated.store(true, Ordering::Relaxed);
            if let Ok(mut guard) = shared.lock() {
                guard.calibration_active = false;
            }
            portal_telemetry.set_debug_enabled(track_cfg.debug_overlay || train_cap_active);
        }
        if let Ok(mut cs) = calibration_state.lock() {
            *cs = combiner.calibration_state();
        }
    }

    let ext = ExternalTrackingInput {
        mic_rms: mic_meter.rms(),
        mic_zcr: mic_meter.zcr(),
        face: face_sample.clone(),
        vmc: vmc_state.snapshot(),
        manual_expressions,
    };

    let tracking = combiner.update(dt, &track_cfg, pose.frozen, &ext);
    metrics.talking.store(tracking.talking, Ordering::Relaxed);

    engine.render_frame(
        cam_cfg.width,
        cam_cfg.height,
        cam_cfg.background,
        time_sec,
        dt,
        tracking,
        &pose,
    )?;
    if show_debug {
        waytuber_render::debug_overlay::draw_debug_overlay(
            engine.last_frame_mut(),
            latest_frame.as_deref(),
            &face_sample,
            tracking,
        );
    }
    let fb = engine.last_frame();
    exchange.update_rgba(fb.width, fb.height, &fb.rgba);
    Ok(())
}

pub struct WaytuberDbus {
    controller: Arc<DaemonController>,
}

impl WaytuberDbus {
    pub fn new(controller: Arc<DaemonController>) -> Self {
        Self { controller }
    }
}

fn to_fdo_err(err: anyhow::Error) -> fdo::Error {
    fdo::Error::Failed(format!("{err:#}"))
}

#[interface(name = "io.github.waytuber.Daemon")]
impl WaytuberDbus {
    async fn get_status(&self) -> fdo::Result<String> {
        let st = self.controller.status().await;
        serde_json::to_string(&st).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn list_models(&self) -> fdo::Result<String> {
        let models = self.controller.list_models().await;
        serde_json::to_string(&models).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn load_model(&self, spec: &str) -> fdo::Result<String> {
        let model = self.controller.load_model(spec).await.map_err(to_fdo_err)?;
        serde_json::to_string(&model).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn pick_model(&self) -> fdo::Result<String> {
        let picked = self
            .controller
            .pick_model_via_portal()
            .await
            .map_err(to_fdo_err)?;
        serde_json::to_string(&picked).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn set_camera_enabled(&self, enabled: bool) -> fdo::Result<String> {
        let st = self
            .controller
            .set_camera_enabled(enabled)
            .await
            .map_err(to_fdo_err)?;
        serde_json::to_string(&st).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn toggle_camera(&self) -> fdo::Result<String> {
        let st = self.controller.toggle_camera().await.map_err(to_fdo_err)?;
        serde_json::to_string(&st).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn configure_camera(
        &self,
        width: u32,
        height: u32,
        fps: u32,
        background: &str,
        lazy_render: bool,
    ) -> fdo::Result<String> {
        let st = self
            .controller
            .configure_camera(width, height, fps, background, lazy_render)
            .await
            .map_err(to_fdo_err)?;
        serde_json::to_string(&st).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn set_expression(
        &self,
        name: &str,
        weight: f64,
        exclusive: bool,
    ) -> fdo::Result<String> {
        let st = self
            .controller
            .set_expression(name, weight as f32, exclusive)
            .await
            .map_err(to_fdo_err)?;
        serde_json::to_string(&st).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn cycle_expression(&self) -> fdo::Result<String> {
        let st = self.controller.cycle_expression().await.map_err(to_fdo_err)?;
        serde_json::to_string(&st).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    #[allow(clippy::too_many_arguments)]
    async fn set_pose(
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
    ) -> fdo::Result<String> {
        let st = self
            .controller
            .set_pose(PoseOverride {
                yaw_deg: yaw_deg as f32,
                pitch_deg: pitch_deg as f32,
                roll_deg: roll_deg as f32,
                zoom: zoom as f32,
                offset_x: offset_x as f32,
                offset_y: offset_y as f32,
                look_x: look_x as f32,
                look_y: look_y as f32,
                frozen,
            })
            .await
            .map_err(to_fdo_err)?;
        serde_json::to_string(&st).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn reset_pose(&self) -> fdo::Result<String> {
        let st = self.controller.recalibrate().await.map_err(to_fdo_err)?;
        serde_json::to_string(&st).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn recalibrate(&self) -> fdo::Result<String> {
        let st = self.controller.recalibrate().await.map_err(to_fdo_err)?;
        serde_json::to_string(&st).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn start_calibration(&self) -> fdo::Result<String> {
        let st = self
            .controller
            .start_calibration()
            .await
            .map_err(to_fdo_err)?;
        serde_json::to_string(&st).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn calibration_next(&self) -> fdo::Result<String> {
        let st = self
            .controller
            .calibration_next()
            .await
            .map_err(to_fdo_err)?;
        serde_json::to_string(&st).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn calibration_back(&self) -> fdo::Result<String> {
        let st = self
            .controller
            .calibration_back()
            .await
            .map_err(to_fdo_err)?;
        serde_json::to_string(&st).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn calibration_skip(&self) -> fdo::Result<String> {
        let st = self
            .controller
            .calibration_skip()
            .await
            .map_err(to_fdo_err)?;
        serde_json::to_string(&st).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn cancel_calibration(&self) -> fdo::Result<String> {
        let st = self
            .controller
            .cancel_calibration()
            .await
            .map_err(to_fdo_err)?;
        serde_json::to_string(&st).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn reset_calibration(&self) -> fdo::Result<String> {
        let st = self
            .controller
            .reset_calibration()
            .await
            .map_err(to_fdo_err)?;
        serde_json::to_string(&st).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn get_calibration_state(&self) -> fdo::Result<String> {
        let st = self.controller.calibration_state();
        serde_json::to_string(&st).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn start_training_capture(&self) -> fdo::Result<String> {
        let st = self
            .controller
            .start_training_capture()
            .await
            .map_err(to_fdo_err)?;
        serde_json::to_string(&st).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn training_set_recording(&self, recording: bool) -> fdo::Result<String> {
        let st = self
            .controller
            .training_set_recording(recording)
            .await
            .map_err(to_fdo_err)?;
        serde_json::to_string(&st).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn training_next(&self) -> fdo::Result<String> {
        let st = self
            .controller
            .training_next()
            .await
            .map_err(to_fdo_err)?;
        serde_json::to_string(&st).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn training_back(&self) -> fdo::Result<String> {
        let st = self
            .controller
            .training_back()
            .await
            .map_err(to_fdo_err)?;
        serde_json::to_string(&st).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn training_redo(&self) -> fdo::Result<String> {
        let st = self
            .controller
            .training_redo()
            .await
            .map_err(to_fdo_err)?;
        serde_json::to_string(&st).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn start_training_run(&self) -> fdo::Result<String> {
        let st = self
            .controller
            .start_training_run()
            .await
            .map_err(to_fdo_err)?;
        serde_json::to_string(&st).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn cancel_training(&self) -> fdo::Result<String> {
        let st = self
            .controller
            .cancel_training()
            .await
            .map_err(to_fdo_err)?;
        serde_json::to_string(&st).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn reset_trained_models(&self) -> fdo::Result<String> {
        let st = self
            .controller
            .reset_trained_models()
            .await
            .map_err(to_fdo_err)?;
        serde_json::to_string(&st).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn get_training_state(&self) -> fdo::Result<String> {
        let st = self.controller.training_state();
        serde_json::to_string(&st).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    #[allow(clippy::too_many_arguments)]
    async fn configure_tracking(
        &self,
        mic_enabled: bool,
        mic_threshold: f64,
        mic_gain: f64,
        vmc_enabled: bool,
        vmc_port: u16,
        camera_portal_enabled: bool,
        idle_enabled: bool,
    ) -> fdo::Result<String> {
        let (camera_device, debug_overlay) = {
            let inner = self.controller.inner.lock().await;
            (
                inner.config.tracking.camera_device.clone(),
                inner.config.tracking.debug_overlay,
            )
        };
        let st = self
            .controller
            .configure_tracking(TrackingConfig {
                mic_enabled,
                mic_threshold: mic_threshold as f32,
                mic_gain: mic_gain as f32,
                vmc_enabled,
                vmc_port,
                camera_portal_enabled,
                idle_enabled,
                camera_device,
                debug_overlay,
            })
            .await
            .map_err(to_fdo_err)?;
        serde_json::to_string(&st).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn set_tracking_camera(&self, device: &str) -> fdo::Result<String> {
        let st = self
            .controller
            .set_tracking_camera(device)
            .await
            .map_err(to_fdo_err)?;
        serde_json::to_string(&st).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn set_debug_overlay(&self, enabled: bool) -> fdo::Result<String> {
        let st = self
            .controller
            .set_debug_overlay(enabled)
            .await
            .map_err(to_fdo_err)?;
        serde_json::to_string(&st).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn set_notifications_enabled(&self, enabled: bool) -> bool {
        self.controller.set_notifications_enabled(enabled).await
    }

    async fn snapshot(&self, path: &str) -> fdo::Result<String> {
        self.controller
            .snapshot(PathBuf::from(path))
            .await
            .map_err(to_fdo_err)
    }

    async fn bind_global_shortcuts(&self) -> fdo::Result<String> {
        let bound = self
            .controller
            .bind_global_shortcuts()
            .await
            .map_err(to_fdo_err)?;
        serde_json::to_string(&bound).map_err(|e| fdo::Error::Failed(e.to_string()))
    }

    async fn request_background(&self, autostart: bool) -> fdo::Result<bool> {
        waytuber_portals::request_background(autostart)
            .await
            .map_err(to_fdo_err)
    }

    async fn shutdown(&self) {
        self.controller.request_shutdown();
    }

    #[zbus(property)]
    async fn camera_enabled(&self) -> bool {
        self.controller.inner.lock().await.camera.is_some()
    }

    #[zbus(property)]
    async fn camera_streaming(&self) -> bool {
        self.controller
            .inner
            .lock()
            .await
            .camera
            .as_ref()
            .is_some_and(|c| c.is_streaming())
    }

    #[zbus(property)]
    async fn active_model_id(&self) -> String {
        self.controller.inner.lock().await.active_model.id.clone()
    }

    #[zbus(property)]
    async fn active_model_name(&self) -> String {
        self.controller.inner.lock().await.active_model.name.clone()
    }

    #[zbus(property)]
    async fn active_expression(&self) -> String {
        self.controller.inner.lock().await.active_expression.clone()
    }

    #[zbus(property)]
    async fn pipewire_node_id(&self) -> u32 {
        self.controller
            .inner
            .lock()
            .await
            .camera
            .as_ref()
            .and_then(|c| c.node_id())
            .unwrap_or(0)
    }

    #[zbus(signal)]
    pub async fn event(emitter: &SignalEmitter<'_>, event_json: &str) -> zbus::Result<()>;
}
