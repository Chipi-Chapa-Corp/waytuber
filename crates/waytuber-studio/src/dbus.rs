use anyhow::{Context, Result};
use std::sync::mpsc;
use std::thread;
use waytuber_core::{
    CalibrationState, DBUS_OBJECT_PATH, DBUS_SERVICE_NAME, DaemonStatus, ModelEntry, PoseOverride,
    TrackingConfig, TrainingState,
};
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
    fn configure_camera(
        &self,
        width: u32,
        height: u32,
        fps: u32,
        background: &str,
        lazy_render: bool,
    ) -> zbus::Result<String>;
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
    fn set_debug_overlay(&self, enabled: bool) -> zbus::Result<String>;
    fn start_calibration(&self) -> zbus::Result<String>;
    fn calibration_next(&self) -> zbus::Result<String>;
    fn calibration_back(&self) -> zbus::Result<String>;
    fn calibration_skip(&self) -> zbus::Result<String>;
    fn cancel_calibration(&self) -> zbus::Result<String>;
    fn reset_calibration(&self) -> zbus::Result<String>;
    fn get_calibration_state(&self) -> zbus::Result<String>;
    fn start_training_capture(&self) -> zbus::Result<String>;
    fn training_set_recording(&self, recording: bool) -> zbus::Result<String>;
    fn training_next(&self) -> zbus::Result<String>;
    fn training_back(&self) -> zbus::Result<String>;
    fn training_redo(&self) -> zbus::Result<String>;
    fn start_training_run(&self) -> zbus::Result<String>;
    fn cancel_training(&self) -> zbus::Result<String>;
    fn reset_trained_models(&self) -> zbus::Result<String>;
    fn get_training_state(&self) -> zbus::Result<String>;
}

#[derive(Debug)]
pub enum DaemonResponse {
    Snapshot {
        status: DaemonStatus,
        models: Vec<ModelEntry>,
        calibration: CalibrationState,
        training: TrainingState,
    },
    Poll {
        status: DaemonStatus,
        calibration: CalibrationState,
        training: TrainingState,
    },
    Calibration(CalibrationState),
    Training(TrainingState),
    Status(DaemonStatus),
    Error(String),
}

pub enum DaemonRequest {
    RefreshAll,
    PollFast,
    SetCameraEnabled(bool),
    ConfigureCamera {
        width: u32,
        height: u32,
        fps: u32,
        background: String,
        lazy_render: bool,
    },
    LoadModel(String),
    PickModel,
    ConfigureTracking(TrackingConfig),
    SetTrackingCamera(String),
    SetDebugOverlay(bool),
    SetPose(PoseOverride),
    ResetPose,
    StartCalibration,
    CalibrationNext,
    CalibrationBack,
    CalibrationSkip,
    CancelCalibration,
    ResetCalibration,
    StartTrainingCapture,
    TrainingSetRecording(bool),
    TrainingNext,
    TrainingBack,
    TrainingRedo,
    StartTrainingRun,
    CancelTraining,
    ResetTrainedModels,
}

#[derive(Clone)]
pub struct DaemonClient {
    tx: mpsc::Sender<DaemonRequest>,
}

impl DaemonClient {
    pub fn spawn() -> (Self, mpsc::Receiver<DaemonResponse>) {
        let (req_tx, req_rx) = mpsc::channel::<DaemonRequest>();
        let (res_tx, res_rx) = mpsc::channel::<DaemonResponse>();

        thread::Builder::new()
            .name("waytuber-studio-dbus".to_string())
            .spawn(move || {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("studio tokio runtime");
                rt.block_on(async move {
                    let mut proxy: Option<WaytuberDaemonProxy<'static>> = None;
                    while let Ok(req) = req_rx.recv() {
                        if proxy.is_none() {
                            match connect_proxy().await {
                                Ok(p) => proxy = Some(p),
                                Err(err) => {
                                    let _ = res_tx.send(DaemonResponse::Error(format!("{err:#}")));
                                    continue;
                                }
                            }
                        }
                        let Some(ref p) = proxy else { continue };
                        let resp = handle_request(p, req).await;
                        if matches!(resp, DaemonResponse::Error(_)) {
                            proxy = None;
                        }
                        let _ = res_tx.send(resp);
                    }
                });
            })
            .expect("spawning dbus worker");

        (Self { tx: req_tx }, res_rx)
    }

    pub fn send(&self, req: DaemonRequest) {
        let _ = self.tx.send(req);
    }
}

async fn connect_proxy() -> Result<WaytuberDaemonProxy<'static>> {
    let conn = zbus::Connection::session()
        .await
        .context("connecting to session D-Bus")?;
    WaytuberDaemonProxy::builder(&conn)
        .destination(DBUS_SERVICE_NAME)
        .path(DBUS_OBJECT_PATH)
        .build()
        .await
        .context("connecting to io.github.waytuber.Daemon")
}

async fn handle_request(p: &WaytuberDaemonProxy<'_>, req: DaemonRequest) -> DaemonResponse {
    let res: Result<DaemonResponse> = async {
        match req {
            DaemonRequest::RefreshAll => {
                let status: DaemonStatus = serde_json::from_str(&p.get_status().await?)?;
                let models: Vec<ModelEntry> = serde_json::from_str(&p.list_models().await?)?;
                let calibration: CalibrationState =
                    serde_json::from_str(&p.get_calibration_state().await?)?;
                let training: TrainingState =
                    serde_json::from_str(&p.get_training_state().await?)?;
                Ok(DaemonResponse::Snapshot {
                    status,
                    models,
                    calibration,
                    training,
                })
            }
            DaemonRequest::PollFast => {
                let status: DaemonStatus = serde_json::from_str(&p.get_status().await?)?;
                let calibration: CalibrationState =
                    serde_json::from_str(&p.get_calibration_state().await?)?;
                let training: TrainingState =
                    serde_json::from_str(&p.get_training_state().await?)?;
                Ok(DaemonResponse::Poll {
                    status,
                    calibration,
                    training,
                })
            }
            DaemonRequest::SetCameraEnabled(v) => {
                let st = serde_json::from_str(&p.set_camera_enabled(v).await?)?;
                Ok(DaemonResponse::Status(st))
            }
            DaemonRequest::ConfigureCamera {
                width,
                height,
                fps,
                background,
                lazy_render,
            } => {
                let st = serde_json::from_str(
                    &p.configure_camera(width, height, fps, &background, lazy_render)
                        .await?,
                )?;
                Ok(DaemonResponse::Status(st))
            }
            DaemonRequest::LoadModel(spec) => {
                let _ = p.load_model(&spec).await?;
                let st = serde_json::from_str(&p.get_status().await?)?;
                Ok(DaemonResponse::Status(st))
            }
            DaemonRequest::PickModel => {
                let _ = p.pick_model().await?;
                let status: DaemonStatus = serde_json::from_str(&p.get_status().await?)?;
                let models: Vec<ModelEntry> = serde_json::from_str(&p.list_models().await?)?;
                let calibration: CalibrationState =
                    serde_json::from_str(&p.get_calibration_state().await?)?;
                let training: TrainingState =
                    serde_json::from_str(&p.get_training_state().await?)?;
                Ok(DaemonResponse::Snapshot {
                    status,
                    models,
                    calibration,
                    training,
                })
            }
            DaemonRequest::ConfigureTracking(c) => {
                let st = serde_json::from_str(
                    &p.configure_tracking(
                        c.mic_enabled,
                        c.mic_threshold as f64,
                        c.mic_gain as f64,
                        c.vmc_enabled,
                        c.vmc_port,
                        c.camera_portal_enabled,
                        c.idle_enabled,
                    )
                    .await?,
                )?;
                Ok(DaemonResponse::Status(st))
            }
            DaemonRequest::SetTrackingCamera(dev) => {
                let st = serde_json::from_str(&p.set_tracking_camera(&dev).await?)?;
                Ok(DaemonResponse::Status(st))
            }
            DaemonRequest::SetDebugOverlay(v) => {
                let st = serde_json::from_str(&p.set_debug_overlay(v).await?)?;
                Ok(DaemonResponse::Status(st))
            }
            DaemonRequest::SetPose(pose) => {
                let st = serde_json::from_str(
                    &p.set_pose(
                        pose.yaw_deg as f64,
                        pose.pitch_deg as f64,
                        pose.roll_deg as f64,
                        pose.zoom as f64,
                        pose.offset_x as f64,
                        pose.offset_y as f64,
                        pose.look_x as f64,
                        pose.look_y as f64,
                        pose.frozen,
                    )
                    .await?,
                )?;
                Ok(DaemonResponse::Status(st))
            }
            DaemonRequest::ResetPose => {
                let st = serde_json::from_str(&p.reset_pose().await?)?;
                Ok(DaemonResponse::Status(st))
            }
            DaemonRequest::StartCalibration => {
                Ok(DaemonResponse::Calibration(serde_json::from_str(
                    &p.start_calibration().await?,
                )?))
            }
            DaemonRequest::CalibrationNext => {
                Ok(DaemonResponse::Calibration(serde_json::from_str(
                    &p.calibration_next().await?,
                )?))
            }
            DaemonRequest::CalibrationBack => {
                Ok(DaemonResponse::Calibration(serde_json::from_str(
                    &p.calibration_back().await?,
                )?))
            }
            DaemonRequest::CalibrationSkip => {
                Ok(DaemonResponse::Calibration(serde_json::from_str(
                    &p.calibration_skip().await?,
                )?))
            }
            DaemonRequest::CancelCalibration => {
                Ok(DaemonResponse::Calibration(serde_json::from_str(
                    &p.cancel_calibration().await?,
                )?))
            }
            DaemonRequest::ResetCalibration => {
                Ok(DaemonResponse::Calibration(serde_json::from_str(
                    &p.reset_calibration().await?,
                )?))
            }
            DaemonRequest::StartTrainingCapture => {
                Ok(DaemonResponse::Training(serde_json::from_str(
                    &p.start_training_capture().await?,
                )?))
            }
            DaemonRequest::TrainingSetRecording(rec) => {
                Ok(DaemonResponse::Training(serde_json::from_str(
                    &p.training_set_recording(rec).await?,
                )?))
            }
            DaemonRequest::TrainingNext => {
                Ok(DaemonResponse::Training(serde_json::from_str(
                    &p.training_next().await?,
                )?))
            }
            DaemonRequest::TrainingBack => {
                Ok(DaemonResponse::Training(serde_json::from_str(
                    &p.training_back().await?,
                )?))
            }
            DaemonRequest::TrainingRedo => {
                Ok(DaemonResponse::Training(serde_json::from_str(
                    &p.training_redo().await?,
                )?))
            }
            DaemonRequest::StartTrainingRun => {
                Ok(DaemonResponse::Training(serde_json::from_str(
                    &p.start_training_run().await?,
                )?))
            }
            DaemonRequest::CancelTraining => {
                Ok(DaemonResponse::Training(serde_json::from_str(
                    &p.cancel_training().await?,
                )?))
            }
            DaemonRequest::ResetTrainedModels => {
                Ok(DaemonResponse::Training(serde_json::from_str(
                    &p.reset_trained_models().await?,
                )?))
            }
        }
    }
    .await;

    match res {
        Ok(r) => r,
        Err(err) => DaemonResponse::Error(format!("{err:#}")),
    }
}
