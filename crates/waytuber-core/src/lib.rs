pub mod config;
pub mod dbus;
pub mod manifest;
pub mod types;

pub use config::{AppPaths, WaytuberConfig};
pub use dbus::{DBUS_INTERFACE_NAME, DBUS_OBJECT_PATH, DBUS_SERVICE_NAME};
pub use manifest::{PngTuberManifest, discover_models, resolve_model_spec};
pub use types::{
    CalibrationCheckItem, CalibrationState, CameraConfig, ColorRgba, DaemonEvent, DaemonStatus,
    FaceCropAnchors, FaceTrackingSample, ModelEntry, ModelKind, PortalCapabilities, PoseOverride,
    TrackingConfig, TrackingFrame, TrackingStatus, TrainedModelSummary, TrainingEmoteProgress,
    TrainingState,
};
