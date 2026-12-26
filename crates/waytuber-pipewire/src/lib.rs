pub mod audio;
pub mod camera;
pub mod capture;

pub use audio::{MicMeter, MicMonitorHandle};
pub use camera::{FrameExchange, Screen, VirtualCameraHandle};
pub use capture::{PortalCameraHandle, PortalCameraTelemetry, TrackedFrame};

pub fn init_pipewire() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        pipewire::init();
    });
}
