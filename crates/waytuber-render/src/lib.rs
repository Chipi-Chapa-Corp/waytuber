pub mod debug_overlay;
pub mod extensions;
pub mod pngtuber;
pub mod vrm;

use anyhow::{Result, anyhow};
use std::path::Path;
use waytuber_core::{ColorRgba, ModelEntry, ModelKind, PoseOverride, TrackingFrame};

pub struct FrameBuffer {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl FrameBuffer {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            rgba: vec![0; (width * height * 4) as usize],
        }
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if self.width != width || self.height != height {
            self.width = width;
            self.height = height;
            self.rgba.resize((width * height * 4) as usize, 0);
        }
    }

    pub fn clear(&mut self, color: ColorRgba) {
        let px = [color.r, color.g, color.b, color.a];
        for chunk in self.rgba.chunks_exact_mut(4) {
            chunk.copy_from_slice(&px);
        }
    }

    pub fn save_png(&self, path: &Path) -> Result<()> {
        let img = image::RgbaImage::from_raw(self.width, self.height, self.rgba.clone())
            .ok_or_else(|| anyhow!("frame buffer dimensions mismatch"))?;
        img.save(path)?;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RenderTimings {
    pub physics_ms: f32,
    pub encode_ms: f32,
    pub gpu_readback_ms: f32,
}

pub struct RenderContext {
    pub width: u32,
    pub height: u32,
    pub background: ColorRgba,
    pub time_sec: f32,
    pub dt: f32,
}

pub trait AvatarBackend: Send {
    fn model_info(&self) -> ModelEntry;
    fn backend_label(&self) -> String;
    fn last_timings(&self) -> RenderTimings {
        RenderTimings::default()
    }
    fn render(
        &mut self,
        ctx: &RenderContext,
        tracking: &TrackingFrame,
        pose: &PoseOverride,
        out: &mut FrameBuffer,
    ) -> Result<()>;
}

pub struct RenderEngine {
    active: Option<Box<dyn AvatarBackend>>,
    gpu: Option<vrm::SharedGpu>,
    frame: FrameBuffer,
}

impl RenderEngine {
    pub fn new(width: u32, height: u32) -> Self {
        let gpu = match vrm::SharedGpu::init() {
            Ok(g) => Some(g),
            Err(err) => {
                tracing::warn!("wgpu headless GPU init failed: {err:#}");
                None
            }
        };
        Self {
            active: None,
            gpu,
            frame: FrameBuffer::new(width, height),
        }
    }

    pub fn load_model(&mut self, entry: &ModelEntry) -> Result<ModelEntry> {
        let backend: Box<dyn AvatarBackend> = match entry.kind {
            ModelKind::PngTuber => {
                Box::new(pngtuber::PngTuberAvatar::load(Path::new(&entry.source))?)
            }
            ModelKind::Vrm | ModelKind::Gltf => {
                let gpu = match &self.gpu {
                    Some(g) => g.clone(),
                    None => {
                        let g = vrm::SharedGpu::init()?;
                        self.gpu = Some(g.clone());
                        g
                    }
                };
                Box::new(vrm::VrmAvatar::load(Path::new(&entry.source), entry.kind, gpu)?)
            }
        };
        let info = backend.model_info();
        self.active = Some(backend);
        Ok(info)
    }

    pub fn active_model(&self) -> Option<ModelEntry> {
        self.active.as_ref().map(|a| a.model_info())
    }

    pub fn backend_label(&self) -> String {
        self.active
            .as_ref()
            .map(|a| a.backend_label())
            .unwrap_or_else(|| "none".to_string())
    }

    pub fn render_frame(
        &mut self,
        width: u32,
        height: u32,
        background: ColorRgba,
        time_sec: f32,
        dt: f32,
        tracking: &TrackingFrame,
        pose: &PoseOverride,
    ) -> Result<&FrameBuffer> {
        self.frame.resize(width, height);
        let ctx = RenderContext {
            width,
            height,
            background,
            time_sec,
            dt,
        };
        if let Some(active) = &mut self.active {
            active.render(&ctx, tracking, pose, &mut self.frame)?;
        } else {
            self.frame.clear(background);
        }
        Ok(&self.frame)
    }

    pub fn last_frame(&self) -> &FrameBuffer {
        &self.frame
    }

    pub fn last_frame_mut(&mut self) -> &mut FrameBuffer {
        &mut self.frame
    }

    pub fn last_timings(&self) -> RenderTimings {
        self.active
            .as_ref()
            .map(|a| a.last_timings())
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use waytuber_core::manifest::inspect_model_path;

    #[test]
    fn renders_seed_san_vrm_with_skinning_and_morphs() {
        let path = Path::new("../../assets/Seed-san.vrm");
        if !path.is_file() {
            return;
        }
        let mut engine = RenderEngine::new(320, 240);
        let entry = inspect_model_path(path).unwrap();
        let loaded = engine.load_model(&entry).unwrap();
        assert!(loaded.expressions.contains(&"aa".to_string()) || loaded.expressions.contains(&"happy".to_string()));
        assert!(loaded.bones.contains(&"head".to_string()));

        let mut tracking = TrackingFrame::default();
        tracking.mouth_aa = 0.85;
        tracking.mouth_open = 0.85;
        tracking.head_yaw = 0.2;
        tracking.expressions.insert("happy".into(), 0.9);
        tracking
            .bone_rotations
            .insert("leftUpperArm".into(), [0.0, 0.0, 0.25, 0.968]);
        tracking
            .bone_rotations
            .insert("leftIndexProximal".into(), [0.0, 0.0, -0.35, 0.937]);
        let fb = engine
            .render_frame(
                320,
                240,
                ColorRgba::DEFAULT_STUDIO,
                1.0,
                1.0 / 30.0,
                &tracking,
                &PoseOverride::default(),
            )
            .unwrap();
        let first_frame = fb.rgba.clone();
        let first = &first_frame[0..4];
        assert!(first_frame.chunks_exact(4).any(|p| p != first));

        tracking.head_yaw = -0.35;
        engine
            .render_frame(
                320,
                240,
                ColorRgba::DEFAULT_STUDIO,
                1.033,
                1.0 / 30.0,
                &tracking,
                &PoseOverride::default(),
            )
            .unwrap();
        let fb3 = engine
            .render_frame(
                320,
                240,
                ColorRgba::DEFAULT_STUDIO,
                1.066,
                1.0 / 30.0,
                &tracking,
                &PoseOverride::default(),
            )
            .unwrap();
        assert_ne!(fb3.rgba, first_frame);
    }

    #[test]
    fn renders_sigrid_vrm_with_waytuber_extensions_if_available() {
        let Ok(sigrid_path) = std::env::var("WAYTUBER_TEST_SIGRID") else {
            return;
        };
        let path = Path::new(&sigrid_path);
        if !path.is_file() {
            return;
        }
        let mut engine = RenderEngine::new(320, 240);
        let entry = inspect_model_path(path).unwrap();
        let loaded = engine.load_model(&entry).unwrap();
        assert!(loaded.bones.contains(&"head".to_string()));
        assert!(loaded.bones.contains(&"leftHand".to_string()));

        let mut tracking = TrackingFrame::default();
        tracking.arkit.insert("jawOpen".into(), 0.55);
        tracking.arkit.insert("mouthSmileLeft".into(), 0.65);
        tracking.arkit.insert("mouthSmileRight".into(), 0.65);
        tracking.arkit.insert("browInnerUp".into(), 0.4);

        let fb = engine
            .render_frame(
                320,
                240,
                ColorRgba::DEFAULT_STUDIO,
                0.033,
                1.0 / 30.0,
                &tracking,
                &PoseOverride::default(),
            )
            .unwrap();
        let first = &fb.rgba[0..4];
        assert!(fb.rgba.chunks_exact(4).any(|p| p != first));
    }
}
