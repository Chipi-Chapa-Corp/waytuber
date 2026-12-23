pub mod pngtuber;
pub mod procedural;
pub mod vrm;

use anyhow::Result;
use std::path::Path;
use waytuber_core::{
    ColorRgba, ModelEntry, ModelKind, PoseOverride, TrackingFrame,
    manifest::{BUILTIN_NEON_FOX, BUILTIN_WAYTUBER_CHAN},
};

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

    pub fn write_bgrx_into(&self, dst: &mut [u8], dst_stride: usize) {
        let row_bytes = (self.width as usize) * 4;
        for y in 0..self.height as usize {
            let src_row = &self.rgba[y * row_bytes..(y + 1) * row_bytes];
            let dst_row = &mut dst[y * dst_stride..y * dst_stride + row_bytes];
            for (s, d) in src_row.chunks_exact(4).zip(dst_row.chunks_exact_mut(4)) {
                d[0] = s[2];
                d[1] = s[1];
                d[2] = s[0];
                d[3] = 255;
            }
        }
    }

    pub fn save_png(&self, path: &Path) -> Result<()> {
        let img = image::RgbaImage::from_raw(self.width, self.height, self.rgba.clone())
            .ok_or_else(|| anyhow::anyhow!("frame buffer dimensions mismatch"))?;
        img.save(path)?;
        Ok(())
    }
}

pub struct RenderContext {
    pub width: u32,
    pub height: u32,
    pub background: ColorRgba,
    pub time_sec: f32,
    pub accent_rgb: [u8; 3],
}

pub trait AvatarBackend: Send {
    fn model_info(&self) -> ModelEntry;
    fn backend_label(&self) -> String;
    fn render(
        &mut self,
        ctx: &RenderContext,
        tracking: &TrackingFrame,
        pose: &PoseOverride,
        out: &mut FrameBuffer,
    ) -> Result<()>;
}

pub struct RenderEngine {
    active: Box<dyn AvatarBackend>,
    gpu: Option<vrm::SharedGpu>,
    frame: FrameBuffer,
    accent_rgb: [u8; 3],
}

impl RenderEngine {
    pub fn new(width: u32, height: u32) -> Self {
        let gpu = match vrm::SharedGpu::init() {
            Ok(g) => Some(g),
            Err(err) => {
                tracing::warn!("wgpu headless GPU init unavailable ({err}); 2D/builtin models still work");
                None
            }
        };
        let active: Box<dyn AvatarBackend> =
            Box::new(procedural::ProceduralAvatar::new(procedural::ProceduralStyle::WaytuberChan));
        Self {
            active,
            gpu,
            frame: FrameBuffer::new(width, height),
            accent_rgb: [120, 185, 255],
        }
    }

    pub fn set_accent_rgb(&mut self, rgb: [u8; 3]) {
        self.accent_rgb = rgb;
    }

    pub fn load_model(&mut self, entry: &ModelEntry) -> Result<ModelEntry> {
        let backend: Box<dyn AvatarBackend> = match entry.kind {
            ModelKind::Builtin => {
                let style = if entry.source == BUILTIN_NEON_FOX || entry.id == "neon-fox" {
                    procedural::ProceduralStyle::NeonFox
                } else {
                    debug_assert!(
                        entry.source == BUILTIN_WAYTUBER_CHAN || entry.id == "waytuber-chan"
                    );
                    procedural::ProceduralStyle::WaytuberChan
                };
                Box::new(procedural::ProceduralAvatar::new(style))
            }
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
        self.active = backend;
        Ok(info)
    }

    pub fn active_model(&self) -> ModelEntry {
        self.active.model_info()
    }

    pub fn backend_label(&self) -> String {
        self.active.backend_label()
    }

    pub fn render_frame(
        &mut self,
        width: u32,
        height: u32,
        background: ColorRgba,
        time_sec: f32,
        tracking: &TrackingFrame,
        pose: &PoseOverride,
    ) -> Result<&FrameBuffer> {
        self.frame.resize(width, height);
        let ctx = RenderContext {
            width,
            height,
            background,
            time_sec,
            accent_rgb: self.accent_rgb,
        };
        self.active.render(&ctx, tracking, pose, &mut self.frame)?;
        Ok(&self.frame)
    }

    pub fn last_frame(&self) -> &FrameBuffer {
        &self.frame
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use waytuber_core::{manifest::inspect_model_path, sample};

    fn non_uniform_pixels(rgba: &[u8]) -> bool {
        if rgba.len() < 8 {
            return false;
        }
        let first = &rgba[0..4];
        rgba.chunks_exact(4).any(|p| p != first)
    }

    #[test]
    fn renders_builtin_pngtuber_and_vrm_models() {
        let dir = std::env::temp_dir().join(format!("waytuber-render-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let samples = sample::create_sample_models(&dir).unwrap();

        let mut engine = RenderEngine::new(320, 240);
        let mut tracking = TrackingFrame::default();
        tracking.expressions.insert("happy".into(), 1.0);
        tracking.talking = true;
        tracking.mouth_open = 0.7;
        let pose = PoseOverride::default();

        let f1 = engine
            .render_frame(320, 240, ColorRgba::DEFAULT_STUDIO, 0.5, &tracking, &pose)
            .unwrap();
        assert_eq!(f1.rgba.len(), 320 * 240 * 4);
        assert!(non_uniform_pixels(&f1.rgba));

        let png_entry = inspect_model_path(&samples.pngtuber_manifest).unwrap();
        engine.load_model(&png_entry).unwrap();
        let f2 = engine
            .render_frame(320, 240, ColorRgba::CHROMA_GREEN, 0.5, &tracking, &pose)
            .unwrap();
        assert!(non_uniform_pixels(&f2.rgba));

        let vrm_entry = inspect_model_path(&samples.vrm_glb_path).unwrap();
        engine.load_model(&vrm_entry).unwrap();
        let f3 = engine
            .render_frame(320, 240, ColorRgba::DEFAULT_STUDIO, 0.5, &tracking, &pose)
            .unwrap();
        assert!(non_uniform_pixels(&f3.rgba));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
