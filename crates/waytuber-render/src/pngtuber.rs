use crate::{AvatarBackend, FrameBuffer, RenderContext};
use anyhow::{Context, Result};
use image::RgbaImage;
use std::collections::BTreeMap;
use std::path::Path;
use waytuber_core::{ModelEntry, ModelKind, PngTuberManifest, PoseOverride, TrackingFrame};

pub struct PngTuberAvatar {
    info: ModelEntry,
    idle: RgbaImage,
    blink: Option<RgbaImage>,
    talk: Option<RgbaImage>,
    talk_blink: Option<RgbaImage>,
    expressions: BTreeMap<String, RgbaImage>,
    bounce_strength: f32,
    base_scale: f32,
    base_offset_y: f32,
}

impl PngTuberAvatar {
    pub fn load(path: &Path) -> Result<Self> {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();

        if ext == "toml" {
            let manifest = PngTuberManifest::load(path)?;
            let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
            let load_img = |rel: &Path| -> Result<RgbaImage> {
                let p = manifest.resolve_asset(base_dir, rel);
                let img = image::open(&p)
                    .with_context(|| format!("loading pngtuber image {}", p.display()))?;
                Ok(img.to_rgba8())
            };

            let idle = load_img(&manifest.idle)?;
            let blink = manifest.blink.as_deref().map(load_img).transpose()?;
            let talk = manifest.talk.as_deref().map(load_img).transpose()?;
            let talk_blink = manifest.talk_blink.as_deref().map(load_img).transpose()?;

            let mut expressions = BTreeMap::new();
            let mut expr_names = vec!["neutral".to_string()];
            for (name, rel) in &manifest.expressions {
                expressions.insert(name.clone(), load_img(rel)?);
                expr_names.push(name.clone());
            }

            let id = base_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(&manifest.name)
                .to_string();

            Ok(Self {
                info: ModelEntry {
                    id,
                    name: manifest.name,
                    kind: ModelKind::PngTuber,
                    source: path.to_string_lossy().into_owned(),
                    expressions: expr_names,
                    bones: Vec::new(),
                },
                idle,
                blink,
                talk,
                talk_blink,
                expressions,
                bounce_strength: manifest.bounce_strength,
                base_scale: manifest.scale,
                base_offset_y: manifest.offset_y,
            })
        } else {
            let idle = image::open(path)
                .with_context(|| format!("loading image avatar {}", path.display()))?
                .to_rgba8();
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("pngtuber")
                .to_string();
            Ok(Self {
                info: ModelEntry {
                    id: stem.clone(),
                    name: stem,
                    kind: ModelKind::PngTuber,
                    source: path.to_string_lossy().into_owned(),
                    expressions: vec!["neutral".into()],
                    bones: Vec::new(),
                },
                idle,
                blink: None,
                talk: None,
                talk_blink: None,
                expressions: BTreeMap::new(),
                bounce_strength: 20.0,
                base_scale: 0.86,
                base_offset_y: 0.0,
            })
        }
    }

    fn select_sprite(&self, tracking: &TrackingFrame) -> &RgbaImage {
        let mut best_expr: Option<(&str, f32)> = None;
        for (name, weight) in &tracking.expressions {
            if *weight > 0.35 && self.expressions.contains_key(name) {
                if best_expr.is_none_or(|(_, bw)| *weight > bw) {
                    best_expr = Some((name.as_str(), *weight));
                }
            }
        }
        if let Some((name, _)) = best_expr {
            if let Some(img) = self.expressions.get(name) {
                return img;
            }
        }

        let blinking = tracking.blink_left.max(tracking.blink_right) > 0.55;
        match (tracking.talking, blinking) {
            (true, true) => self
                .talk_blink
                .as_ref()
                .or(self.talk.as_ref())
                .or(self.blink.as_ref())
                .unwrap_or(&self.idle),
            (true, false) => self.talk.as_ref().unwrap_or(&self.idle),
            (false, true) => self.blink.as_ref().unwrap_or(&self.idle),
            (false, false) => &self.idle,
        }
    }
}

impl AvatarBackend for PngTuberAvatar {
    fn model_info(&self) -> ModelEntry {
        self.info.clone()
    }

    fn backend_label(&self) -> String {
        "pngtuber-2d-compositor".to_string()
    }

    fn render(
        &mut self,
        ctx: &RenderContext,
        tracking: &TrackingFrame,
        pose: &PoseOverride,
        out: &mut FrameBuffer,
    ) -> Result<bool> {
        out.clear(ctx.background);
        out.filmed = ctx.filmed;
        let sprite = self.select_sprite(tracking);
        let sw = sprite.width() as f32;
        let sh = sprite.height() as f32;
        let dw = ctx.width as f32;
        let dh = ctx.height as f32;

        let fit = (dh * self.base_scale / sh).min(dw * self.base_scale / sw) * pose.zoom.clamp(0.25, 4.0);
        let squash = if tracking.talking {
            1.0 + (ctx.time_sec * 18.0).sin().abs() * 0.03 * tracking.audio_level.clamp(0.2, 1.0)
        } else {
            1.0 + tracking.breath * 0.012
        };
        let scale_x = fit / squash.sqrt();
        let scale_y = fit * squash;

        let bounce_px = if tracking.talking {
            (ctx.time_sec * 18.0).sin().abs() * self.bounce_strength * tracking.audio_level.clamp(0.25, 1.0)
        } else {
            0.0
        };

        let cx = dw * 0.5 + pose.offset_x * dw * 0.4 + tracking.body_sway * 14.0;
        let cy = dh * 0.54 - (self.base_offset_y + pose.offset_y) * dh * 0.4 - bounce_px
            - tracking.breath * 8.0;

        let angle = (tracking.head_roll + pose.roll_deg.to_radians()).clamp(-0.6, 0.6);
        let cos_a = angle.cos();
        let sin_a = angle.sin();

        let half_w = (sw * scale_x * 0.5) * cos_a.abs() + (sh * scale_y * 0.5) * sin_a.abs();
        let half_h = (sw * scale_x * 0.5) * sin_a.abs() + (sh * scale_y * 0.5) * cos_a.abs();

        let min_x = (cx - half_w - 2.0).max(0.0) as u32;
        let max_x = (cx + half_w + 2.0).min(dw) as u32;
        let min_y = (cy - half_h - 2.0).max(0.0) as u32;
        let max_y = (cy + half_h + 2.0).min(dh) as u32;

        let src_buf = sprite.as_raw();
        let sw_u = sprite.width() as usize;
        let sh_u = sprite.height() as usize;
        let dw_u = ctx.width as usize;

        for y in min_y..max_y {
            let dy = y as f32 - cy;
            for x in min_x..max_x {
                let dx = x as f32 - cx;
                let rx = dx * cos_a + dy * sin_a;
                let ry = -dx * sin_a + dy * cos_a;
                let sx = rx / scale_x + sw * 0.5;
                let sy = ry / scale_y + sh * 0.5;

                if sx < 0.0 || sy < 0.0 || sx >= sw - 1.0 || sy >= sh - 1.0 {
                    continue;
                }

                let x0 = sx as usize;
                let y0 = sy as usize;
                let x1 = (x0 + 1).min(sw_u - 1);
                let y1 = (y0 + 1).min(sh_u - 1);
                let fx = sx - x0 as f32;
                let fy = sy - y0 as f32;

                let p00 = (y0 * sw_u + x0) * 4;
                let p10 = (y0 * sw_u + x1) * 4;
                let p01 = (y1 * sw_u + x0) * 4;
                let p11 = (y1 * sw_u + x1) * 4;

                let w00 = (1.0 - fx) * (1.0 - fy);
                let w10 = fx * (1.0 - fy);
                let w01 = (1.0 - fx) * fy;
                let w11 = fx * fy;

                let sa = (src_buf[p00 + 3] as f32 * w00
                    + src_buf[p10 + 3] as f32 * w10
                    + src_buf[p01 + 3] as f32 * w01
                    + src_buf[p11 + 3] as f32 * w11)
                    / 255.0;
                if sa <= 0.002 {
                    continue;
                }

                let sr = src_buf[p00] as f32 * w00
                    + src_buf[p10] as f32 * w10
                    + src_buf[p01] as f32 * w01
                    + src_buf[p11] as f32 * w11;
                let sg = src_buf[p00 + 1] as f32 * w00
                    + src_buf[p10 + 1] as f32 * w10
                    + src_buf[p01 + 1] as f32 * w01
                    + src_buf[p11 + 1] as f32 * w11;
                let sb = src_buf[p00 + 2] as f32 * w00
                    + src_buf[p10 + 2] as f32 * w10
                    + src_buf[p01 + 2] as f32 * w01
                    + src_buf[p11 + 2] as f32 * w11;

                let idx = (y as usize * dw_u + x as usize) * 4;
                let inv = 1.0 - sa;
                out.rgba[idx] = (out.rgba[idx] as f32 * inv + sr * sa).min(255.0) as u8;
                out.rgba[idx + 1] = (out.rgba[idx + 1] as f32 * inv + sg * sa).min(255.0) as u8;
                out.rgba[idx + 2] = (out.rgba[idx + 2] as f32 * inv + sb * sa).min(255.0) as u8;
                let da = out.rgba[idx + 3] as f32 / 255.0;
                out.rgba[idx + 3] = ((sa + da * inv) * 255.0).min(255.0) as u8;
            }
        }

        Ok(true)
    }
}
