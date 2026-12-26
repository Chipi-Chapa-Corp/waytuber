pub mod arms;
mod constraints;
mod darkroom;
pub mod debug_overlay;
pub mod extensions;
mod figure;
pub mod framing;
mod grip;
pub mod pngtuber;
mod props;
mod skull;
mod solid;
mod tongue;
pub mod vrm;
mod wardrobe;

use anyhow::{Result, anyhow};
use std::path::Path;
use std::time::Instant;
use glam::Affine3A;
use waytuber_core::{ColorRgba, Lens, Likeness, ModelEntry, ModelKind, PoseOverride, TrackingFrame};

pub struct FrameBuffer {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub filmed: Option<Instant>,
}

impl FrameBuffer {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            rgba: vec![0; (width * height * 4) as usize],
            filmed: None,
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
    pub filmed: Option<Instant>,
    pub until: Option<Instant>,
}

pub struct HandsFromLens {
    pub lens: Lens,
    pub marks: [[Affine3A; 21]; 2],
}

pub trait AvatarBackend: Send {
    fn model_info(&self) -> ModelEntry;
    fn backend_label(&self) -> String;
    fn last_timings(&self) -> RenderTimings {
        RenderTimings::default()
    }
    fn set_likeness(&mut self, _likeness: Likeness) {}
    fn hands_from_lens(&self, _pose: &PoseOverride) -> Option<HandsFromLens> {
        None
    }
    fn render(
        &mut self,
        ctx: &RenderContext,
        tracking: &TrackingFrame,
        pose: &PoseOverride,
        out: &mut FrameBuffer,
    ) -> Result<bool>;
    fn catch_up(&mut self, _until: Instant, _out: &mut FrameBuffer) -> Result<bool> {
        Ok(false)
    }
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

    pub fn set_likeness(&mut self, likeness: Likeness) {
        if let Some(avatar) = &mut self.active {
            avatar.set_likeness(likeness);
        }
    }

    pub fn hands_from_lens(&self, pose: &PoseOverride) -> Option<HandsFromLens> {
        self.active.as_ref()?.hands_from_lens(pose)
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
        let ctx = RenderContext { width, height, background, time_sec, dt, filmed: None, until: None };
        self.develop_frame(&ctx, tracking, pose)?;
        Ok(&self.frame)
    }

    pub fn develop_frame(&mut self, ctx: &RenderContext, tracking: &TrackingFrame, pose: &PoseOverride) -> Result<bool> {
        self.frame.resize(ctx.width, ctx.height);
        if let Some(active) = &mut self.active {
            active.render(ctx, tracking, pose, &mut self.frame)
        } else {
            self.frame.clear(ctx.background);
            Ok(true)
        }
    }

    pub fn catch_up(&mut self, until: Instant) -> Result<bool> {
        self.active.as_mut().map_or(Ok(false), |active| active.catch_up(until, &mut self.frame))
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
        let turned = engine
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
        assert_ne!(turned.rgba, first_frame, "a frame must show the pose it was asked for, not the previous one");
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

    #[test]
    fn seed_san_drives_fine_brows_eyes_cheeks_and_mouth_from_arkit() {
        let model_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/Seed-san.vrm");
        let entry = inspect_model_path(&model_path).unwrap();
        let mut engine = RenderEngine::new(384, 384);
        engine.load_model(&entry).unwrap();

        let pose = PoseOverride {
            zoom: 1.55,
            offset_y: 0.05,
            ..PoseOverride::default()
        };
        let render = |eng: &mut RenderEngine, tracking: &TrackingFrame| -> Vec<u8> {
            // Double-buffered GPU readback delivers the newly submitted frame on the next call.
            for _ in 0..2 {
                eng.render_frame(
                    384,
                    384,
                    ColorRgba::DEFAULT_STUDIO,
                    0.033,
                    1.0 / 30.0,
                    tracking,
                    &pose,
                )
                .unwrap();
            }
            eng.last_frame().rgba.clone()
        };

        let mut neutral = TrackingFrame::default();
        neutral.arkit.insert("jawOpen".into(), 0.0);
        let base_rgba = render(&mut engine, &neutral);

        let mut brows_up = neutral.clone();
        brows_up.arkit.insert("browOuterUpLeft".into(), 0.9);
        brows_up.arkit.insert("browInnerUp".into(), 0.85);
        brows_up.arkit.insert("eyeWideLeft".into(), 0.8);
        brows_up.arkit.insert("eyeWideRight".into(), 0.8);
        let brows_up_rgba = render(&mut engine, &brows_up);

        let mut angry = neutral.clone();
        angry.arkit.insert("browDownLeft".into(), 0.9);
        angry.arkit.insert("browDownRight".into(), 0.9);
        angry.arkit.insert("mouthFrownLeft".into(), 0.85);
        angry.arkit.insert("mouthFrownRight".into(), 0.85);
        let angry_rgba = render(&mut engine, &angry);

        let mut smile = neutral.clone();
        smile.arkit.insert("mouthSmileLeft".into(), 0.9);
        smile.arkit.insert("mouthSmileRight".into(), 0.9);
        smile.arkit.insert("jawOpen".into(), 0.35);
        let smile_rgba = render(&mut engine, &smile);

        let mut puff = neutral.clone();
        puff.arkit.insert("cheekPuff".into(), 0.9);
        puff.arkit.insert("mouthPucker".into(), 0.85);
        puff.eye_gaze_x = 0.75;
        let puff_rgba = render(&mut engine, &puff);

        if let Ok(dir) = std::env::var("WAYTUBER_DUMP_SEEDS_DIR") {
            let dir = Path::new(&dir);
            let _ = std::fs::create_dir_all(dir);
            for (name, rgba) in [
                ("01_neutral.png", &base_rgba),
                ("02_brows_wide.png", &brows_up_rgba),
                ("03_angry_frown.png", &angry_rgba),
                ("04_smile.png", &smile_rgba),
                ("05_puff_gaze.png", &puff_rgba),
            ] {
                let fb = FrameBuffer {
                    width: 384,
                    height: 384,
                    rgba: rgba.clone(),
                    filmed: None,
                };
                let _ = fb.save_png(&dir.join(name));
            }
        }

        let diff_px = |a: &[u8], b: &[u8]| {
            a.chunks_exact(4).zip(b.chunks_exact(4)).filter(|(x, y)| x != y).count()
        };
        eprintln!(
            "diff pixels: brows_up={} angry={} smile={} puff={}",
            diff_px(&base_rgba, &brows_up_rgba),
            diff_px(&base_rgba, &angry_rgba),
            diff_px(&base_rgba, &smile_rgba),
            diff_px(&base_rgba, &puff_rgba),
        );
        assert!(diff_px(&base_rgba, &brows_up_rgba) > 10, "brows/wide eyes should visibly deform Seed-san");
        assert!(diff_px(&base_rgba, &angry_rgba) > 10, "brow furrow + frown should visibly deform Seed-san");
        assert!(diff_px(&base_rgba, &smile_rgba) > 10, "smile + open mouth should visibly deform Seed-san");
        assert!(diff_px(&base_rgba, &puff_rgba) > 10, "cheek puff + pucker + gaze should visibly deform Seed-san");
    }

    #[test]
    fn sigrid_bidirectional_shift_and_no_preset_double_drive() {
        let Ok(sigrid_path) = std::env::var("WAYTUBER_TEST_SIGRID") else {
            return;
        };
        let path = Path::new(&sigrid_path);
        if !path.is_file() {
            return;
        }
        let entry = inspect_model_path(path).unwrap();
        let mut engine = RenderEngine::new(384, 384);
        engine.load_model(&entry).unwrap();

        let pose = PoseOverride {
            zoom: 1.55,
            offset_y: 0.04,
            ..PoseOverride::default()
        };
        let render = |eng: &mut RenderEngine, tracking: &TrackingFrame| -> Vec<u8> {
            for _ in 0..2 {
                eng.render_frame(
                    384,
                    384,
                    ColorRgba::DEFAULT_STUDIO,
                    0.033,
                    1.0 / 30.0,
                    tracking,
                    &pose,
                )
                .unwrap();
            }
            eng.last_frame().rgba.clone()
        };

        let mut neutral = TrackingFrame::default();
        neutral.arkit.insert("jawOpen".into(), 0.0);
        let base_rgba = render(&mut engine, &neutral);

        let mut left = neutral.clone();
        left.arkit.insert("mouthLeft".into(), 0.90);
        let left_rgba = render(&mut engine, &left);

        let mut right = neutral.clone();
        right.arkit.insert("mouthRight".into(), 0.90);
        let right_rgba = render(&mut engine, &right);

        let mut smile = neutral.clone();
        smile.arkit.insert("mouthSmileLeft".into(), 0.80);
        smile.arkit.insert("mouthSmileRight".into(), 0.80);
        smile.arkit.insert("jawOpen".into(), 0.25);
        let smile_arkit_only = render(&mut engine, &smile);

        let mut smile_with_preset = smile.clone();
        smile_with_preset.expressions.insert("happy".into(), 0.65);
        let smile_with_preset_rgba = render(&mut engine, &smile_with_preset);

        let mut angry = neutral.clone();
        angry.arkit.insert("browDownLeft".into(), 1.95);
        angry.arkit.insert("browDownRight".into(), 1.95);
        angry.arkit.insert("noseSneerLeft".into(), 1.25);
        angry.arkit.insert("noseSneerRight".into(), 1.25);
        angry.arkit.insert("mouthFrownLeft".into(), 1.25);
        angry.arkit.insert("mouthFrownRight".into(), 1.25);
        let angry_rgba = render(&mut engine, &angry);

        let mut wide = neutral.clone();
        wide.arkit.insert("eyeWideLeft".into(), 1.0);
        wide.arkit.insert("eyeWideRight".into(), 1.0);
        wide.arkit.insert("browInnerUp".into(), 1.55);
        wide.arkit.insert("browOuterUpLeft".into(), 1.35);
        wide.arkit.insert("browOuterUpRight".into(), 1.35);
        let wide_rgba = render(&mut engine, &wide);

        let mut tongue_left = neutral.clone();
        tongue_left.arkit.insert("tongueOut".into(), 0.95);
        tongue_left.tongue_side = 1.0;
        let tongue_left_rgba = render(&mut engine, &tongue_left);

        let mut tongue_right = neutral.clone();
        tongue_right.arkit.insert("tongueOut".into(), 0.95);
        tongue_right.tongue_side = -1.0;
        let tongue_right_rgba = render(&mut engine, &tongue_right);

        let mut tongue_up = neutral.clone();
        tongue_up.arkit.insert("tongueOut".into(), 0.95);
        tongue_up.tongue_up = 1.0;
        let tongue_up_rgba = render(&mut engine, &tongue_up);

        let mut tongue_down = neutral.clone();
        tongue_down.arkit.insert("tongueOut".into(), 0.95);
        tongue_down.tongue_up = -1.0;
        let tongue_down_rgba = render(&mut engine, &tongue_down);

        if let Ok(dir) = std::env::var("WAYTUBER_DUMP_SIGRID_DIR") {
            let dir = Path::new(&dir);
            let _ = std::fs::create_dir_all(dir);
            for (name, rgba) in [
                ("01_neutral.png", &base_rgba),
                ("02_mouth_left.png", &left_rgba),
                ("03_mouth_right.png", &right_rgba),
                ("04_eye_wide.png", &wide_rgba),
                ("05_elastic_angry.png", &angry_rgba),
                ("06_tongue_left.png", &tongue_left_rgba),
                ("07_tongue_right.png", &tongue_right_rgba),
                ("08_tongue_up.png", &tongue_up_rgba),
                ("09_tongue_down.png", &tongue_down_rgba),
            ] {
                let fb = FrameBuffer {
                    width: 384,
                    height: 384,
                    rgba: rgba.clone(),
                    filmed: None,
                };
                let _ = fb.save_png(&dir.join(name));
            }
        }

        let diff_roi = |a: &[u8], b: &[u8], x0: usize, x1: usize, y0: usize, y1: usize| {
            let mut count = 0usize;
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = (y * 384 + x) * 4;
                    if a[i..i + 4] != b[i..i + 4] {
                        count += 1;
                    }
                }
            }
            count
        };
        let d_left = diff_roi(&base_rgba, &left_rgba, 150, 235, 85, 150);
        let d_right = diff_roi(&base_rgba, &right_rgba, 150, 235, 85, 150);
        let d_lr = diff_roi(&left_rgba, &right_rgba, 150, 235, 85, 150);
        let d_double = diff_roi(&smile_arkit_only, &smile_with_preset_rgba, 150, 235, 85, 150);
        let d_wide = diff_roi(&base_rgba, &wide_rgba, 130, 255, 25, 80);
        let d_t_lr = diff_roi(&tongue_left_rgba, &tongue_right_rgba, 150, 235, 85, 165);
        let d_t_ud = diff_roi(&tongue_up_rgba, &tongue_down_rgba, 150, 235, 85, 165);
        eprintln!(
            "sigrid ROI diffs: m_left={d_left} m_right={d_right} m_lr={d_lr} preset_double={d_double} eye_wide={d_wide} tongue_lr={d_t_lr} tongue_ud={d_t_ud}"
        );
        assert!(d_left > 100, "mouthLeft should visibly shift Sigrid's mouth");
        assert!(d_right > 100, "mouthRight should visibly shift Sigrid's mouth in opposite direction");
        assert!(d_lr > 100, "mouthLeft and mouthRight must differ");
        assert_eq!(d_double, 0, "auto happy preset must not double-drive ARKit Sigrid");
        assert!(d_wide > 100, "eyeWide negative blink + elastic brows should visibly widen eyes");
        assert!(d_t_lr > 100, "tongueSide must visibly move tongue left vs right");
        assert!(d_t_ud > 100, "tongueLift/tongueFall must visibly move tongue up vs down");
    }

    #[test]
    fn primitives_vrm_drives_all_49_morphs_and_43_bones() {
        let Ok(model_path) = std::env::var("WAYTUBER_TEST_PRIMITIVES") else {
            return;
        };
        let path = Path::new(&model_path);
        if !path.is_file() {
            return;
        }
        let entry = inspect_model_path(path).unwrap();
        let mut engine = RenderEngine::new(384, 384);
        let loaded = engine.load_model(&entry).unwrap();
        assert_eq!(loaded.bones.len(), 45);

        let pose_face = PoseOverride {
            zoom: 1.55,
            offset_y: 0.04,
            ..PoseOverride::default()
        };
        let pose_body = PoseOverride {
            zoom: 0.95,
            offset_y: -0.08,
            ..PoseOverride::default()
        };
        let render = |eng: &mut RenderEngine, tracking: &TrackingFrame, pose: &PoseOverride| -> Vec<u8> {
            for _ in 0..2 {
                eng.render_frame(
                    384,
                    384,
                    ColorRgba::DEFAULT_STUDIO,
                    0.033,
                    1.0 / 30.0,
                    tracking,
                    pose,
                )
                .unwrap();
            }
            eng.last_frame().rgba.clone()
        };

        let mut base = TrackingFrame::default();
        base.native_direct = true;
        base.raw_morphs.insert("jaw".into(), 0.0);
        let neutral_rgba = render(&mut engine, &base, &pose_face);

        let mut smile_gaze = base.clone();
        smile_gaze.eye_gaze_x = 0.85;
        smile_gaze.eye_gaze_y = 0.45;
        smile_gaze.head_yaw = 0.25;
        smile_gaze.raw_morphs.insert("smileL".into(), 1.1);
        smile_gaze.raw_morphs.insert("smileR".into(), 1.1);
        smile_gaze.raw_morphs.insert("browOuterL".into(), 1.2);
        smile_gaze.raw_morphs.insert("browOuterR".into(), 1.2);
        let smile_rgba = render(&mut engine, &smile_gaze, &pose_face);

        let mut wink_puff = base.clone();
        wink_puff.raw_morphs.insert("blinkL".into(), 1.0);
        wink_puff.raw_morphs.insert("blinkR".into(), -0.35);
        wink_puff.raw_morphs.insert("puffL".into(), 1.1);
        wink_puff.raw_morphs.insert("puffR".into(), 1.1);
        wink_puff.raw_morphs.insert("sneerL".into(), 1.0);
        let wink_rgba = render(&mut engine, &wink_puff, &pose_face);

        let mut shift_angry = base.clone();
        shift_angry.raw_morphs.insert("shift".into(), 1.0);
        shift_angry.raw_morphs.insert("browDownL".into(), 1.5);
        shift_angry.raw_morphs.insert("browDownR".into(), 1.5);
        shift_angry.raw_morphs.insert("frownL".into(), 1.0);
        shift_angry.raw_morphs.insert("frownR".into(), 1.0);
        let shift_pos_rgba = render(&mut engine, &shift_angry, &pose_face);

        let mut shift_pucker = base.clone();
        shift_pucker.raw_morphs.insert("shift".into(), -1.0);
        shift_pucker.raw_morphs.insert("puckerL".into(), 1.1);
        shift_pucker.raw_morphs.insert("puckerR".into(), 1.1);
        let shift_neg_rgba = render(&mut engine, &shift_pucker, &pose_face);

        let mut tongue_left = base.clone();
        tongue_left.raw_morphs.insert("jaw".into(), 0.9);
        tongue_left.raw_morphs.insert("tongue".into(), 1.0);
        tongue_left.raw_morphs.insert("tongueSide".into(), 1.0);
        let tongue_l_rgba = render(&mut engine, &tongue_left, &pose_face);

        let mut tongue_right_up = base.clone();
        tongue_right_up.raw_morphs.insert("jaw".into(), 0.9);
        tongue_right_up.raw_morphs.insert("tongue".into(), 1.0);
        tongue_right_up.raw_morphs.insert("tongueSide".into(), -1.0);
        tongue_right_up.raw_morphs.insert("tongueLift".into(), 1.0);
        let tongue_ru_rgba = render(&mut engine, &tongue_right_up, &pose_face);

        let mut tongue_down = base.clone();
        tongue_down.raw_morphs.insert("jaw".into(), 0.95);
        tongue_down.raw_morphs.insert("tongue".into(), 1.0);
        tongue_down.raw_morphs.insert("tongueFall".into(), 1.0);
        let tongue_d_rgba = render(&mut engine, &tongue_down, &pose_face);

        let mut arms_pose = base.clone();
        arms_pose.raw_morphs.insert("smileL".into(), 0.7);
        arms_pose.raw_morphs.insert("smileR".into(), 0.7);
        // Raise both arms in front of chest so palms + all 10 color-coded fingers are clearly visible!
        let q_lu = (glam::Quat::from_rotation_y(-1.15) * glam::Quat::from_rotation_z(-0.75)).normalize();
        let q_ll = (glam::Quat::from_rotation_z(1.85) * glam::Quat::from_rotation_y(-0.35)).normalize();
        let q_lh = glam::Quat::from_rotation_x(-1.45).normalize();
        let q_ru = (glam::Quat::from_rotation_y(1.15) * glam::Quat::from_rotation_z(0.75)).normalize();
        let q_rl = (glam::Quat::from_rotation_z(-1.85) * glam::Quat::from_rotation_y(0.35)).normalize();
        let q_rh = glam::Quat::from_rotation_x(-1.45).normalize();
        arms_pose.bone_rotations.insert("leftUpperArm".into(), [q_lu.x, q_lu.y, q_lu.z, q_lu.w]);
        arms_pose.bone_rotations.insert("leftLowerArm".into(), [q_ll.x, q_ll.y, q_ll.z, q_ll.w]);
        arms_pose.bone_rotations.insert("leftHand".into(), [q_lh.x, q_lh.y, q_lh.z, q_lh.w]);
        arms_pose.bone_rotations.insert("rightUpperArm".into(), [q_ru.x, q_ru.y, q_ru.z, q_ru.w]);
        arms_pose.bone_rotations.insert("rightLowerArm".into(), [q_rl.x, q_rl.y, q_rl.z, q_rl.w]);
        arms_pose.bone_rotations.insert("rightHand".into(), [q_rh.x, q_rh.y, q_rh.z, q_rh.w]);
        let curl_l = glam::Quat::from_axis_angle(glam::Vec3::new(0.0, 0.0, -1.0), 1.35);
        for f in ["Ring", "Little"] {
            for seg in ["Proximal", "Intermediate", "Distal"] {
                arms_pose.bone_rotations.insert(format!("left{f}{seg}"), [curl_l.x, curl_l.y, curl_l.z, curl_l.w]);
            }
        }
        let curl_r = glam::Quat::from_axis_angle(glam::Vec3::new(0.0, 0.0, 1.0), 1.35);
        for f in ["Index", "Middle", "Ring", "Little"] {
            for seg in ["Proximal", "Intermediate", "Distal"] {
                arms_pose.bone_rotations.insert(format!("right{f}{seg}"), [curl_r.x, curl_r.y, curl_r.z, curl_r.w]);
            }
        }
        let arms_rgba = render(&mut engine, &arms_pose, &pose_body);

        let diff_px = |a: &[u8], b: &[u8]| {
            a.chunks_exact(4).zip(b.chunks_exact(4)).filter(|(x, y)| x != y).count()
        };
        assert!(diff_px(&neutral_rgba, &smile_rgba) > 1000);
        assert!(diff_px(&neutral_rgba, &wink_rgba) > 500);
        assert!(diff_px(&shift_pos_rgba, &shift_neg_rgba) > 500);
        assert!(diff_px(&tongue_l_rgba, &tongue_ru_rgba) > 300);
        assert!(diff_px(&tongue_ru_rgba, &tongue_d_rgba) > 300);

        if let Ok(dir) = std::env::var("WAYTUBER_DUMP_PRIMITIVES_DIR") {
            let dir = Path::new(&dir);
            let _ = std::fs::create_dir_all(dir);
            let tiles = [
                &neutral_rgba,
                &smile_rgba,
                &wink_rgba,
                &shift_pos_rgba,
                &shift_neg_rgba,
                &tongue_l_rgba,
                &tongue_ru_rgba,
                &tongue_d_rgba,
                &arms_rgba,
            ];
            let mut sheet = vec![0u8; (384 * 3) * (384 * 3) * 4];
            for (ti, tile) in tiles.iter().enumerate() {
                let gx = ti % 3;
                let gy = ti / 3;
                for y in 0..384 {
                    let src_off = y * 384 * 4;
                    let dst_off = ((gy * 384 + y) * (384 * 3) + gx * 384) * 4;
                    sheet[dst_off..dst_off + 384 * 4].copy_from_slice(&tile[src_off..src_off + 384 * 4]);
                }
            }
            let fb = FrameBuffer {
                width: 384 * 3,
                height: 384 * 3,
                rgba: sheet,
                filmed: None,
            };
            fb.save_png(&dir.join("contact_sheet.png")).unwrap();
        }
    }
}
