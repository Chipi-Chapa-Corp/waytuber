use anyhow::{Context, Result};
use glam::{Affine3A, EulerRot, Quat, Vec2, Vec3};
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc::{Receiver, channel}};
use std::time::Instant;
use waytuber_core::{
    ColorRgba, HandPose, Lens, Likeness, ModelEntry, PoseOverride, TrackingFrame,
};
use waytuber_pipewire::FrameExchange;
use waytuber_render::{HandsFromLens, RenderEngine, framing::FOV_Y_DEG};
use waytuber_tracking::{NativeSigridTracker, discover_sigrid_mask_dir, sigrid::face::solve};

const WIDE: u32 = 1280;
const HIGH: u32 = 720;
const ROUNDS: usize = 3;
const MARKS: usize = 21;
const UNKNOWNS: usize = 2 + MARKS * 3;
const CAUTION: f64 = 0.05;
const KNUCKLE: usize = 9;
const BELIEVABLE: f32 = 0.2;
const UNDISTURBING: f32 = 4.0;
const ROOTS: [[f32; 3]; 6] = [
    [0.06, -0.98, -0.04],
    [0.45, -0.63, 0.24],
    [0.42, 0.35, 0.04],
    [0.06, 0.47, -0.04],
    [-0.29, 0.31, -0.02],
    [-0.56, 0.16, 0.04],
];
const LENGTHS: [[f32; 3]; 5] = [
    [0.46, 0.38, 0.44],
    [0.46, 0.32, 0.30],
    [0.46, 0.34, 0.34],
    [0.43, 0.33, 0.33],
    [0.30, 0.25, 0.29],
];
const POSES: [([f32; 2], [f32; 3], f32); 8] = [
    ([3.4, -0.2], [0.0, 0.0, 0.0], 0.0),
    ([3.4, 0.4], [0.0, 0.0, -0.5], 0.4),
    ([3.0, 0.3], [0.0, 0.0, 0.4], 1.0),
    ([3.6, 0.0], [0.4, 0.0, -0.2], 0.2),
    ([3.4, 0.2], [-0.4, 0.0, 0.0], 0.6),
    ([3.0, 0.6], [0.0, 0.5, 0.0], 0.8),
    ([3.6, -0.3], [0.0, -0.5, 0.0], 0.0),
    ([2.8, 0.8], [0.2, 0.3, -0.3], 0.5),
];
const OPEN: [[[f32; 3]; 3]; 5] = [
    [[0.67, 0.64, 0.37], [0.49, 0.79, 0.38], [0.30, 0.86, 0.40]],
    [[0.02, 1.0, 0.07], [-0.02, 0.91, 0.42], [0.0, 0.92, 0.39]],
    [[-0.05, 1.0, 0.05], [-0.05, 0.91, 0.40], [-0.05, 0.94, 0.32]],
    [[-0.04, 1.0, 0.02], [-0.04, 0.92, 0.37], [-0.03, 0.92, 0.38]],
    [[-0.23, 0.97, 0.0], [-0.17, 0.94, 0.27], [-0.02, 0.93, 0.31]],
];
const BENT: [[[f32; 3]; 3]; 5] = [
    [[0.43, 0.70, 0.58], [0.30, 0.79, 0.54], [-0.14, 0.73, 0.67]],
    [[0.06, 0.73, 0.68], [0.15, 0.10, 0.96], [0.12, -0.20, 0.87]],
    [[-0.12, 0.93, 0.34], [-0.16, 0.65, 0.74], [-0.16, 0.45, 0.85]],
    [[-0.18, 0.90, 0.35], [-0.21, 0.60, 0.70], [-0.14, 0.40, 0.85]],
    [[-0.40, 0.85, 0.25], [-0.40, 0.60, 0.60], [-0.30, 0.45, 0.80]],
];

fn posed(side: usize, (at, turn, bend): ([f32; 2], [f32; 3], f32), lens: Lens) -> HandPose {
    let outward = [1.0, -1.0][side];
    let facing = [Quat::from_rotation_y(std::f32::consts::PI), Quat::IDENTITY][side];
    let [pitch, yaw, roll] = turn;
    let palm = Quat::from_euler(EulerRot::YXZ, yaw * outward, pitch, roll * outward) * facing;
    let own = |way: [f32; 3]| Vec3::from_array(way) * Vec3::new(1.0, 1.0, -outward);
    let mut joints = [own(ROOTS[0]); MARKS];
    for finger in 0..LENGTHS.len() {
        let first = 1 + finger * 4;
        joints[first] = own(ROOTS[1 + finger]);
        for k in 0..3 {
            let [open, bent] = [OPEN, BENT].map(|grip| Vec3::from_array(grip[finger][k]));
            let way = own(open.lerp(bent, bend).normalize().to_array());
            joints[first + k + 1] = joints[first + k] + way * LENGTHS[finger][k];
        }
    }
    let palm_at = Vec3::new(at[0] * outward, at[1], 1.5);
    let solid = lens.solid(palm_at);
    HandPose {
        share: 1.0,
        palm_at: palm_at.to_array(),
        joints: joints.map(|joint| (lens.seen(solid + palm * joint) - palm_at).to_array()),
        elbow: [0.0, -1.0, -0.35],
        touch: 0.0,
    }
}

struct Misread {
    swell: f32,
    up: f32,
}

impl Misread {
    fn mended(&self, seen: Vec3) -> Vec3 {
        seen * (1.0 - self.swell) - Vec3::Y * self.up
    }
}

struct Glimpse {
    wanted: [Vec3; MARKS],
    seen: [Vec3; MARKS],
    bones: [Affine3A; MARKS],
}

fn marks(hand: &HandPose) -> [Vec3; MARKS] {
    hand.joints.map(|joint| Vec3::from_array(hand.palm_at) + Vec3::from_array(joint))
}

fn shape(marks: [Vec3; MARKS]) -> [Vec2; MARKS] {
    let marks = marks.map(Vec3::truncate);
    let middle = marks.iter().sum::<Vec2>() / MARKS as f32;
    let size = (marks.iter().map(|at| at.distance_squared(middle)).sum::<f32>() / MARKS as f32).sqrt();
    marks.map(|at| (at - middle) / size)
}

fn apart(one: [Vec2; MARKS], other: [Vec2; MARKS]) -> f32 {
    one.iter().zip(other).map(|(one, other)| one.distance(other)).sum::<f32>() / MARKS as f32
}

impl Glimpse {
    fn gap(&self) -> f32 {
        apart(shape(self.wanted), shape(self.seen))
    }

    fn misfit(&self, misread: &Misread, flesh: &[Vec3; MARKS]) -> f32 {
        let drawn = std::array::from_fn(|mark| self.bones[mark].transform_point3(flesh[mark]).truncate());
        let seen = self.seen.map(|seen| misread.mended(seen).truncate());
        apart(drawn, seen) / drawn[0].distance(drawn[KNUCKLE])
    }
}

fn mean(glimpses: &[Glimpse], of: impl Fn(&Glimpse) -> f32) -> f32 {
    glimpses.iter().map(of).sum::<f32>() / glimpses.len() as f32
}

fn liken(glimpses: &[Glimpse]) -> (Misread, [Vec3; MARKS]) {
    let (mut left, mut right) = ([0.0; UNKNOWNS * UNKNOWNS], [0.0; UNKNOWNS]);
    for Glimpse { seen, bones, .. } in glimpses {
        for (mark, (seen, bone)) in seen.iter().zip(bones).enumerate() {
            for axis in 0..2 {
                let gap = f64::from(seen[axis] - bone.translation[axis]);
                let row = [
                    (0, seen[axis]),
                    (1, axis as f32),
                    (2 + mark * 3, bone.x_axis[axis]),
                    (3 + mark * 3, bone.y_axis[axis]),
                    (4 + mark * 3, bone.z_axis[axis]),
                ]
                .map(|(place, slope)| (place, f64::from(slope)));
                for (i, slope) in row {
                    right[i] += slope * gap;
                    row.iter().for_each(|&(j, other)| left[i * UNKNOWNS + j] += slope * other);
                }
            }
        }
    }
    (0..UNKNOWNS).for_each(|i| left[i * UNKNOWNS + i] += CAUTION);
    solve(&mut left, &mut right, UNKNOWNS, 1);
    let [swell, up] = [right[0], right[1]].map(|v| v as f32);
    let flesh = std::array::from_fn(|mark| {
        Vec3::from_array(std::array::from_fn(|axis| right[2 + mark * 3 + axis] as f32))
    });
    (Misread { swell, up }, flesh)
}

fn diagonal_fov_deg() -> f32 {
    let (wide, high) = (WIDE as f32, HIGH as f32);
    let focal = high / 2.0 / (FOV_Y_DEG.to_radians() / 2.0).tan();
    2.0 * (wide.hypot(high) / 2.0 / focal).atan().to_degrees()
}

pub fn study(model: &ModelEntry, mask: &Path, breather: impl Fn() -> f32) -> Result<Likeness> {
    let mut engine = RenderEngine::new(WIDE, HIGH);
    engine.load_model(model)?;
    let mut tracker = NativeSigridTracker::stranger(mask, diagonal_fov_deg())?;
    let view = PoseOverride::default();
    let (mut likeness, mut best) = (Likeness::default(), (f32::MAX, Likeness::default()));
    for _ in 0..ROUNDS {
        engine.set_likeness(likeness);
        let mut glimpses = Vec::new();
        for pose in POSES {
            let started = Instant::now();
            let HandsFromLens { lens, .. } = engine.hands_from_lens(&view).context("the avatar has no hands")?;
            let wanted = [0, 1].map(|side| posed(side, pose, lens));
            let frame = TrackingFrame {
                hands: wanted.map(Some),
                native_direct: true,
                ..TrackingFrame::default()
            };
            let shot = engine.render_frame(
                WIDE,
                HIGH,
                ColorRgba { r: 150, g: 160, b: 170, a: 255 },
                0.0,
                1.0,
                &frame,
                &view,
            )?;
            let rgb: Vec<u8> = shot.rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
            let shown = engine.hands_from_lens(&view).context("the avatar has no hands")?;
            let eyes = shown.lens.0 * Vec3::new(-1.0, 1.0, 1.0);
            let seen = tracker.stare(&rgb, eyes, &wanted)?;
            glimpses.extend((0..2).filter_map(|side| {
                Some(Glimpse {
                    wanted: marks(&wanted[side]),
                    seen: marks(&seen[side].filter(|hand| hand.share > 0.9)?),
                    bones: shown.marks[side],
                })
            }));
            std::thread::sleep(started.elapsed().mul_f32(breather()));
        }
        if glimpses.is_empty() {
            break;
        }
        let (misread, flesh) = liken(&glimpses);
        let gap = mean(&glimpses, Glimpse::gap);
        let misfit = mean(&glimpses, |glimpse| glimpse.misfit(&misread, &flesh));
        if misfit > BELIEVABLE {
            break;
        }
        if gap < best.0 {
            best = (gap, likeness);
        }
        likeness = Likeness { flesh: Some(flesh.map(|off| off.to_array())) };
    }
    Ok(best.1)
}

pub fn recall(model: &ModelEntry, mask: &Path, folder: &Path, breather: impl Fn() -> f32) -> Result<Likeness> {
    let source = Path::new(&model.source);
    let name = source.file_stem().context("the model has no name")?.to_string_lossy();
    let size = std::fs::metadata(source)?.len();
    let file = folder.join(format!("{name}-{size}.json"));
    let known = std::fs::read(&file).ok();
    if let Some(likeness) = known.and_then(|known| serde_json::from_slice(&known).ok()) {
        return Ok(likeness);
    }
    let likeness = study(model, mask, breather)?;
    std::fs::create_dir_all(folder)?;
    std::fs::write(&file, serde_json::to_vec(&likeness)?)?;
    Ok(likeness)
}

pub struct Mirror {
    folder: PathBuf,
    exchange: Arc<FrameExchange>,
    studied: Option<Receiver<Likeness>>,
}

impl Mirror {
    pub fn new(folder: PathBuf, exchange: Arc<FrameExchange>) -> Self {
        Self { folder, exchange, studied: None }
    }

    pub fn face(&mut self, model: ModelEntry) {
        let (done, studied) = channel();
        self.studied = Some(studied);
        let (folder, exchange) = (self.folder.clone(), self.exchange.clone());
        std::thread::spawn(move || {
            let Some(mask) = discover_sigrid_mask_dir() else {
                return;
            };
            let breather = || if exchange.screen().is_some() { UNDISTURBING } else { 0.0 };
            match recall(&model, &mask, &folder, breather) {
                Ok(likeness) => {
                    let learnt = likeness != Likeness::default();
                    tracing::info!(model = %model.source, learnt, "studied the avatar's hands");
                    let _ = done.send(likeness);
                }
                Err(err) => tracing::warn!("could not study the avatar's hands: {err:#}"),
            }
        });
    }

    pub fn studied(&mut self) -> Option<Likeness> {
        self.studied.as_ref()?.try_recv().ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flesh_on_foreign_bones_is_found_from_a_few_looks() {
        let (swell, eyes_up) = (-0.09, -0.05);
        let flesh: [Vec3; MARKS] =
            std::array::from_fn(|mark| Vec3::new(0.02, 0.01 * mark as f32, 0.2 - 0.01 * mark as f32));
        let glimpses: Vec<Glimpse> = POSES
            .iter()
            .flat_map(|&pose| [0, 1].map(|side| (side, posed(side, pose, Lens(Vec3::new(0.0, 0.5, 18.0))))))
            .map(|(side, hand)| {
                let wanted = marks(&hand);
                let bones = std::array::from_fn(|mark| {
                    let way = Quat::from_rotation_arc(Vec3::Y, (wanted[mark] - wanted[0]).normalize_or(Vec3::Y));
                    let mirror = Vec3::new([1.0, -1.0][side], 1.0, 1.0);
                    Affine3A::from_scale_rotation_translation(mirror, way, wanted[mark])
                });
                let seen = std::array::from_fn(|mark| {
                    (bones[mark].transform_point3(flesh[mark]) + Vec3::Y * eyes_up) / (1.0 - swell)
                });
                Glimpse { wanted, seen, bones }
            })
            .collect();
        let (misread, found) = liken(&glimpses);
        assert!((misread.swell - swell).abs() < 0.01, "found a swell of {}", misread.swell);
        assert!(mean(&glimpses, |glimpse| glimpse.misfit(&misread, &found)) < 0.02);
    }

    #[test]
    fn a_hand_the_tracker_cannot_make_out_teaches_nothing() {
        let glimpses: Vec<Glimpse> = POSES
            .iter()
            .enumerate()
            .map(|(k, &pose)| {
                let wanted = marks(&posed(0, pose, Lens(Vec3::new(0.0, 0.5, 18.0))));
                let bones = wanted.map(Affine3A::from_translation);
                let blur = |mark: usize| Vec2::from_angle((k * 5 + mark * mark) as f32).extend(0.0);
                Glimpse { wanted, seen: std::array::from_fn(|mark| wanted[mark] + blur(mark)), bones }
            })
            .collect();
        let (misread, flesh) = liken(&glimpses);
        assert!(mean(&glimpses, |glimpse| glimpse.misfit(&misread, &flesh)) > BELIEVABLE);
    }
}
