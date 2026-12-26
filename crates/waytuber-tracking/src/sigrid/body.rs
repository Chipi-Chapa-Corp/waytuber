use super::{
    face::{CENTRE, Marks},
    hands::Hand,
    net::{Crop, Engine, Image, Net},
};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use glam::{Vec2, Vec3};
use ort::value::TensorRef;

const SIDE: usize = 288;
const AREA: ([f32; 2], f32) = ([640.0, 420.0], 1120.0);
const FACE: f32 = 0.40;
const NECK: f32 = 0.18;
pub const PALM: f32 = 0.08;
const CLOSE: f32 = 0.25;
const ASTRAY: f32 = 0.75;
const REACH: f32 = 1.75;

#[derive(Clone, Serialize, Deserialize)]
pub struct Body {
    pub yaw: f32,
    pub elbows: [Vec3; 2],
    pub wrists: [Vec3; 2],
    pub shoulders: [Vec3; 2],
}

pub struct Aim {
    pub palms: [Vec2; 2],
    pub face: f32,
}

impl Aim {
    fn far(&self, palm: Vec2, side: usize) -> f32 {
        palm.distance(self.palms[side]) / self.face
    }

    pub fn shows_the_other(&self, palm: Vec2, side: usize) -> bool {
        self.far(palm, side) > ASTRAY.max(self.far(palm, 1 - side) * 2.0)
    }

    pub fn reaches(&self, palm: Vec2, side: usize) -> bool {
        self.far(palm, side) < REACH
    }
}

impl Body {
    fn seen(&self, marks: &Marks, focal: f32) -> (f32, impl Fn(Vec3) -> Vec2) {
        let [low, high] = marks.span().map(|p| p.as_vec2());
        let (face, scale) = ((low + high) / 2.0, (high.y - low.y) / FACE);
        let neck = (self.shoulders[0] + self.shoulders[1]) / 2.0;
        let project = move |pt: Vec3| {
            let off = pt - neck + Vec3::Y * NECK;
            face + off.truncate() * scale / (1.0 + off.z * scale / focal).max(CLOSE)
        };
        (high.y - low.y, project)
    }

    pub fn aim(&self, marks: &Marks, focal: f32) -> Aim {
        let (face, project) = self.seen(marks, focal);
        let palm = |side: usize| self.wrists[side] + (self.wrists[side] - self.elbows[side]).normalize_or_zero() * PALM;
        Aim { palms: [0, 1].map(|side| project(palm(side))), face }
    }

    pub fn debug_lines(
        &self,
        marks: &Marks,
        hands: &[Option<Hand>; 2],
        focal: f32,
        w: f32,
        h: f32,
    ) -> Vec<[f32; 4]> {
        let (_, onto) = self.seen(marks, focal);
        let project = |pt: Vec3| (onto(pt) / Vec2::new(w, h)).to_array();
        let sh = self.shoulders.map(project);
        let el = self.elbows.map(project);
        let wr = [0, 1].map(|side| {
            if let Some(hand) = &hands[side] {
                [hand.flat[0].x / w, hand.flat[0].y / h]
            } else {
                project(self.wrists[side])
            }
        });
        vec![
            [sh[0][0], sh[0][1], sh[1][0], sh[1][1]],
            [sh[0][0], sh[0][1], el[0][0], el[0][1]],
            [el[0][0], el[0][1], wr[0][0], wr[0][1]],
            [sh[1][0], sh[1][1], el[1][0], el[1][1]],
            [el[1][0], el[1][1], wr[1][0], wr[1][1]],
        ]
    }
}

pub struct Watcher {
    net: Net,
    pose: Net,
    area: [f32; 4],
    pixels: Vec<u8>,
    centre_x: f32,
    focal: f32,
}

impl Watcher {
    pub fn new(engine: &Engine, focal: f32) -> Result<Self> {
        Ok(Self {
            focal,
            net: engine.open("body.onnx", &["found"])?,
            pose: engine.small("pose.onnx", &["skeleton/joints_3d"])?,
            area: [0.0; 4],
            pixels: vec![0; SIDE * SIDE * 3],
            centre_x: AREA.0[0],
        })
    }

    pub fn start(&mut self, image: &Image, hint_x: Option<f32>) -> Result<()> {
        if let Some(hx) = hint_x {
            let target = hx.clamp(440.0, 840.0);
            self.centre_x += (target - self.centre_x) * 0.15;
        }
        let centre = [self.centre_x, AREA.0[1]];
        let extent = AREA.1;
        let crop = Crop::around(centre, extent, SIDE);
        crop.cut(image, [SIDE, SIDE], 0, &mut self.pixels);
        let focal = self.focal;
        let middle = CENTRE.as_vec2();
        let view = [
            ((centre[0] - middle.x) / focal).atan(),
            ((centre[1] - middle.y) / focal).atan(),
            extent / focal,
        ];
        self.area = [crop.shift[0], crop.shift[1], extent, extent];
        self.net.start(&[
            (
                "image",
                TensorRef::from_array_view(([1, SIDE, SIDE, 3], &self.pixels[..]))?.upcast_ref(),
            ),
            (
                "cliff_cond",
                TensorRef::from_array_view(([1, 3], &view[..]))?.upcast_ref(),
            ),
        ])
    }

    pub fn finish(&mut self) -> Result<Body> {
        let thoughts = self.net.finish()?;
        let lens = [self.focal, CENTRE.x as f32, CENTRE.y as f32];
        let found = self.pose.run(&[
            (
                "found",
                TensorRef::from_array_view(([1, thoughts[0].len()], &thoughts[0][..]))?.upcast_ref(),
            ),
            (
                "crop_box",
                TensorRef::from_array_view(([1, 4], &self.area[..]))?.upcast_ref(),
            ),
            (
                "cam",
                TensorRef::from_array_view(([1, 3], &lens[..]))?.upcast_ref(),
            ),
        ])?;
        let points: Vec<Vec3> = found[0].chunks_exact(3).map(Vec3::from_slice).collect();
        let up = (points[5] + points[6] - points[9] - points[10]) / 2.0;
        let ahead = (points[5] - points[6]).cross(up);
        Ok(Body {
            yaw: ahead.x.atan2(-ahead.z),
            shoulders: [points[5], points[6]],
            elbows: [points[7], points[8]],
            wrists: [points[62], points[41]],
        })
    }
}
