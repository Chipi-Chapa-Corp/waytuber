use anyhow::{Context, Result};
use glam::{EulerRot, Quat, Vec3};
use std::path::PathBuf;
use waytuber_core::{
    ColorRgba, HandPose, Hold, Look, PoseOverride, Prop, Spot, Thing, TrackingFrame, manifest::inspect_model_path,
};
use waytuber_render::RenderEngine;

const SPAN: f32 = 0.063;
const WIDE: u32 = 640;
const HIGH: u32 = 480;

fn hand(side: usize, palm_at: Vec3, turn: Quat, curl: f32) -> HandPose {
    let mirror = Vec3::new([-1.0, 1.0][side], 1.0, 1.0);
    let knuckles = [[0.03, 0.082], [0.008, 0.088], [-0.012, 0.082], [-0.03, 0.07]];
    let phalanges = [[0.042, 0.026, 0.022], [0.046, 0.03, 0.024], [0.042, 0.028, 0.024], [0.034, 0.02, 0.02]];
    let mut joints = vec![Vec3::ZERO];
    let mut thumb = Vec3::new(0.018, 0.022, 0.012);
    joints.push(thumb);
    for (length, bend) in [(0.042, 0.35), (0.032, 0.8), (0.026, 1.1)] {
        let bend = 0.5 + bend * curl;
        thumb += Vec3::new(0.75 - 0.5 * curl, 0.55, bend).normalize() * length;
        joints.push(thumb);
    }
    for ([x, y], lengths) in knuckles.into_iter().zip(phalanges) {
        let mut at = Vec3::new(x, y, 0.0);
        joints.push(at);
        let mut bend = 0.0f32;
        for length in lengths {
            bend += curl;
            at += Vec3::new(0.0, bend.cos(), bend.sin()) * length;
            joints.push(at);
        }
    }
    let middle = [0, 5, 9, 17].iter().map(|&k| joints[k]).sum::<Vec3>() / 4.0;
    HandPose {
        share: 1.0,
        palm_at: palm_at.to_array(),
        joints: std::array::from_fn(|k| (turn * ((joints[k] - middle) * mirror) / SPAN).to_array()),
        elbow: [0.2 * -mirror.x, -0.9, -0.2],
        touch: 0.0,
    }
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1).map(PathBuf::from);
    let (model, out) = (args.next().context("usage: props MODEL OUT_DIR")?, args.next().context("no OUT_DIR")?);
    std::fs::create_dir_all(&out)?;
    let mut engine = RenderEngine::new(WIDE, HIGH);
    engine.load_model(&inspect_model_path(&model)?)?;
    let grips = |curl: f32| {
        let left = Quat::from_euler(EulerRot::YXZ, 0.5, 0.1, -1.35);
        let right = Quat::from_euler(EulerRot::YXZ, -0.5, 0.1, 1.35);
        [
            Some(hand(0, Vec3::new(3.3, -2.6, 2.2), left, curl)),
            Some(hand(1, Vec3::new(-3.3, -2.6, 2.2), right, curl)),
        ]
    };
    for prop in Prop::ALL {
        let curl = match prop {
            Prop::Phone => 0.45,
            Prop::ChipsBag => 0.6,
            Prop::ToiletRoll => 0.55,
            _ => 0.75,
        };
        let thing = |spot: Spot| Thing { look: Look::Prop(prop), spot, share: 1.0, tint: None };
        let things = if prop.worn() {
            vec![thing(Spot::Head)]
        } else {
            [0, 1].map(|side| thing(Spot::Hand { side, hold: Hold::default() })).into()
        };
        let tracking = TrackingFrame {
            hands: if prop.worn() { [None; 2] } else { grips(curl) },
            head_yaw: 0.35,
            things,
            native_direct: true,
            ..TrackingFrame::default()
        };
        for k in 0..40 {
            let colour = ColorRgba { r: 150, g: 160, b: 170, a: 255 };
            let time = k as f32 / 30.0;
            engine.render_frame(WIDE, HIGH, colour, time, 1.0 / 30.0, &tracking, &PoseOverride::default())?;
        }
        engine.last_frame().save_png(&out.join(format!("{prop:?}.png")))?;
    }
    Ok(())
}
