use anyhow::{Context, Result, ensure};
use glam::Vec3;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::Arc;
use std::time::Instant;
use waytuber_core::{
    FaceTrackingSample, Look, ObjectsConfig, Spot,
    manifest::inspect_model_path,
    types::{ColorRgba, PoseOverride, TrackingConfig},
};
use waytuber_render::RenderEngine;
use waytuber_tracking::{
    ExternalTrackingInput, Mouth, NativeSigridTracker, TrackingCombiner, Voice,
    discover_sigrid_mask_dir,
    sigrid::{
        Mind,
        net::Image,
        objects::{Objects, Pace},
        tongue::Glimpse,
        watch::Sight,
    },
    voice::RATE,
};

#[allow(dead_code)]
#[path = "../src/mirror.rs"]
mod mirror;

const WIDE: u32 = 1280;
const HIGH: u32 = 720;
const LEAP: f32 = 0.5;
const TONGUE_SHOWN: f32 = 0.3;

#[derive(Default)]
struct Take {
    frames: usize,
    face: usize,
    hands: usize,
    signals: BTreeMap<String, Vec<f32>>,
    spent_ms: Vec<f32>,
}

impl Take {
    fn push(&mut self, sample: &FaceTrackingSample, spent_ms: f32) {
        let row = signals(sample);
        let names: BTreeSet<String> = self.signals.keys().chain(row.keys()).cloned().collect();
        for name in names {
            let column = self.signals.entry(name.clone()).or_default();
            column.resize(self.frames, 0.0);
            column.push(row.get(&name).copied().unwrap_or(0.0));
        }
        let debug = sample.debug.as_ref().expect("replay runs with debug enabled");
        self.frames += 1;
        self.face += usize::from(!debug.face_pts.is_empty());
        self.hands += usize::from(debug.hands_detected);
        self.spent_ms.push(spent_ms);
    }

    fn jitter(&self, group: &str) -> f32 {
        let columns: Vec<&Vec<f32>> = self.of(group).map(|(_, column)| column).collect();
        let shakes: Vec<f32> = (0..self.frames.saturating_sub(4))
            .map(|k| {
                columns
                    .iter()
                    .map(|c| jolt(std::array::from_fn(|n| c[k + n + 1] - c[k + n])))
                    .fold(0.0, f32::max)
            })
            .collect();
        percentile(shakes, 0.95)
    }

    fn leaps(&self) -> usize {
        self.of("morph")
            .map(|(_, c)| c.windows(2).filter(|w| (w[1] - w[0]).abs() > LEAP).count())
            .sum()
    }

    fn of<'a>(&'a self, group: &'a str) -> impl Iterator<Item = (&'a String, &'a Vec<f32>)> {
        self.signals
            .iter()
            .filter(move |(name, _)| name.split('/').next() == Some(group))
    }

    fn save(&self, path: &Path) -> Result<()> {
        let mut out = std::fs::File::create(path)?;
        let names: Vec<&str> = self.signals.keys().map(String::as_str).collect();
        writeln!(out, "{}", names.join(","))?;
        for k in 0..self.frames {
            let row: Vec<String> = self.signals.values().map(|c| format!("{:.4}", c[k])).collect();
            writeln!(out, "{}", row.join(","))?;
        }
        Ok(())
    }
}

fn signals(sample: &FaceTrackingSample) -> BTreeMap<String, f32> {
    let mut row: BTreeMap<String, f32> = [
        ("head/yaw", sample.head_yaw.to_degrees()),
        ("head/pitch", sample.head_pitch.to_degrees()),
        ("head/roll", sample.head_roll.to_degrees()),
        ("place/x", sample.head_x),
        ("place/y", sample.head_y),
        ("place/z", sample.head_z),
        ("gaze/x", sample.eye_gaze_x),
        ("gaze/y", sample.eye_gaze_y),
        ("tongue/up", sample.tongue_up),
        ("mouth/shown", sample.mouth_shown.unwrap_or(0.0)),
    ]
    .map(|(name, value)| (name.to_string(), value))
    .into();
    row.extend(
        sample
            .raw_morphs
            .iter()
            .map(|(name, &value)| (format!("morph/{name}"), value)),
    );
    row.extend(sample.things.iter().map(|thing| {
        let spot = match thing.spot {
            Spot::Hand { side, .. } => ["left", "right"][side],
            Spot::Head => "head",
            Spot::Space { .. } => "laid",
        };
        let look = match thing.look {
            Look::Prop(prop) => format!("{prop:?}"),
            Look::Picture(_) => "Picture".to_string(),
        };
        (format!("thing/{spot}{look}"), thing.share)
    }));
    for thing in &sample.things {
        if let Spot::Hand { side, hold } = thing.spot {
            let side = ["left", "right"][side];
            let [x, y, z] = hold.up;
            let known = [
                ("tilt", x.atan2(y).to_degrees()), ("deep", z), ("slide", hold.slide), ("girth", hold.size[0]), ("size", hold.size[1]),
                ("near", hold.near), ("gapX", hold.gap[0]), ("gapY", hold.gap[1]), ("tip", hold.tip), ("helped", hold.helped),
            ];
            row.extend(known.map(|(name, value)| (format!("hold/{side}.{name}"), value)));
        }
    }
    let limbs = sample.debug.iter().flat_map(|debug| &debug.pose_lines);
    for ([_, _, x, y], joint) in limbs.zip(["shoulders", "elbowL", "wristL", "elbowR", "wristR"]) {
        row.extend([("x", *x), ("y", *y)].map(|(axis, v)| (format!("body/{joint}.{axis}"), v)));
    }
    let hands = sample.hands.iter().zip(["left", "right"]);
    for (hand, side) in hands.filter_map(|(hand, side)| Some((hand.as_ref()?, side))) {
        let joints = hand.joints.map(Vec3::from_array);
        for (k, joint) in (1..joints.len()).filter(|joint| joint % 4 != 0).enumerate() {
            let way = (joints[joint + 1] - joints[joint]).normalize();
            row.extend((0..3).map(|i| (format!("finger/{side}{k}.{i}"), way[i].asin().to_degrees())));
        }
        row.extend((0..3).map(|i| (format!("arm/{side}Palm.{i}"), hand.palm_at[i])));
    }
    for (bone, &[x, y, z, w]) in &sample.bone_rotations {
        let turn = 2.0 * w.signum();
        row.extend(
            [("x", x), ("y", y), ("z", z)]
                .map(|(axis, v)| (format!("arm/{bone}.{axis}"), (v * turn).to_degrees())),
        );
    }
    row
}

fn jolt(steps: [f32; 4]) -> f32 {
    let back = |a: usize, b: usize| {
        if steps[a] * steps[b] < 0.0 {
            steps[a].abs().min(steps[b].abs())
        } else {
            0.0
        }
    };
    back(1, 2).min(back(0, 1).max(back(2, 3)))
}

fn percentile(mut values: Vec<f32>, share: f32) -> f32 {
    values.sort_by(f32::total_cmp);
    values[((values.len() - 1) as f32 * share) as usize]
}

fn frame_seconds(clip: &Path) -> Result<f32> {
    let probe = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0"])
        .args(["-show_entries", "stream=avg_frame_rate", "-of", "csv=p=0"])
        .arg(clip)
        .output()?;
    let rate = String::from_utf8(probe.stdout)?;
    let (frames, seconds) = rate.trim().split_once('/').context("unreadable frame rate")?;
    Ok(seconds.parse::<f32>()? / frames.parse::<f32>()?)
}

struct Stage {
    engine: RenderEngine,
    combiner: TrackingCombiner,
    config: TrackingConfig,
    encoder: Child,
    picture: ChildStdin,
    seconds: f32,
}

impl Stage {
    fn open(model: &Path, dt: f32, out: &Path) -> Result<Self> {
        let mut engine = RenderEngine::new(WIDE, HIGH);
        let entry = engine.load_model(&inspect_model_path(model)?)?;
        let mask = discover_sigrid_mask_dir().context("mask assets are missing")?;
        let likenesses = out.parent().context("the render has no folder")?.with_file_name("flesh");
        engine.set_likeness(mirror::recall(&entry, &mask, &likenesses, || 0.0)?);
        let mut encoder = Command::new("ffmpeg")
            .args(["-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba"])
            .args(["-s", &format!("{WIDE}x{HIGH}"), "-r", &format!("{}", 1.0 / dt)])
            .args(["-i", "-", "-pix_fmt", "yuv420p", "-b:v", "40M"])
            .arg(out)
            .stdin(Stdio::piped())
            .spawn()?;
        let picture = encoder.stdin.take().context("ffmpeg has no input")?;
        Ok(Self {
            engine,
            combiner: TrackingCombiner::new(),
            config: TrackingConfig {
                camera_portal_enabled: true,
                idle_enabled: false,
                ..TrackingConfig::default()
            },
            encoder,
            picture,
            seconds: 0.0,
        })
    }

    fn show(&mut self, face: FaceTrackingSample, mouth: Option<Mouth>, dt: f32) -> Result<()> {
        self.seconds += dt;
        let input = ExternalTrackingInput {
            face,
            mouth,
            ..ExternalTrackingInput::default()
        };
        let tracking = self.combiner.update(dt, &self.config, false, &input);
        let shot = self.engine.render_frame(
            WIDE,
            HIGH,
            ColorRgba { r: 150, g: 160, b: 170, a: 255 },
            self.seconds,
            dt,
            tracking,
            &PoseOverride::default(),
        )?;
        self.picture.write_all(&shot.rgba)?;
        Ok(())
    }

    fn close(mut self) -> Result<()> {
        drop(self.picture);
        ensure!(self.encoder.wait()?.success(), "ffmpeg failed to encode the render");
        Ok(())
    }
}

type Seen = (Sight, Option<Glimpse>, f32);

fn watch(clip: &Path, mut show: impl FnMut(&[u8]) -> Result<()>) -> Result<()> {
    let mut decoder = Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(clip)
        .args(["-vf", &format!("scale={WIDE}:{HIGH}:flags=lanczos")])
        .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        .stdout(Stdio::piped())
        .spawn()?;
    let mut video = decoder.stdout.take().context("ffmpeg has no output")?;
    let mut frame = vec![0; (WIDE * HIGH * 3) as usize];
    loop {
        match video.read_exact(&mut frame) {
            Ok(()) => {}
            Err(err) if err.kind() == ErrorKind::UnexpectedEof => break,
            Err(err) => return Err(err.into()),
        }
        show(&frame)?;
    }
    ensure!(decoder.wait()?.success(), "ffmpeg failed on {}", clip.display());
    Ok(())
}

fn look(mask: &Path, fov_deg: f32, clip: &Path) -> Result<Vec<Seen>> {
    let mut tracker = NativeSigridTracker::load(mask, fov_deg)?;
    let mut seen = Vec::new();
    watch(clip, |frame| {
        let started = Instant::now();
        let (sight, tongue) = tracker.look(frame)?;
        seen.push((sight, tongue, started.elapsed().as_secs_f32() * 1000.0));
        Ok(())
    })?;
    Ok(seen)
}

fn remembered(mask: &Path, fov_deg: f32, clip: &Path, file: &Path) -> Result<Vec<Seen>> {
    if !file.is_file() {
        serde_json::to_writer(std::fs::File::create(file)?, &look(mask, fov_deg, clip)?)?;
    }
    Ok(serde_json::from_slice(&std::fs::read(file)?)?)
}

fn listen(clip: &Path, frames: usize, dt: f32) -> Result<Vec<Option<Mouth>>> {
    let decoded = Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(clip)
        .args(["-map", "0:a?", "-f", "f32le", "-ac", "1", "-ar", &RATE.to_string(), "-"])
        .output()?;
    let sound: Vec<f32> = decoded
        .stdout
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let mut voice = Voice::load()?;
    let (mut heard, mut mouth) = (0, None);
    (1..=frames)
        .map(|k| {
            let now = ((k as f32 * dt * RATE as f32) as usize).min(sound.len());
            mouth = voice.hear(&sound[heard..now])?.or(mouth);
            heard = now;
            Ok(mouth)
        })
        .collect()
}

fn replay(
    mask: &Path,
    fov_deg: f32,
    dt: f32,
    seen: &[Seen],
    said: &[Option<Mouth>],
    clip: &Path,
    stage: Option<Stage>,
) -> Result<Take> {
    let mut mind = Mind::load(mask, fov_deg, None)?;
    let (mut take, mut stage) = (Take::default(), stage);
    let objects = std::env::var_os("WAYTUBER_REPLAY_OBJECTS").map(PathBuf::from);
    let config = ObjectsConfig { camera_cutouts: true, ..ObjectsConfig::default() };
    let mut objects = objects
        .map(|folder| anyhow::Ok(Objects::new(mind.lookout(&folder, config)?, Pace::Rehearsal)))
        .transpose()?;
    let mut frames = Vec::new();
    if objects.is_some() {
        watch(clip, |frame| {
            frames.push(Arc::new(Image { wide: WIDE as usize, high: HIGH as usize, pixels: frame.to_vec() }));
            Ok(())
        })?;
    }
    for (k, ((sight, tongue, looked_ms), &mouth)) in seen.iter().zip(said).enumerate() {
        let started = Instant::now();
        let licked = |_: &_| tongue.context("the recording has a face without a tongue");
        let mut sample = mind.follow(sight, licked, (WIDE, HIGH), dt, true)?;
        if let Some(objects) = &mut objects {
            sample.things = mind.things(objects, &frames[k], sight, &sample, dt, true)?;
        }
        take.push(&sample, looked_ms + started.elapsed().as_secs_f32() * 1000.0);
        if let Some(stage) = &mut stage {
            stage.show(sample, mouth, dt)?;
        }
    }
    stage.map(Stage::close).transpose()?;
    ensure!(take.frames > 4, "the clip is too short");
    Ok(take)
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1).map(PathBuf::from);
    let out = args.next().context("usage: replay OUT_DIR DIAGONAL_FOV_DEG CLIP...")?;
    let fov_deg = args
        .next()
        .and_then(|v| v.to_str()?.parse().ok())
        .context("the diagonal field of view must be a number of degrees")?;
    std::fs::create_dir_all(&out)?;
    let mask = discover_sigrid_mask_dir().context("mask assets are missing")?;
    let model = std::env::var_os("WAYTUBER_REPLAY_MODEL").map(PathBuf::from);
    println!(
        "{:26} {:>6} {:>5} {:>5} {:>7} {:>7} {:>7} {:>7} {:>5} {:>7} {:>13} {:>7}",
        "clip", "frames", "face", "hands", "head°", "arm°", "finger°", "morph%", "leaps", "tongue%", "side", "ms p50"
    );
    for clip in args {
        let name = clip.file_stem().context("clip has no name")?.to_string_lossy().into_owned();
        let render = out.join(format!("{name}.mp4"));
        let dt = frame_seconds(&clip)?;
        let seen = remembered(&mask, fov_deg, &clip, &clip.with_extension("looks.json"))?;
        let stage = model.as_deref().map(|model| Stage::open(model, dt, &render)).transpose()?;
        let said = listen(&clip, seen.len(), dt)?;
        let take = replay(&mask, fov_deg, dt, &seen, &said, &clip, stage)?;
        take.save(&out.join(format!("{name}.csv")))?;
        let column = |name: &str| take.signals.get(name).cloned().unwrap_or_default();
        let shown = column("morph/tongue").iter().filter(|&&v| v > TONGUE_SHOWN).count();
        let (low, high) = column("morph/tongueSide")
            .iter()
            .fold((0.0f32, 0.0f32), |(l, h), &v| (l.min(v), h.max(v)));
        println!(
            "{name:26} {:6} {:4.0}% {:5.2} {:7.2} {:7.2} {:7.2} {:7.2} {:5} {:6.0}% {:+6.2}{:+7.2} {:7.0}",
            take.frames,
            100.0 * take.face as f32 / take.frames as f32,
            take.hands as f32 / take.frames as f32,
            take.jitter("head"),
            take.jitter("arm"),
            take.jitter("finger"),
            take.jitter("morph") * 100.0,
            take.leaps(),
            100.0 * shown as f32 / take.frames as f32,
            low,
            high,
            percentile(take.spent_ms.clone(), 0.5),
        );
    }
    Ok(())
}
