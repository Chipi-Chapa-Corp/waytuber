use super::{
    body::Body,
    face::{Marks, Person, Reader, middle},
    hands::Hand,
    lids::{GAZE_LID, Lids, Look},
    mimic::{Mimic, Sides},
    seat::Seat,
    tongue::Tongue,
};
use crate::steady::{Band, Flow, smoothstep};
use glam::{DMat3, EulerRot, Vec2, Vec3};
use waytuber_core::GAZE_REACH;
use std::f32::consts::{PI, TAU};

pub const SHAPES: [&str; 31] = [
    "blink",
    "squint",
    "smileL",
    "smileR",
    "cheek",
    "browInner",
    "browOuterL",
    "browOuterR",
    "browDownL",
    "browDownR",
    "sneer",
    "jaw",
    "press",
    "pucker",
    "funnel",
    "stretch",
    "frown",
    "dimple",
    "upperUp",
    "lowerDown",
    "roll",
    "rollUp",
    "shrug",
    "chin",
    "shift",
    "puff",
    "close",
    "tongue",
    "tongueLift",
    "tongueFall",
    "tongueSide",
];

const BROAD: f32 = 1280.0;
const TALL: f32 = 720.0;
const GLANCE: [f32; 2] = [1.42, 1.73];
const MOST: f32 = 1.4;
const GAPS: [(&str, f32); 12] = [
    ("jaw", DROP),
    ("sneer", 8.0),
    ("funnel", 11.1),
    ("upperUp", 5.6),
    ("lowerDown", 6.2),
    ("shrug", 4.4),
    ("press", -4.3),
    ("pucker", 0.45),
    ("dimple", -2.4),
    ("roll", -1.9),
    ("rollUp", -2.5),
    ("chin", -7.65),
];
const AJAR: [f32; 2] = [0.05, 0.15];
const LIPS: Band = Band {
    still: 2.0,
    quick: 10.0,
};
const VISIBLE: [f32; 2] = [0.5, 0.95];
const FORGET: f32 = 0.4;
const POUT: f32 = 6.0;
const ROLLED: f32 = 3.0;
const PURSED: [f32; 2] = [5.0, 8.0];
const SPREAD: f32 = 9.0;
const OUTER: f32 = 0.95;
const AVATAR_LIPS: f32 = 0.9;
const EASE: f32 = 120.0;
const PARTED: f32 = 1.2;
const UNSEALED: [f32; 2] = [0.8, 2.2];
const SEALED: f32 = -2.4;
const CLOSING: f32 = 35.6;
const DROP: f32 = 33.6;
const BARING: [(f32, f32, f32); 2] = [(0.20, 6.2, 0.5), (0.13, 5.6, 0.35)];
const GAINS: [(&str, f32, f32); 9] = [
    ("smileL", 1.5, MOST),
    ("smileR", 1.5, MOST),
    ("frown", 1.3, 1.0),
    ("browDownL", 2.2, 1.8),
    ("browDownR", 2.2, 1.8),
    ("browInner", 1.6, 1.8),
    ("sneer", 1.2, MOST),
    ("shift", 1.35, 1.35),
    ("pucker", 1.2, 1.1),
];
const SIDELONG: [(&str, f32); 4] = [
    ("pucker", 0.45),
    ("funnel", 0.45),
    ("roll", 0.85),
    ("rollUp", 0.85),
];
const ASKEW: [f32; 2] = [0.15, 0.80];
const MOUTH: [&str; 18] = [
    "jaw", "close", "press", "pucker", "funnel", "stretch", "frown", "dimple", "upperUp",
    "lowerDown", "roll", "rollUp", "shrug", "chin", "shift", "puff", "smileL", "smileR",
];
const BORDER: f64 = 14.0;
const PINCH_SQUINT: f32 = 0.50;
const PINCH_RAISED: [f32; 3] = [0.26, 0.13, 0.12];
const MERRY: f32 = 0.10;
const FREE: [&str; 4] = ["shift", "blink", "tongueLift", "tongueSide"];
const FAINT: f32 = 0.008;
const TURN: [f32; 3] = [80.0, 55.0, 60.0];
const MIRTH: f32 = 0.6;
const SLACK: f32 = 0.10;
const NECK: f32 = 0.30;
const KNEE: f32 = 0.0375;
const PAIRED: f32 = 0.5;
const EYE: Band = Band {
    still: 0.3,
    quick: 12.0,
};
const NOD: Band = Band {
    still: 0.5,
    quick: 6.0,
};
const TILT: Band = Band {
    still: 0.5,
    quick: 10.0,
};
const TWIST: Band = Band {
    still: 0.3,
    quick: 0.7,
};
const DEGREE: f32 = 0.1;
const TRUNK_LAG: f32 = 0.05;
const FOG: [f32; 2] = [0.012, 0.028];
const PATIENCE: f32 = 0.5;
const AWAY: f32 = 1.2;
const LEARN: f32 = 12.0;
const FACING: f32 = 35.0;
const LEVEL: [f32; 2] = [-6.0, 18.0];

pub struct Mime {
    pub sides: Vec<Sides>,
    pub gaze: [f32; 2],
    pub lids: [f32; 2],
    pub head_deg: [f32; 3],
    pub trunk_yaw: f32,
    pub place: Vec3,
    pub lick: [f32; 2],
}

#[derive(Default)]
struct Rest {
    seen: Vec<[f32; 5]>,
    age: f32,
    facing: f32,
    calm: Option<[f32; 5]>,
}

impl Rest {
    fn learn(&mut self, now: [f32; 5], mouth_shown: f32, dt: f32) -> [f32; 5] {
        if self.seen.is_empty() || self.age < LEARN && mouth_shown > VISIBLE[0] {
            self.age += dt;
            self.seen.push(now);
            self.facing += dt * f32::from(now[0].abs() < FACING);
            let known = (self.facing / LEARN).min(1.0);
            self.calm = Some(std::array::from_fn(|i| {
                let upright = [0, 2].contains(&i);
                let resting = self.seen.iter().filter(|s| !upright || s[0].abs() < FACING);
                let calm = middle(resting.map(|s| s[i] as f64)) as f32;
                if upright { calm * known } else { calm }
            }));
        }
        let mut calm = self.calm.unwrap();
        calm[1] = calm[1].clamp(LEVEL[0], LEVEL[1]);
        calm
    }
}

struct Names {
    blink: usize,
    squint: usize,
    cheek: usize,
    smile: [usize; 2],
    frown: usize,
    jaw: usize,
    close: usize,
    sneer: usize,
    shift: usize,
    lower: usize,
    upper: usize,
    funnel: usize,
    pucker: usize,
    roll: usize,
    roll_up: usize,
}

fn wrap(angle: f32) -> f32 {
    (angle + PI).rem_euclid(TAU) - PI
}

fn turned_from(turn: DMat3, calm_deg: [f32; 3]) -> [f32; 3] {
    let [yaw, pitch, roll] = calm_deg.map(|angle| f64::from(angle).to_radians());
    let at_rest = DMat3::from_euler(EulerRot::YXZ, yaw, pitch, roll);
    let (yaw, pitch, roll) = (turn * at_rest.transpose()).to_euler(EulerRot::YXZ);
    [yaw, pitch, roll].map(|angle| angle.to_degrees() as f32)
}

pub struct Puppet {
    pub tongue: Tongue,
    mimic: Mimic,
    gaps: Vec<(usize, f32)>,
    gains: Vec<(usize, f32)>,
    most: Vec<f32>,
    mouth: Vec<usize>,
    scowl: [usize; 2],
    sidelong: Vec<(usize, f32)>,
    split: Vec<Option<usize>>,
    free: Vec<bool>,
    at: Names,
    goal: Vec<Sides>,
    face: Vec<Sides>,
    lids: Lids,
    gaze: [f32; 2],
    head: [f32; 3],
    yaw: f32,
    trunk_goal: f32,
    turns: f32,
    faced: Option<f32>,
    absent: f32,
    rest: Rest,
    kept: Vec<Sides>,
    kept_lips: f32,
    lips: Flow,
    gazing: Flow,
    turning: Flow,
    twisting: Flow,
    seat: Seat,
    breath: f32,
    time: f32,
}

impl Puppet {
    pub fn new(mimic: Mimic) -> Self {
        let id = |name: &str| SHAPES.iter().position(|s| *s == name).unwrap();
        let split = SHAPES
            .iter()
            .map(|s| match s.as_bytes().last() {
                Some(b'L') => Some(0),
                Some(b'R') => Some(1),
                _ => None,
            })
            .collect();
        let count = SHAPES.len();
        Self {
            tongue: Tongue::new(id),
            mimic,
            gains: GAINS
                .iter()
                .filter(|(_, gain, _)| *gain > 1.0)
                .map(|&(name, gain, _)| (id(name), gain))
                .collect(),
            most: SHAPES
                .iter()
                .map(|s| {
                    GAINS
                        .iter()
                        .find(|(name, ..)| name == s)
                        .map_or(MOST, |(_, _, most)| *most)
                })
                .collect(),
            mouth: MOUTH.iter().map(|name| id(name)).collect(),
            sidelong: SIDELONG
                .iter()
                .map(|&(name, share)| (id(name), share))
                .collect(),
            scowl: ["browDownL", "browDownR"].map(id),
            gaps: GAPS.iter().map(|&(name, gain)| (id(name), gain)).collect(),
            split,
            free: SHAPES.iter().map(|s| FREE.contains(s)).collect(),
            at: Names {
                blink: id("blink"),
                squint: id("squint"),
                cheek: id("cheek"),
                smile: [id("smileL"), id("smileR")],
                frown: id("frown"),
                jaw: id("jaw"),
                close: id("close"),
                sneer: id("sneer"),
                shift: id("shift"),
                lower: id("lowerDown"),
                upper: id("upperUp"),
                funnel: id("funnel"),
                pucker: id("pucker"),
                roll: id("roll"),
                roll_up: id("rollUp"),
            },
            goal: vec![[0.0; 2]; count],
            face: vec![[0.0; 2]; count],
            lids: Lids::default(),
            gaze: [0.0; 2],
            head: [0.0; 3],
            yaw: 0.0,
            trunk_goal: 0.0,
            turns: 0.0,
            faced: None,
            absent: f32::MAX,
            rest: Rest::default(),
            kept: vec![[0.0; 2]; count],
            kept_lips: 0.0,
            lips: Flow::new(vec![LIPS], [0, 0].into_iter()),
            gazing: Flow::new(vec![EYE], [0, 0].into_iter()),
            turning: Flow::new(vec![NOD, TILT], [0, 0, 1].into_iter()),
            twisting: Flow::new(vec![TWIST], [0].into_iter()),
            seat: Seat::default(),
            breath: 0.0,
            time: 0.0,
        }
    }

    pub fn calm(&mut self) {
        self.rest = Rest::default();
        self.seat = Seat::default();
        self.lids = Lids::default();
        self.mimic.calm();
    }

    pub fn trunk(&mut self, body: &Body, aside: f32, head: Option<f32>, dt: f32) {
        self.turns += wrap(body.yaw - aside - self.turns);
        self.faced = head.or(self.faced.filter(|faced| faced.to_degrees().abs() < FACING));
        if let Some(head) = self.faced {
            let near = wrap(self.turns);
            self.turns += near.clamp(head.min(0.0) - NECK, head.max(0.0) + NECK) - near;
        }
        self.trunk_goal = (self.twisting.next(&[self.turns.to_degrees() * DEGREE], &[dt])[0] / DEGREE).to_radians();
    }

    fn turned(&self) -> f32 {
        let near = wrap(self.yaw);
        self.yaw - near + near.signum() * (near.abs() - SLACK).max(0.0)
    }

    pub fn follow(
        &mut self,
        person: &Person,
        seen: Option<(&Reader, &Marks)>,
        hands: &[Option<Hand>; 2],
        mouth_shown: f32,
        dt: f32,
    ) {
        let Some((reader, marks)) = seen else {
            self.absent += dt;
            return;
        };
        if self.absent > AWAY {
            self.seat.arrive();
        }
        self.absent = 0.0;
        let open = reader.openings(person, marks);
        let turn = reader.shown_turn();
        let ahead = turn.z_axis;
        let Some(place) = reader.place else {
            return;
        };
        let sway = reader.sway();
        let now = [
            sway.to_degrees(),
            (-ahead.y).asin().to_degrees() as f32,
            turn.x_axis.y.atan2(turn.y_axis.y).to_degrees() as f32,
            reader.gaze[0][0].midpoint(reader.gaze[1][0]) as f32,
            reader.gaze[0][1].midpoint(reader.gaze[1][1]) as f32,
        ];
        let calm = self.rest.learn(now, mouth_shown, dt);
        let dim = 1.0 - 0.8 * smoothstep(marks.haze(), FOG[0], FOG[1]);
        let moved: [f32; 5] = std::array::from_fn(|i| now[i] - calm[i]);

        let mut goal = self.mimic.read(
            reader,
            person,
            marks,
            hands,
            mouth_shown,
            Vec2::new(BROAD, TALL),
            dim,
            dt,
        );
        self.pair(&mut goal);
        for &(shape, gain) in &self.gains {
            goal[shape].iter_mut().for_each(|v| {
                *v *= gain * v.powi(2) / (v.powi(2) + (KNEE * (gain - 1.0)).powi(2) + 1e-8)
            });
        }
        self.cheer(&mut goal);
        let lips = self.apart(&goal, open.lips, open.mouth);
        let [lips, shown] = self.lips.next(&[lips, mouth_shown], &[dt * dim; 2])[..] else {
            unreachable!()
        };
        let lips = self.remember(&mut goal, lips, shown, dt);
        let middle_fn = |list: &[Sides], shape: usize| list[shape][0].midpoint(list[shape][1]);
        goal[self.at.jaw] = [middle_fn(&goal, self.at.jaw); 2];
        goal[self.at.shift] = [middle_fn(&goal, self.at.shift); 2];
        let askew = smoothstep(goal[self.at.shift][0].abs(), ASKEW[0], ASKEW[1]);
        for &(shape, share) in &self.sidelong {
            goal[shape]
                .iter_mut()
                .for_each(|v| *v *= 1.0 - askew * share);
        }
        let parted = PARTED
            + self
                .gaps
                .iter()
                .map(|&(shape, gain)| middle_fn(&goal, shape) * gain)
                .sum::<f32>();
        let lips = lips.max(0.0);
        let wanted = SEALED + smoothstep(lips, UNSEALED[0], UNSEALED[1]) * (lips * AVATAR_LIPS - SEALED);
        let excess = parted - wanted;
        if excess > 0.0 {
            goal[self.at.close] = [(excess / CLOSING).min(0.9); 2];
        } else {
            self.bare(&mut goal, -excess);
        }
        for (goal, &most) in goal.iter_mut().zip(&self.most) {
            goal.iter_mut().for_each(|v| *v = v.clamp(-most, most));
        }
        self.goal = goal;

        let look = Look {
            open: open.lids,
            doubt: open.doubt,
            veiled: reader.veiled(marks, hands, BORDER),
            sway,
            haze: marks.haze(),
            dim,
            lowered: self.lowered(),
        };
        self.lids.follow(&look, dt);
        if self.lids.at[0].max(self.lids.at[1]) < 0.6 {
            let seen: [f32; 2] = std::array::from_fn(|i| {
                let look = [moved[3], -moved[4]][i] * GLANCE[i];
                DEGREE * look.clamp(-GAZE_REACH[i], GAZE_REACH[i]).to_degrees()
            });
            let smooth = self.gazing.next(&seen, &[dt * dim; 2]);
            self.gaze = std::array::from_fn(|i| (smooth[i] / DEGREE).to_radians());
        }
        let turned = turned_from(turn, [calm[0], calm[1], calm[2]]);
        let seen: [f32; 3] = std::array::from_fn(|i| {
            DEGREE * turned[i] / (1.0 + (turned[i] / TURN[i]).powi(4)).powf(0.25)
        });
        let smooth = self.turning.next(&seen, &[dt * dim; 3]);
        self.head = std::array::from_fn(|i| smooth[i] / DEGREE);
        let at = Vec3::new(place.x as f32, -place.y as f32, -place.z as f32);
        self.seat.follow(at, marks.whole(f64::from(BROAD)), dim, dt);
    }

    fn remember(&mut self, goal: &mut [Sides], lips: f32, shown: f32, dt: f32) -> f32 {
        let (seen, fade) = (smoothstep(shown, VISIBLE[0], VISIBLE[1]), (-dt / FORGET).exp());
        let keep = |kept: &mut f32, now: f32| {
            *kept *= fade;
            *kept += (now - *kept) * seen;
            *kept
        };
        for &shape in &self.mouth {
            for (kept, now) in self.kept[shape].iter_mut().zip(&mut goal[shape]) {
                *now = keep(kept, *now);
            }
        }
        keep(&mut self.kept_lips, lips)
    }

    fn pair(&self, goal: &mut [Sides]) {
        let [left, right] = self.scowl;
        let least = goal[left][0].min(goal[right][1]);
        goal[left][0] += (least - goal[left][0]) * PAIRED;
        goal[right][1] += (least - goal[right][1]) * PAIRED;
    }

    fn cheer(&self, goal: &mut [Sides]) {
        for (side, smile) in self.at.smile.into_iter().enumerate() {
            let merry = goal[smile][side].clamp(0.0, 1.0);
            goal[self.at.frown][side] *= 1.0 - merry;
            goal[self.scowl[side]][side] *= 1.0 - MIRTH * merry;
        }
        let [left, right] = goal[self.at.frown];
        let pout = goal[self.at.pucker].map(|v| v.clamp(0.0, 1.0));
        goal[self.at.frown] = [left - left.min(right) * pout[0], right - left.min(right) * pout[1]];
    }

    fn apart(&self, goal: &[Sides], lips: f32, mouth: f32) -> f32 {
        let mean = |shape: usize| goal[shape][0].midpoint(goal[shape][1]);
        let (ajar, pout) = (
            smoothstep(mean(self.at.jaw), AJAR[0], AJAR[1]),
            mean(self.at.pucker),
        );
        let rolled = (mean(self.at.roll) + mean(self.at.roll_up)).max(0.0);
        let unsure = 1.0 - smoothstep(lips, PURSED[0], PURSED[1]);
        let apart = lips - ROLLED * rolled * unsure;
        (apart - POUT * pout * (1.0 - ajar) * unsure)
            .max((mouth * smoothstep(apart, 0.0, 1.2) - SPREAD * pout) * ajar * OUTER)
    }

    fn bare(&self, goal: &mut [Sides], missing: f32) {
        let lips = [self.at.lower, self.at.upper].into_iter().zip(BARING);
        let left = lips.fold(missing, |left, (shape, (share, reach, most))| {
            let more = (missing * share / reach).min(most);
            goal[shape].iter_mut().for_each(|v| *v += more);
            left - more * reach
        });
        goal[self.at.jaw].iter_mut().for_each(|v| *v += left / DROP);
    }

    fn lowered(&self) -> f32 {
        GAZE_LID * (-self.gaze[1]).max(0.0)
    }

    pub fn update(&mut self, dt: f32) -> Mime {
        self.time += dt;
        self.yaw += (self.trunk_goal - self.yaw) * (1.0 - (-dt / TRUNK_LAG).exp());
        self.breath += dt * 1.5;
        let inhale = self.breath.sin();
        if self.absent > PATIENCE {
            let ease = (-dt * 4.0).exp();
            self.goal
                .as_flattened_mut()
                .iter_mut()
                .chain(&mut self.tongue.at)
                .chain(&mut self.lids.at)
                .chain(&mut self.gaze)
                .chain(&mut self.head)
                .for_each(|v| *v *= ease);
            let beat = (self.time % 3.7) / 0.18;
            if beat < 1.0 {
                self.lids.at = [(beat * PI).sin(); 2];
            }
        }
        let share = 1.0 - (-dt * EASE).exp();
        for (face, goal) in self
            .face
            .as_flattened_mut()
            .iter_mut()
            .zip(self.goal.as_flattened())
        {
            *face += (goal - *face) * share;
        }
        let at = &self.at;
        let mut sides = self.face.clone();
        let mut squeezed = [0.0; 2];
        for s in 0..2 {
            let bare = 1.0 - self.lids.shut(s);
            let raised = PINCH_RAISED
                .iter()
                .zip([at.cheek, at.sneer, at.smile[s]])
                .map(|(share, shape)| share * self.face[shape][s].max(0.0))
                .sum::<f32>();
            let squint = 0.8 * self.face[at.squint][s]
                + 0.7 * self.face[at.cheek][s]
                + 0.44 * self.face[at.smile[s]][s];
            let room = (self.lids.lowered(s, self.lowered()) + MERRY - raised * bare).max(0.0);
            sides[at.squint][s] = (squint.clamp(0.0, 0.85) * bare).min(room / PINCH_SQUINT);
            squeezed[s] = PINCH_SQUINT * sides[at.squint][s] + raised * bare;
            sides[at.blink][s] = self.lids.drawn(s, squeezed[s], self.lowered());
            let parted = self.face[at.jaw][s]
                + 0.5 * self.face[at.lower][s]
                + self.face[at.upper][s]
                + self.face[at.funnel][s];
            sides[at.close][s] =
                sides[at.close][s].max(0.10 * (1.0 - smoothstep(parted, 0.01, 0.16)));
            sides[at.sneer][s] += 0.03 * inhale.max(0.0);
        }
        self.tongue.pose(&mut sides, dt);
        for (shape, pair) in sides.iter_mut().enumerate() {
            if let Some(side) = self.split[shape] {
                *pair = [pair[side]; 2];
            }
            for value in pair.iter_mut() {
                let kept = if self.free[shape] {
                    *value
                } else {
                    value.max(0.0)
                };
                *value = kept.signum() * (kept.abs() - FAINT).max(0.0);
            }
        }
        let place = self.seat.update(dt);
        Mime {
            sides,
            gaze: [self.gaze[0], self.gaze[1].min(-self.lids.cast_down(squeezed))],
            lids: self.lids.at,
            head_deg: [
                wrap(self.head[0].to_radians() - self.turned()).to_degrees(),
                self.head[1],
                self.head[2],
            ],
            trunk_yaw: self.turned(),
            place,
            lick: self.tongue.lick(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sigrid::discover_sigrid_mask_dir;

    fn puppet() -> Option<Puppet> {
        let mask = discover_sigrid_mask_dir()?;
        Some(Puppet::new(Mimic::load(&mask.join("assets/mask"), &SHAPES).unwrap()))
    }

    #[test]
    fn a_grin_does_not_squint_open_eyes_shut() {
        let Some(mut puppet) = puppet() else {
            return;
        };
        puppet.absent = 0.0;
        for shape in [puppet.at.squint, puppet.at.smile[0], puppet.at.smile[1]] {
            puppet.goal[shape] = [1.0; 2];
        }
        let (squint, blink) = (puppet.at.squint, puppet.at.blink);
        let grin = (0..30).map(|_| puppet.update(1.0 / 30.0)).last().unwrap();
        assert!(grin.sides[squint][0] * PINCH_SQUINT <= MERRY, "{:?}", grin.sides[squint]);
        assert_eq!(grin.sides[blink], [0.0; 2]);
    }

    #[test]
    fn a_covered_mouth_closes_calmly_and_an_uncovered_one_is_believed_at_once() {
        let Some(mut puppet) = puppet() else {
            return;
        };
        let dt = 1.0 / 30.0;
        let jaw = puppet.at.jaw;
        let mut look = |open: f32, shown: f32| {
            let mut goal = vec![[0.0; 2]; SHAPES.len()];
            goal[jaw] = [open; 2];
            puppet.remember(&mut goal, 0.0, shown, dt);
            goal[jaw][0]
        };
        assert_eq!(look(0.8, 1.0), 0.8);
        let covered: Vec<f32> = (0..60).map(|k| look([0.0, 1.3][k % 2], 0.3)).collect();
        assert!(covered[0] > 0.7 && covered.windows(2).all(|pair| (0.0..0.08).contains(&(pair[0] - pair[1]))), "{covered:?}");
        assert!(covered[59] < 0.01);
        assert_eq!(look(0.6, 1.0), 0.6);
    }

    #[test]
    fn brows_drawn_together_keep_their_anger_and_a_lone_one_is_half_believed() {
        let Some(puppet) = puppet() else { return };
        let [left, right] = puppet.scowl;
        let paired = |down: Sides| {
            let mut goal = vec![[0.0; 2]; SHAPES.len()];
            (goal[left][0], goal[right][1]) = (down[0], down[1]);
            puppet.pair(&mut goal);
            [goal[left][0], goal[right][1]]
        };
        assert_eq!(paired([0.6, 0.6]), [0.6, 0.6]);
        assert_eq!(paired([0.6, 0.0]), [0.3, 0.0]);
    }

    #[test]
    fn a_smile_outweighs_a_frown_on_its_own_side_only() {
        let Some(puppet) = puppet() else {
            return;
        };
        let mut goal = vec![[0.0; 2]; SHAPES.len()];
        goal[puppet.at.frown] = [0.6; 2];
        goal[puppet.at.smile[0]] = [1.0; 2];
        puppet.cheer(&mut goal);
        assert_eq!(goal[puppet.at.frown], [0.0, 0.6]);
    }

    #[test]
    fn a_grin_is_not_angry() {
        let Some(puppet) = puppet() else { return };
        let mut goal = vec![[0.0; 2]; SHAPES.len()];
        for shape in puppet.scowl.into_iter().chain(puppet.at.smile) {
            goal[shape] = [1.0; 2];
        }
        puppet.cheer(&mut goal);
        assert!(puppet.scowl.iter().enumerate().all(|(side, &shape)| goal[shape][side] < 0.5));
    }

    #[test]
    fn a_wide_open_mouth_opens_no_wider_than_the_persons() {
        let Some(puppet) = puppet() else { return };
        let mut goal = vec![[0.0; 2]; SHAPES.len()];
        goal[puppet.at.jaw] = [0.5; 2];
        assert_eq!(puppet.apart(&goal, 14.0, 14.0), 14.0);
    }

    #[test]
    fn a_pout_is_not_sad_but_may_be_crooked() {
        let Some(puppet) = puppet() else {
            return;
        };
        let mut goal = vec![[0.0; 2]; SHAPES.len()];
        goal[puppet.at.pucker] = [1.0; 2];
        for (seen, shown) in [([0.8; 2], [0.0; 2]), ([0.0, 0.8], [0.0, 0.8])] {
            goal[puppet.at.frown] = seen;
            puppet.cheer(&mut goal);
            assert_eq!(goal[puppet.at.frown], shown);
        }
    }

    #[test]
    fn bared_teeth_open_the_lips_before_the_jaw() {
        let Some(puppet) = puppet() else {
            return;
        };
        let mut goal = vec![[0.0; 2]; SHAPES.len()];
        puppet.bare(&mut goal, 6.0);
        let [lower, upper, jaw] = [puppet.at.lower, puppet.at.upper, puppet.at.jaw].map(|shape| goal[shape][0]);
        let gap = lower * BARING[0].1 + upper * BARING[1].1 + jaw * DROP;
        assert!((gap - 6.0).abs() < 1e-3, "{gap}");
        assert!(lower > jaw && upper > jaw && jaw < 0.15, "{lower} {upper} {jaw}");
    }

    #[test]
    fn a_pout_keeps_nearly_closed_lips_shut_but_not_clearly_parted_ones() {
        let Some(puppet) = puppet() else {
            return;
        };
        let mut goal = vec![[0.0; 2]; SHAPES.len()];
        goal[puppet.at.pucker] = [0.8; 2];
        goal[puppet.at.roll] = [0.5; 2];
        assert!(puppet.apart(&goal, 3.0, 3.0) <= 0.0);
        assert_eq!(puppet.apart(&goal, 9.0, 9.0), 9.0);
    }

    #[test]
    fn a_head_that_rests_looking_down_tilts_without_turning_or_nodding() {
        let calm = [4.0, 12.0, -3.0];
        let [yaw, pitch, roll] = calm.map(|angle| f64::from(angle).to_radians());
        let at_rest = DMat3::from_euler(EulerRot::YXZ, yaw, pitch, roll);
        for tilt in [-40.0f64, 0.0, 40.0] {
            let seen = DMat3::from_rotation_z(tilt.to_radians()) * at_rest;
            let [yaw, pitch, roll] = turned_from(seen, calm);
            assert!(yaw.abs() < 1e-3 && pitch.abs() < 1e-3, "tilting by {tilt} turned the head {yaw} {pitch}");
            assert!((f64::from(roll) - tilt).abs() < 1e-3);
        }
    }

    #[test]
    fn a_head_turned_away_at_the_start_is_not_taken_for_rest() {
        let aside = [20.0, 0.0, 15.0, 0.0, 0.0];
        let mut rest = Rest::default();
        let dt = 1.0 / 30.0;
        let at_first = rest.learn(aside, 1.0, dt);
        assert!(at_first[0] < 1.0 && at_first[2] < 1.0, "the first look became rest: {at_first:?}");
        let habit = (0..(LEARN / dt) as usize + 1).map(|_| rest.learn(aside, 1.0, dt)).last().unwrap();
        assert_eq!(habit, aside);
    }

    #[test]
    fn a_head_tipped_back_to_drink_is_not_taken_for_rest() {
        let mut rest = Rest::default();
        let level = [0.0; 5];
        let drinking = [0.0, -30.0, 0.0, 0.0, 0.0];
        (0..15).for_each(|_| assert_eq!(rest.learn(level, 1.0, 1.0 / 30.0), level));
        (0..150).for_each(|_| assert_eq!(rest.learn(drinking, 0.0, 1.0 / 30.0), level));
        assert_eq!(rest.learn(level, 1.0, 1.0 / 30.0), level);
    }

    #[test]
    fn a_profile_at_the_start_does_not_turn_the_head_away_later() {
        let mut rest = Rest::default();
        let profile = [-60.0, 0.0, 0.0, 0.0, 0.0];
        (0..150).for_each(|_| assert_eq!(rest.learn(profile, 1.0, 1.0 / 30.0)[0], 0.0));
        assert_eq!(rest.learn([0.0; 5], 1.0, 1.0 / 30.0)[0], 0.0);
    }

    #[test]
    fn a_head_bowed_over_a_phone_is_not_taken_for_rest() {
        let bowed = [0.0, 34.0, 0.0, 0.0, 0.0];
        let mut rest = Rest::default();
        let habit = (0..600).map(|_| rest.learn(bowed, 1.0, 1.0 / 30.0)[1]).fold(f32::MIN, f32::max);
        assert!(bowed[1] - habit > 15.0, "a bowed head rests at {habit}");
    }

    #[test]
    fn a_jumping_torso_does_not_turn_the_face() {
        let Some(mut puppet) = puppet() else {
            return;
        };
        puppet.head[0] = 10.0;
        puppet.absent = 0.0;
        for yaw in [0.0, 0.3, -0.3, 0.3, 0.6, 0.6] {
            puppet.trunk(&torso(yaw), 0.0, None, 0.1);
            for _ in 0..10 {
                let mime = puppet.update(1.0 / 30.0);
                let face = mime.head_deg[0] + mime.trunk_yaw.to_degrees();
                assert!((face - 10.0).abs() < 1e-3, "the face turned to {face}");
            }
        }
        assert!(puppet.turned().abs() > 0.01, "the torso never moved");
    }
    #[test]
    fn a_torso_misread_for_a_moment_hardly_sways() {
        let Some(mut puppet) = puppet() else {
            return;
        };
        let misread = 0.3;
        let sway = [0.0; 10]
            .into_iter()
            .chain([misread; 4])
            .chain([0.0; 10])
            .map(|yaw| {
                puppet.trunk(&torso(yaw), 0.0, None, 0.1);
                (0..3).for_each(|_| drop(puppet.update(1.0 / 30.0)));
                puppet.turned().abs()
            })
            .fold(0.0, f32::max);
        assert!(sway < misread / 2.0, "the trunk swayed by {sway}");
    }

    #[test]
    fn a_face_lost_from_the_front_leaves_the_torso_and_one_lost_aside_lets_it_turn_round() {
        for (lost_at, round) in [(0.1, false), (0.9, true)] {
            let Some(mut puppet) = puppet() else {
                return;
            };
            puppet.trunk(&torso(lost_at), 0.0, Some(lost_at), 0.1);
            for step in 0..30 {
                puppet.trunk(&torso(lost_at + step as f32 * 0.1), 0.0, None, 0.1);
            }
            assert_eq!(puppet.turns > 2.0, round, "{lost_at} turned to {}", puppet.turns);
        }
    }

    fn torso(yaw: f32) -> Body {
        Body {
            yaw,
            elbows: [Vec3::ZERO; 2],
            wrists: [Vec3::ZERO; 2],
            shoulders: [Vec3::ZERO; 2],
        }
    }
}
