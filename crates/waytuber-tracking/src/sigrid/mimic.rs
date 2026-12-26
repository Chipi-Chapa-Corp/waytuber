use super::{
    face::{Marks, Person, Reader, floats, solve},
    hands::Hand,
    mood::Mood,
    tongue::Muzzle,
};
use crate::steady::{Band, Flow, smoothstep};
use anyhow::Result;
use glam::{DMat3, DVec2, DVec3, Vec2};
use serde::Deserialize;
use std::path::Path;

pub type Sides = [f32; 2];

const RIDGE: f64 = 0.05;
const RIDGES: [(&str, f64); 7] = [
    ("press", 0.5),
    ("puff", 0.6),
    ("close", 8.0),
    ("stretch", 0.35),
    ("shrug", 0.15),
    ("cheek", 0.15),
    ("frown", 0.15),
];
const BOTH_WAYS: &str = "shift";
const MOST: f64 = 1.5;
const BLUR: f64 = 2.0;
const EDGE: f64 = 6.0;
const HIDDEN: [f32; 2] = [0.15, 0.5];
const MEMORY: [f64; 2] = [1.0, 300.0];
const STRANGE: f64 = 1.5;
const SURE: f64 = 1.0;
const UNMET: f64 = 0.4;
const SMALL_BUT_MEANT: &str = "browDown";
const MEANT: f64 = 0.15;
const FAMILIAR: f64 = 3.0;
const HABIT: f64 = 15.0;
const TIES: DVec3 = DVec3::new(0.04, 0.04, 0.10);
const HOLD: f64 = 0.3;
const PACE: f64 = 1.0 / 30.0;
const ROUNDS: usize = 24;
const BROWS: Band = Band { still: 0.6, quick: 6.4 };
const SMILE: Band = Band { still: 0.6, quick: 8.0 };
const MOUTH: Band = Band { still: 1.0, quick: 10.0 };
const BANDS: [Band; 4] = [BROWS, SMILE, MOUTH, BROWS];
const GROUPS: [(&str, usize); 13] = [
    ("brow", 0),
    ("squint", 1),
    ("cheek", 1),
    ("smile", 1),
    ("sneer", 1),
    ("dimple", 1),
    ("frown", 3),
    ("chin", 3),
    ("shrug", 3),
    ("puff", 3),
    ("stretch", 3),
    ("roll", 3),
    ("pucker", 3),
];

#[derive(Deserialize)]
struct Names {
    marks: Vec<usize>,
    shapes: Vec<(String, Option<usize>)>,
}

struct Column {
    shape: usize,
    side: Option<usize>,
    ridge: f64,
    least: f64,
}

#[derive(Clone, Copy)]
struct Habit {
    left: DMat3,
    right: DVec3,
    at: DVec3,
}

impl Habit {
    const UNKNOWN: Self = Self {
        left: DMat3::ZERO,
        right: DVec3::ZERO,
        at: DVec3::ZERO,
    };

    fn learn(&mut self, gap: DVec2, axes: &[DVec3; 2], clear: f64, known: f64, dt: f64) {
        let memory = (MEMORY[0] + known).min(MEMORY[1]);
        let odd = gap - DVec2::from(axes.map(|axis| axis.dot(self.at)));
        let share = clear * dt / (1.0 + self.sure(axes) * odd.length_squared() / (STRANGE * STRANGE));
        let fade = (-dt / memory).exp();
        let seen = |a: DVec3| DMat3::from_cols(a * a.x, a * a.y, a * a.z);
        self.left = self.left * fade + (seen(axes[0]) + seen(axes[1])) * share;
        self.right = self.right * fade + (axes[0] * gap.x + axes[1] * gap.y) * share;
        self.at = ((self.left + DMat3::from_diagonal(TIES)).inverse() * self.right)
            .clamp_length_max(HABIT);
    }

    fn sure(&self, axes: &[DVec3; 2]) -> f64 {
        1.0 / (1.0 + SURE * vague(self.left + DMat3::from_diagonal(TIES), axes))
    }

    fn met(&self, axes: &[DVec3; 2]) -> f64 {
        let lived = self.left + DMat3::from_diagonal(DVec3::splat(TIES.z));
        let best = lived.x_axis.x.max(lived.y_axis.y).max(lived.z_axis.z);
        1.0 / (1.0 + UNMET * (vague(lived, axes) - 1.0 / best).max(0.0))
    }
}

fn vague(lived: DMat3, axes: &[DVec3; 2]) -> f64 {
    let ways = lived.inverse();
    axes.iter().map(|axis| axis.dot(ways * *axis)).fold(0.0, f64::max)
}

fn at_rest(scowl: impl Iterator<Item = f64>, known: f64) -> f64 {
    let meant: f64 = scowl.map(|shown| (shown / MEANT).powi(2)).sum();
    1.0 / (1.0 + meant * known / (known + FAMILIAR))
}

pub struct Mimic {
    marks: Vec<usize>,
    trust: Vec<f64>,
    ways: Vec<Vec<DVec3>>,
    columns: Vec<Column>,
    flow: Flow,
    at: Vec<f64>,
    scowl: Vec<usize>,
    habits: Vec<Habit>,
    mood: Mood,
    known: f64,
    count: usize,
}

impl Mimic {
    pub fn load(folder: &Path, shapes: &[&str]) -> Result<Self> {
        let names: Names = serde_json::from_slice(&std::fs::read(folder.join("mimic.json"))?)?;
        let data = floats(&std::fs::read(folder.join("mimic.bin"))?);
        let (trust, ways) = data.split_at(names.marks.len());
        let columns: Vec<Column> = names
            .shapes
            .iter()
            .map(|(name, side)| Column {
                shape: shapes.iter().position(|s| *s == name).unwrap(),
                side: side.or(match name.as_bytes().last() {
                    Some(b'L') => Some(0),
                    Some(b'R') => Some(1),
                    _ => None,
                }),
                ridge: RIDGES
                    .iter()
                    .find(|(own, _)| own == name)
                    .map_or(RIDGE, |(_, ridge)| *ridge),
                least: if name == BOTH_WAYS { -MOST } else { 0.0 },
            })
            .collect();
        let groups = names.shapes.iter().map(|(name, _)| {
            GROUPS
                .iter()
                .find(|(own, _)| name.starts_with(own))
                .map_or(2, |(_, group)| *group)
        });
        let flow = Flow::new(BANDS.to_vec(), groups);
        let ways = ways
            .chunks_exact(3 * columns.len())
            .map(|row| row.chunks_exact(3).map(DVec3::from_slice).collect())
            .collect();
        Ok(Self {
            trust: trust.to_vec(),
            ways,
            flow,
            at: vec![0.0; columns.len()],
            scowl: names
                .shapes
                .iter()
                .enumerate()
                .filter(|(_, (name, _))| name.starts_with(SMALL_BUT_MEANT))
                .map(|(column, _)| column)
                .collect(),
            habits: vec![Habit::UNKNOWN; names.marks.len()],
            mood: Mood::load(&names.marks),
            known: 0.0,
            count: shapes.len(),
            marks: names.marks,
            columns,
        })
    }

    pub fn calm(&mut self) {
        self.habits.fill(Habit::UNKNOWN);
        self.known = 0.0;
        self.flow.reset();
    }

    pub fn read(
        &mut self,
        reader: &Reader,
        person: &Person,
        marks: &Marks,
        hands: &[Option<Hand>; 2],
        mouth_shown: f32,
        size: Vec2,
        clear: f32,
        dt: f32,
    ) -> Vec<Sides> {
        let edge = size.as_dvec2() - EDGE;
        let muzzle = Muzzle::of(marks);
        let drifts: Vec<_> = self
            .marks
            .iter()
            .map(|&mark| {
                let (gap, axes, scale) = reader.drift(person, marks, mark);
                let at = marks.at[mark];
                let inside = at.cmpgt(DVec2::splat(EDGE)).all() && at.cmplt(edge).all();
                let bare = 1.0
                    - hands
                        .iter()
                        .flatten()
                        .map(|hand| hand.covers(at.as_vec2(), 18.0))
                        .fold(0.0, f32::max);
                let bare = if muzzle.holds(at) { bare * mouth_shown } else { bare };
                (
                    gap,
                    axes,
                    if inside {
                        f64::from(bare) / (1.0 + (marks.blur[mark] * scale / BLUR).powi(2))
                    } else {
                        0.0
                    },
                )
            })
            .collect();
        self.known += f64::from(dt);
        let gaps: Vec<_> = drifts.iter().map(|&(gap, _, clear)| (gap, clear)).collect();
        let worn = self.mood.read(&gaps, person.known(), reader.shown_turn().z_axis.z as f32);
        let scowl = self.scowl.iter().map(|&column| self.at[column]);
        let step = f64::from(dt) * worn.calm * at_rest(scowl, self.known);
        for ((habit, (gap, axes, clear)), moved) in self.habits.iter_mut().zip(&drifts).zip(&worn.moved) {
            let rest = *gap - DVec2::from(axes.map(|axis| axis.dot(*moved)));
            habit.learn(rest, axes, *clear, self.known, step);
        }
        let count = self.columns.len();
        let (mut left, mut right) = (vec![0.0; count * count], vec![0.0; count]);
        let mut full = vec![0.0; count];
        let whole: f64 = self.trust.iter().sum();
        let mut familiar = 0.0;
        for (((ways, habit), trust), (gap, axes, clear)) in self
            .ways
            .iter()
            .zip(&self.habits)
            .zip(&self.trust)
            .zip(&drifts)
        {
            let share = trust * clear / whole;
            let met = habit.met(axes);
            familiar += met / self.habits.len() as f64;
            for (axis, gap) in axes.iter().zip(gap.to_array()) {
                let gap = (gap - axis.dot(habit.at)) * met;
                let row: Vec<f64> = ways.iter().map(|way| axis.dot(*way)).collect();
                for (i, own) in row.iter().enumerate() {
                    full[i] += own * own * trust / whole;
                    let own = own * share;
                    right[i] += own * gap;
                    left[i * count..(i + 1) * count]
                        .iter_mut()
                        .zip(&row)
                        .for_each(|(sum, other)| *sum += own * other);
                }
            }
        }
        let steps: Vec<f32> = full
            .iter()
            .enumerate()
            .map(|(i, full)| {
                dt * clear
                    * smoothstep(
                        (left[i * count + i] / full.max(1e-12)) as f32,
                        HIDDEN[0],
                        HIDDEN[1],
                    )
            })
            .collect();
        for (i, column) in self.columns.iter().enumerate() {
            left[i * count + i] += column.ridge;
        }
        solve(&mut left.clone(), &mut right, count, 1);
        let seen: Vec<f32> = right.iter().map(|&v| v as f32).collect();
        let smooth = self.flow.next(&seen, &steps);
        for (row, right) in left.chunks_exact(count).zip(&mut right) {
            *right = row.iter().zip(&smooth).map(|(a, &b)| a * f64::from(b)).sum();
        }
        let (before, hold) = (self.at.clone(), HOLD * PACE / f64::from(dt.max(1e-3)));
        for _ in 0..ROUNDS {
            for (i, column) in self.columns.iter().enumerate() {
                let row = &left[i * count..(i + 1) * count];
                let pull = right[i]
                    - row.iter().zip(&self.at).map(|(a, b)| a * b).sum::<f64>()
                    + hold * (before[i] - self.at[i]);
                self.at[i] = (self.at[i] + pull / (row[i] + hold)).clamp(column.least, MOST);
            }
        }
        let mut shown = self.at.clone();
        self.scowl.iter().for_each(|&column| shown[column] *= familiar.powi(2));
        let mut goal = vec![[0.0; 2]; self.count];
        for (column, shown) in self.columns.iter().zip(shown) {
            for side in column.side.map_or(0..2, |side| side..side + 1) {
                goal[column.shape][side] = shown as f32;
            }
        }
        goal
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_strangers_face_is_learnt_at_once_and_a_grimace_does_not_replace_it() {
        let (axes, dt) = ([DVec3::X, DVec3::Y], 1.0 / 30.0);
        let (calm, grimace) = (DVec2::new(5.0, -3.0), DVec2::new(-1.0, 4.0));
        let mut habit = Habit::UNKNOWN;
        let mut known = 0.0;
        let mut live = |gap: DVec2, seconds: f64| {
            let until = known + seconds;
            while known < until {
                known += dt;
                habit.learn(gap, &axes, 1.0, known, dt);
            }
            habit.at.truncate()
        };
        let met = live(calm, 2.0);
        assert!(met.distance(calm) < 0.5, "{met}");
        live(calm, 30.0);
        let kept = live(grimace, 5.0);
        assert!(kept.distance(calm) < 0.5, "{kept}");
    }
    #[test]
    fn a_rest_met_in_a_smile_gives_way_to_the_calm_face_behind_it() {
        let (axes, dt) = ([DVec3::X, DVec3::Y], 1.0 / 30.0);
        let (calm, smile) = (DVec2::new(1.0, 0.0), DVec2::new(4.0, 5.0));
        let mut habit = Habit::UNKNOWN;
        let mut live = |gap: DVec2, calm: f64, frames: std::ops::Range<i32>| {
            for frame in frames {
                habit.learn(gap, &axes, 1.0, f64::from(frame) * dt, calm * dt);
            }
            habit.at.truncate()
        };
        live(smile, 0.05, 0..90);
        let met = live(calm, 1.0, 90..115);
        assert!(met.distance(calm) < 1.0, "{met}");
    }

    #[test]
    fn a_face_known_from_the_front_is_doubted_from_above_until_met_there() {
        let (front, dt) = ([DVec3::X, DVec3::Y], 1.0 / 30.0);
        let tilt = 35f64.to_radians();
        let bowed = [DVec3::X, DVec3::new(0.0, tilt.cos(), tilt.sin())];
        let mut habit = Habit::UNKNOWN;
        assert!(habit.met(&front) > 0.99);
        (0..150).for_each(|k| habit.learn(DVec2::ZERO, &front, 1.0, f64::from(k) * dt, dt));
        assert!(habit.met(&front) > 0.95 && habit.met(&bowed) < 0.6, "{}", habit.met(&bowed));
        (0..150).for_each(|k| habit.learn(DVec2::ZERO, &bowed, 1.0, 5.0 + f64::from(k) * dt, dt));
        assert!(habit.met(&bowed) > 0.9, "{}", habit.met(&bowed));
    }

    #[test]
    fn a_scowl_held_by_a_known_face_is_no_new_rest() {
        let scowl = |known: f64| at_rest([0.35; 2].into_iter(), known);
        assert!(scowl(0.0) > 0.95);
        assert!(scowl(10.0) < 0.15);
        assert!(at_rest([0.03; 2].into_iter(), 300.0) > 0.9);
    }
}
