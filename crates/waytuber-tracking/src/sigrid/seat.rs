use super::face::middle;
use crate::steady::{NoiseFloor, Spring, Steady3};
use glam::Vec3;

const LEARN: f32 = 12.0;
const SETTLE: f32 = 1.0;
const STEP: f32 = 0.04;
const STOPPED: f32 = 0.25;
const LONGEST_WALK: f32 = 1.5;
const DRIFT: f32 = 0.09;
const LOW: Vec3 = Vec3::new(-0.55, -0.45, -0.90);
const HIGH: Vec3 = Vec3::new(0.55, 0.40, 0.55);
const ROOT: [NoiseFloor; 3] = [
    NoiseFloor {
        floor: 0.4,
        size: 0.0004,
    },
    NoiseFloor {
        floor: 0.4,
        size: 0.0007,
    },
    NoiseFloor {
        floor: 0.4,
        size: 0.002,
    },
];

#[derive(Default)]
struct Walk {
    foot: Vec3,
    still: f32,
    spell: f32,
}

impl Walk {
    fn goes_on(&mut self, at: Vec3, dt: f32) -> bool {
        self.still = if at.truncate().distance(self.foot.truncate()) > STEP { 0.0 } else { self.still + dt };
        if self.still == 0.0 {
            self.foot = at;
        }
        self.spell += dt;
        let goes_on = self.still < STOPPED && self.spell < LONGEST_WALK;
        if !goes_on {
            self.spell = LONGEST_WALK;
        }
        goes_on
    }
}

#[derive(Default)]
pub struct Seat {
    seen: Vec<Vec3>,
    age: f32,
    home: Vec3,
    origin: Vec3,
    walk: Walk,
    steady: Steady3,
    goal: Vec3,
    spring: Spring,
}

impl Seat {
    pub fn arrive(&mut self) {
        self.walk = Walk::default();
        self.steady.reset();
        self.spring = Spring::default();
    }

    pub fn follow(&mut self, at: Vec3, whole: f32, clear: f32, dt: f32) {
        if self.walk.goes_on(at, dt) {
            self.origin = at;
        } else {
            self.learn(at, dt);
            self.origin = self.home + (self.origin - self.home) * (-dt / SETTLE).exp();
        }
        let moved = self.goal.lerp((at - self.origin).clamp(LOW, HIGH), whole);
        self.goal = self.steady.next(moved, ROOT.map(|noise| noise.thick(clear)), dt);
    }

    fn learn(&mut self, at: Vec3, dt: f32) {
        if self.age < LEARN {
            self.age += dt;
            self.seen.push(at);
            self.home = Vec3::from_array(std::array::from_fn(|axis| {
                middle(self.seen.iter().map(|seen| f64::from(seen[axis]))) as f32
            }));
        }
    }

    pub fn update(&mut self, dt: f32) -> Vec3 {
        self.spring.pull(self.goal, DRIFT, dt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 30.0;

    fn shown(seat: &mut Seat, at: Vec3, whole: f32) -> Vec3 {
        seat.follow(at, whole, 1.0, DT);
        seat.update(DT)
    }

    fn walked_in(from: f32, to: f32) -> (Seat, f32) {
        let mut seat = Seat::default();
        let way = |k: usize| from + (to - from) * (k as f32 / 15.0).min(1.0);
        let farthest = (0..450).map(|k| shown(&mut seat, Vec3::new(way(k), 0.0, -0.7), 1.0).length()).fold(0.0, f32::max);
        (seat, farthest)
    }

    #[test]
    fn whoever_walks_in_is_at_home_where_they_sit_down() {
        for from in [-0.35, 0.4] {
            let (mut seat, farthest) = walked_in(from, 0.05);
            assert!(farthest < 0.01, "somebody who walked in was seen {farthest} m aside");
            let aside = (0..60).map(|_| shown(&mut seat, Vec3::new(0.15, 0.0, -0.7), 1.0).x).last().unwrap();
            assert!((aside - 0.1).abs() < 0.01, "{aside}");
        }
    }

    #[test]
    fn another_chair_is_reached_without_a_leap() {
        let (mut seat, _) = walked_in(-0.35, 0.0);
        seat.arrive();
        let mut before = Vec3::ZERO;
        for _ in 0..150 {
            let now = shown(&mut seat, Vec3::new(0.3, 0.0, -0.7), 1.0);
            assert!(now.distance(before) / DT < 0.35, "leapt from {before} to {now}");
            before = now;
        }
        assert!((before.x - 0.3).abs() < 0.02, "{before}");
    }

    #[test]
    fn a_face_cut_by_the_edge_does_not_throw_the_body() {
        let (mut seat, _) = walked_in(0.0, 0.0);
        let thrown = (0..6).map(|_| shown(&mut seat, Vec3::new(-0.5, 0.2, -1.2), 0.0).length()).last().unwrap();
        assert!(thrown < 0.05, "{thrown}");
    }
}
