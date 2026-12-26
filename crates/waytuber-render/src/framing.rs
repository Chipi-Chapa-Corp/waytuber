use glam::{Vec2, Vec3};

pub const FOV_Y_DEG: f32 = 28.0;
const HEADS_SHOWN: f32 = 3.1;
const HEADROOM: f32 = 0.11;
const EMPTY_ABOVE: f32 = 0.16;
const EDGE: f32 = 0.08;
const CUT_BELOW: f32 = 0.05;
const TILT: f32 = 0.066;
const SLACK: Vec2 = Vec2::new(0.3, 0.12);
const HEAD_ASIDE: f32 = 1.1;
const FARTHEST: f32 = 1.25;
const CLOSER: f32 = 0.8;
const OFF_CENTRE: f32 = 0.5;
const LOWEST_FACE: f32 = 0.35;
const GLIDE_SEC: f32 = 0.22;
const NOTICE_SEC: f32 = 0.12;
const HOLD_SEC: f32 = 1.2;
const RELAX_SEC: f32 = 1.0;
const NEAREST: f32 = 0.35;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shot {
    pub centre: Vec2,
    pub half_height: f32,
}

impl Shot {
    pub fn distance(&self) -> f32 {
        self.half_height / half_view()
    }

    pub fn lens_over(&self, plane: f32) -> Vec3 {
        Vec3::new(self.centre.x, self.centre.y + self.half_height * TILT, plane + self.distance())
    }

    fn seen(&self, at: Vec3) -> Vec2 {
        let nearer = self.distance() / (self.distance() - at.z).max(self.distance() * NEAREST);
        self.centre + (at.truncate() - self.centre) * nearer
    }
}

fn half_view() -> f32 {
    (0.5 * FOV_Y_DEG.to_radians()).tan()
}

pub struct Build {
    pub head: Vec2,
    pub crown: f32,
    pub sole: f32,
}

pub struct Reached {
    pub at: Vec3,
    pub room: f32,
    pub share: f32,
}

pub struct Framing {
    pub rest: Shot,
    pub now: Shot,
    build: Build,
    carried: Vec2,
    speed: Vec3,
    needs: [Need; 4],
}

#[derive(Clone, Copy, Default)]
struct Need {
    room: f32,
    unused: f32,
}

impl Need {
    fn follow(&mut self, room: f32, dt: f32) -> f32 {
        self.unused = if room < self.room { self.unused + dt } else { 0.0 };
        let haste = match room < self.room {
            false => 1.0 / NOTICE_SEC,
            true if self.unused > HOLD_SEC => 1.0 / RELAX_SEC,
            true => 0.0,
        };
        self.room = room + (self.room - room) * (-dt * haste).exp();
        self.room
    }
}

impl Framing {
    pub fn of(build: Build) -> Self {
        let tall = build.crown - build.sole;
        let half_height = 0.5 * (HEADS_SHOWN * (build.crown - build.head.y)).min(tall * (1.0 - CUT_BELOW) / (1.0 - HEADROOM));
        let rest = Shot {
            centre: Vec2::new(build.head.x, build.crown - half_height * (1.0 - 2.0 * HEADROOM)),
            half_height,
        };
        Self { rest, now: rest, build, carried: Vec2::ZERO, speed: Vec3::ZERO, needs: Default::default() }
    }

    pub fn follow(&mut self, moved: Vec3, upright: f32, reached: &[Reached], aspect: f32, dt: f32) {
        let Shot { centre: rest, half_height: closest } = self.rest;
        let drift = self.drift(moved.truncate());
        self.now.centre += drift - std::mem::replace(&mut self.carried, drift);
        let up = self.build.crown - self.build.head.y;
        let above_neck = up * (1.0 + upright) / 2.0;
        let neck = self.build.head.extend(0.0) + moved;
        let head = self.now.seen(neck);
        let crown = self.now.seen(neck + Vec3::Y * above_neck).y.max(head.y + above_neck);
        let cut = self.build.sole + CUT_BELOW * (self.build.crown - self.build.sole);
        let sole = self.now.seen(Vec3::new(self.build.head.x, cut, 0.0) + moved).y;
        let mut needed = [0.0; 4];
        for Reached { at, room, share } in reached {
            let off = self.now.seen(*at) - head;
            let edge = room + EDGE * closest;
            let beyond = [edge - off.x, edge + off.x, edge + off.y, room - off.y].map(|off| off * share);
            needed = std::array::from_fn(|edge| beyond[edge].max(needed[edge]));
        }
        let [to_left, to_right, above, below] = std::array::from_fn(|edge| self.needs[edge].follow(needed[edge], dt));
        let aside = up * HEAD_ASIDE;
        let (left, right) = (head.x - to_left.max(aside), head.x + to_right.max(aside));
        let top = (crown + 2.0 * HEADROOM * closest).max(head.y + above);
        let highest = crown.max(head.y + above);
        let low = (rest.y - closest + drift.y).min(head.y - below);
        let filled = (highest - sole) / (2.0 * (1.0 - EMPTY_ABOVE));
        let half_height = filled
            .clamp(closest * CLOSER, closest)
            .max((right - left) / (2.0 * aspect))
            .max((top - low) / 2.0)
            .min(closest * FARTHEST);
        let half_width = half_height * aspect;
        let within = |at: f32, [low, high]: [f32; 2], half: f32| {
            if high - low > 2.0 * half { (low + high) / 2.0 } else { at.max(high - half).min(low + half) }
        };
        let beside = |half_width: f32| {
            let aside = aside.max(half_width * (1.0 - OFF_CENTRE));
            [head.x - aside, head.x + aside]
        };
        let across = within(rest.x + drift.x, [left, right], half_width);
        let across = within(across, beside(half_width), half_width);
        let height = (low + half_height)
            .min(highest - half_height * (1.0 - 2.0 * EMPTY_ABOVE))
            .max(top - half_height)
            .min(head.y + LOWEST_FACE * half_height);
        self.glide(Shot { centre: Vec2::new(across, height), half_height }, dt);
        let Shot { centre, half_height } = self.now;
        self.now.centre.x = within(centre.x, beside(half_height * aspect), half_height * aspect);
        self.now.centre.y = centre.y.max(crown - half_height).max(sole + half_height);
    }

    fn drift(&self, moved: Vec2) -> Vec2 {
        let slack = SLACK * self.rest.half_height;
        let slack = slack.with_y(slack.y.min(self.rest.centre.y - self.rest.half_height - self.build.sole));
        moved - slack * (moved / slack).map(f32::tanh)
    }

    fn glide(&mut self, goal: Shot, dt: f32) {
        let pull = 2.0 / GLIDE_SEC;
        let goal = goal.centre.extend(goal.half_height);
        let off = self.now.centre.extend(self.now.half_height) - goal;
        let (push, fading) = ((self.speed + off * pull) * dt, (-pull * dt).exp());
        let now = goal + (off + push) * fading;
        self.speed = (self.speed - push * pull) * fading;
        self.now = Shot { centre: now.truncate(), half_height: now.z };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 30.0;
    const ASPECT: f32 = 16.0 / 9.0;

    fn person() -> Framing {
        Framing::of(Build { head: Vec2::new(0.0, 1.527), crown: 1.723, sole: 0.0 })
    }

    fn puppy() -> Framing {
        Framing::of(Build { head: Vec2::new(0.0, 0.325), crown: 0.535, sole: 0.0 })
    }

    fn held(at: Vec3, room: f32) -> Reached {
        Reached { at, room, share: 1.0 }
    }

    fn settled(framing: &mut Framing, moved: Vec3, reached: &[Reached]) -> Shot {
        (0..90).for_each(|_| framing.follow(moved, 1.0, reached, ASPECT, DT));
        framing.now
    }

    fn shows(shot: Shot, at: Vec3) -> bool {
        let off = (shot.seen(at) - shot.centre) / shot.half_height;
        off.x.abs() < ASPECT && off.y.abs() < 1.0
    }

    #[test]
    fn a_still_person_gets_a_still_picture() {
        for mut framing in [person(), puppy()] {
            let rest = framing.rest;
            let shot = settled(&mut framing, Vec3::ZERO, &[]);
            assert!(shot.centre.distance(rest.centre) < 1e-3 && (shot.half_height - rest.half_height).abs() < 1e-3, "{shot:?} {rest:?}");
        }
    }

    #[test]
    fn small_moves_are_seen_and_large_ones_followed() {
        let mut framing = person();
        assert!(settled(&mut framing, Vec3::X * 0.03, &[]).centre.x < 0.005);
        let far = settled(&mut framing, Vec3::X * 0.5, &[]);
        assert!((0.38..0.48).contains(&far.centre.x), "{far:?}");
    }

    #[test]
    fn somebody_who_walks_across_the_room_never_shoots_across_the_picture() {
        for mut framing in [person(), puppy()] {
            let aside = |framing: &Framing, moved: Vec3| {
                (framing.build.head.x + moved.x - framing.now.centre.x) / (framing.rest.half_height * ASPECT)
            };
            let mut before = aside(&framing, Vec3::ZERO);
            for k in 0..60 {
                let moved = Vec3::X * 0.5 * (1.0 - (k as f32 / 15.0).min(1.0));
                framing.follow(moved, 1.0, &[], ASPECT, DT);
                let now = aside(&framing, moved);
                assert!((-0.01..0.2).contains(&now) && (k == 0 || now <= before + 1e-3), "from {before} to {now}");
                before = now;
            }
        }
    }

    #[test]
    fn whatever_the_hands_hold_up_stays_in_the_picture_with_the_head() {
        for (moved, hand) in [
            (Vec3::X * -0.2, Vec3::new(-0.62, 1.5, 0.1)),
            (Vec3::ZERO, Vec3::new(0.3, 1.88, 0.0)),
            (Vec3::X * 0.1, Vec3::new(0.7, 1.6, 0.15)),
            (Vec3::ZERO, Vec3::new(0.25, 1.17, 0.2)),
        ] {
            let mut framing = person();
            let shot = settled(&mut framing, moved, &[held(hand, 0.01)]);
            let crown = Vec3::new(0.0, 1.723, 0.0) + moved;
            assert!(shows(shot, hand) && shows(shot, crown), "{shot:?} misses {hand}");
            let above = 1.0 - (shot.seen(hand).y - shot.centre.y) / shot.half_height;
            assert!(above > EDGE * 0.7, "{hand} touches the edge of {shot:?}");
        }
    }

    #[test]
    fn nothing_pushes_the_face_out_of_the_middle_half() {
        for hand in [Vec3::new(-4.0, 1.5, 0.0), Vec3::new(3.0, 5.0, 1.0), Vec3::new(1.0, -3.0, 0.5)] {
            let shot = settled(&mut person(), Vec3::ZERO, &[held(hand, 0.0)]);
            let off = (shot.seen(Vec3::new(0.0, 1.527, 0.0)) - shot.centre) / shot.half_height;
            assert!(off.x.abs() <= ASPECT * OFF_CENTRE + 1e-3 && off.y >= -LOWEST_FACE - 0.05, "{hand} pushes the face to {off}");
        }
    }

    #[test]
    fn a_head_thrown_back_leaves_no_empty_picture_above_it() {
        for mut framing in [person(), puppy()] {
            let up = framing.build.crown - framing.build.head.y;
            let thrown = Vec3::new(0.0, -0.18, -0.35) * up;
            (0..90).for_each(|_| framing.follow(thrown, 0.4, &[], ASPECT, DT));
            let shot = framing.now;
            let crown = shot.seen(framing.build.head.extend(0.0) + thrown + Vec3::Y * up * 0.7).y;
            let empty = 0.5 - 0.5 * (crown - shot.centre.y) / shot.half_height;
            assert!((HEADROOM * 0.7..EMPTY_ABOVE + 0.02).contains(&empty), "{empty} of the picture is empty above the head");
        }
    }

    #[test]
    fn a_resting_hand_changes_nothing() {
        let mut framing = person();
        let rest = framing.rest;
        let shot = settled(&mut framing, Vec3::ZERO, &[Reached { share: 0.0, ..held(Vec3::new(0.6, 0.9, 0.2), 0.1) }]);
        assert!((shot.half_height - rest.half_height).abs() < 1e-3);
    }

    #[test]
    fn a_small_creature_never_floats() {
        let mut framing = puppy();
        for k in 0..300 {
            let time = k as f32 * DT;
            let moved = Vec3::new(0.2 * (time * 2.0).sin(), 0.15 * (time * 5.0).sin(), -0.1 - 0.1 * time.sin());
            let paw = Vec3::new(0.2, 0.5 + 0.1 * time.sin(), 0.1);
            framing.follow(moved, 1.0, &[held(paw, 0.05)], ASPECT, DT);
            assert!(!shows(framing.now, moved), "the puppy hangs in the air at {moved}");
        }
    }

    #[test]
    fn a_leap_across_the_room_never_leaves_the_picture() {
        for mut framing in [person(), puppy()] {
            let up = framing.build.crown - framing.build.head.y;
            for k in 0..60 {
                let moved = Vec3::new(up * 8.0 * (k as f32 * DT * 4.0).sin(), 0.0, -up * 0.5);
                framing.follow(moved, 1.0, &[], ASPECT, DT);
                for side in [-up, up] {
                    let ear = framing.build.head.extend(0.0) + moved + Vec3::X * side;
                    assert!(shows(framing.now, ear), "{ear} is outside of {:?}", framing.now);
                }
            }
        }
    }

    #[test]
    fn a_glitch_of_one_frame_hardly_moves_the_picture() {
        let mut framing = person();
        let rest = framing.rest;
        framing.follow(Vec3::ZERO, 1.0, &[held(Vec3::new(0.5, 2.2, 0.0), 0.1)], ASPECT, DT);
        for _ in 0..60 {
            framing.follow(Vec3::ZERO, 1.0, &[], ASPECT, DT);
            assert!(framing.now.half_height < rest.half_height * 1.08, "{:?}", framing.now);
        }
    }

    #[test]
    fn a_hand_waving_at_the_edge_does_not_shake_the_picture() {
        let mut framing = person();
        let mut before = (settled(&mut framing, Vec3::ZERO, &[held(Vec3::new(0.67, 1.6, 0.1), 0.1)]), 0.0);
        for k in 0..240 {
            let hand = Vec3::new(0.55 + 0.12 * (k as f32 * DT * 9.0).sin(), 1.6, 0.1);
            framing.follow(Vec3::ZERO, 1.0, &[held(hand, 0.1)], ASPECT, DT);
            let speed = (framing.now.centre.x - before.0.centre.x) / DT;
            assert!((speed - before.1).abs() < 0.04, "the picture jerked by {}", speed - before.1);
            before = (framing.now, speed);
        }
    }
}
