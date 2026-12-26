use super::{face::middle, mimic::Sides};
use crate::steady::{Band, Flow, smoothstep};
use waytuber_core::GAZE_REACH;

const HABIT: [f32; 2] = [60.0, 300.0];
const FIRST_LOOK: [f32; 2] = [2.0, 4.0];
const FIRST_REST: [f32; 2] = [3.0, 6.0];
const SETTLED: f32 = 20.0;
const NARROW: f32 = 0.4;
const BEYOND: [f32; 2] = [1.1, 1.4];
const LOWERED: [f32; 2] = [0.75, 1.0];
const SIDEWAYS: [f32; 2] = [14.0, 28.0];
const APART: [f32; 2] = [0.22, 0.42];
const BLINK_LASTS: f32 = 0.25;
const HAZE: [f32; 2] = [0.014, 0.022];
const WAKING: f32 = 4.0;
const OPEN: [f32; 2] = [0.13, 1.05];
const SLIT: f32 = 0.58;
const CLOSED: [f32; 2] = [0.06, 0.20];
const VAGUE: f32 = 0.15;
const BLINK: [f32; 2] = [0.28, 0.48];
const DROWSY: [f32; 2] = [0.40, 0.60];
const WINK: [f32; 2] = [0.28, 0.60];
const WIDE: [f32; 2] = [1.10, 2.30];
const RAISED: f32 = 0.34;
const LIFTED: f32 = 0.10;
const HEAVY: f32 = 0.15;
const HOODED: f32 = 0.30;
pub const GAZE_LID: f32 = 0.95;
const DOUBT: [f32; 2] = [0.024, 0.036];
const BAND: Band = Band {
    still: 0.8,
    quick: 8.0,
};

pub struct Look {
    pub open: Sides,
    pub doubt: Sides,
    pub veiled: Sides,
    pub sway: f32,
    pub haze: f32,
    pub dim: f32,
    pub lowered: f32,
}

pub struct Lids {
    pub at: Sides,
    usual: Sides,
    known: f32,
    awake: Sides,
    skew: [f32; 5],
    alone: f32,
    flow: Flow,
}

impl Default for Lids {
    fn default() -> Self {
        Self {
            at: [0.0; 2],
            usual: [1.0; 2],
            known: 0.0,
            awake: [1.0; 2],
            skew: [0.0; 5],
            alone: 0.0,
            flow: Flow::new(vec![BAND], [0, 0].into_iter()),
        }
    }
}

impl Lids {
    pub fn follow(&mut self, look: &Look, dt: f32) {
        let steps = look
            .doubt
            .map(|doubt| dt * look.dim * (1.0 - 0.9 * smoothstep(doubt, DOUBT[0], DOUBT[1])));
        let first = self.known == 0.0;
        self.known += dt;
        let habit = (HABIT[0] + self.known).min(HABIT[1]);
        let [rising, falling] = [FIRST_LOOK, FIRST_REST].map(|[first, slower]| (first + slower * self.known).min(habit));
        let sleepy = NARROW + (1.0 - NARROW) * (self.known / SETTLED).min(1.0);
        let veiled = look.veiled;
        let ahead = (1.0 - look.lowered / LIFTED).max(0.0);
        let lids: Sides = std::array::from_fn(|side| {
            let (open, usual) = (look.open[side].max(0.0), &mut self.usual[side]);
            let own = open / *usual;
            let resting = ahead * smoothstep(own, DROWSY[0] * sleepy, DROWSY[1] * sleepy);
            let beyond = smoothstep(own, BEYOND[0], BEYOND[1])
                * (1.0 - smoothstep(*usual, LOWERED[0], LOWERED[1]));
            let memory = if open > *usual { rising + (FIRST_LOOK[0] - rising) * beyond } else { falling };
            let step = steps[side] * (1.0 - veiled[side]) * resting / memory;
            *usual *= (step * (open - *usual).signum()).exp();
            open / *usual
        });
        let lids: Sides = std::array::from_fn(|side| {
            let other = lids[1 - side] + (self.awake[side] - lids[1 - side]) * veiled[1 - side];
            lids[side] + (other - lids[side]) * veiled[side]
        });
        let side_on = smoothstep(look.sway.abs().to_degrees(), SIDEWAYS[0], SIDEWAYS[1]);
        let near = lids[usize::from(look.sway > 0.0)];
        let lids = lids.map(|lid| lid * (1.0 - side_on) + near * side_on);
        self.skew.rotate_left(1);
        self.skew[4] = lids[0] - lids[1];
        let skew = middle(self.skew.iter().map(|&v| f64::from(v))) as f32;
        let alone = smoothstep(skew.abs(), APART[0], APART[1])
            * (1.0 - smoothstep(look.haze, HAZE[0], HAZE[1]));
        self.alone += (alone - self.alone).clamp(-dt / BLINK_LASTS, dt / BLINK_LASTS);
        let lids = lids.map(|lid| lid * self.alone + lids[0].midpoint(lids[1]) * (1.0 - self.alone));
        if first {
            self.awake = lids;
        }
        let seen: Sides = std::array::from_fn(|side| {
            let (own, other) = (lids[side], lids[1 - side]);
            let wink = |mine: f32, theirs: f32| {
                smoothstep(theirs - mine, WINK[0], WINK[1]) * (1.0 - smoothstep(mine, 0.45, 0.7))
            };
            self.awake[side] += (own - self.awake[side]) * (1.0 - (-WAKING * dt).exp());
            let blink = smoothstep(self.awake[side] - own, BLINK[0], BLINK[1])
                * (1.0 - smoothstep(own, DROWSY[0], DROWSY[1]));
            let wide = own * self.usual[side].min(1.0).powf(HEAVY);
            let shut = shut_of(wide, side_on);
            let raised = RAISED * (wide.min(WIDE[1]) - WIDE[0]).max(0.0);
            shut.max(blink).max(wink(own, other)) * (1.0 - wink(other, own)) - raised
        });
        self.at.copy_from_slice(&self.flow.next(&seen, &steps));
    }

    pub fn shut(&self, side: usize) -> f32 {
        self.at[side].max(0.0)
    }

    pub fn cast_down(&self, pinched: Sides) -> f32 {
        let [left, right] =
            std::array::from_fn(|side| narrowed(self.awake[side]) - pinched[side] - HOODED);
        (left.min(right).max(0.0) / GAZE_LID).min(GAZE_REACH[1])
    }

    pub fn lowered(&self, side: usize, by_gaze: f32) -> f32 {
        let raised = self.at[side].min(0.0);
        self.shut(side).max(by_gaze * (1.0 + raised / LIFTED).max(0.0))
    }

    pub fn drawn(&self, side: usize, pinched: f32, by_gaze: f32) -> f32 {
        (self.lowered(side, by_gaze) - pinched).max(0.0) + self.at[side].min(0.0)
    }
}

fn narrowed(open: f32) -> f32 {
    1.0 - ((open - OPEN[0]) / (OPEN[1] - OPEN[0])).clamp(0.0, 1.0)
}

fn shut_of(open: f32, side_on: f32) -> f32 {
    let clear = open - VAGUE * side_on;
    narrowed(open).min(1.0 - (1.0 - SLIT) * smoothstep(clear, CLOSED[0], CLOSED[1]))
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 30.0;
    const CLEAR: Look = Look {
        open: [1.0; 2],
        doubt: [0.018; 2],
        veiled: [0.0; 2],
        sway: 0.0,
        haze: 0.0,
        dim: 1.0,
        lowered: 0.0,
    };

    fn watch(lids: &mut Lids, look: &Look, seconds: f32) {
        for _ in 0..(seconds / DT) as usize {
            lids.follow(look, DT);
        }
    }

    fn settled(open: Sides) -> Lids {
        let mut lids = Lids::default();
        watch(&mut lids, &CLEAR, 10.0);
        watch(&mut lids, &Look { open, ..CLEAR }, 2.0);
        lids
    }

    #[test]
    fn a_half_closed_eye_is_drawn_half_closed() {
        for open in [0.35, 0.5, 0.65] {
            let shut = settled([open; 2]).drawn(0, 0.0, 0.0);
            assert!((shut - (1.0 - open)).abs() < 0.12, "{open} drew {shut}");
        }
    }

    #[test]
    fn eyes_cast_down_stay_a_slit_and_only_closed_ones_shut() {
        let [reading, asleep] = [0.24, 0.03].map(|open| settled([open; 2]).at[0]);
        assert!((0.5..0.6).contains(&reading), "{reading}");
        assert!(asleep > 0.95, "{asleep}");
    }

    #[test]
    fn eyes_open_wide_even_in_a_grin_and_wider_the_wider_they_are() {
        let [rest, wide, widest] = [1.0, 1.6, 2.2].map(|open| settled([open; 2]).drawn(0, 0.3, 0.0));
        assert!(rest.abs() < 0.02, "{rest}");
        let restless = [0.0, 0.2].map(|lowered| settled([1.6; 2]).drawn(0, 0.0, lowered));
        assert_eq!(restless[0], restless[1]);
        assert!(wide < -0.1 && widest < wide - 0.1, "{wide} {widest}");
    }

    #[test]
    fn a_blink_shuts_the_eyes_and_a_wink_only_one() {
        let mut lids = Lids::default();
        watch(&mut lids, &CLEAR, 1.0);
        watch(&mut lids, &Look { open: [0.2; 2], ..CLEAR }, 0.14);
        assert!(lids.at.iter().all(|&lid| lid > 0.85), "{:?}", lids.at);
        watch(&mut lids, &CLEAR, 0.3);
        assert!(lids.at.iter().all(|&lid| lid < 0.1), "{:?}", lids.at);
        let [left, right] = settled([0.2, 1.0]).at;
        assert!(left > 0.9 && right < 0.05, "{left} {right}");
    }

    #[test]
    fn a_blink_misread_on_one_eye_is_no_wink() {
        let mut lids = Lids::default();
        watch(&mut lids, &CLEAR, 1.0);
        for _ in 0..4 {
            lids.follow(&Look { open: [0.5, 0.1], ..CLEAR }, DT);
            assert!((lids.at[0] - lids.at[1]).abs() < 0.3, "{:?}", lids.at);
        }
        assert!(lids.at[0] > 0.6, "{:?}", lids.at);
    }

    #[test]
    fn lids_that_hang_look_down_but_a_blink_a_grin_and_a_wink_do_not() {
        let down = |open| settled(open).cast_down([0.0; 2]);
        assert!(down([0.3; 2]) > 0.35 && down([0.45; 2]) > 0.2, "{}", down([0.3; 2]));
        assert_eq!(down([1.0; 2]), 0.0);
        assert_eq!(down([0.2, 1.0]), 0.0);
        assert_eq!(settled([0.45; 2]).cast_down([0.4; 2]), 0.0);
        let mut lids = Lids::default();
        watch(&mut lids, &CLEAR, 1.0);
        watch(&mut lids, &Look { open: [0.1; 2], ..CLEAR }, 0.1);
        assert!(lids.cast_down([0.0; 2]) < 0.10, "{}", lids.cast_down([0.0; 2]));
    }

    #[test]
    fn a_smeared_look_does_not_shut_the_eyes() {
        let mut lids = Lids::default();
        watch(&mut lids, &CLEAR, 1.0);
        watch(&mut lids, &Look { open: [0.4; 2], doubt: [0.04; 2], ..CLEAR }, 0.2);
        assert!(lids.at[0] < 0.4, "{}", lids.at[0]);
    }

    #[test]
    fn naturally_narrow_eyes_become_open_ones_and_still_blink() {
        let mut lids = Lids::default();
        let narrow = Look { open: [0.6; 2], ..CLEAR };
        watch(&mut lids, &narrow, 60.0);
        assert!((0.05..0.2).contains(&lids.at[0]), "{}", lids.at[0]);
        watch(&mut lids, &Look { open: [0.13; 2], ..CLEAR }, 0.14);
        assert!(lids.at[0] > 0.85, "{}", lids.at[0]);
    }

    #[test]
    fn very_narrow_eyes_open_within_seconds_and_a_downcast_start_does_not_startle() {
        let mut lids = Lids::default();
        watch(&mut lids, &Look { open: [0.35; 2], ..CLEAR }, 0.03);
        assert!(lids.at[0] < 0.8, "{}", lids.at[0]);
        watch(&mut lids, &Look { open: [0.35; 2], ..CLEAR }, 30.0);
        assert!(lids.at[0] < 0.44, "{}", lids.at[0]);
        watch(&mut lids, &CLEAR, 4.0);
        assert!(lids.at[0].abs() < 0.08, "{}", lids.at[0]);
    }

    #[test]
    fn big_eyes_do_not_look_startled_for_long() {
        let mut lids = Lids::default();
        watch(&mut lids, &Look { open: [1.5; 2], ..CLEAR }, 3.0);
        assert!(lids.at[0].abs() < 0.07, "{}", lids.at[0]);
    }

    #[test]
    fn an_ordinary_look_after_a_downcast_start_is_not_startled() {
        let mut lids = Lids::default();
        watch(&mut lids, &Look { open: [0.6; 2], ..CLEAR }, 10.0);
        watch(&mut lids, &Look { open: [0.95; 2], ..CLEAR }, 0.5);
        assert!(lids.at[0] > -0.06, "{}", lids.at[0]);
    }

    #[test]
    fn minutes_of_reading_or_rest_do_not_leave_the_eyes_wide() {
        for (open, lowered) in [(0.6, 0.2), (0.15, 0.0)] {
            let mut lids = Lids::default();
            watch(&mut lids, &CLEAR, 60.0);
            watch(&mut lids, &Look { open: [open; 2], lowered, ..CLEAR }, 600.0);
            watch(&mut lids, &CLEAR, 2.0);
            assert!(lids.at[0].abs() < 0.07, "{open} left {}", lids.at[0]);
        }
    }
}
