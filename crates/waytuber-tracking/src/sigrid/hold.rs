use super::face::CENTRE;
use crate::steady::smoothstep;
use glam::{FloatExt, Mat2, Vec2, Vec3};
use std::f32::consts::TAU;
use waytuber_core::Prop;

const TRIES: usize = 120;
pub const EDGE: f32 = 4.0;
const BOX_DOUBT: f32 = 0.05;
const LENGTH_DOUBT: f32 = 0.35;
const WIDTH_DOUBT: f32 = 0.35;
const GRASPED_ACROSS: f32 = 4.0;
const KEPT: f32 = 3.0;
const SIPPED: f32 = 4.0;
const SIP_REACH: f32 = 0.08;
const SHORTENED: f32 = 0.93;
const DEEPEST: f32 = 0.7;
const SLENDER: f32 = 1.6;
const SIZES: [f32; 2] = [0.6, 1.35];
const WIDTHS: [f32; 2] = [0.8, 1.6];
const GRASPED: f32 = 0.03;
const LEARN: f32 = 0.3;
const WIDTH_LEARN: f32 = 0.7;
const FORGET: f32 = 0.03;
const VISIBLE: [f32; 2] = [0.35, 0.7];
const BODY: usize = 24;
const BARREL: f32 = 0.7;

pub struct Look {
    pub low: Vec2,
    pub high: Vec2,
    pub pixels_per_metre: f32,
    pub palm: Vec2,
    pub across: Vec3,
    pub facing: Vec3,
    pub mouth: Option<Vec2>,
    pub before: Option<Vec3>,
    pub size: [f32; 2],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lie {
    pub up: Vec3,
    pub off: Vec2,
    pub slide: f32,
    pub size: [f32; 2],
    pub pixels_per_metre: f32,
    pub visible: f32,
}

impl Lie {
    pub fn share(&self, prop: Prop) -> [f32; 2] {
        let [wide, long] = prop.metres();
        let (girth, long) = (self.size[0] / wide, self.size[1] / long);
        match prop {
            Prop::Bottle | Prop::Can | Prop::ToiletRoll => [girth, long],
            Prop::Mug => [(girth * long).sqrt(), long],
            _ => [long; 2],
        }
    }

    pub fn spread(&self) -> impl Iterator<Item = Vec2> {
        let [wide, long] = self.size;
        let up = Vec2::new(self.up.x, -self.up.y);
        (0..BODY).flat_map(move |k| {
            let along = up * long * (k as f32 / (BODY - 1) as f32 * BARREL - BARREL * 0.6);
            [-0.25, 0.0, 0.25].map(|aside| along + up.normalize_or_zero().perp() * wide * aside)
        })
    }
}

struct Fit {
    up: Vec2,
    centre: Vec2,
    size: Vec2,
    loss: f32,
}

const fn upright(prop: Prop) -> f32 {
    match prop {
        Prop::Mug => 7.0,
        Prop::ChipsBag => 5.0,
        Prop::Can => 2.0,
        Prop::Bottle | Prop::Phone => 0.7,
        _ => 0.0,
    }
}

const fn thickness(prop: Prop) -> Option<f32> {
    match prop {
        Prop::Phone => Some(0.15),
        Prop::ChipsBag => Some(0.35),
        _ => None,
    }
}

pub const fn drinkable(prop: Prop) -> bool {
    matches!(prop, Prop::Mug | Prop::Bottle | Prop::Can)
}

pub fn slid(slide: f32, long: f32) -> f32 {
    let most = (0.5 - GRASPED / long).max(0.0);
    slide.clamp(-most, most)
}

pub fn whole(low: f32, high: f32, last: f32, extent: f32) -> f32 {
    match (low < EDGE, high > last - EDGE) {
        (true, false) => high - extent / 2.0,
        (false, true) => low + extent / 2.0,
        _ => (low + high) / 2.0,
    }
}

pub fn shifted([from_low, from_high]: [f32; 2], [low, high]: [f32; 2], last: f32) -> f32 {
    let cut = [low, from_low].iter().any(|&low| low < EDGE);
    match (cut, high.max(from_high) > last - EDGE) {
        (true, false) => high - from_high,
        (false, true) => low - from_low,
        _ => (low + high - from_low - from_high) / 2.0,
    }
}

impl Look {
    fn fit(&self, prop: Prop, angle: f32) -> Fit {
        let up = Vec2::new(angle.sin(), -angle.cos());
        let (aside, upwards) = (up.x.abs(), up.y.abs());
        let last = CENTRE.as_vec2() * 2.0;
        let seen = self.high - self.low;
        let [wide, long] = self.size.map(|metres| metres * self.pixels_per_metre);
        let wide = wide * thickness(prop).map_or(1.0, |thin| thin.lerp(1.0, self.facing.z.abs()));
        let sure = 1.0 / (BOX_DOUBT * seen.max_element());
        let whole_box = |axis: usize| self.low[axis] >= EDGE && self.high[axis] <= last[axis] - EDGE;
        let rows = [
            (Vec2::new(aside, upwards), seen.x, if whole_box(0) { sure } else { 0.0 }),
            (Vec2::new(upwards, aside), seen.y, if whole_box(1) { sure } else { 0.0 }),
            (Vec2::X, long, 1.0 / (LENGTH_DOUBT * long)),
            (Vec2::Y, wide, 1.0 / (WIDTH_DOUBT * wide)),
        ];
        let square = rows.iter().fold(Mat2::ZERO, |sum, &(row, _, weight)| {
            sum + Mat2::from_cols(row * row.x, row * row.y) * weight * weight
        });
        let side: Vec2 = rows.iter().map(|&(row, value, weight)| row * value * weight * weight).sum();
        let size = square.inverse() * side;
        let extent = Vec2::new(rows[0].0.dot(size), rows[1].0.dot(size));
        let centre = Vec2::new(
            whole(self.low.x, self.high.x, last.x, extent.x),
            whole(self.low.y, self.high.y, last.y, extent.y),
        );
        let missed: f32 = rows.iter().map(|&(row, value, weight)| ((row.dot(size) - value) * weight).powi(2)).sum();
        let shown = Vec2::new(up.x, -up.y);
        let against = |way: Vec3| way.truncate().length() - way.truncate().dot(shown);
        let top = centre + up * size.x / 2.0;
        let sip = self.mouth.filter(|_| drinkable(prop)).map_or(1.0, |mouth| {
            (top.distance(mouth) / (SIP_REACH * self.pixels_per_metre)).min(1.0)
        });
        let loss = missed
            + GRASPED_ACROSS * against(self.across)
            + KEPT * self.before.map_or(0.0, against)
            + SIPPED * sip
            + upright(prop) * (1.0 - shown.y);
        Fit { up, centre, size, loss }
    }

    pub fn lie(&self, prop: Prop) -> Lie {
        let fits = (0..TRIES).map(|k| self.fit(prop, TAU * k as f32 / TRIES as f32));
        let Fit { up, centre, size: seen, .. } = fits.min_by(|a, b| a.loss.total_cmp(&b.loss)).expect("some angle is tried");
        let [wide, tall] = prop.metres();
        let long = seen.x;
        let [own_wide, own_long] = self.size;
        let [seen_wide, seen_long] = [seen.y, seen.x].map(|pixels| pixels / self.pixels_per_metre);
        let slender = tall / wide > SLENDER;
        let shown = (seen_long / (own_long * SHORTENED)).min(1.0);
        let deep = if slender && thickness(prop).is_none() { (1.0 - shown * shown).sqrt().min(DEEPEST) } else { 0.0 };
        let sipped = self.mouth.is_some_and(|mouth| {
            (centre + up * long / 2.0).distance(mouth) < SIP_REACH * self.pixels_per_metre
        });
        let towards = if sipped { -1.0 } else { self.across.z.signum() * smoothstep(self.across.z.abs(), 0.0, 0.3) };
        let flat = Vec2::new(up.x, -up.y) * (1.0 - deep * deep).sqrt();
        let size = [
            if thickness(prop).is_some() { own_wide } else { (own_wide + (seen_wide - own_wide) * WIDTH_LEARN).clamp(wide * WIDTHS[0], wide * WIDTHS[1]) },
            (own_long + (seen_long - own_long) * if slender && seen_long < own_long { FORGET } else { LEARN })
                .clamp(tall * SIZES[0], tall * SIZES[1]),
        ];
        Lie {
            up: flat.extend(deep * towards).normalize(),
            off: (centre - self.palm) / self.pixels_per_metre * Vec2::new(1.0, -1.0),
            slide: slid((centre - self.palm).dot(up) / long, size[1]),
            size,
            pixels_per_metre: self.pixels_per_metre,
            visible: smoothstep((self.high - self.low).length() / self.pixels_per_metre / own_long, VISIBLE[0], VISIBLE[1]),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCALE: f32 = 1800.0;
    const PALM: Vec2 = Vec2::new(600.0, 350.0);

    fn seen(prop: Prop, tilt: f32, slide: f32) -> Look {
        let [wide, tall] = prop.metres().map(|metres| metres * SCALE);
        let up = Vec2::new(tilt.sin(), -tilt.cos());
        let half = (up.abs() * tall + up.perp().abs() * wide) / 2.0;
        let centre = PALM + up * slide * tall;
        Look {
            low: centre - half,
            high: centre + half,
            pixels_per_metre: SCALE,
            palm: PALM,
            across: Vec3::new((tilt + 0.4).sin(), (tilt + 0.4).cos(), 0.0),
            facing: Vec3::Z,
            mouth: None,
            before: None,
            size: prop.metres(),
        }
    }

    #[test]
    fn a_box_and_a_palm_tell_how_a_bottle_is_held() {
        for tilt in [-1.6f32, -1.0, -0.5, 0.0, 0.3, 0.8, 1.2, 1.7] {
            let lie = seen(Prop::Bottle, tilt, 0.15).lie(Prop::Bottle);
            let off = lie.up.x.atan2(lie.up.y) - tilt;
            assert!(off.abs() < 0.2, "tilted by {tilt}, read as {}", tilt + off);
            assert!((lie.slide - 0.15).abs() < 0.08, "{} at {tilt}", lie.slide);
        }
    }

    #[test]
    fn a_bottle_half_out_of_the_picture_keeps_its_length() {
        let whole = seen(Prop::Bottle, 0.3, 0.0);
        let down = Vec2::Y * (CENTRE.y as f32 * 2.0 - whole.palm.y);
        let cut = Look { low: whole.low + down, high: (whole.high + down).min(CENTRE.as_vec2() * 2.0), palm: whole.palm + down, ..whole };
        let lie = cut.lie(Prop::Bottle);
        assert!((lie.up.x.atan2(lie.up.y) - 0.3).abs() < 0.3 && lie.slide.abs() < 0.12, "{lie:?}");
    }

    #[test]
    fn a_hand_below_a_mug_still_has_its_fingers_on_it() {
        let lie = seen(Prop::Mug, 0.0, 0.6).lie(Prop::Mug);
        assert!(lie.slide > 0.0 && (0.5 - lie.slide) * Prop::Mug.metres()[1] > GRASPED * 0.8, "{lie:?}");
    }

    #[test]
    fn a_stout_bottle_at_the_mouth_is_shown_stout() {
        let slim = seen(Prop::Bottle, 1.5, 0.0);
        let stouter = Vec2::from_angle(1.5) * 0.015 * SCALE;
        let mut look = Look { low: slim.low - stouter, high: slim.high + stouter, mouth: Some(PALM + Vec2::X * 0.11 * SCALE), ..slim };
        for _ in 0..20 {
            let lie = look.lie(Prop::Bottle);
            look = Look { size: lie.size, before: Some(lie.up), ..look };
        }
        let [girth, length] = look.lie(Prop::Bottle).share(Prop::Bottle);
        assert!(girth > 1.25 && (length - 1.0).abs() < 0.1, "{girth} {length}");
    }

    #[test]
    fn a_thing_of_which_little_is_seen_is_still_held() {
        for share in [0.05, 0.2, 0.5] {
            for prop in Prop::ALL.into_iter().filter(|prop| !prop.worn()) {
                let whole = seen(prop, 0.4, 0.0);
                let look = Look { high: whole.low + (whole.high - whole.low) * share, ..whole };
                let lie = look.lie(prop);
                assert!(lie.up.is_finite() && lie.slide.abs() < 0.5, "{prop:?} {lie:?}");
            }
        }
    }

    #[test]
    fn a_mug_is_never_poured_out_by_a_twisted_hand() {
        let look = Look { across: Vec3::X, ..seen(Prop::Mug, 0.0, 0.0) };
        assert!(look.lie(Prop::Mug).up.y > 0.8);
    }

    #[test]
    fn the_end_at_the_mouth_is_the_one_to_drink_from() {
        let look = seen(Prop::Bottle, 1.4, 0.0);
        let mouth = PALM + Vec2::new(1.4f32.sin(), -1.4f32.cos()) * 0.12 * SCALE;
        let lie = Look { across: Vec3::Y * 0.4, mouth: Some(mouth), ..look }.lie(Prop::Bottle);
        assert!(lie.up.x > 0.9, "{lie:?}");
    }
}
