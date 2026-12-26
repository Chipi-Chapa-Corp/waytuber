use crate::{idle::IdleSample, steady::smoothstep};
use glam::Vec3;
use std::collections::BTreeMap;
use waytuber_core::{FaceTrackingSample, HandPose, Look, Thing};

const PATIENCE: f32 = 0.3;
const HANDOVER: f32 = 0.6;
const WALK: f32 = 0.6;
const STROLL: f32 = 0.2;

pub struct Presence {
    here: bool,
    missing: f32,
    share: f32,
    arrived: f32,
    origin: FaceTrackingSample,
    shown: FaceTrackingSample,
}

impl Default for Presence {
    fn default() -> Self {
        let rest = resting(None);
        Self { here: false, missing: PATIENCE, share: 1.0, arrived: 1.0, origin: rest.clone(), shown: rest }
    }
}

impl Presence {
    pub fn follow(&mut self, seen: &FaceTrackingSample, idle: Option<&IdleSample>, dt: f32) -> FaceTrackingSample {
        self.missing = if seen.detected { 0.0 } else { self.missing + dt };
        let here = self.missing < PATIENCE;
        if here != self.here {
            self.origin = self.shown.clone();
            (self.here, self.share, self.arrived) = (here, 0.0, 0.0);
        }
        let target = match (here, seen.detected) {
            (true, true) => seen.clone(),
            (true, false) => self.shown.clone(),
            (false, _) => resting(idle),
        };
        let path = place(&target) - place(&self.origin);
        self.share = (self.share + dt / HANDOVER).min(1.0);
        let speed = if here { WALK } else { STROLL };
        self.arrived = (self.arrived + dt / HANDOVER.max(path.length() / speed)).min(1.0);
        let at = place(&self.origin) + path * smoothstep(self.arrived, 0.0, 1.0);
        self.shown = if self.share < 1.0 {
            handed_over(&self.origin, target, smoothstep(self.share, 0.0, 1.0))
        } else {
            target
        };
        [self.shown.head_x, self.shown.head_y, self.shown.head_z] = at.to_array();
        self.shown.clone()
    }
}

fn place(sample: &FaceTrackingSample) -> Vec3 {
    Vec3::new(sample.head_x, sample.head_y, sample.head_z)
}

fn resting(idle: Option<&IdleSample>) -> FaceTrackingSample {
    let mut rest = FaceTrackingSample {
        detected: true,
        native_direct: true,
        mouth_shown: Some(0.0),
        ..FaceTrackingSample::default()
    };
    if let Some(idle) = idle {
        let lids = |left: &str, right: &str| BTreeMap::from([(left.into(), idle.blink), (right.into(), idle.blink)]);
        rest.head_yaw = idle.head_yaw;
        rest.head_pitch = idle.head_pitch;
        rest.head_roll = idle.head_roll;
        rest.eye_gaze_x = idle.gaze_x;
        rest.eye_gaze_y = idle.gaze_y;
        rest.blink_left = idle.blink;
        rest.blink_right = idle.blink;
        rest.raw_morphs = lids("blinkL", "blinkR");
        rest.arkit = lids("eyeBlinkLeft", "eyeBlinkRight");
    }
    rest
}

fn handed_over(from: &FaceTrackingSample, to: FaceTrackingSample, share: f32) -> FaceTrackingSample {
    let mut mixed = FaceTrackingSample::between(from, &to, share);
    let faded = |hand: &HandPose, part: f32| HandPose { share: hand.share * part, ..*hand };
    mixed.hands = std::array::from_fn(|side| match (&from.hands[side], &to.hands[side], mixed.hands[side]) {
        (Some(before), None, _) => Some(faded(before, 1.0 - share)),
        (None, Some(after), _) => Some(faded(after, share)),
        (_, _, both) => both,
    });
    let grown = |things: &[Thing], look: &Look| things.iter().find(|thing| thing.look == *look).map_or(0.0, |thing| thing.share);
    let gone = from.things.iter().filter(|thing| to.things.iter().all(|kept| kept.look != thing.look));
    mixed.things.extend(gone.cloned());
    for thing in &mut mixed.things {
        let [before, after] = [&from.things, &to.things].map(|things| grown(things, &thing.look));
        thing.share = before + (after - before) * share;
    }
    mixed.mouth_shown = from.mouth_shown.zip(to.mouth_shown).map(|(from, to)| from + (to - from) * share);
    mixed
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 30.0;

    fn seen(yaw: f32, hands: bool) -> FaceTrackingSample {
        let hand = HandPose { share: 1.0, palm_at: [1.0; 3], joints: [[0.0; 3]; 21], elbow: [0.0; 3], touch: 0.0 };
        FaceTrackingSample {
            detected: true,
            native_direct: true,
            head_yaw: yaw,
            head_x: 0.4,
            raw_morphs: BTreeMap::from([("jaw".into(), 0.9)]),
            hands: [hands.then_some(hand), None],
            ..FaceTrackingSample::default()
        }
    }

    fn away() -> FaceTrackingSample {
        FaceTrackingSample { detected: false, ..seen(0.0, false) }
    }

    fn numbers(sample: &FaceTrackingSample) -> [f32; 4] {
        let hand = sample.hands[0].map_or(0.0, |hand| hand.share);
        [sample.head_yaw, sample.head_x, sample.raw_morphs.get("jaw").copied().unwrap_or(0.0), hand]
    }

    #[test]
    fn coming_and_leaving_at_any_moment_never_jumps() {
        let mut presence = Presence::default();
        let mut before = numbers(&presence.shown);
        for (person, frames) in [(true, 60), (false, 14), (true, 7), (false, 25), (true, 3), (false, 60), (true, 40)] {
            let sample = if person { seen(0.8, true) } else { away() };
            for _ in 0..frames {
                let now = numbers(&presence.follow(&sample, None, DT));
                let step = before.iter().zip(now).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
                assert!(step < 0.11, "{before:?} jumped to {now:?}");
                before = now;
            }
        }
        assert_eq!(before, numbers(&seen(0.8, true)));
    }

    #[test]
    fn somebody_who_returns_elsewhere_is_walked_there() {
        let mut presence = Presence::default();
        let at = |x: f32| FaceTrackingSample { head_x: x, head_z: x, ..seen(0.5, false) };
        (0..60).for_each(|_| drop(presence.follow(&at(-0.5), None, DT)));
        (0..60).for_each(|_| drop(presence.follow(&away(), None, DT)));
        let mut before = place(&presence.shown);
        for _ in 0..120 {
            let now = place(&presence.follow(&at(0.5), None, DT));
            assert!(before.distance(now) / DT < WALK * 1.6);
            before = now;
        }
        assert_eq!(before, place(&at(0.5)));
    }

    #[test]
    fn an_empty_chair_drifts_back_to_the_middle() {
        let mut presence = Presence::default();
        (0..60).for_each(|_| drop(presence.follow(&seen(0.5, true), None, DT)));
        let mut before = place(&presence.shown);
        for _ in 0..90 {
            let now = place(&presence.follow(&away(), None, DT));
            assert!(before.distance(now) / DT < STROLL * 1.6);
            before = now;
        }
        assert_eq!(numbers(&presence.shown), [0.0; 4]);
    }

    #[test]
    fn a_blink_of_the_detector_changes_nothing() {
        let mut presence = Presence::default();
        (0..60).for_each(|_| drop(presence.follow(&seen(0.5, false), None, DT)));
        for _ in 0..8 {
            assert_eq!(numbers(&presence.follow(&FaceTrackingSample::default(), None, DT)), numbers(&seen(0.5, false)));
        }
    }
}
