use super::face::{POINTS, floats};
use crate::steady::smoothstep;
use glam::{DVec2, DVec3};

const LOOKS: usize = 11;
const HIDDEN: usize = 96;
const LIVELY: f64 = 0.25;
const SCOWL: std::ops::Range<usize> = 2..4;
const HEAVY: f64 = 0.5;
const AHEAD: [f32; 2] = [0.70, 0.90];

struct Layer {
    ways: Vec<Vec<f64>>,
    bias: Vec<f64>,
}

impl Layer {
    fn take(data: &mut &[f64], from: usize, to: usize) -> Self {
        let (ways, rest) = data.split_at(from * to);
        let (bias, rest) = rest.split_at(to);
        *data = rest;
        Self {
            ways: ways.chunks_exact(to).map(<[f64]>::to_vec).collect(),
            bias: bias.to_vec(),
        }
    }

    fn felt(&self, seen: impl Iterator<Item = f64>) -> Vec<f64> {
        let mut felt = self.bias.clone();
        for (seen, ways) in seen.zip(&self.ways) {
            felt.iter_mut().zip(ways).for_each(|(sum, way)| *sum += seen * way);
        }
        felt.iter_mut().for_each(|sum| *sum = sum.max(0.0));
        felt
    }
}

pub struct Mood {
    usual: Vec<DVec2>,
    layers: [Layer; 3],
    looks: Vec<Vec<DVec3>>,
}

pub struct Worn {
    pub moved: Vec<DVec3>,
    pub calm: f64,
}

impl Mood {
    pub fn load(marks: &[usize]) -> Self {
        let data = floats(include_bytes!("../../mood/mood.bin"));
        let (fields, mut data) = data.split_at((1 + LOOKS) * 2 * POINTS);
        let mut fields = fields
            .chunks_exact(2 * POINTS)
            .map(|field| marks.iter().map(|&mark| DVec2::from_slice(&field[2 * mark..])).collect::<Vec<_>>());
        let usual = fields.next().unwrap();
        let mut first = Layer::take(&mut data, 2 * POINTS, HIDDEN);
        first.ways = marks.iter().flat_map(|&mark| first.ways[2 * mark..2 * mark + 2].to_vec()).collect();
        Self {
            usual,
            layers: [first, Layer::take(&mut data, HIDDEN, HIDDEN), Layer::take(&mut data, HIDDEN, LOOKS)],
            looks: fields.map(|moves| moves.iter().map(|way| DVec3::new(way.x, -way.y, 0.0)).collect()).collect(),
        }
    }

    pub fn read(&self, drifts: &[(DVec2, f64)], known: bool, ahead: f32) -> Worn {
        let facing = f64::from(smoothstep(ahead, AHEAD[0], AHEAD[1]));
        let odd = drifts
            .iter()
            .zip(&self.usual)
            .flat_map(|(&(gap, clear), &usual)| ((if known { gap } else { gap - usual }) * clear).to_array());
        let [first, second, last] = &self.layers;
        let shown = last.felt(second.felt(first.felt(odd).into_iter()).into_iter());
        let mut moved = vec![DVec3::ZERO; drifts.len()];
        let mut lively = 0.0;
        for (look, (moves, shown)) in self.looks.iter().zip(shown).enumerate() {
            let heavy = SCOWL.contains(&look);
            let shown = shown * facing * if heavy { HEAVY } else { 1.0 };
            if !heavy {
                lively += (shown / LIVELY).powi(2);
            }
            moved.iter_mut().zip(moves).for_each(|(sum, way)| *sum += *way * shown);
        }
        Worn { moved, calm: 1.0 / (1.0 + lively) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(looks: &[usize], ahead: f32) -> (Worn, f64) {
        let marks: Vec<usize> = (0..POINTS).collect();
        let mood = Mood::load(&marks);
        let moves: Vec<DVec3> = (0..POINTS)
            .map(|k| looks.iter().map(|&look| mood.looks[look][k]).sum())
            .collect();
        let drifts: Vec<_> = mood
            .usual
            .iter()
            .zip(&moves)
            .map(|(usual, way)| (*usual + DVec2::new(way.x, -way.y), 1.0))
            .collect();
        let worn = mood.read(&drifts, false, ahead);
        let along = worn.moved.iter().zip(&moves).map(|(a, b)| a.dot(*b)).sum::<f64>()
            / moves.iter().map(|way| way.length_squared()).sum::<f64>();
        (worn, along)
    }

    #[test]
    fn a_smile_raised_brows_an_open_and_a_crooked_mouth_are_seen_on_a_stranger() {
        for looks in [&[0, 1][..], &[4, 5, 6], &[7], &[9], &[10]] {
            let (worn, along) = read(looks, 1.0);
            assert!((0.25..1.2).contains(&along), "{looks:?} are read as {along}");
            assert!(worn.calm < 0.35, "{looks:?} pass for calm at {}", worn.calm);
        }
    }

    #[test]
    fn brows_met_low_are_half_the_strangers_own_and_are_learnt() {
        let (worn, along) = read(&[2, 3], 1.0);
        assert!((0.1..0.8).contains(&along), "{along}");
        assert!(worn.calm > 0.5, "{}", worn.calm);
    }

    #[test]
    fn an_ordinary_face_and_a_profile_are_no_look() {
        for (looks, ahead) in [(&[][..], 1.0), (&[0, 1], 0.6)] {
            assert!(read(looks, ahead).0.calm > 0.7);
        }
    }
}
