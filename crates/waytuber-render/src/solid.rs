use crate::figure::Triangle;
use glam::{UVec3, Vec3};

pub const COARSE: usize = 56;
pub const FINE: usize = 80;
pub const TALL: usize = 128;
const RIM: f32 = 3.0;
const GAP: f32 = 2.5;
const FAR: f32 = 1e9;

pub struct Solid {
    low: Vec3,
    pub cell: f32,
    grid: Grid,
    depth: Vec<f32>,
}

#[derive(Clone, Copy)]
struct Grid([usize; 3]);

impl Grid {
    fn at(self, [x, y, z]: [usize; 3]) -> usize {
        (z * self.0[1] + y) * self.0[0] + x
    }

    fn size(self) -> usize {
        self.0.iter().product()
    }

    fn step(self, axis: usize) -> usize {
        self.0[..axis].iter().product()
    }

    fn distances(self, full: impl Fn(usize) -> bool) -> Vec<f32> {
        let mut far: Vec<f32> = (0..self.size()).map(|k| if full(k) { 0.0 } else { FAR }).collect();
        for (axis, &side) in self.0.iter().enumerate() {
            let step = self.step(axis);
            let (mut from, mut line) = (vec![0.0; side], vec![0.0; side]);
            for start in (0..far.len()).filter(|k| (k / step).is_multiple_of(side)) {
                from.iter_mut().enumerate().for_each(|(k, v)| *v = far[start + k * step]);
                nearest_along(&from, &mut line);
                line.iter().enumerate().for_each(|(k, v)| far[start + k * step] = *v);
            }
        }
        far.into_iter().map(f32::sqrt).collect()
    }

    fn flooded(self, free: impl Fn(usize) -> bool) -> Vec<bool> {
        let mut wet = vec![false; self.size()];
        let mut shore = vec![0];
        while let Some(k) = shore.pop() {
            if wet[k] || !free(k) {
                continue;
            }
            wet[k] = true;
            for (axis, &side) in self.0.iter().enumerate() {
                let step = self.step(axis);
                let spot = k / step % side;
                shore.extend((spot > 0).then(|| k - step));
                shore.extend((spot + 1 < side).then(|| k + step));
            }
        }
        wet
    }

    fn filled(self, skin: &[bool]) -> Vec<bool> {
        let [wide, tall, deep] = self.0;
        let mut full = skin.to_vec();
        for y in 0..tall {
            let walled = |side: usize, hit: &dyn Fn(usize) -> bool| Some(((0..side).find(|&k| hit(k))?, (0..side).rfind(|&k| hit(k))?));
            let rows: Vec<_> = (0..deep).map(|z| walled(wide, &|x| skin[self.at([x, y, z])])).collect();
            let columns: Vec<_> = (0..wide).map(|x| walled(deep, &|z| skin[self.at([x, y, z])])).collect();
            for z in 0..deep {
                for x in 0..wide {
                    let within = |walls: Option<(usize, usize)>, k: usize| walls.is_some_and(|(from, to)| (from..=to).contains(&k));
                    full[self.at([x, y, z])] |= within(rows[z], x) && within(columns[x], z);
                }
            }
        }
        full
    }
}

fn spread([a, b, c]: &Triangle, step: f32) -> impl Iterator<Item = Vec3> {
    let (a, ab, ac) = (*a, b - a, c - a);
    let far = [ab, ac, ac - ab].map(Vec3::length).into_iter().fold(0.0, f32::max);
    let steps = (far / step).ceil().max(1.0) as usize;
    (0..=steps).flat_map(move |i| (0..=steps - i).map(move |j| a + (ab * i as f32 + ac * j as f32) / steps as f32))
}

fn nearest_along(from: &[f32], line: &mut [f32]) {
    let meet = |a: usize, b: usize| {
        let [near, far] = [a, b].map(|k| f64::from(from[k]) + (k * k) as f64);
        (far - near) / (2 * (b - a)) as f64
    };
    let mut lowest = vec![0];
    for next in 1..from.len() {
        while let [.., before, last] = lowest[..] && meet(last, next) <= meet(before, last) {
            lowest.pop();
        }
        lowest.push(next);
    }
    let mut lowest = lowest.into_iter().peekable();
    let mut own = 0;
    for (here, best) in line.iter_mut().enumerate() {
        while let Some(next) = lowest.next_if(|&next| next == 0 || meet(own, next) <= here as f64) {
            own = next;
        }
        *best = from[own] + (here as f32 - own as f32).powi(2);
    }
}

pub fn bounds(corners: impl Iterator<Item = Vec3>) -> Option<[Vec3; 2]> {
    corners.map(|at| [at, at]).reduce(|[low, high], [at, _]| [low.min(at), high.max(at)])
}

struct Raster {
    low: Vec3,
    cell: f32,
    grid: Grid,
}

impl Raster {
    fn new([low, high]: [Vec3; 2], cells: usize) -> Self {
        let cell = (high - low).max_element() / (cells as f32 - 2.0 * RIM);
        let grid = Grid(((high - low) / cell + 2.0 * RIM).ceil().as_uvec3().to_array().map(|cells| cells as usize + 1));
        Self { low: low - cell * RIM, cell, grid }
    }

    fn skin(&self, flesh: &[Triangle]) -> Vec<bool> {
        let mut skin = vec![false; self.grid.size()];
        let last = Vec3::from_array(self.grid.0.map(|side| side as f32 - 1.0));
        for point in flesh.iter().flat_map(|triangle| spread(triangle, self.cell * 0.7)) {
            let spot = ((point - self.low) / self.cell).round();
            if spot.cmpge(Vec3::ZERO).all() && spot.cmple(last).all() {
                skin[self.grid.at(spot.as_uvec3().to_array().map(|k| k as usize))] = true;
            }
        }
        skin
    }

    fn solid(self, full: impl Fn(usize) -> bool) -> Solid {
        let Self { low, cell, grid } = self;
        let (outward, inward) = (grid.distances(&full), grid.distances(|k| !full(k)));
        let depth = outward.into_iter().zip(inward).map(|(out, into)| (into - out) * cell).collect();
        Solid { low, cell, grid, depth }
    }
}

impl Solid {
    pub fn of(flesh: &[Triangle], cells: usize) -> Option<Self> {
        let raster = Raster::new(bounds(flesh.iter().flatten().copied())?, cells);
        let full = raster.grid.filled(&raster.skin(flesh));
        Some(raster.solid(|k| full[k]))
    }

    pub fn part(own: &[Triangle], rest: &[Triangle], within: [Vec3; 2], cells: usize) -> Self {
        let raster = Raster::new(within, cells);
        let [to_own, to_rest] = [own, rest].map(|flesh| {
            let skin = raster.skin(flesh);
            raster.grid.distances(|k| skin[k])
        });
        let open = raster.grid.flooded(|k| to_own[k].min(to_rest[k]) > GAP);
        let to_open = raster.grid.distances(|k| open[k]);
        raster.solid(|k| to_open[k] > GAP && to_own[k] <= to_rest[k])
    }

    pub fn depth(&self, point: Vec3) -> f32 {
        let last = Vec3::from_array(self.grid.0.map(|side| side as f32 - 1.0));
        let spot = (point - self.low) / self.cell;
        let near = spot.clamp(Vec3::ZERO, last);
        let from = near.floor().min(last - 1.0);
        let (UVec3 { x, y, z }, part) = (from.as_uvec3(), near - from);
        let (x, y, z) = (x as usize, y as usize, z as usize);
        let mix = |a: f32, b: f32, share: f32| a + (b - a) * share;
        let row = |y: usize, z: usize| mix(self.depth[self.grid.at([x, y, z])], self.depth[self.grid.at([x + 1, y, z])], part.x);
        let sheet = |z: usize| mix(row(y, z), row(y + 1, z), part.y);
        mix(sheet(z), sheet(z + 1), part.z) - spot.distance(near) * self.cell
    }

    pub fn way_out(&self, point: Vec3) -> Vec3 {
        let slope = Vec3::AXES.map(|axis| self.depth(point - axis * self.cell) - self.depth(point + axis * self.cell));
        Vec3::from_array(slope).normalize_or(Vec3::Z)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::figure::tests::block;

    #[test]
    fn a_hollow_open_shell_is_solid_inside_and_points_to_the_nearest_wall() {
        let mut shell = block(Vec3::new(-1.0, -2.0, -2.0), Vec3::new(1.0, 1.0, 0.5));
        shell.retain(|triangle| triangle.iter().any(|corner| corner.y > -2.0));
        let solid = Solid::of(&shell, COARSE).unwrap();
        for (at, way) in [(Vec3::new(0.7, 0.0, -0.8), Vec3::X), (Vec3::new(0.0, 0.0, 0.3), Vec3::Z), (Vec3::new(0.1, -0.2, -1.8), Vec3::NEG_Z)] {
            assert!((solid.depth(at) - 0.25).abs() < 0.16, "{at} lies {} deep", solid.depth(at));
            assert!(solid.way_out(at).dot(way) > 0.95);
        }
        assert!((solid.depth(Vec3::new(3.0, 0.0, -0.8)) + 2.0).abs() < 0.2);
    }

    #[test]
    fn a_head_and_a_neck_cut_apart_aslant_stay_solid_up_to_the_cut() {
        let whole = block(Vec3::new(-1.0, -2.0, -1.0), Vec3::new(1.0, 2.0, 1.0));
        let fine: Vec<Triangle> = (0..6).fold(whole, |flesh, _| flesh.iter().flat_map(halved).collect());
        let (head, neck): (Vec<_>, Vec<_>) = fine.into_iter().partition(|triangle| triangle.iter().map(|at| at.y + at.z).sum::<f32>() > 0.0);
        let solids = [(&head, &neck), (&neck, &head)].map(|(own, rest)| Solid::part(own, rest, bounds(own.iter().flatten().copied()).unwrap(), COARSE));
        for at in [Vec3::new(0.3, -0.3, 0.7), Vec3::new(0.2, 1.2, 0.0)] {
            assert!(solids[0].depth(at) > 0.1 && solids[1].depth(at) < 0.0, "{at} is not in the head");
            assert!(solids[1].depth(-at) > 0.1 && solids[0].depth(-at) < 0.0, "{} is not in the neck", -at);
        }
    }

    #[test]
    fn a_pack_on_the_back_and_an_arm_held_out_leave_the_air_between_them_free() {
        let trunk = [block(Vec3::new(-1.0, -4.0, -1.0), Vec3::new(1.0, 0.0, 1.0)), block(Vec3::new(1.0, -1.0, -3.0), Vec3::new(3.0, 0.0, -2.0))].concat();
        let arm = block(Vec3::new(1.0, -1.0, -0.5), Vec3::new(5.0, 0.0, 0.5));
        let solid = Solid::part(&trunk, &arm, bounds(trunk.iter().flatten().copied()).unwrap(), TALL);
        assert!(solid.depth(Vec3::new(0.0, -0.5, 0.0)) > 0.4 && solid.depth(Vec3::new(2.0, -0.5, -2.5)) > 0.2);
        assert!(solid.depth(Vec3::new(2.0, -0.5, -1.2)) < -0.4, "the air between the arm and the pack is solid");
    }

    #[test]
    fn every_cell_finds_its_nearest_wall() {
        let walls = [FAR, 4.0, FAR, 0.0, 25.0, FAR, 1.0, 81.0, FAR, FAR];
        for from in [&walls[..], &walls[4..], &[FAR; 5], &walls[..1]] {
            let mut line = vec![0.0; from.len()];
            nearest_along(from, &mut line);
            for (here, best) in line.into_iter().enumerate() {
                let nearest = from.iter().enumerate().map(|(there, far)| far + (here as f32 - there as f32).powi(2)).fold(f32::MAX, f32::min);
                assert!((best - nearest).abs() < 1e-3 * nearest.max(1.0), "{here}: {best} instead of {nearest}");
            }
        }
    }

    fn halved(&[a, b, c]: &Triangle) -> [Triangle; 2] {
        let sides = [(b.distance(c), [a, b, c]), (c.distance(a), [b, c, a]), (a.distance(b), [c, a, b])];
        let [tip, from, to] = sides.into_iter().max_by(|a, b| a.0.total_cmp(&b.0)).unwrap().1;
        let middle = (from + to) / 2.0;
        [[tip, from, middle], [tip, middle, to]]
    }
}
