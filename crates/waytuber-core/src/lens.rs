use glam::Vec3;

#[derive(Clone, Copy, Debug)]
pub struct Lens(pub Vec3);

impl Lens {
    pub fn seen(self, solid: Vec3) -> Vec3 {
        self.shifted(solid, self.0.z / (self.0.z - solid.z)).with_z(solid.z)
    }

    pub fn solid(self, seen: Vec3) -> Vec3 {
        self.shifted(seen.with_z(0.0), (self.0.z - seen.z) / self.0.z)
    }

    fn shifted(self, at: Vec3, share: f32) -> Vec3 {
        self.0 + (at - self.0) * share
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_point_seen_through_the_lens_is_found_again_and_looks_bigger_up_close() {
        let lens = Lens(Vec3::new(0.7, 0.4, 10.0));
        let solid = Vec3::new(2.0, -1.0, 3.0);
        assert!(lens.solid(lens.seen(solid)).distance(solid) < 1e-5);
        let width = |z: f32| lens.seen(Vec3::new(1.0, 0.0, z)).x - lens.seen(Vec3::new(0.0, 0.0, z)).x;
        assert!((width(0.0) - 1.0).abs() < 1e-5 && (width(5.0) - 2.0).abs() < 1e-5);
    }
}
