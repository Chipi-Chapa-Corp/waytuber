use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Prop {
    Mug,
    Bottle,
    Can,
    Phone,
    ToiletRoll,
    ChipsBag,
    Headphones,
    Glasses,
    Hat,
}

impl Prop {
    pub const ALL: [Self; 9] = [
        Self::Mug,
        Self::Bottle,
        Self::Can,
        Self::Phone,
        Self::ToiletRoll,
        Self::ChipsBag,
        Self::Headphones,
        Self::Glasses,
        Self::Hat,
    ];

    pub const fn metres(self) -> [f32; 2] {
        match self {
            Self::Mug => [0.082, 0.095],
            Self::Bottle => [0.065, 0.22],
            Self::Can => [0.066, 0.115],
            Self::Phone => [0.072, 0.15],
            Self::ToiletRoll => [0.11, 0.1],
            Self::ChipsBag => [0.15, 0.21],
            Self::Headphones => [0.19, 0.2],
            Self::Glasses => [0.14, 0.05],
            Self::Hat => [0.2, 0.14],
        }
    }

    pub const fn worn(self) -> bool {
        matches!(self, Self::Headphones | Self::Glasses | Self::Hat)
    }
}

#[derive(Debug, PartialEq)]
pub struct Picture {
    pub side: u32,
    pub rgba: Vec<u8>,
    pub metres: f32,
    pub from_palm: [f32; 2],
}

#[derive(Clone, Debug, PartialEq)]
pub enum Look {
    Prop(Prop),
    Picture(Arc<Picture>),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hold {
    pub up: [f32; 3],
    pub slide: f32,
    pub size: [f32; 2],
    pub near: f32,
    pub gap: [f32; 2],
    pub tip: f32,
    pub helped: f32,
    pub helper_slide: f32,
}

impl Default for Hold {
    fn default() -> Self {
        Self { up: [0.0, 1.0, 0.0], slide: 0.0, size: [1.0; 2], near: 0.0, gap: [0.0; 2], tip: 0.0, helped: 0.0, helper_slide: 0.0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Spot {
    Hand { side: usize, hold: Hold },
    Head,
    Space { at: [f32; 3], size: [f32; 2] },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Thing {
    pub look: Look,
    pub spot: Spot,
    pub share: f32,
    pub tint: Option<[f32; 3]>,
}
