use crate::arms::{ArmRig, Eyes, HUMAN_HAND, HUMAN_PALM_DEPTH, Palm, View};
use crate::figure::{Figure, Triangle};
use crate::grip::{MARKS, palm_frame};
use crate::skull::{ARC, Crown, Skull};
use crate::vrm::{HOLDS, Vertex};
use glam::{FloatExt, Mat3, Mat4, Quat, Vec2, Vec3, Vec3Swizzles, Vec4};
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};
use waytuber_core::{HandPose, Hold, Picture, Prop, Spot};

const HUMAN_HEAD: f32 = 0.155;
const FINGER: f32 = 0.012;
const ROUND: usize = 40;
const CREASE: f32 = 0.7;
const HANDLE_WAY: Vec2 = Vec2::new(0.45, 1.0);
const LEANING: f32 = 0.25;
const HALFWAY: f32 = 0.5;
const OFF_THE_LIPS: f32 = 0.8;
const LIPS_ON_RIM: f32 = 0.7;
const EARPIECE: f32 = 0.25;
const MOUTHWARD: f32 = 0.7;
const SPOUT: f32 = 0.5;
const MOST_LEAN: f32 = 0.2;
const GRASPED: f32 = 0.03;
const CLEARED: usize = 8;
const SETTLES: usize = 8;
const PALM_WORTH: f32 = 2.0;
const MOST_SLIP: f32 = HUMAN_HAND / 2.0;

const CERAMIC: [f32; 3] = [0.0, 0.25, 0.0];
const PLASTIC: [f32; 3] = [0.0, 0.42, 0.0];
const SOFT: [f32; 3] = [0.0, 0.9, 0.0];
const METAL: [f32; 3] = [0.85, 0.32, 0.0];
const FOIL: [f32; 3] = [0.35, 0.35, 0.0];

pub struct Part {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub pbr: [f32; 3],
    pub colour: [f32; 3],
    pub dye: Option<f32>,
}

struct Paint {
    colour: [f32; 3],
    pbr: [f32; 3],
    dye: Option<f32>,
}

impl Paint {
    fn dyed(self, shade: f32) -> Self {
        Self { dye: Some(shade), ..self }
    }
}

pub fn linear(tone: f32) -> f32 {
    tone.powf(2.2)
}

fn paint(hex: u32, pbr: [f32; 3]) -> Paint {
    let [_, r, g, b] = hex.to_be_bytes().map(|v| linear(f32::from(v) / 255.0));
    Paint { colour: [r, g, b], pbr, dye: None }
}

fn part(triangles: Vec<Triangle>, Paint { colour, pbr, dye }: Paint) -> Part {
    let key = |at: Vec3| (at * 2e4).round().as_ivec3();
    let normal = |[a, b, c]: &Triangle| (b - a).cross(c - a);
    let mut around: HashMap<_, Vec<Vec3>> = HashMap::new();
    for triangle in &triangles {
        triangle.iter().for_each(|&at| around.entry(key(at)).or_default().push(normal(triangle)));
    }
    let vertices: Vec<Vertex> = triangles
        .iter()
        .flat_map(|triangle| {
            let own = normal(triangle).normalize_or_zero();
            let smooth = |at: Vec3| {
                let near = around[&key(at)].iter().filter(|other| other.normalize_or_zero().dot(own) > CREASE);
                near.sum::<Vec3>().normalize_or(own)
            };
            triangle.map(|at| Vertex {
                position: at.to_array(),
                normal: smooth(at).to_array(),
                uv: [0.5; 2],
                color: Vec3::from_array(colour).extend(1.0).to_array(),
                joint_indices: [0; HOLDS],
                joint_weights: std::array::from_fn(|slot| if slot == 0 { u16::MAX } else { 0 }),
            })
        })
        .collect();
    Part { indices: (0..vertices.len() as u32).collect(), vertices, pbr, colour, dye }
}

fn sheet(rows: &[Vec<Vec3>]) -> Vec<Triangle> {
    rows.windows(2)
        .flat_map(|pair| {
            let (low, high) = (&pair[0], &pair[1]);
            (1..low.len()).flat_map(move |k| {
                [[low[k - 1], low[k], high[k]], [low[k - 1], high[k], high[k - 1]]]
            })
        })
        .collect()
}

fn lathe(profile: &[(f32, f32)]) -> Vec<Triangle> {
    let ring = |&(radius, up): &(f32, f32)| {
        let spot = |k: usize| {
            let way = Vec2::from_angle(-TAU * (k % ROUND) as f32 / ROUND as f32) * radius;
            Vec3::new(way.x, up, way.y)
        };
        (0..=ROUND).map(spot).collect()
    };
    sheet(&profile.iter().map(ring).collect::<Vec<_>>())
}

fn tube(path: &[Vec3], radius: Vec2, flat: Vec3) -> Vec<Triangle> {
    let sides = 14;
    let rows: Vec<Vec<Vec3>> = (0..path.len())
        .map(|k| {
            let way = path[(k + 1).min(path.len() - 1)] - path[k.saturating_sub(1)];
            let across = way.cross(flat).normalize();
            let spot = |j: usize| {
                let turn = Vec2::from_angle(-TAU * (j % sides) as f32 / sides as f32) * radius;
                path[k] + across * turn.x + flat * turn.y
            };
            (0..=sides).map(spot).collect()
        })
        .collect();
    sheet(&rows)
}

fn slab(size: Vec3, corner: f32, bevel: f32) -> Vec<Triangle> {
    let outline = |inset: f32, z: f32| -> Vec<Vec3> {
        let half = Vec2::new(size.x, size.y) / 2.0 - corner;
        let spot = |k: usize| {
            let (quarter, step) = ((k / 7) % 4, (k % 7) as f32 / 6.0);
            let middle = half * [Vec2::ONE, Vec2::new(-1.0, 1.0), Vec2::NEG_ONE, Vec2::new(1.0, -1.0)][quarter];
            (middle + Vec2::from_angle((quarter as f32 + step) * PI / 2.0) * (corner - inset)).extend(z)
        };
        (0..29).map(|k| spot(k % 28)).collect()
    };
    let deep = size.z / 2.0;
    let edge = [(corner, -deep), (bevel, -deep), (0.0, bevel - deep), (0.0, deep - bevel), (bevel, deep)];
    let mut rows: Vec<Vec<Vec3>> = edge.iter().map(|&(inset, z)| outline(inset, z)).collect();
    let centre = |z: f32| vec![Vec3::Z * z; 29];
    rows[0] = centre(-deep);
    rows.push(centre(deep));
    sheet(&rows)
}

fn moved(triangles: Vec<Triangle>, by: Mat4) -> Vec<Triangle> {
    triangles.into_iter().map(|triangle| triangle.map(|at| by.transform_point3(at))).collect()
}

fn mug() -> Vec<Part> {
    let [wide, high] = Prop::Mug.metres();
    let (r, h) = (wide / 2.0, high / 2.0);
    let shell = [
        (0.0, -h), (r * 0.8, -h), (r * 0.9, -h + 0.002), (r * 0.98, -h + 0.009), (r, -h + 0.02), (r, h - 0.0015),
        (r - 0.0012, h), (r - 0.0028, h), (r - 0.004, h - 0.0015),
    ];
    let inside = [(r - 0.004, h - 0.0015), (r - 0.004, -h + 0.02), (r * 0.7, -h + 0.006), (0.0, -h + 0.005)];
    let handle: Vec<Vec3> = (0..=20)
        .map(|k| {
            let turn = Vec2::from_angle(-PI / 2.0 + PI * k as f32 / 20.0) * Vec2::new(0.03, 0.03);
            Vec3::new(r - 0.003 + turn.x, turn.y, 0.0)
        })
        .collect();
    let handle = moved(
        tube(&handle, Vec2::new(0.0045, 0.008), Vec3::Z),
        Mat4::from_rotation_y(-HANDLE_WAY.to_angle()),
    );
    let band = [(r + 0.0004, -0.012), (r + 0.0004, 0.012)];
    vec![
        part([lathe(&shell), handle].concat(), paint(0xE4572E, CERAMIC).dyed(1.0)),
        part(lathe(&inside), paint(0xFFF4E6, CERAMIC)),
        part(lathe(&band), paint(0xFFF4E6, CERAMIC).dyed(0.7)),
        part(lathe(&[(r - 0.0045, h - 0.014), (0.0, h - 0.014)]), paint(0x4A2A18, CERAMIC)),
    ]
}

fn bottle() -> Vec<Part> {
    let [wide, high] = Prop::Bottle.metres();
    let (r, h) = (wide / 2.0, high / 2.0);
    let shoulder = (0..=10).map(|k| {
        let share = k as f32 / 10.0;
        (0.0135 + (r - 0.0135) * (1.0 + (PI * share).cos()) / 2.0, h - 0.085 + 0.055 * share)
    });
    let body = [(0.0, -h), (r * 0.75, -h), (r * 0.95, -h + 0.005), (r, -h + 0.014), (r, -h + 0.045), (r - 0.0015, -h + 0.05)];
    let label = [(r - 0.0015, -h + 0.05), (r + 0.0002, -h + 0.051), (r + 0.0002, h - 0.086), (r, h - 0.085)];
    let neck = [(0.0135, h - 0.018)];
    let lip = [(0.0135, h - 0.018), (0.0152, h - 0.017), (0.0152, h - 0.0015), (0.014, h), (0.0115, h), (0.0105, h - 0.0015)];
    let opening = [(0.0105, h - 0.0015), (0.0105, h - 0.02), (0.0, h - 0.02)];
    let stripe = [(r + 0.0006, -0.022), (r + 0.0006, -0.006)];
    vec![
        part(lathe(&body), paint(0x5EB6E4, CERAMIC).dyed(1.0)),
        part(lathe(&shoulder.chain(neck).collect::<Vec<_>>()), paint(0x5EB6E4, CERAMIC).dyed(1.0)),
        part(lathe(&label), paint(0xF7FAFC, PLASTIC).dyed(1.2)),
        part([lathe(&lip), lathe(&stripe)].concat(), paint(0x1F6FD0, PLASTIC).dyed(0.6)),
        part(lathe(&opening), paint(0x12161C, SOFT)),
    ]
}

fn can() -> Vec<Part> {
    let [wide, high] = Prop::Can.metres();
    let (r, h) = (wide / 2.0, high / 2.0);
    let base = [(0.0, -h + 0.004), (r * 0.72, -h), (r * 0.8, -h + 0.002), (r, -h + 0.012)];
    let body = [(r, -h + 0.012), (r, h - 0.012), (r * 0.94, h - 0.005)];
    let lid = [(r * 0.94, h - 0.005), (r * 0.84, h - 0.003), (r * 0.84, h), (r * 0.79, h), (r * 0.77, h - 0.005), (0.0, h - 0.005)];
    let stripe = |low: f32, high: f32| lathe(&[(r + 0.0004, low), (r + 0.0004, high)]);
    let tab = slab(Vec3::new(0.014, 0.024, 0.0014), 0.0065, 0.0004);
    let tab = moved(tab, Mat4::from_translation(Vec3::new(0.0, h - 0.0035, 0.008)) * Mat4::from_rotation_x(PI / 2.0));
    vec![
        part([lathe(&base), lathe(&lid), tab].concat(), paint(0xD8DCE2, METAL)),
        part(lathe(&body), paint(0x18A878, FOIL).dyed(1.0)),
        part([stripe(-0.02, 0.012), stripe(0.018, 0.022)].concat(), paint(0xFFE14D, FOIL).dyed(0.6)),
    ]
}

fn phone() -> Vec<Part> {
    let [wide, high] = Prop::Phone.metres();
    let screen = slab(Vec3::new(wide - 0.005, high - 0.005, 0.0004), 0.008, 0.0001);
    let icon = |k: usize| {
        let at = Vec3::new((k % 4) as f32 * 0.015 - 0.0225, 0.045 - (k / 4) as f32 * 0.018, 0.0046);
        moved(slab(Vec3::new(0.01, 0.01, 0.0004), 0.0025, 0.0001), Mat4::from_translation(at))
    };
    let lens = |k: usize| {
        let spot = Vec3::new(0.022, 0.06 - 0.017 * k as f32, -0.0045);
        let ring = lathe(&[(0.0065, -0.001), (0.0065, 0.0012), (0.0055, 0.0015), (0.0, 0.001)]);
        moved(ring, Mat4::from_translation(spot) * Mat4::from_rotation_x(-PI / 2.0))
    };
    let icons = |own: usize| (0..12).filter(|k| k % 3 == own).flat_map(icon).collect::<Vec<_>>();
    vec![
        part(slab(Vec3::new(wide, high, 0.008), 0.0105, 0.0022), paint(0x2B2D3A, PLASTIC)),
        part(moved(screen, Mat4::from_translation(Vec3::Z * 0.0041)), paint(0x23305E, CERAMIC)),
        part([lens(0), lens(1)].concat(), paint(0x15161C, CERAMIC)),
        part(icons(0), paint(0x5FE3A1, SOFT)),
        part(icons(1), paint(0xFFC857, SOFT)),
        part(icons(2), paint(0xFF6B8B, SOFT)),
    ]
}

fn toilet_roll() -> Vec<Part> {
    let [wide, high] = Prop::ToiletRoll.metres();
    let (r, h, core) = (wide / 2.0, high / 2.0, 0.021);
    let paper = [(core, -h), (r - 0.003, -h), (r, -h + 0.003), (r, h - 0.003), (r - 0.003, h), (core, h)];
    let tail: Vec<Vec<Vec3>> = (0..=14)
        .map(|k| {
            let share = k as f32 / 14.0;
            let spot = Vec2::new(r + 0.0012 + 0.006 * share * share, 0.03 - 0.085 * share);
            [-h + 0.002, h - 0.002].map(|up| Vec3::new(spot.y, up, spot.x)).to_vec()
        })
        .collect();
    vec![
        part([lathe(&paper), sheet(&tail)].concat(), paint(0xFBF9F4, SOFT)),
        part(lathe(&[(core, h), (core, -h)]), paint(0xB98B5E, SOFT)),
    ]
}

fn chips_bag() -> Vec<Part> {
    let [wide, high] = Prop::ChipsBag.metres();
    let face = |way: f32, low: f32, high_share: f32, left: f32, right: f32, lift: f32| -> Vec<Triangle> {
        let (rows, columns) = (28, 24);
        let row = |j: usize| -> Vec<Vec3> {
            let v = low + (high_share - low) * j as f32 / rows as f32;
            let spot = |k: usize| {
                let u = left + (right - left) * k as f32 / columns as f32;
                let puff = ((1.0 - u.powi(4)) * (1.0 - (v / 0.86).powi(4)).max(0.0)).sqrt() * 0.03;
                let crimp = if v.abs() > 0.86 { (u * 60.0).sin() * 0.0009 } else { 0.0 };
                let pinch = 1.0 - 0.05 * (1.0 - v * v);
                let crease = (u * 9.0 + v * 2.0).sin() * 0.0012 * v.abs().powi(2);
                Vec3::new(u * wide / 2.0 * pinch, v * high / 2.0, way * (puff + crease + lift) + crimp)
            };
            (0..=columns).map(|k| spot(if way > 0.0 { k } else { columns - k })).collect()
        };
        sheet(&(0..=rows).map(row).collect::<Vec<_>>())
    };
    let crisp = |at: Vec2, turn: f32| {
        let rows: Vec<Vec<Vec3>> = (0..=6)
            .map(|j| {
                let r = j as f32 / 6.0;
                let spot = |k: usize| {
                    let way = Vec2::from_angle(-TAU * (k % 24) as f32 / 24.0) * r * Vec2::new(0.024, 0.017);
                    Vec3::new(way.x, way.y, 0.034 + 9.0 * (way.x * way.x - way.y * way.y))
                };
                (0..=24).map(spot).collect()
            })
            .collect();
        moved(sheet(&rows), Mat4::from_translation(at.extend(0.0)) * Mat4::from_rotation_z(turn))
    };
    let whole = |way: f32| face(way, -1.0, 1.0, -1.0, 1.0, 0.0);
    vec![
        part([whole(1.0), whole(-1.0)].concat(), paint(0xE23B3B, FOIL).dyed(1.0)),
        part(face(1.0, 0.28, 0.66, -1.0, 1.0, 0.001), paint(0xFFD23F, FOIL).dyed(0.6)),
        part(
            [crisp(Vec2::new(-0.02, -0.03), 0.4), crisp(Vec2::new(0.024, -0.042), -0.5)].concat(),
            paint(0xF6C667, SOFT),
        ),
    ]
}

fn headphones(skull: &Skull, scale: f32) -> Vec<Part> {
    let gap = 0.012 * scale;
    let arc = |far: f32, from: usize, to: usize| -> Vec<Vec3> {
        (from * 4..=to * 4)
            .map(|k| {
                let (step, share) = (k / 4, (k % 4) as f32 / 4.0);
                let next = (step + 1).min(ARC - 1);
                let radius = skull.around[step] + (skull.around[next] - skull.around[step]) * share;
                let way = Vec2::from_angle(PI * k as f32 / 4.0 / (ARC - 1) as f32);
                skull.ear + (way * (radius + far)).extend(0.0)
            })
            .collect()
    };
    let round = |path: Vec<Vec3>| -> Vec<Vec3> {
        let near = |k: usize| {
            let window = k.saturating_sub(5)..(k + 6).min(path.len());
            let count = window.len() as f32;
            path[window].iter().sum::<Vec3>() / count
        };
        (0..path.len()).map(|k| if k < 5 || k + 5 >= path.len() { path[k] } else { near(k) }).collect()
    };
    let band = tube(&round(arc(gap, 0, ARC - 1)), Vec2::new(0.0045, 0.013) * scale, Vec3::Z);
    let pad = tube(&round(arc(gap * 0.45, 3, ARC - 4)), Vec2::new(0.007, 0.011) * scale, Vec3::Z);
    let on_ears = |profile: &[(f32, f32)]| -> Vec<Triangle> {
        let cup = lathe(&profile.iter().map(|&(r, up)| (r * scale, up * scale)).collect::<Vec<_>>());
        [1.0f32, -1.0]
            .into_iter()
            .flat_map(|side| {
                let at = Mat4::from_translation(skull.ear + Vec3::X * side * (skull.half + 0.002 * scale));
                let oval = Mat4::from_scale(Vec3::new(1.0, 1.12, 0.95));
                moved(cup.clone(), at * oval * Mat4::from_rotation_z(-side * PI / 2.0))
            })
            .collect()
    };
    let cushion = [(0.026, 0.004), (0.028, -0.004), (0.036, -0.006), (0.042, 0.001), (0.042, 0.01), (0.037, 0.014)];
    let shell = [(0.037, 0.013), (0.0405, 0.015), (0.0405, 0.023), (0.036, 0.029), (0.025, 0.031)];
    let badge = [(0.025, 0.031), (0.023, 0.0325), (0.0, 0.0325)];
    vec![
        part([band, on_ears(&shell)].concat(), paint(0x2B2D3A, PLASTIC)),
        part([pad, on_ears(&cushion)].concat(), paint(0x4A4D60, SOFT)),
        part(on_ears(&badge), paint(0x55D6E8, METAL)),
    ]
}

fn glasses(skull: &Skull, scale: f32) -> Vec<Part> {
    let lenses = skull.lenses;
    let thick = Vec2::splat(0.0022 * scale);
    let round = lenses.across.cross(Vec3::Y);
    let mirrored = |at: Vec3, side: f32| at * Vec3::new(side, 1.0, 1.0);
    let rim = |side: f32| -> Vec<Triangle> {
        let ring = (0..=40).map(|k| mirrored(lenses.rim(TAU * k as f32 / 40.0), side)).collect::<Vec<_>>();
        tube(&ring, thick, mirrored(round, side))
    };
    let arm = |side: f32| -> Vec<Triangle> {
        let [hinge, temple] = [lenses.rim(0.0).with_y(lenses.temple.y), lenses.temple].map(|at| mirrored(at, side));
        let path: Vec<Vec3> = (0..=8).map(|k| hinge.lerp(temple, k as f32 / 8.0)).collect();
        tube(&path, thick, Vec3::Y)
    };
    let nose: Vec<Vec3> = (0..=8)
        .map(|k| {
            let share = k as f32 / 4.0 - 1.0;
            let end = mirrored(lenses.rim(PI), share.signum());
            lenses.bridge.lerp(end, share * share)
        })
        .collect();
    let frame = [rim(1.0), rim(-1.0), arm(1.0), arm(-1.0), tube(&nose, thick, Vec3::Z)].concat();
    vec![part(frame, paint(0x2A2430, PLASTIC))]
}

fn hat(skull: &Skull, scale: f32) -> Vec<Part> {
    let Crown { centre: middle, top, radii } = skull.crown;
    let half = radii * 1.06 + 0.004 * scale;
    let tall = (top - middle.y) * 1.08 + 0.006 * scale;
    let dome: Vec<(f32, f32)> = (0..=14)
        .map(|k| {
            let way = Vec2::from_angle(PI / 2.0 * k as f32 / 14.0);
            (way.x.max(0.0).powf(0.8), way.y)
        })
        .collect();
    let place = Mat4::from_translation(middle) * Mat4::from_scale(Vec3::new(half.x, tall, half.y));
    let visor: Vec<Vec<Vec3>> = (0..=8)
        .map(|j| {
            let share = j as f32 / 8.0;
            let spot = |k: usize| {
                let way = Vec2::from_angle(PI * (0.12 + 0.76 * k as f32 / 24.0));
                let out = 1.0 + 0.75 * share * ((way.y - 0.36) / 0.64).max(0.0).sqrt();
                Vec3::new(way.x * half.x * (1.0 + 0.04 * share), -share * (0.06 + 0.16 * share + 0.3 * way.x * way.x), way.y * half.y * out)
            };
            (0..=24).map(|k| middle + spot(k)).collect()
        })
        .collect();
    let button = moved(lathe(&[(0.05, 0.99), (0.045, 1.03), (0.0, 1.04)]), place);
    let band = moved(lathe(&[(1.006, -0.02), (1.006, 0.13)]), place);
    vec![
        part(moved(lathe(&dome), place), paint(0x3F6FD9, SOFT)),
        part([sheet(&visor), button, band].concat(), paint(0x27396F, SOFT)),
    ]
}

pub fn build(prop: Prop, skull: &Skull) -> Vec<Part> {
    let scale = 2.0 * skull.half / HUMAN_HEAD;
    match prop {
        Prop::Mug => mug(),
        Prop::Bottle => bottle(),
        Prop::Can => can(),
        Prop::Phone => phone(),
        Prop::ToiletRoll => toilet_roll(),
        Prop::ChipsBag => chips_bag(),
        Prop::Headphones => headphones(skull, scale),
        Prop::Glasses => glasses(skull, scale),
        Prop::Hat => hat(skull, scale),
    }
}

pub fn billboard() -> Part {
    let corner = |k: usize| Vec3::new([-0.5, 0.5, 0.5, -0.5][k], [-0.5, -0.5, 0.5, 0.5][k], 0.0);
    let mut quad = part(vec![[0, 1, 2].map(corner), [0, 2, 3].map(corner)], paint(0xFFFFFF, SOFT));
    for vertex in &mut quad.vertices {
        vertex.uv = [vertex.position[0] + 0.5, 0.5 - vertex.position[1]];
    }
    quad
}

struct Grasp {
    seat: Vec3,
    along: Vec3,
    volar: Vec3,
}

fn grasp(marks: &[Vec3; MARKS], side: usize) -> Grasp {
    let palm = palm_frame(marks);
    let volar = palm.z_axis * [-1.0, 1.0][side];
    let mean = |own: [usize; 4]| own.map(|k| marks[k]).iter().sum::<Vec3>() / 4.0;
    let seat = mean([5, 9, 13, 17]).lerp(marks[0], 0.2);
    Grasp { seat, along: palm.y_axis, volar }
}

fn frame(up: Vec3, ahead: Vec3) -> Quat {
    let up = up.normalize_or(Vec3::Y);
    let ahead = ahead.reject_from_normalized(up).try_normalize().unwrap_or_else(|| up.any_orthonormal_vector());
    Quat::from_mat3(&Mat3::from_cols(up.cross(ahead), up, ahead))
}

fn flat(prop: Prop) -> Option<f32> {
    match prop {
        Prop::Phone => Some(0.004),
        Prop::ChipsBag => Some(0.03),
        _ => None,
    }
}

fn open(prop: Prop) -> f32 {
    match prop {
        Prop::Mug => 0.5,
        Prop::Can => 0.4,
        _ => 0.0,
    }
}

fn grasped(grip: Vec3, up: Vec3, radius: f32, marks: &[Vec3; MARKS], palm: &Palm) -> Vec3 {
    (0..SETTLES).fold(grip, |grip, _| {
        let gap = |mark: usize| {
            let (way, far) = (marks[mark] - grip).reject_from_normalized(up).normalize_and_length();
            if mark % 4 == 1 {
                (way * (far - radius - palm.thick) * PALM_WORTH).extend(PALM_WORTH)
            } else {
                (way * (far - radius - FINGER * palm.scale).max(0.0)).extend(1.0)
            }
        };
        let gaps = (5..MARKS).map(gap).sum::<Vec4>();
        grip + gaps.truncate() / gaps.w
    })
}

fn touching(hold: &Hold) -> f32 {
    hold.near * (1.0 - Vec2::from_array(hold.gap).length() / OFF_THE_LIPS).max(0.0)
}

fn stretch([girth, length]: [f32; 2]) -> Vec3 {
    Vec3::new(girth, length, girth)
}

struct Carried {
    grip: Vec3,
    up: Vec3,
    ahead: Vec3,
    fingers: Vec3,
    tall: f32,
    wide: f32,
    slide: f32,
    scale: Vec3,
}

impl Carried {
    fn new(prop: Prop, hold: &Hold, marks: &[Vec3; MARKS], side: usize, palm: &Palm) -> Self {
        let Grasp { seat, along, volar } = grasp(marks, side);
        let scale = stretch(hold.size) * palm.scale;
        let [wide, tall] = prop.metres();
        let (wide, tall) = (wide * scale.x, tall * scale.y);
        let away = flat(prop).map_or(wide / 2.0, |deep| deep * scale.z) + palm.thick;
        let up = Vec3::from_array(hold.up);
        let ahead = (volar - along * LEANING).reject_from(up).normalize_or(volar);
        let grip = seat + ahead * away;
        let grip = if flat(prop).is_some() { grip } else { grasped(grip, up, wide / 2.0, marks, palm) };
        Self { grip, up, ahead, fingers: along, tall, wide, slide: hold.slide * tall, scale }
    }

    fn calling(self, into: Vec3, behind: Vec3, near: f32) -> Self {
        let along_the_cheek = self.up.with_z(0.0) + behind * MOUTHWARD;
        let up = self.up.lerp(along_the_cheek.reject_from(into).normalize_or(self.up), near).normalize_or(self.up);
        let ahead = self.ahead.lerp(into, near).reject_from(up).normalize_or(self.ahead);
        Self { up, ahead, slide: self.slide * (1.0 - near), ..self }
    }

    fn tipped(self, into: Vec3, tip: f32) -> Self {
        let level = into.reject_from(self.up).normalize_or_zero();
        Self { up: (self.up * (1.0 - tip * tip).sqrt() + level * tip).normalize(), ..self }
    }

    fn rim(&self, prop: Prop, into: Vec3) -> Vec3 {
        into.reject_from(self.up).normalize_or_zero() * self.wide * open(prop)
    }

    fn missing(&self, prop: Prop, contact: Vec3, into: Vec3) -> Vec3 {
        let end = if prop == Prop::Phone {
            self.up * self.tall * EARPIECE + into * 0.004 * self.scale.z
        } else {
            self.up * self.tall / 2.0 + self.rim(prop, into)
        };
        contact - (self.grip + self.up * self.slide + end)
    }

    fn leaning(self, contact: Vec3, end: f32, near: f32) -> Self {
        let way = contact - self.grip;
        let (axis, angle) = Quat::from_rotation_arc(self.up, way.normalize_or(self.up)).to_axis_angle();
        let up = Quat::from_axis_angle(axis, angle.min(MOST_LEAN) * near) * self.up;
        let most = self.tall / 2.0 - GRASPED * self.scale.y;
        let slide = (way.dot(up) - self.tall * end).clamp(-most, most);
        Self { up, slide: self.slide.lerp(slide, near), ..self }
    }

    fn brought(self, prop: Prop, contact: Vec3, into: Vec3, hold: &Hold) -> Self {
        let missing = self.missing(prop, contact, into);
        let aside = self.up.cross(into).normalize_or_zero();
        let room = self.wide * open(prop) * LIPS_ON_RIM;
        let by = missing - aside * missing.dot(aside).clamp(-room, room);
        let past_the_wrist = (by.dot(self.fingers) + GRASPED * self.scale.y).min(0.0);
        let by = by - self.fingers * past_the_wrist;
        let off_the_palm = flat(prop).map_or(0.0, |_| (by.dot(self.ahead) - FINGER * self.scale.y).max(0.0));
        let by = by - self.ahead * off_the_palm;
        let most = FINGER.lerp(MOST_SLIP, touching(hold));
        self.slipped(by * hold.near, most)
    }

    fn slipped(self, by: Vec3, most: f32) -> Self {
        Self { grip: self.grip + by.clamp_length_max(most * self.scale.y), ..self }
    }

    fn place(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(
            self.scale,
            frame(self.up, self.ahead),
            self.grip + self.up * self.slide,
        )
    }
}

pub fn wrapped(hand: &HandPose, side: usize, prop: Prop, hold: &Hold, share: f32) -> HandPose {
    let marks = hand.joints.map(Vec3::from_array);
    let along = [0, 9, 10, 11, 12].map(|mark| marks[mark]);
    let scale = along.windows(2).map(|ends| ends[0].distance(ends[1])).sum::<f32>() / HUMAN_HAND;
    let place = Carried::new(prop, hold, &marks, side, &Palm { scale, thick: HUMAN_PALM_DEPTH * scale }).place();
    let inward = place.inverse();
    let [wide, high] = prop.metres();
    let joints = std::array::from_fn(|mark| {
        let at = inward.transform_point3(marks[mark]);
        if mark < 2 || mark % 4 == 1 || at.y.abs() > high / 2.0 {
            return hand.joints[mark];
        }
        let clear = match flat(prop) {
            Some(deep) if at.x.abs() > wide / 2.0 => at.with_z(at.z.min(deep)),
            Some(deep) if mark < 5 && hold.near < HALFWAY => at.with_z(at.z.max(deep + FINGER)),
            Some(deep) => at.with_z(at.z.min(-deep - FINGER)),
            None => {
                let off = Vec2::new(at.x, at.z);
                let skin = wide / 2.0 + FINGER;
                let far = if mark % 4 == 2 { off.length().max(skin) } else { skin };
                let out = off.normalize_or(Vec2::NEG_Y) * far;
                Vec3::new(out.x, at.y, out.y)
            }
        };
        marks[mark].lerp(place.transform_point3(clear), share).to_array()
    });
    HandPose { joints, ..*hand }
}

pub struct Wearer<'a> {
    pub eyes: &'a Eyes,
    pub arms: &'a [Option<ArmRig>; 2],
    pub view: View<'a>,
    pub skull: &'a Skull,
    pub figure: &'a Figure,
    pub outlines: &'a HashMap<Prop, Vec<Vec3>>,
}

impl Wearer<'_> {
    fn contact(&self, prop: Prop, hold: &Hold, side: usize) -> Option<Vec3> {
        let gap = Vec2::from_array(hold.gap).extend(0.0);
        self.skull.contact(prop, side).map(|at| self.eyes.head_turn(&self.view) * at + gap)
    }

    fn into_head(&self, prop: Prop, side: usize) -> Vec3 {
        self.eyes.head_turn(&self.view) * if prop == Prop::Phone { Vec3::X * [-1.0, 1.0][side] } else { Vec3::NEG_Z }
    }

    fn carried(&self, prop: Prop, hold: &Hold, side: usize) -> Option<Carried> {
        let arm = self.arms[side].as_ref()?;
        let carried = Carried::new(prop, hold, &arm.marks(self.eyes, &self.view), side, &arm.palm);
        let into = self.into_head(prop, side);
        Some(match prop {
            Prop::Phone => carried.calling(into, self.eyes.head_turn(&self.view) * Vec3::NEG_Z, hold.near),
            Prop::Mug | Prop::Can => carried.tipped(into, hold.tip * touching(hold)),
            _ => carried,
        })
    }

    pub fn missing(&self, prop: Prop, hold: &Hold, side: usize) -> Option<Vec3> {
        let contact = self.contact(prop, hold, side)?;
        Some(self.carried(prop, hold, side)?.missing(prop, contact, self.into_head(prop, side)))
    }

    pub fn held(&self, prop: Prop, hold: &Hold, side: usize) -> Option<Mat4> {
        let carried = self.carried(prop, hold, side)?;
        let into = self.into_head(prop, side);
        let brought = match self.contact(prop, hold, side) {
            Some(contact) if prop == Prop::Phone => carried.leaning(contact, EARPIECE, hold.near).brought(prop, contact, into, hold),
            Some(contact) if prop == Prop::Bottle => carried.leaning(contact, SPOUT, hold.near).brought(prop, contact, into, hold),
            Some(contact) => carried.brought(prop, contact, into, hold),
            None => carried,
        };
        let out = self.clearing(prop, brought.place(), Vec3::Z.lerp(-into, hold.near).normalize(), side)?;
        Some(brought.slipped(out, MOST_SLIP).place())
    }

    pub fn outline(&self, prop: Prop, hold: &Hold, side: usize) -> Option<Vec<Vec3>> {
        let place = self.held(prop, hold, side)?;
        let spared = self.contact(prop, hold, side).map(|at| (at, touching(hold) * place.y_axis.length() * prop.metres()[1]));
        let skin = self.outlines[&prop].iter().map(|&at| place.transform_point3(at));
        Some(skin.filter(|point| spared.is_none_or(|(at, room)| point.distance(at) > room)).collect())
    }

    fn clearing(&self, prop: Prop, place: Mat4, from_face: Vec3, side: usize) -> Option<Vec3> {
        let skin: Vec<_> = self.outlines[&prop].iter().map(|&at| place.transform_point3(at)).collect();
        self.cleared(self.arms[side].as_ref()?, &skin, from_face)
    }

    fn cleared(&self, arm: &ArmRig, skin: &[Vec3], from_face: Vec3) -> Option<Vec3> {
        let places = arm.body(self.eyes, self.figure, &self.view)?;
        Some((0..CLEARED).fold(Vec3::ZERO, |by, _| {
            let [head, trunk] = places.map(|(solid, into)| {
                let sunk = skin.iter().map(|&at| into.transform_point3(at + by)).map(|at| (at, solid.depth(at)));
                let (at, deep) = sunk.fold((Vec3::ZERO, 0.0), |most, own| if own.1 > most.1 { own } else { most });
                (into.inverse().transform_vector3(solid.way_out(at)), deep)
            });
            by + from_face * head.1 + trunk.0 * trunk.1
        }))
    }

    fn standing(&self, prop: Prop, at: Vec3, size: [f32; 2]) -> Option<Mat4> {
        let arm = self.arms[0].as_ref()?;
        let head = Mat3::from_quat(self.eyes.head_turn(&self.view));
        let at = self.eyes.lens(&self.view).solid(self.figure.posed(head).at(at));
        let outward = Vec3::new(at.x, 0.0, 1.0).normalize();
        let turn = match prop {
            Prop::Mug => Quat::from_rotation_arc(HANDLE_WAY.extend(0.0).xzy().normalize(), outward),
            _ => Quat::IDENTITY,
        };
        let place = Mat4::from_scale_rotation_translation(stretch(size) * arm.palm.scale, turn, at);
        Some(Mat4::from_translation(self.clearing(prop, place, Vec3::Z, 0)?) * place)
    }

    pub fn beside(&self, prop: Prop, hold: &Hold, side: usize) -> Option<Vec3> {
        let helper = Hold { slide: hold.helper_slide, ..*hold };
        let [place, own] = [self.held(prop, hold, side)?, self.carried(prop, &helper, 1 - side)?.place()];
        Some((place.w_axis - own.w_axis).truncate())
    }

    pub fn place(&self, prop: Prop, spot: Spot, share: f32) -> Option<Mat4> {
        let place = match spot {
            Spot::Head => Mat4::from_quat(self.eyes.head_turn(&self.view)),
            Spot::Hand { side, hold } => self.held(prop, &hold, side)?,
            Spot::Space { at, size } => self.standing(prop, Vec3::from_array(at), size)?,
        };
        Some(self.eyes.to_world(&self.view) * place * Mat4::from_scale(Vec3::splat(share)))
    }

    pub fn place_picture(&self, picture: &Picture, side: usize, share: f32) -> Option<Mat4> {
        let arm = self.arms[side].as_ref()?;
        let (marks, Palm { scale, thick }) = (arm.marks(self.eyes, &self.view), &arm.palm);
        let palm = [0, 5, 9, 17].map(|k| marks[k]).iter().sum::<Vec3>() / 4.0;
        let at = palm + Vec2::from_array(picture.from_palm).extend(0.0) * scale + Vec3::Z * thick;
        let size = Vec3::splat(picture.metres * scale * share);
        Some(self.eyes.to_world(&self.view) * Mat4::from_scale_rotation_translation(size, Quat::IDENTITY, at))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skull::Lenses;

    fn fist(side: usize) -> [Vec3; MARKS] {
        let mirror = Vec3::new([-1.0, 1.0][side], 1.0, 1.0);
        std::array::from_fn(|mark| {
            let (finger, along) = ((mark + 3) / 4, (mark + 3) % 4);
            let bent = Vec2::from_angle(PI / 2.0 - along as f32 * 0.9) * 0.05 * along as f32;
            let at = match mark {
                0 => Vec3::ZERO,
                1..=4 => Vec3::new(0.03 + 0.005 * along as f32, 0.02 + 0.02 * along as f32, 0.02 * along as f32),
                _ => Vec3::new(0.05 - 0.02 * finger as f32, 0.09 + bent.y.max(-0.02), bent.x),
            };
            at * mirror
        })
    }

    #[test]
    fn a_grasped_thing_rests_on_the_palm_on_the_side_the_fingers_close() {
        for side in 0..2 {
            let marks = fist(side);
            for prop in Prop::ALL.into_iter().filter(|prop| !prop.worn()) {
                let hold = Hold { up: palm_frame(&marks).x_axis.to_array(), ..Hold::default() };
                let place = Carried::new(prop, &hold, &marks, side, &Palm { scale: 1.0, thick: HUMAN_PALM_DEPTH }).place();
                let skin = [0, 5, 17].map(|mark| place.inverse().transform_point3(marks[mark]));
                let deepest = build(prop, &SKULL)
                    .iter()
                    .flat_map(|part| part.vertices.iter().map(|v| v.position[2]))
                    .fold(f32::MAX, f32::min);
                let palm = skin.iter().map(|at| at.z).fold(f32::MIN, f32::max);
                assert!(palm < deepest + 0.02, "{prop:?} {side}: the palm at {palm} is inside {deepest}");
                assert!(place.w_axis.z > 0.0, "{prop:?} lies on the back of the hand");
            }
        }
    }

    #[test]
    fn a_round_thing_away_from_open_fingers_settles_between_them_and_the_palm() {
        let palm = Palm { scale: 1.0, thick: HUMAN_PALM_DEPTH };
        let radius = Prop::Bottle.metres()[0] / 2.0;
        let around = |mark: usize| Vec2::from_angle(PI + 0.8 * ((mark + 3) % 4) as f32);
        let far = |mark: usize| radius + if mark % 4 == 1 { palm.thick } else { FINGER };
        let marks = std::array::from_fn(|mark| (around(mark) * far(mark)).extend(0.02 * (mark / 4) as f32).xzy());
        for off in [Vec3::X, Vec3::NEG_X, Vec3::Z] {
            let grip = grasped(off * 0.02, Vec3::Y, radius, &marks, &palm);
            assert!(grip.with_y(0.0).length() < 0.005, "{off} settles at {grip}");
        }
    }

    #[test]
    fn a_mug_leaves_the_fingers_only_to_be_drunk_from() {
        let palm = Palm { scale: 1.0, thick: HUMAN_PALM_DEPTH };
        let slipped = |gap: f32| {
            let hold = Hold { near: 1.0, gap: [gap, 0.0], ..Hold::default() };
            let carried = Carried::new(Prop::Mug, &hold, &fist(0), 0, &palm);
            let own = carried.grip;
            carried.brought(Prop::Mug, own + Vec3::new(0.0, 0.2, 0.0), Vec3::NEG_Z, &hold).grip.distance(own)
        };
        assert!(slipped(0.0) > 0.05 && slipped(1.0) < FINGER * 1.01, "{} {}", slipped(0.0), slipped(1.0));
    }

    #[test]
    fn a_hand_pulled_by_what_is_missing_brings_the_thing_to_the_face() {
        for side in 0..2 {
            let marks = fist(side);
            for (prop, up) in [(Prop::Mug, Vec3::Y), (Prop::Can, Vec3::new(0.5, 0.8, 0.0)), (Prop::Bottle, Vec3::X), (Prop::Phone, Vec3::Y)] {
                let hold = Hold { up: up.normalize().to_array(), near: 1.0, ..Hold::default() };
                let contact = Vec3::new(0.3, 0.4, -0.3);
                let into = Vec3::X * [-1.0, 1.0][side];
                let mut carried = Carried::new(prop, &hold, &marks, side, &Palm { scale: 1.0, thick: HUMAN_PALM_DEPTH });
                for _ in 0..4 {
                    carried.grip += carried.missing(prop, contact, into);
                }
                assert!(carried.missing(prop, contact, into).length() < 1e-3, "{prop:?} {side}");
                let held = Carried { grip: carried.grip + Vec3::new(0.0, 0.02, 0.02), ..carried }.brought(prop, contact, into, &hold);
                let end = held.place().transform_point3(Vec3::Y * prop.metres()[1] / 2.0);
                assert!(prop != Prop::Bottle || end.distance(contact) < 1e-3, "{end}");
            }
        }
    }

    #[test]
    fn a_phone_reaches_from_the_hand_to_the_ear() {
        let hold = Hold { near: 1.0, ..Hold::default() };
        let carried = Carried::new(Prop::Phone, &hold, &fist(1), 1, &Palm { scale: 1.0, thick: HUMAN_PALM_DEPTH });
        let contact = carried.grip + Vec3::new(0.01, 0.07, 0.0);
        let held = carried.leaning(contact, EARPIECE, 1.0);
        assert!(held.missing(Prop::Phone, contact, Vec3::X).length() < 0.01 && held.up.angle_between(Vec3::Y) < MOST_LEAN);
    }

    #[test]
    fn a_phone_at_the_ear_points_to_the_mouth_and_not_into_the_wrist() {
        for side in 0..2 {
            let marks = fist(side);
            let (hold, into) = (Hold { near: 1.0, ..Hold::default() }, Vec3::X * [-1.0, 1.0][side]);
            let carried = Carried::new(Prop::Phone, &hold, &marks, side, &Palm { scale: 1.0, thick: HUMAN_PALM_DEPTH });
            let up = carried.calling(into, Vec3::NEG_Z, 1.0).up;
            assert!(up.y > 0.7 && up.z < -0.4 && up.x.abs() < 1e-3, "{side}: {up}");
        }
    }

    #[test]
    fn a_phone_stays_on_the_palm_of_a_hand_that_cannot_come_to_the_ear() {
        for side in 0..2 {
            let hold = Hold { near: 1.0, ..Hold::default() };
            let into = Vec3::X * [-1.0, 1.0][side];
            let palm = Palm { scale: 1.0, thick: HUMAN_PALM_DEPTH };
            let carried = Carried::new(Prop::Phone, &hold, &fist(side), side, &palm).calling(into, Vec3::NEG_Z, 1.0);
            let own = carried.grip;
            let held = carried.brought(Prop::Phone, own + into * 0.08, into, &hold);
            assert!((held.grip - own).dot(into) < FINGER + 1e-4, "{side}: the phone hangs in the air at {}", held.grip);
        }
    }

    const CROWN: Crown = Crown { centre: Vec3::new(0.0, 0.7, -1.0), top: 1.8, radii: Vec2::new(1.2, 1.4) };
    const LENSES: Lenses = Lenses { middle: Vec3::new(0.52, 0.0, 0.4), radius: 0.44, across: Vec3::X, bridge: Vec3::new(0.0, 0.1, 0.5), temple: Vec3::new(1.2, 0.08, -0.6) };
    const SKULL: Skull = Skull { mouth: Vec3::new(0.0, -1.15, 0.41), cheek: Vec3::new(1.2, -0.3, -0.6), ear: Vec3::new(0.0, -0.3, -1.2), half: 1.2, lenses: LENSES, around: [1.6; ARC], crown: CROWN };

    #[test]
    fn headwear_clears_the_head_of_any_width() {
        for half in [0.9, 1.2, 1.9] {
            let skull = Skull { half, around: [half * 1.2; ARC], ..SKULL };
            let parts = build(Prop::Headphones, &skull);
            let inside = |at: Vec3| (at - skull.ear).truncate().length() < half && at.y > skull.ear.y + 0.8;
            let mut spots = parts.iter().flat_map(|part| &part.vertices).map(|v| Vec3::from_array(v.position));
            assert!(!spots.any(inside), "the band cuts a head of {half}");
        }
    }
}
