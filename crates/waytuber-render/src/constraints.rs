use crate::vrm::NodeRest;
use glam::{Mat4, Quat, Vec3};
use std::collections::HashSet;

enum Way {
    Roll(Vec3),
    Aim(Vec3),
    Copy,
}

pub struct Constraint {
    pub node: usize,
    source: usize,
    weight: f32,
    way: Way,
}

impl Constraint {
    fn parse(node: usize, json: &serde_json::Value) -> Option<Self> {
        let axis = |name: &str| match name.chars().last()? {
            'X' => Some(Vec3::X),
            'Y' => Some(Vec3::Y),
            'Z' => Some(Vec3::Z),
            _ => None,
        };
        let (way, rule) = if let Some(rule) = json.get("roll") {
            (Way::Roll(axis(rule["rollAxis"].as_str()?)?), rule)
        } else if let Some(rule) = json.get("aim") {
            let name = rule["aimAxis"].as_str()?;
            let sign = if name.starts_with("Negative") { -1.0 } else { 1.0 };
            (Way::Aim(axis(name)? * sign), rule)
        } else {
            (Way::Copy, json.get("rotation")?)
        };
        Some(Self {
            node,
            source: rule["source"].as_u64()? as usize,
            weight: rule.get("weight").and_then(|w| w.as_f64()).unwrap_or(1.0) as f32,
            way,
        })
    }

    pub fn leader(&self, nodes: &[NodeRest]) -> Option<usize> {
        match self.way {
            Way::Aim(_) => nodes[self.source].parent,
            Way::Roll(_) | Way::Copy => Some(self.source),
        }
    }

    pub fn turn(&self, nodes: &[NodeRest], local: &[Mat4], world: &[Mat4]) -> Quat {
        let turn = |mat: Mat4| mat.to_scale_rotation_translation().1;
        let (rest, source_rest) = (nodes[self.node].rotation, nodes[self.source].rotation);
        let source = turn(local[self.source]);
        let wanted = match self.way {
            Way::Copy => rest * source_rest.conjugate() * source,
            Way::Roll(axis) => {
                let moved = rest.conjugate() * source * source_rest.conjugate() * rest;
                rest * Quat::from_rotation_arc(axis, moved * axis).conjugate() * moved
            }
            Way::Aim(axis) => {
                let above = nodes[self.node].parent.map_or(Quat::IDENTITY, |parent| turn(world[parent]));
                let gap = (world[self.source].w_axis - world[self.node].w_axis).truncate();
                let ahead = (above * rest * axis).normalize();
                let swing = Quat::from_rotation_arc(ahead, gap.normalize());
                above.conjugate() * swing * above * rest
            }
        };
        rest.slerp(wanted.normalize(), self.weight)
    }
}

pub fn parse_constraints(json: &serde_json::Value, nodes: &[NodeRest]) -> Vec<Constraint> {
    let mut waiting: Vec<Constraint> = json["nodes"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
        .filter_map(|(node, json)| {
            Constraint::parse(node, json.pointer("/extensions/VRMC_node_constraint/constraint")?)
        })
        .collect();
    let mut ordered = Vec::with_capacity(waiting.len());
    while !waiting.is_empty() {
        let held: HashSet<usize> = waiting.iter().map(|constraint| constraint.node).collect();
        let free = |constraint: &Constraint| {
            std::iter::successors(Some(constraint.source), |&node| nodes[node].parent)
                .all(|node| !held.contains(&node))
        };
        let (ready, blocked): (Vec<_>, Vec<_>) = waiting.into_iter().partition(free);
        if ready.is_empty() {
            tracing::warn!("ignoring {} node constraints that depend on each other", blocked.len());
            break;
        }
        ordered.extend(ready);
        waiting = blocked;
    }
    ordered
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn rig(constraint: serde_json::Value) -> (Vec<NodeRest>, Vec<Constraint>) {
        let node = |translation, rotation| NodeRest {
            parent: None,
            children: Vec::new(),
            translation,
            rotation,
            scale: Vec3::ONE,
        };
        let nodes = vec![
            node(Vec3::ZERO, Quat::from_rotation_y(0.7)),
            node(Vec3::X, Quat::from_rotation_z(0.4)),
        ];
        let json = json!({"nodes": [{}, {"extensions": {"VRMC_node_constraint": {"constraint": constraint}}}]});
        let constraints = parse_constraints(&json, &nodes);
        (nodes, constraints)
    }

    fn turned(constraint: serde_json::Value, source: Mat4) -> Quat {
        let (nodes, constraints) = rig(constraint);
        let mats = [source, Mat4::from_rotation_translation(nodes[1].rotation, nodes[1].translation)];
        nodes[1].rotation.conjugate() * constraints[0].turn(&nodes, &mats, &mats)
    }

    #[test]
    fn a_twist_bone_takes_half_of_the_twist_and_none_of_the_swing() {
        let roll = json!({"roll": {"source": 0, "rollAxis": "X", "weight": 0.5}});
        let axis = Quat::from_rotation_z(0.4) * Vec3::X;
        let twist = Quat::from_axis_angle(axis, 1.0) * Quat::from_rotation_y(0.7);
        let turn = turned(roll.clone(), Mat4::from_quat(twist));
        assert!(turn.angle_between(Quat::from_rotation_x(0.5)) < 1e-3, "{turn}");
        let swing = Quat::from_axis_angle(axis.any_orthonormal_vector(), 1.0) * Quat::from_rotation_y(0.7);
        assert!(turned(roll, Mat4::from_quat(swing)).angle_between(Quat::IDENTITY) < 1e-3);
    }

    #[test]
    fn an_aiming_bone_points_at_its_source() {
        let aim = json!({"aim": {"source": 0, "aimAxis": "NegativeY"}});
        let turn = turned(aim, Mat4::from_translation(Vec3::new(1.0, 2.0, 0.0)));
        let ahead = Quat::from_rotation_z(0.4) * turn * Vec3::NEG_Y;
        assert!(ahead.distance(Vec3::Y) < 1e-3, "{ahead}");
    }

    #[test]
    fn a_copying_bone_repeats_the_local_turn() {
        let copy = json!({"rotation": {"source": 0, "weight": 1}});
        let local = Quat::from_rotation_x(0.6);
        let turn = turned(copy, Mat4::from_quat(Quat::from_rotation_y(0.7) * local));
        assert!(turn.angle_between(local) < 1e-3, "{turn}");
    }
}
