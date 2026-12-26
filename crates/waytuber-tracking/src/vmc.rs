use anyhow::Result;
use glam::{EulerRot, Quat};
use rosc::{OscMessage, OscPacket, OscType};
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::net::UdpSocket;
use tokio::task::JoinHandle;

#[derive(Debug, Default, Clone)]
pub struct VmcSnapshot {
    pub head_yaw: f32,
    pub head_pitch: f32,
    pub head_roll: f32,
    pub bone_rotations: BTreeMap<String, [f32; 4]>,
    pub blendshapes: BTreeMap<String, f32>,
    pub last_packet: Option<Instant>,
    pub packets_received: u64,
}

#[derive(Default)]
struct VmcInner {
    snapshot: VmcSnapshot,
    staging_blends: BTreeMap<String, f32>,
    listening: bool,
}

#[derive(Clone, Default)]
pub struct VmcState {
    inner: Arc<Mutex<VmcInner>>,
}

impl VmcState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn snapshot(&self) -> VmcSnapshot {
        self.inner
            .lock()
            .map(|g| g.snapshot.clone())
            .unwrap_or_default()
    }

    pub fn is_listening(&self) -> bool {
        self.inner.lock().map(|g| g.listening).unwrap_or(false)
    }

    pub fn apply_packet(&self, packet: &OscPacket) {
        match packet {
            OscPacket::Message(msg) => self.apply_message(msg),
            OscPacket::Bundle(bundle) => {
                for p in &bundle.content {
                    self.apply_packet(p);
                }
            }
        }
    }

    fn apply_message(&self, msg: &OscMessage) {
        let Ok(mut guard) = self.inner.lock() else {
            return;
        };
        guard.snapshot.last_packet = Some(Instant::now());
        guard.snapshot.packets_received += 1;

        match msg.addr.as_str() {
            "/VMC/Ext/Bone/Pos" => {
                if msg.args.len() >= 8 {
                    if let OscType::String(bone) = &msg.args[0] {
                        let qx = osc_f32(&msg.args[4]);
                        let qy = osc_f32(&msg.args[5]);
                        let qz = osc_f32(&msg.args[6]);
                        let qw = osc_f32(&msg.args[7]);
                        let raw_q = Quat::from_xyzw(qx, qy, qz, qw);
                        let q = if raw_q.length_squared() > 1e-8 {
                            raw_q.normalize()
                        } else {
                            Quat::IDENTITY
                        };
                        if bone.eq_ignore_ascii_case("Head") {
                            let (yaw, pitch, roll) = q.to_euler(EulerRot::YXZ);
                            guard.snapshot.head_yaw = yaw;
                            guard.snapshot.head_pitch = pitch;
                            guard.snapshot.head_roll = roll;
                        } else {
                            let camel = vmc_bone_to_vrm_name(bone);
                            guard
                                .snapshot
                                .bone_rotations
                                .insert(camel, [q.x, q.y, q.z, q.w]);
                        }
                    }
                }
            }
            "/VMC/Ext/Blend/Val" => {
                if msg.args.len() >= 2 {
                    if let OscType::String(name) = &msg.args[0] {
                        let val = osc_f32(&msg.args[1]).clamp(0.0, 1.0);
                        guard
                            .staging_blends
                            .insert(name.to_ascii_lowercase(), val);
                    }
                }
            }
            "/VMC/Ext/Blend/Apply" => {
                let staged = std::mem::take(&mut guard.staging_blends);
                for (k, v) in staged {
                    guard.snapshot.blendshapes.insert(k, v);
                }
            }
            _ => {}
        }
    }
}

fn vmc_bone_to_vrm_name(raw: &str) -> String {
    let mut chars = raw.chars();
    match chars.next() {
        Some(first) => first.to_ascii_lowercase().to_string() + chars.as_str(),
        None => String::new(),
    }
}

fn osc_f32(arg: &OscType) -> f32 {
    let value = match arg {
        OscType::Float(v) => *v,
        OscType::Double(v) => *v as f32,
        OscType::Int(v) => *v as f32,
        _ => 0.0,
    };
    if value.is_finite() { value } else { 0.0 }
}

pub struct VmcReceiver {
    task: JoinHandle<()>,
    state: VmcState,
    port: u16,
}

impl VmcReceiver {
    pub async fn spawn(port: u16, state: VmcState) -> Result<Self> {
        let addr: SocketAddr = ([0, 0, 0, 0], port).into();
        let socket = UdpSocket::bind(addr).await?;
        if let Ok(mut g) = state.inner.lock() {
            g.listening = true;
        }
        let st = state.clone();
        let task = tokio::spawn(async move {
            let mut buf = [0u8; 4096];
            loop {
                match socket.recv_from(&mut buf).await {
                    Ok((len, _)) => {
                        if let Ok((_, packet)) = rosc::decoder::decode_udp(&buf[..len]) {
                            st.apply_packet(&packet);
                        }
                    }
                    Err(err) => {
                        tracing::warn!("VMC UDP receive error: {err}");
                        break;
                    }
                }
            }
            if let Ok(mut g) = st.inner.lock() {
                g.listening = false;
            }
        });
        Ok(Self { task, state, port })
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn state(&self) -> &VmcState {
        &self.state
    }

    pub fn stop(self) {
        self.task.abort();
        if let Ok(mut g) = self.state.inner.lock() {
            g.listening = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_vmc_bone_and_blendshapes() {
        let state = VmcState::new();
        let q = Quat::from_euler(EulerRot::YXZ, 0.25, -0.1, 0.05);
        state.apply_packet(&OscPacket::Message(OscMessage {
            addr: "/VMC/Ext/Bone/Pos".into(),
            args: vec![
                OscType::String("Head".into()),
                OscType::Float(0.0),
                OscType::Float(0.0),
                OscType::Float(0.0),
                OscType::Float(q.x),
                OscType::Float(q.y),
                OscType::Float(q.z),
                OscType::Float(q.w),
            ],
        }));
        state.apply_packet(&OscPacket::Message(OscMessage {
            addr: "/VMC/Ext/Blend/Val".into(),
            args: vec![OscType::String("Joy".into()), OscType::Float(0.8)],
        }));
        state.apply_packet(&OscPacket::Message(OscMessage {
            addr: "/VMC/Ext/Blend/Apply".into(),
            args: vec![],
        }));

        let snap = state.snapshot();
        assert!((snap.head_yaw - 0.25).abs() < 0.01);
        assert!((snap.head_pitch + 0.1).abs() < 0.01);
        assert_eq!(snap.blendshapes.get("joy").copied(), Some(0.8));
        assert_eq!(snap.packets_received, 3);
    }

    #[test]
    fn numbers_out_of_range_from_a_foreign_app_are_not_taken_over() {
        let state = VmcState::new();
        let say = |addr: &str, name: &str, numbers: usize| {
            let numbers = std::iter::repeat_n(OscType::Float(f32::NAN), numbers);
            let args = std::iter::once(OscType::String(name.into())).chain(numbers).collect();
            state.apply_packet(&OscPacket::Message(OscMessage { addr: addr.into(), args }));
        };
        say("/VMC/Ext/Bone/Pos", "Head", 7);
        say("/VMC/Ext/Bone/Pos", "Spine", 7);
        say("/VMC/Ext/Blend/Val", "Joy", 1);
        say("/VMC/Ext/Blend/Apply", "", 0);
        let seen = state.snapshot();
        assert_eq!([seen.head_yaw, seen.head_pitch, seen.head_roll], [0.0; 3]);
        assert_eq!(seen.bone_rotations["spine"], [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(seen.blendshapes["joy"], 0.0);
    }
}
