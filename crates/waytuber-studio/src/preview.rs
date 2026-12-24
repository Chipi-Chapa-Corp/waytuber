use anyhow::Result;
use pipewire as pw;
use pw::spa;
use spa::pod::Pod;
use spa::pod::serialize::PodSerializer;
use std::cell::Cell;
use std::io::Cursor;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

pub struct PreviewFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub seq: u64,
}

pub struct PreviewReceiver {
    frame: Arc<Mutex<Option<PreviewFrame>>>,
    seq: Arc<AtomicU64>,
    shutdown: Arc<AtomicBool>,
    tx: Option<pw::channel::Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

impl PreviewReceiver {
    pub fn start() -> Self {
        let frame = Arc::new(Mutex::new(None));
        let seq = Arc::new(AtomicU64::new(0));
        let shutdown = Arc::new(AtomicBool::new(false));
        let (tx, rx) = pw::channel::channel::<()>();

        let frame_c = frame.clone();
        let seq_c = seq.clone();
        let shut_c = shutdown.clone();
        let thread = thread::Builder::new()
            .name("waytuber-studio-pw".to_string())
            .spawn(move || {
                pw::init();
                while !shut_c.load(Ordering::Relaxed) {
                    if run_pw_stream(&frame_c, &seq_c, &shut_c).is_err() {
                        thread::sleep(std::time::Duration::from_millis(600));
                    } else {
                        break;
                    }
                }
                drop(rx);
            })
            .ok();

        Self {
            frame,
            seq,
            shutdown,
            tx: Some(tx),
            thread,
        }
    }

    pub fn take_if_newer(&self, last_seq: u64) -> Option<(u32, u32, Vec<u8>, u64)> {
        let cur = self.seq.load(Ordering::Relaxed);
        if cur == 0 || cur == last_seq {
            return None;
        }
        let guard = self.frame.lock().ok()?;
        let f = guard.as_ref()?;
        Some((f.width, f.height, f.rgba.clone(), f.seq))
    }

    pub fn stop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(());
        }
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for PreviewReceiver {
    fn drop(&mut self) {
        self.stop();
    }
}

fn run_pw_stream(
    frame_slot: &Arc<Mutex<Option<PreviewFrame>>>,
    seq: &Arc<AtomicU64>,
    shutdown: &Arc<AtomicBool>,
) -> Result<()> {
    let mainloop = pw::main_loop::MainLoopRc::new(None)?;
    let context = pw::context::ContextBox::new(mainloop.loop_(), None)?;
    let core = context.connect(None)?;

    let target_serial = Rc::new(std::cell::RefCell::new(None::<String>));
    let target_cb = target_serial.clone();
    let registry = core.get_registry()?;
    let _reg_listener = registry
        .add_listener_local()
        .global(move |global| {
            if global.type_ != pw::types::ObjectType::Node {
                return;
            }
            if let Some(props) = global.props {
                if props.get("node.name") == Some("waytuber-camera") {
                    let s = props
                        .get("object.serial")
                        .map(String::from)
                        .unwrap_or_else(|| global.id.to_string());
                    *target_cb.borrow_mut() = Some(s);
                }
            }
        })
        .register();

    let done = Rc::new(Cell::new(false));
    let done_cb = done.clone();
    let pending = core.sync(0)?;
    let _core_listener = core
        .add_listener_local()
        .done(move |_, s| {
            if s == pending {
                done_cb.set(true);
            }
        })
        .register();
    while !done.get() && !shutdown.load(Ordering::Relaxed) {
        mainloop
            .loop_()
            .iterate(pw::loop_::Timeout::Finite(std::time::Duration::from_millis(20)));
    }
    if shutdown.load(Ordering::Relaxed) {
        return Ok(());
    }

    let Some(target) = target_serial.borrow().clone() else {
        anyhow::bail!("waytuber-camera node not found yet");
    };

    let props = pw::properties::properties! {
        *pw::keys::MEDIA_TYPE => "Video",
        *pw::keys::MEDIA_CATEGORY => "Capture",
        *pw::keys::MEDIA_ROLE => "Camera",
        *pw::keys::NODE_NAME => "waytuber-studio-preview",
        *pw::keys::APP_NAME => "Waytuber Studio",
        "target.object" => target,
    };

    let stream = pw::stream::StreamBox::new(&core, "waytuber-studio-preview", props)?;
    let width_cell = Rc::new(Cell::new(1280u32));
    let height_cell = Rc::new(Cell::new(720u32));
    let format_cell = Rc::new(Cell::new(spa::param::video::VideoFormat::BGRA));
    let w_cb = width_cell.clone();
    let h_cb = height_cell.clone();
    let f_cb = format_cell.clone();
    let slot_cb = frame_slot.clone();
    let seq_cb = seq.clone();

    let _listener = stream
        .add_local_listener_with_user_data(())
        .param_changed(move |stream, _, id, param| {
            if id != spa::param::ParamType::Format.as_raw() {
                return;
            }
            if let Some(param) = param {
                let mut info = spa::param::video::VideoInfoRaw::new();
                if info.parse(param).is_ok() {
                    let s = info.size();
                    if s.width > 0 && s.height > 0 {
                        w_cb.set(s.width);
                        h_cb.set(s.height);
                    }
                    f_cb.set(info.format());
                    let buf_pod = build_buffers_pod();
                    let mut params = [Pod::from_bytes(&buf_pod).expect("valid buffers pod")];
                    let _ = stream.update_params(&mut params);
                }
            }
        })
        .process(move |stream, _| {
            let Some(mut buffer) = stream.dequeue_buffer() else {
                return;
            };
            let datas = buffer.datas_mut();
            if datas.is_empty() {
                return;
            }
            let Some(raw) = datas[0].data() else {
                return;
            };
            let w = width_cell.get() as usize;
            let h = height_cell.get() as usize;
            if w == 0 || h == 0 {
                return;
            }
            let fmt = format_cell.get();
            if let Some(rgba) = convert_to_rgba(raw, w, h, fmt) {
                let next_seq = seq_cb.fetch_add(1, Ordering::Relaxed) + 1;
                if let Ok(mut guard) = slot_cb.try_lock() {
                    *guard = Some(PreviewFrame {
                        width: w as u32,
                        height: h as u32,
                        rgba,
                        seq: next_seq,
                    });
                }
            }
        })
        .register()?;

    let obj = spa::pod::object!(
        spa::utils::SpaTypes::ObjectParamFormat,
        spa::param::ParamType::EnumFormat,
        spa::pod::property!(
            spa::param::format::FormatProperties::MediaType,
            Id,
            spa::param::format::MediaType::Video
        ),
        spa::pod::property!(
            spa::param::format::FormatProperties::MediaSubtype,
            Id,
            spa::param::format::MediaSubtype::Raw
        ),
        spa::pod::property!(
            spa::param::format::FormatProperties::VideoFormat,
            Choice,
            Enum,
            Id,
            spa::param::video::VideoFormat::BGRA,
            spa::param::video::VideoFormat::BGRA,
            spa::param::video::VideoFormat::BGRx,
            spa::param::video::VideoFormat::RGBA,
            spa::param::video::VideoFormat::RGBx,
            spa::param::video::VideoFormat::YUY2
        )
    );
    let pod_bytes = PodSerializer::serialize(Cursor::new(Vec::new()), &spa::pod::Value::Object(obj))
        .expect("serializing preview format pod")
        .0
        .into_inner();
    let mut params = [Pod::from_bytes(&pod_bytes).expect("valid preview format pod")];

    stream.connect(
        spa::utils::Direction::Input,
        None,
        pw::stream::StreamFlags::AUTOCONNECT | pw::stream::StreamFlags::MAP_BUFFERS,
        &mut params,
    )?;

    while !shutdown.load(Ordering::Relaxed) {
        mainloop
            .loop_()
            .iterate(pw::loop_::Timeout::Finite(std::time::Duration::from_millis(30)));
    }
    Ok(())
}

fn convert_to_rgba(
    raw: &[u8],
    w: usize,
    h: usize,
    fmt: spa::param::video::VideoFormat,
) -> Option<Vec<u8>> {
    let px = w * h;
    match fmt {
        spa::param::video::VideoFormat::RGBA | spa::param::video::VideoFormat::RGBx => {
            if raw.len() < px * 4 {
                return None;
            }
            let mut out = raw[..px * 4].to_vec();
            for p in out.chunks_exact_mut(4) {
                p[3] = 255;
            }
            Some(out)
        }
        spa::param::video::VideoFormat::BGRA | spa::param::video::VideoFormat::BGRx => {
            if raw.len() < px * 4 {
                return None;
            }
            let mut out = vec![0u8; px * 4];
            for (src, dst) in raw[..px * 4].chunks_exact(4).zip(out.chunks_exact_mut(4)) {
                dst[0] = src[2];
                dst[1] = src[1];
                dst[2] = src[0];
                dst[3] = 255;
            }
            Some(out)
        }
        spa::param::video::VideoFormat::YUY2 => {
            if raw.len() < px * 2 {
                return None;
            }
            let mut out = Vec::with_capacity(px * 4);
            for pair in raw[..px * 2].chunks_exact(4) {
                let y0 = (pair[0] as i32 - 16).max(0);
                let u = pair[1] as i32 - 128;
                let y1 = (pair[2] as i32 - 16).max(0);
                let v = pair[3] as i32 - 128;
                for y in [y0, y1] {
                    let r = ((298 * y + 409 * v + 128) >> 8).clamp(0, 255) as u8;
                    let g = ((298 * y - 100 * u - 208 * v + 128) >> 8).clamp(0, 255) as u8;
                    let b = ((298 * y + 516 * u + 128) >> 8).clamp(0, 255) as u8;
                    out.extend_from_slice(&[r, g, b, 255]);
                }
            }
            Some(out)
        }
        _ => None,
    }
}

fn build_buffers_pod() -> Vec<u8> {
    let data_types = (1 << spa::buffer::DataType::MemPtr.as_raw())
        | (1 << spa::buffer::DataType::MemFd.as_raw())
        | (1 << spa::buffer::DataType::DmaBuf.as_raw());
    let obj = spa::pod::Object {
        type_: spa::utils::SpaTypes::ObjectParamBuffers.as_raw(),
        id: spa::param::ParamType::Buffers.as_raw(),
        properties: vec![
            spa::pod::Property {
                key: spa::sys::SPA_PARAM_BUFFERS_buffers,
                flags: spa::pod::PropertyFlags::empty(),
                value: spa::pod::Value::Choice(spa::pod::ChoiceValue::Int(spa::utils::Choice(
                    spa::utils::ChoiceFlags::empty(),
                    spa::utils::ChoiceEnum::Range {
                        default: 4,
                        min: 2,
                        max: 8,
                    },
                ))),
            },
            spa::pod::Property {
                key: spa::sys::SPA_PARAM_BUFFERS_dataType,
                flags: spa::pod::PropertyFlags::empty(),
                value: spa::pod::Value::Int(data_types),
            },
        ],
    };
    PodSerializer::serialize(Cursor::new(Vec::new()), &spa::pod::Value::Object(obj))
        .expect("serializing buffers pod")
        .0
        .into_inner()
}
