use rustix::ioctl::{Updater, ioctl, opcode};
use std::{
    fs::{read_dir, read_link, read_to_string},
    os::fd::BorrowedFd,
    path::Path,
    sync::mpsc::{Receiver, RecvTimeoutError},
    time::Duration,
};

const LOOKING: Duration = Duration::from_secs(1);
const PATIENCE: Duration = Duration::from_secs(60);
const BREATHER: Duration = Duration::from_millis(30);
const LITTLE: u64 = 16 << 20;
const PORTION: u64 = 64 << 20;
const RESERVE: u64 = 512 << 20;
const UNUSED_IN_A_ROW: u32 = 256;
const ON_THE_CARD: u64 = 4;
const TELL_ORIGIN: u32 = 0;
const PLACE: u32 = 1;

#[repr(C)]
struct Request {
    handle: u32,
    what: u32,
    value: u64,
}

#[repr(C)]
#[derive(Default)]
struct Origin {
    size: u64,
    alignment: u64,
    places: u64,
    flags: u64,
}

struct Client<'a> {
    card: BorrowedFd<'a>,
    outside: u64,
    free: u64,
}

pub fn watch(over: Receiver<()>) {
    let mut pause = LOOKING;
    while over.recv_timeout(pause) == Err(RecvTimeoutError::Timeout) {
        let mut next = LOOKING;
        for client in clients().filter(|client| client.outside > LITTLE && client.free > client.outside + RESERVE) {
            tracing::debug!(megabytes = client.outside >> 20, "other programs pushed us out of graphics memory; coming home");
            client.come_home();
            next = (pause * 2).min(PATIENCE);
        }
        pause = next;
    }
}

fn clients() -> impl Iterator<Item = Client<'static>> {
    let handles = read_dir("/proc/self/fd").into_iter().flatten().flatten();
    handles.filter_map(|entry| {
        let card = read_link(entry.path()).ok()?;
        let name = entry.file_name().into_string().ok()?;
        card.starts_with("/dev/dri").then_some(())?;
        let told = read_to_string(Path::new("/proc/self/fdinfo").join(&name)).ok()?;
        let device = Path::new("/sys/bus/pci/devices").join(field(&told, "drm-pdev:")?);
        let kilobytes = |name: &str| -> Option<u64> { field(&told, name)?.parse().ok() };
        let memory = |what: &str| -> Option<u64> { read_to_string(device.join(what)).ok()?.trim().parse().ok() };
        Some(Client {
            outside: kilobytes("amd-requested-vram:")?.saturating_sub(kilobytes("drm-memory-vram:")?) << 10,
            free: memory("mem_info_vram_total")?.saturating_sub(memory("mem_info_vram_used")?),
            card: unsafe { BorrowedFd::borrow_raw(name.parse().ok()?) },
        })
    })
}

fn field<'a>(told: &'a str, name: &str) -> Option<&'a str> {
    told.lines().find_map(|line| line.strip_prefix(name))?.split_whitespace().next()
}

impl Client<'_> {
    fn come_home(&self) {
        let (mut unused, mut moving) = (0, 0);
        for handle in 1.. {
            let mut origin = Origin::default();
            if !self.ask(Request { handle, what: TELL_ORIGIN, value: (&raw mut origin).addr() as u64 }) {
                unused += 1;
                if unused == UNUSED_IN_A_ROW {
                    return;
                }
                continue;
            }
            unused = 0;
            if origin.places & ON_THE_CARD != 0 && self.ask(Request { handle, what: PLACE, value: origin.places }) {
                moving += origin.size;
            }
            if moving > PORTION {
                moving = 0;
                std::thread::sleep(BREATHER);
            }
        }
    }

    fn ask(&self, mut request: Request) -> bool {
        const MEMORY_REQUEST: rustix::ioctl::Opcode = opcode::read_write::<Request>(b'd', 0x50);
        unsafe { ioctl(self.card, Updater::<MEMORY_REQUEST, Request>::new(&mut request)) }.is_ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_is_read_from_what_the_kernel_tells() {
        let told = "drm-driver:\tamdgpu\ndrm-pdev:\t0000:03:00.0\ndrm-memory-vram:\t307140 KiB\namd-requested-vram:\t1671460 KiB\n";
        assert_eq!(field(told, "amd-requested-vram:"), Some("1671460"));
        assert_eq!(field(told, "drm-memory-vram:"), Some("307140"));
        assert_eq!(field(told, "drm-pdev:"), Some("0000:03:00.0"));
        assert_eq!(field("drm-driver:\ti915\n", "amd-requested-vram:"), None);
    }
}
