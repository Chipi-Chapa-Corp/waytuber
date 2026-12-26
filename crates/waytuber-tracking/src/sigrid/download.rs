use anyhow::{Result, ensure};
use std::{
    ffi::{c_char, c_void},
    ptr::{null, null_mut},
    sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    },
    thread,
    time::Duration,
};

type Handle = *mut c_void;

const DEFAULT_CONTEXT: i32 = 0;
const FOR_READING: u64 = 1;
const FOR_COPIES: u64 = 8;
const AS_SOON_AS_KNOWN: u32 = 3;
const SUCCESS: u32 = 1;
const ON_ITS_WAY: u32 = 0;
const GLANCING: Duration = Duration::from_micros(300);

#[repr(C)]
struct Text {
    letters: *const c_char,
    length: usize,
}

#[repr(C)]
struct BufferDescriptor {
    next: *const c_void,
    label: Text,
    usage: u64,
    size: u64,
    mapped: u32,
}

#[repr(C)]
struct WhenMapped {
    next: *const c_void,
    mode: u32,
    call: extern "C" fn(u32, Text, *mut c_void, *mut c_void),
    first: *mut c_void,
    second: *mut c_void,
}

unsafe extern "C" {
    #[link_name = "_ZN11onnxruntime6webgpu9GetDeviceEi"]
    fn device_of(context: i32) -> Handle;
    fn wgpuDeviceGetQueue(device: Handle) -> Handle;
    fn wgpuDeviceCreateBuffer(device: Handle, descriptor: *const BufferDescriptor) -> Handle;
    fn wgpuDeviceCreateCommandEncoder(device: Handle, descriptor: *const c_void) -> Handle;
    fn wgpuDeviceTick(device: Handle) -> u32;
    fn wgpuCommandEncoderCopyBufferToBuffer(encoder: Handle, from: Handle, start: u64, to: Handle, at: u64, size: u64);
    fn wgpuCommandEncoderFinish(encoder: Handle, descriptor: *const c_void) -> Handle;
    fn wgpuCommandEncoderRelease(encoder: Handle);
    fn wgpuCommandBufferRelease(commands: Handle);
    fn wgpuQueueSubmit(queue: Handle, count: usize, commands: *const Handle);
    fn wgpuQueueRelease(queue: Handle);
    fn wgpuBufferMapAsync(buffer: Handle, mode: u64, offset: usize, size: usize, then: WhenMapped) -> u64;
    fn wgpuBufferReadMappedRange(buffer: Handle, offset: usize, data: *mut c_void, size: usize) -> u32;
    fn wgpuBufferUnmap(buffer: Handle);
    fn wgpuBufferRelease(buffer: Handle);
}

extern "C" fn note(status: u32, _: Text, state: *mut c_void, _: *mut c_void) {
    unsafe { Arc::from_raw(state.cast::<AtomicU32>()) }.store(status, Ordering::Release);
}

pub struct Download {
    device: Handle,
    queue: Handle,
    landing: Handle,
    state: Arc<AtomicU32>,
    numbers: usize,
}

unsafe impl Send for Download {}

impl Download {
    pub fn of(numbers: usize) -> Self {
        let descriptor = BufferDescriptor {
            next: null(),
            label: Text { letters: null(), length: 0 },
            usage: FOR_READING | FOR_COPIES,
            size: (size_of::<f32>() * numbers) as u64,
            mapped: 0,
        };
        unsafe {
            let device = device_of(DEFAULT_CONTEXT);
            Self {
                device,
                queue: wgpuDeviceGetQueue(device),
                landing: wgpuDeviceCreateBuffer(device, &descriptor),
                state: Arc::new(AtomicU32::new(ON_ITS_WAY)),
                numbers,
            }
        }
    }

    pub fn start(&mut self, graphics: *const c_void) {
        self.state.store(ON_ITS_WAY, Ordering::Release);
        let size = size_of::<f32>() * self.numbers;
        let then = WhenMapped {
            next: null(),
            mode: AS_SOON_AS_KNOWN,
            call: note,
            first: Arc::into_raw(self.state.clone()).cast_mut().cast(),
            second: null_mut(),
        };
        unsafe {
            let encoder = wgpuDeviceCreateCommandEncoder(self.device, null());
            wgpuCommandEncoderCopyBufferToBuffer(encoder, graphics.cast_mut(), 0, self.landing, 0, size as u64);
            let commands = wgpuCommandEncoderFinish(encoder, null());
            wgpuQueueSubmit(self.queue, 1, &commands);
            wgpuCommandBufferRelease(commands);
            wgpuCommandEncoderRelease(encoder);
            wgpuBufferMapAsync(self.landing, FOR_READING, 0, size, then);
        }
    }

    pub fn finish(&mut self) -> Result<Vec<f32>> {
        while self.state.load(Ordering::Acquire) == ON_ITS_WAY {
            thread::sleep(GLANCING);
            unsafe { wgpuDeviceTick(self.device) };
        }
        let status = self.state.load(Ordering::Acquire);
        ensure!(status == SUCCESS, "the graphics card lost a result (status {status})");
        let mut found = vec![0.0f32; self.numbers];
        let size = size_of_val(&found[..]);
        let read = unsafe { wgpuBufferReadMappedRange(self.landing, 0, found.as_mut_ptr().cast(), size) };
        unsafe { wgpuBufferUnmap(self.landing) };
        ensure!(read == SUCCESS, "a result cannot be read (status {read})");
        Ok(found)
    }
}

impl Drop for Download {
    fn drop(&mut self) {
        unsafe {
            wgpuBufferRelease(self.landing);
            wgpuQueueRelease(self.queue);
        }
    }
}
