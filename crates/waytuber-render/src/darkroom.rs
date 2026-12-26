use crate::FrameBuffer;
use anyhow::{Context, Result};
use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, channel};
use std::time::Instant;

const FRAMES_IN_FLIGHT: usize = 4;
const CALM: usize = 90;

struct Shot {
    pixels: wgpu::Buffer,
    filmed: Option<Instant>,
    submitted: Option<wgpu::SubmissionIndex>,
    news: Receiver<std::result::Result<(), wgpu::BufferAsyncError>>,
    developed: bool,
}

impl Shot {
    fn await_until(&mut self, device: &wgpu::Device, until: Option<Instant>) -> Result<bool> {
        let timeout = until.map(|until| until.saturating_duration_since(Instant::now()));
        match device.poll(wgpu::PollType::Wait { submission_index: self.submitted.clone(), timeout }) {
            Ok(_) | Err(wgpu::PollError::Timeout) => {}
            Err(err) => return Err(err).context("waiting for the graphics card"),
        }
        if let Ok(news) = self.news.try_recv() {
            news.context("mapping the frame")?;
            self.developed = true;
        }
        Ok(self.developed)
    }
}

pub struct Darkroom {
    width: u32,
    height: u32,
    padded_bytes_per_row: u32,
    shots: VecDeque<Shot>,
    spare: Vec<wgpu::Buffer>,
    in_time: usize,
}

impl Darkroom {
    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let padded_bytes_per_row = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let readback = |_| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("waytuber-readback"),
                size: u64::from(padded_bytes_per_row * height),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        };
        let spare = (0..FRAMES_IN_FLIGHT).map(readback).collect();
        Self { width, height, padded_bytes_per_row, shots: VecDeque::new(), spare, in_time: 0 }
    }

    pub fn shoot(
        &mut self,
        queue: &wgpu::Queue,
        mut encoder: wgpu::CommandEncoder,
        picture: &wgpu::Texture,
        filmed: Option<Instant>,
    ) -> Result<()> {
        let pixels = self.spare.pop().context("every readback buffer is in use")?;
        encoder.copy_texture_to_buffer(
            picture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &pixels,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_bytes_per_row),
                    rows_per_image: Some(self.height),
                },
            },
            picture.size(),
        );
        let submitted = queue.submit(Some(encoder.finish()));
        let (tell, news) = channel();
        pixels.map_async(wgpu::MapMode::Read, .., move |result| {
            let _ = tell.send(result);
        });
        self.shots.push_back(Shot { pixels, filmed, submitted, news, developed: false });
        Ok(())
    }

    pub fn develop(&mut self, device: &wgpu::Device, until: Instant, out: &mut FrameBuffer) -> Result<bool> {
        let until = Some(until).filter(|_| !self.spare.is_empty());
        let Some(shot) = self.shots.front_mut() else { return Ok(false) };
        if !shot.await_until(device, until)? {
            return Ok(false);
        }
        self.print(out)
    }

    pub fn catch_up(&mut self, device: &wgpu::Device, until: Instant, out: &mut FrameBuffer) -> Result<bool> {
        let Some(shot) = self.shots.front_mut() else { return Ok(false) };
        self.in_time = if shot.await_until(device, Some(until))? { self.in_time + 1 } else { self.in_time / 2 };
        if self.in_time < CALM {
            return Ok(false);
        }
        self.in_time = 0;
        self.print(out)
    }

    pub fn develop_newest(&mut self, device: &wgpu::Device, out: &mut FrameBuffer) -> Result<bool> {
        let mut developed = false;
        while let Some(shot) = self.shots.front_mut() {
            shot.await_until(device, None)?;
            developed = self.print(out)?;
        }
        Ok(developed)
    }

    fn print(&mut self, out: &mut FrameBuffer) -> Result<bool> {
        let Some(shot) = self.shots.pop_front() else { return Ok(false) };
        let row_bytes = (self.width * 4) as usize;
        let mapped = shot.pixels.get_mapped_range(..).context("reading the frame")?;
        for (row, mapped) in out.rgba.chunks_exact_mut(row_bytes).zip(mapped.chunks_exact(self.padded_bytes_per_row as usize)) {
            row.copy_from_slice(&mapped[..row_bytes]);
        }
        drop(mapped);
        out.filmed = shot.filmed;
        shot.pixels.unmap();
        self.spare.push(shot.pixels);
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vrm::SharedGpu;
    use std::time::Duration;

    const SIDE: u32 = 8;

    #[test]
    fn every_picture_comes_out_once_in_the_order_it_was_taken() {
        let gpu = SharedGpu::init().unwrap();
        let picture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: SIDE, height: SIDE, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::RENDER_ATTACHMENT,
            texture_binding_view_dimension: None,
            view_formats: &[],
        });
        let view = picture.create_view(&Default::default());
        let mut darkroom = Darkroom::new(&gpu.device, SIDE, SIDE);
        let begun = Instant::now();
        let filmed = |k: usize| begun + Duration::from_secs(k as u64);
        let shoot = |darkroom: &mut Darkroom, k: usize| {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let shade = wgpu::Color { r: k as f64 / 255.0, g: 0.0, b: 0.0, a: 1.0 };
            encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(shade), store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            darkroom.shoot(&gpu.queue, encoder, &picture, Some(filmed(k)))
        };
        let soon = || Instant::now() + Duration::from_secs(5);
        let mut out = FrameBuffer::new(SIDE, SIDE);
        let mut shown = Vec::new();
        for k in 0..FRAMES_IN_FLIGHT * 3 {
            shoot(&mut darkroom, k).unwrap();
            if darkroom.develop(&gpu.device, begun, &mut out).unwrap() {
                assert_eq!(out.filmed, Some(filmed(out.rgba[0].into())));
                shown.push(out.rgba[0]);
            }
        }
        while darkroom.develop(&gpu.device, soon(), &mut out).unwrap() {
            shown.push(out.rgba[0]);
        }
        assert_eq!(shown, (0..FRAMES_IN_FLIGHT as u8 * 3).collect::<Vec<_>>());
        shoot(&mut darkroom, 77).unwrap();
        shoot(&mut darkroom, 78).unwrap();
        assert!(darkroom.develop_newest(&gpu.device, &mut out).unwrap());
        assert_eq!(out.rgba[0], 78);
        (0..2).for_each(|k| shoot(&mut darkroom, k).unwrap());
        let mut late = Vec::new();
        for k in 2..CALM * 2 + 4 {
            shoot(&mut darkroom, k).unwrap();
            assert!(darkroom.develop(&gpu.device, soon(), &mut out).unwrap());
            late.push(k - usize::from(out.rgba[0]));
            darkroom.catch_up(&gpu.device, soon(), &mut out).unwrap();
        }
        assert_eq!((late[0], late[CALM], late[CALM * 2]), (2, 1, 0), "the queue empties once the card is quick again");
    }
}
