use super::download::Download;
use anyhow::{Context, Result, anyhow};
use glam::DVec2;
use ort::{
    AsPointer,
    environment::Environment,
    ep::{
        ArbitrarilyConfigurableExecutionProvider,
        webgpu::{DawnBackendType, ValidationMode, WebGPU},
    },
    memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType},
    session::{
        IoBinding, OutputSelector, RunOptions, Session,
        builder::{GraphOptimizationLevel, SessionBuilder},
    },
    sys::OrtValue,
    value::{DynTensor, DynTensorRef, Outlet},
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::ptr::null_mut;
use std::sync::{
    Arc, LazyLock, Mutex, MutexGuard, Weak,
    atomic::{AtomicBool, Ordering},
};

const DISPATCHES_PER_SUBMIT: &str = "512";

static GRAPHICS_WORK: AtomicBool = AtomicBool::new(false);
static RUNNING: LazyLock<Mutex<HashMap<(PathBuf, &[&str]), Weak<Mutex<Reel>>>>> = LazyLock::new(Mutex::default);
static ENVIRONMENT: LazyLock<ort::Result<Environment>> = LazyLock::new(|| ort::init().build());

pub struct Image {
    pub wide: usize,
    pub high: usize,
    pub pixels: Vec<u8>,
}

pub struct Crop {
    pub scale: f32,
    pub shift: [f32; 2],
    pub mirrored: bool,
}

impl Image {
    pub fn tone(&self, at: DVec2) -> [f32; 3] {
        let at = at.clamp(
            DVec2::ZERO,
            DVec2::new(self.wide as f64 - 1.001, self.high as f64 - 1.001),
        );
        let (k, part) = (
            (at.y as usize * self.wide + at.x as usize) * 3,
            at.fract().as_vec2(),
        );
        std::array::from_fn(|c| {
            let row = |k: usize| {
                self.pixels[k + c] as f32 * (1.0 - part.x)
                    + self.pixels[k + 3 + c] as f32 * part.x
            };
            row(k) * (1.0 - part.y) + row(k + self.wide * 3) * part.y
        })
    }
}

impl Crop {
    pub fn around(centre: [f32; 2], extent: f32, side: usize) -> Self {
        let (scale, half) = (side as f32 / extent, side as f32 / 2.0);
        Self {
            scale,
            shift: [centre[0] - half / scale, centre[1] - half / scale],
            mirrored: false,
        }
    }

    pub fn back(&self, x: f32, y: f32) -> [f32; 2] {
        [x / self.scale + self.shift[0], y / self.scale + self.shift[1]]
    }

    fn blends(&self, axis: usize, count: usize, limit: usize) -> Vec<Blend> {
        let (step, last) = (1.0 / self.scale, limit as f32 - 1.0);
        let taps = (step.ceil() as usize).clamp(1, 6);
        let mirrored = self.mirrored && axis == 0;
        (0..count)
            .map(|i| {
                let spots = (0..taps).map(|tap| {
                    let x = (i as f32 + (tap as f32 + 0.5) / taps as f32 - 0.5) * step
                        + self.shift[axis];
                    if mirrored { last - x } else { x }
                });
                let inside = spots.filter(|&x| x >= 0.0 && x < last);
                let from = inside.clone().fold(f32::MAX, f32::min) as usize;
                let mut weights = vec![
                    0.0;
                    inside
                        .clone()
                        .map(|x| x as usize + 2 - from)
                        .max()
                        .unwrap_or(0)
                ];
                for x in inside {
                    weights[x as usize - from] += (1.0 - x.fract()) / taps as f32;
                    weights[x as usize - from + 1] += x.fract() / taps as f32;
                }
                Blend {
                    from,
                    kept: weights.iter().sum(),
                    weights,
                }
            })
            .collect()
    }

    pub fn cut(&self, image: &Image, side: [usize; 2], fill: u8, out: &mut [u8]) {
        let (across, down) = (
            self.blends(0, side[0], image.wide),
            self.blends(1, side[1], image.high),
        );
        let used = || across.iter().filter(|b| b.kept > 0.0);
        let (first, end) = (
            used().map(|b| b.from).min().unwrap_or(0),
            used().map(|b| b.from + b.weights.len()).max().unwrap_or(0),
        );
        let mut line = vec![0.0f32; (end - first) * 3];
        for (row, target) in down.iter().zip(out.chunks_exact_mut(side[0] * 3)) {
            line.fill(0.0);
            for (k, weight) in row.weights.iter().enumerate() {
                let start = (row.from + k) * image.wide * 3;
                for (sum, &v) in line
                    .iter_mut()
                    .zip(&image.pixels[start + first * 3..start + end * 3])
                {
                    *sum += v as f32 * weight;
                }
            }
            for (pixel, blend) in target.chunks_exact_mut(3).zip(&across) {
                let mut sum = [fill as f32 * (1.0 - blend.kept * row.kept) + 0.5; 3];
                if blend.kept > 0.0 {
                    let start = (blend.from - first) * 3;
                    for (v, weight) in line[start..start + blend.weights.len() * 3]
                        .chunks_exact(3)
                        .zip(&blend.weights)
                    {
                        sum[0] += v[0] * weight;
                        sum[1] += v[1] * weight;
                        sum[2] += v[2] * weight;
                    }
                }
                pixel.copy_from_slice(&sum.map(|v| v as u8));
            }
        }
    }
}

struct Blend {
    from: usize,
    weights: Vec<f32>,
    kept: f32,
}

pub struct Engine {
    weights: PathBuf,
}

impl Engine {
    pub fn new(weights: &Path) -> Self {
        Self {
            weights: weights.to_path_buf(),
        }
    }

    pub fn small(&self, model: &str, wanted: &'static [&'static str]) -> Result<Net> {
        Ok(Net::on_processor(self.load(model, false, 1, &[])?, wanted))
    }

    pub fn held(model: &[u8], wanted: &'static [&'static str]) -> Result<Net> {
        Ok(Net::on_processor(builder(false, 1)?.commit_from_memory(model)?, wanted))
    }

    pub fn open(&self, model: &str, wanted: &'static [&'static str]) -> Result<Net> {
        self.open_sized(model, wanted, &[])
    }

    pub fn open_sized(
        &self,
        model: &str,
        wanted: &'static [&'static str],
        sizes: &[(&str, usize)],
    ) -> Result<Net> {
        let mut running = locked(&RUNNING)?;
        let known = (self.weights.join(model), wanted);
        if let Some(reel) = running.get(&known).and_then(Weak::upgrade) {
            return Ok(Net::Graphics(Recording::of(reel)?));
        }
        match self.load(model, true, 1, sizes).and_then(|session| Reel::new(session, wanted)) {
            Ok(reel) => {
                GRAPHICS_WORK.store(true, Ordering::Relaxed);
                tracing::info!(model, ep = "WebGPU/Vulkan", "loaded ONNX model on GPU");
                let reel = Arc::new(Mutex::new(reel));
                running.insert(known, Arc::downgrade(&reel));
                Ok(Net::Graphics(Recording::of(reel)?))
            }
            Err(err) if GRAPHICS_WORK.load(Ordering::Relaxed) => Err(err),
            Err(err) => {
                tracing::warn!(model, "WebGPU EP unavailable ({err:#}), falling back to CPU");
                Ok(Net::on_processor(self.load(model, false, 3, sizes)?, wanted))
            }
        }
    }

    fn load(&self, model: &str, gpu: bool, threads: usize, sizes: &[(&str, usize)]) -> Result<Session> {
        sizes
            .iter()
            .try_fold(builder(gpu, threads)?, |builder, &(name, size)| builder.with_dimension_override(name, size as i64))
            .map_err(|e| anyhow!("{e}"))?
            .commit_from_file(self.weights.join(model))
            .map_err(|e| anyhow!("{model}: {e}"))
    }
}

fn environment() -> Result<&'static Environment> {
    ENVIRONMENT.as_ref().map_err(|e| anyhow!("{e}"))
}

fn builder(gpu: bool, threads: usize) -> Result<SessionBuilder> {
    let failed = |e: ort::Error<SessionBuilder>| anyhow!("{e}");
    let builder = Session::builder(environment()?)?
        .with_optimization_level(GraphOptimizationLevel::All)
        .map_err(failed)?
        .with_intra_op_spinning(false)
        .map_err(failed)?
        .with_intra_threads(threads)
        .map_err(failed)?;
    if !gpu {
        return Ok(builder);
    }
    let ep = WebGPU::default()
        .with_dawn_backend_type(DawnBackendType::Vulkan)
        .with_validation_mode(ValidationMode::Disabled)
        .with_arbitrary_config("enableGraphCapture", "1")
        .with_arbitrary_config("maxNumPendingDispatches", DISPATCHES_PER_SUBMIT)
        .build()
        .error_on_failure();
    builder.with_execution_providers([ep]).map_err(failed)
}

pub enum Net {
    Graphics(Recording),
    Processor(Computation),
}

pub struct Computation {
    session: Session,
    wanted: &'static [&'static str],
    found: Vec<Vec<f32>>,
}

pub struct Recording {
    reel: Arc<Mutex<Reel>>,
    downloads: Vec<Download>,
}

struct Reel {
    inputs: Vec<(String, DynTensor)>,
    found: Vec<DynTensor>,
    binding: IoBinding,
    session: Session,
}

impl Reel {
    fn new(session: Session, wanted: &'static [&'static str]) -> Result<Self> {
        let device = MemoryInfo::new(
            AllocationDevice::WEBGPU_BUFFER,
            0,
            AllocatorType::Device,
            MemoryType::Default,
        )?;
        let graphics = Allocator::new(&session, device)?;
        let mut binding = session.create_binding()?;
        let room = |memory: &Allocator, slot: &Outlet| -> Result<DynTensor> {
            let (kind, shape) = slot
                .dtype()
                .tensor_type()
                .zip(slot.dtype().tensor_shape())
                .with_context(|| format!("{} is not a tensor", slot.name()))?;
            Ok(DynTensor::new(memory, kind, shape.clone())?)
        };
        let inputs = session
            .inputs()
            .iter()
            .map(|slot| {
                let tensor = room(&graphics, slot)?;
                binding.bind_input(slot.name(), &tensor)?;
                Ok((slot.name().to_owned(), tensor))
            })
            .collect::<Result<_>>()?;
        let found = wanted
            .iter()
            .map(|&name| {
                let slot = session
                    .outputs()
                    .iter()
                    .find(|slot| slot.name() == name)
                    .with_context(|| format!("the network has no output {name}"))?;
                let mut tensor = room(&graphics, slot)?;
                binding.bind_output(name, &mut tensor)?;
                Ok(tensor)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { inputs, found, binding, session })
    }
}

impl Recording {
    fn of(reel: Arc<Mutex<Reel>>) -> Result<Self> {
        let numbers = |tensor: &DynTensor| Download::of(tensor.shape().num_elements());
        let downloads = locked(&reel)?.found.iter().map(numbers).collect();
        Ok(Self { reel, downloads })
    }

    fn start(&mut self, inputs: &[(&'static str, DynTensorRef)]) -> Result<()> {
        let Reel { inputs: wanted, found, binding, session } = &mut *locked(&self.reel)?;
        for (name, tensor) in wanted {
            let (_, given) = inputs
                .iter()
                .find(|(given, _)| given == name)
                .with_context(|| format!("the network misses its input {name}"))?;
            transfer(&**given, tensor)?;
        }
        session.run_binding(binding)?;
        for (graphics, download) in found.iter().zip(&mut self.downloads) {
            download.start(graphics.data_ptr());
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<Vec<Vec<f32>>> {
        self.downloads.iter_mut().map(Download::finish).collect()
    }
}

fn locked<T>(shared: &Mutex<T>) -> Result<MutexGuard<'_, T>> {
    shared.lock().map_err(|_| anyhow!("the network broke down in another thread"))
}

fn transfer(from: &impl AsPointer<Sys = OrtValue>, to: &mut impl AsPointer<Sys = OrtValue>) -> Result<()> {
    let environment = environment()?.ptr().cast_mut();
    Ok(unsafe {
        let status = (ort::api().CopyTensors)(environment, &from.ptr(), &mut to.ptr(), null_mut(), 1);
        ort::Error::result_from_status(status)
    }?)
}

impl Computation {
    fn start(&mut self, inputs: &[(&'static str, DynTensorRef)]) -> Result<()> {
        let chosen = self
            .wanted
            .iter()
            .fold(OutputSelector::no_default(), |list, name| list.with(*name));
        let options = RunOptions::new()?.with_outputs(chosen);
        let found = self.session.run_with_options(
            inputs
                .iter()
                .map(|(name, value)| (*name, &**value))
                .collect::<Vec<_>>(),
            &options,
        )?;
        self.found = self
            .wanted
            .iter()
            .map(|name| Ok(found[*name].try_extract_tensor::<f32>()?.1.to_vec()))
            .collect::<Result<_>>()?;
        Ok(())
    }
}

impl Net {
    fn on_processor(session: Session, wanted: &'static [&'static str]) -> Self {
        Self::Processor(Computation { session, wanted, found: Vec::new() })
    }

    pub fn start(&mut self, inputs: &[(&'static str, DynTensorRef)]) -> Result<()> {
        match self {
            Self::Graphics(recording) => recording.start(inputs),
            Self::Processor(computation) => computation.start(inputs),
        }
    }

    pub fn finish(&mut self) -> Result<Vec<Vec<f32>>> {
        match self {
            Self::Graphics(recording) => recording.finish(),
            Self::Processor(computation) => Ok(std::mem::take(&mut computation.found)),
        }
    }

    pub fn run(&mut self, inputs: &[(&'static str, DynTensorRef)]) -> Result<Vec<Vec<f32>>> {
        self.start(inputs)?;
        self.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx_export::{OnnxCnnSpec, OnnxConvLayer, OnnxLinearLayer, export_cnn_onnx};
    use ort::value::TensorRef;

    const SIDE: usize = 16;

    fn noise(count: usize, seed: usize) -> Vec<f32> {
        (0..count).map(|k| (((k + 1) * (seed + 7919)) as f32 * 0.37).sin() * 0.5).collect()
    }

    fn export(folder: &Path) {
        let (weights, biases) = (noise(4 * 3 * 9, 1), noise(8, 2));
        let (inner, outer) = (noise(4 * SIDE * SIDE / 4 * 8, 3), noise(8 * 5, 4));
        let layer = OnnxConvLayer {
            in_c: 3,
            out_c: 4,
            kernel: 3,
            stride: 2,
            pad: 1,
            weight: &weights,
            bias: &biases[..4],
        };
        let spec = OnnxCnnSpec {
            model_name: "sample",
            input_name: "image",
            output_name: "found",
            input_shape: [1, 3, SIDE as i64, SIDE as i64],
            output_shape: [1, 5],
            convs: &[layer],
            pool_kernel: 1,
            fc1: OnnxLinearLayer { in_f: SIDE * SIDE, out_f: 8, weight: &inner, bias: &biases },
            fc2: OnnxLinearLayer { in_f: 8, out_f: 5, weight: &outer, bias: &biases[..5] },
        };
        export_cnn_onnx(&spec, &folder.join("sample.onnx")).unwrap();
    }

    #[test]
    fn a_reused_network_answers_each_picture_like_a_fresh_one() {
        let folder = std::env::temp_dir().join(format!("waytuber-net-{}", std::process::id()));
        export(&folder);
        let engine = Engine::new(&folder);
        let answer = |net: &mut Net, picture: usize| {
            let pixels = noise(3 * SIDE * SIDE, 10 + picture);
            let image = TensorRef::from_array_view(([1, 3, SIDE, SIDE], &pixels[..])).unwrap();
            net.start(&[("image", image.upcast_ref())]).unwrap();
            net.finish().unwrap().remove(0)
        };
        let expected = [0, 1].map(|picture| {
            answer(&mut engine.small("sample.onnx", &["found"]).unwrap(), picture)
        });
        assert!(expected[0].iter().zip(&expected[1]).any(|(a, b)| (a - b).abs() > 0.01));
        for _ in 0..2 {
            let mut net = engine.open("sample.onnx", &["found"]).unwrap();
            for picture in [0, 1, 0, 0, 1] {
                for (found, expected) in answer(&mut net, picture).iter().zip(&expected[picture]) {
                    assert!((found - expected).abs() < 1e-3, "{found} instead of {expected}");
                }
            }
        }
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn a_network_opened_again_keeps_the_answers_apart() {
        let folder = std::env::temp_dir().join(format!("waytuber-siblings-{}", std::process::id()));
        export(&folder);
        let engine = Engine::new(&folder);
        let mut nets = [(); 3].map(|()| engine.open("sample.onnx", &["found"]).unwrap());
        let pictures = [0, 1, 2].map(|picture| noise(3 * SIDE * SIDE, 10 + picture));
        let ask = |net: &mut Net, pixels: &Vec<f32>| {
            let image = TensorRef::from_array_view(([1, 3, SIDE, SIDE], &pixels[..])).unwrap();
            net.start(&[("image", image.upcast_ref())]).unwrap();
        };
        let alone = pictures.each_ref().map(|pixels| {
            ask(&mut nets[0], pixels);
            nets[0].finish().unwrap()
        });
        nets.iter_mut().zip(&pictures).for_each(|(net, pixels)| ask(net, pixels));
        assert_eq!(nets.each_mut().map(|net| net.finish().unwrap()), alone);
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
