use anyhow::Result;
use std::path::PathBuf;
use std::time::Instant;
use waytuber_core::manifest::inspect_model_path;
use waytuber_core::{ColorRgba, PoseOverride, TrackingFrame};
use waytuber_render::RenderEngine;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let model_path = PathBuf::from(args.get(1).expect("usage: bench_vrm <model.vrm> [out.png] [frames] [zoom]"));
    let out_png = args.get(2).filter(|s| !s.is_empty()).map(PathBuf::from);
    let frames: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(60);
    let zoom: f32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(1.0);

    let t0 = Instant::now();
    let mut engine = RenderEngine::new(1280, 720);
    let entry = inspect_model_path(&model_path)?;
    let loaded = engine.load_model(&entry)?;
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;

    let mut pose = PoseOverride::default();
    pose.zoom = zoom;
    if zoom < 0.7 {
        pose.offset_y = 0.28;
    }

    let mut times = Vec::with_capacity(frames);
    let mut phys_sum = 0.0f64;
    let mut enc_sum = 0.0f64;
    let mut gpu_sum = 0.0f64;
    for i in 0..frames {
        let t = i as f32 / 30.0;
        let mut tracking = TrackingFrame::default();
        tracking.head_yaw = (t * 1.4).sin() * 0.22;
        tracking.head_pitch = (t * 0.9).cos() * 0.08;
        tracking.mouth_aa = ((t * 3.0).sin() * 0.5 + 0.5) * 0.4;
        tracking.mouth_open = tracking.mouth_aa;
        tracking.expressions.insert("happy".into(), 0.35);

        let f0 = Instant::now();
        engine.render_frame(1280, 720, ColorRgba::DEFAULT_STUDIO, t, 1.0 / 30.0, &tracking, &pose)?;
        times.push(f0.elapsed().as_secs_f64() * 1e3);
        let tm = engine.last_timings();
        phys_sum += tm.physics_ms as f64;
        enc_sum += tm.encode_ms as f64;
        gpu_sum += tm.gpu_readback_ms as f64;
    }

    if let Some(path) = out_png {
        let mut tracking = TrackingFrame::default();
        tracking.head_yaw = 0.12;
        tracking.expressions.insert("happy".into(), 0.4);
        engine.render_frame(1280, 720, ColorRgba::DEFAULT_STUDIO, 2.0, 1.0 / 30.0, &tracking, &pose)?;
        engine.last_frame().save_png(&path)?;
    }

    times.sort_by(f64::total_cmp);
    let avg = times.iter().sum::<f64>() / times.len() as f64;
    let p50 = times[times.len() / 2];
    let p95 = times[(times.len() * 95 / 100).min(times.len() - 1)];
    println!(
        "model={} backend={} load={:.1}ms frames={} avg={:.2}ms p50={:.2}ms p95={:.2}ms ({:.1} fps) [phys={:.2}ms enc={:.2}ms gpu+rb={:.2}ms]",
        loaded.name,
        engine.backend_label(),
        load_ms,
        frames,
        avg,
        p50,
        p95,
        1000.0 / avg,
        phys_sum / frames as f64,
        enc_sum / frames as f64,
        gpu_sum / frames as f64,
    );
    Ok(())
}
