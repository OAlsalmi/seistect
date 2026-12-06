use std::fs::File;
use std::io::Read;
use std::path::PathBuf;

use seis_core::{RangeStep, SurvInfo, VolumeBrick, ZDomain, ZRange};
use seis_io::{BrickedVolume, DEFAULT_BRICK_DIM, InMemoryVolume, VolumeStore};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let in_path = PathBuf::from(
        args.get(1)
            .map(String::as_str)
            .unwrap_or("/tmp/f3_inspect/f3_151x226x255.f32"),
    );
    let out_path = PathBuf::from(
        args.get(2)
            .map(String::as_str)
            .unwrap_or("data/f3/f3_netherlands_3d.sbrk"),
    );

    let (n_il, n_xl, n_z) = (151usize, 226usize, 255usize);
    let expected_vals = n_il * n_xl * n_z;
    let mut raw = Vec::with_capacity(expected_vals * 4);
    File::open(&in_path)
        .expect("failed to open raw F3 f32 volume")
        .read_to_end(&mut raw)
        .expect("failed to read raw F3 f32 volume");
    assert_eq!(
        raw.len(),
        expected_vals * 4,
        "unexpected byte length: got {}, expected {}",
        raw.len(),
        expected_vals * 4
    );

    let mut data = Vec::with_capacity(expected_vals);
    for chunk in raw.chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        data.push(if v.is_finite() { v } else { 0.0 });
    }

    // Exact official Netherlands Offshore F3 Block depth-converted survey geometry
    // (Alaudah et al. 2019: IL 100..700 step 4, XL 300..1200 step 4, Depth 1005..1877 m)
    let dz = (1877.0 - 1005.0) / ((n_z - 1) as f32);
    let survey = SurvInfo {
        name: "Netherlands F3 Block (North Sea 3D)".into(),
        inline: RangeStep::new(100, 700, 4),
        crossline: RangeStep::new(300, 1200, 4),
        z: ZRange::new(1005.0, dz, n_z),
        z_domain: ZDomain::DepthMeters,
        origin_xy: [598408.2476, 6070847.887],
        inline_bin_size: 25.0,
        crossline_bin_size: 25.0,
        azimuth_deg: 1.6,
    };

    let brick = VolumeBrick::from_vec(n_il, n_xl, n_z, data);
    let vol = InMemoryVolume::new(survey, brick);
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent).expect("failed to create output dir");
    }
    BrickedVolume::write_from_store(&out_path, &vol, DEFAULT_BRICK_DIM)
        .expect("failed to write .sbrk");
    let check = BrickedVolume::open(&out_path).expect("failed to reopen .sbrk");
    println!(
        "Built {} ({}x{}x{}, stats: min={:.3}, max={:.3}, p98={:.3})",
        out_path.display(),
        check.survey().n_il(),
        check.survey().n_xl(),
        check.survey().n_z(),
        check.stats().min,
        check.stats().max,
        check.stats().p98_abs
    );
}
