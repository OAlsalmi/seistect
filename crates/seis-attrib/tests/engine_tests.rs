use seis_attrib::{AttributeEngine, AttributeKind};
use seis_core::SliceAxis;
use seis_io::{SyntheticConfig, VolumeStore, generate_synthetic_volume};

#[test]
fn attribute_engine_computes_all_axes_and_attributes() {
    let vol = generate_synthetic_volume(&SyntheticConfig {
        n_il: 20,
        n_xl: 20,
        n_z: 64,
        ..Default::default()
    });
    let mut engine = AttributeEngine::default();

    for kind in AttributeKind::presets() {
        let il = engine.get_slice(&vol, &kind, SliceAxis::Inline, 10);
        assert_eq!((il.width, il.height), (20, 64), "inline shape for {kind:?}");
        assert!(il.values.iter().all(|v| v.is_finite()), "finite inline for {kind:?}");

        let xl = engine.get_slice(&vol, &kind, SliceAxis::Crossline, 10);
        assert_eq!((xl.width, xl.height), (20, 64), "crossline shape for {kind:?}");
        assert!(xl.values.iter().all(|v| v.is_finite()), "finite crossline for {kind:?}");

        let zs = engine.get_slice(&vol, &kind, SliceAxis::ZSlice, 32);
        assert_eq!((zs.width, zs.height), (20, 20), "zslice shape for {kind:?}");
        assert!(zs.values.iter().all(|v| v.is_finite()), "finite zslice for {kind:?}");
    }

    // Verify cache hit returns identical slice
    let a = engine.get_slice(&vol, &AttributeKind::Envelope, SliceAxis::Inline, 10);
    let b = engine.get_slice(&vol, &AttributeKind::Envelope, SliceAxis::Inline, 10);
    assert_eq!(a.values, b.values);

    // Verify invalidation clears cache without panicking
    engine.invalidate();
    let c = engine.get_slice(&vol, &AttributeKind::Envelope, SliceAxis::Inline, 10);
    assert_eq!(a.values, c.values);
}

#[test]
fn attribute_engine_slice_values_match_at_intersection() {
    let vol = generate_synthetic_volume(&SyntheticConfig {
        n_il: 16,
        n_xl: 18,
        n_z: 64,
        ..Default::default()
    });
    let mut engine = AttributeEngine::default();
    let kind = AttributeKind::Envelope;

    let il_idx = 7;
    let xl_idx = 9;
    let z_idx = 30;

    let il_s = engine.get_slice(&vol, &kind, SliceAxis::Inline, il_idx);
    let xl_s = engine.get_slice(&vol, &kind, SliceAxis::Crossline, xl_idx);
    let z_s = engine.get_slice(&vol, &kind, SliceAxis::ZSlice, z_idx);

    let v_il = il_s.values[z_idx * il_s.width + xl_idx];
    let v_xl = xl_s.values[z_idx * xl_s.width + il_idx];
    let v_z = z_s.values[il_idx * z_s.width + xl_idx];

    assert!((v_il - v_xl).abs() < 1e-5, "il={v_il} xl={v_xl}");
    assert!((v_il - v_z).abs() < 1e-5, "il={v_il} z={v_z}");
    assert_eq!(vol.survey().n_il(), 16);
}

#[test]
fn mojo_plugin_abi_v1_dynamic_so_roundtrip() {
    use std::path::PathBuf;
    use std::process::Command;

    use seis_attrib::{ComputeBackend, MojoBackend, RustCpuBackend};

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let src_c = manifest_dir.join("../../mojo/reference_c_kernels.c");
    if !src_c.exists() {
        return;
    }

    let compiler = ["clang", "gcc"].into_iter().find(|cc| {
        Command::new(cc)
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
    });
    let Some(cc) = compiler else {
        return;
    };

    let out_so = std::env::temp_dir().join(format!(
        "seistect_abi_test_{}.so",
        std::process::id()
    ));
    let status = Command::new(cc)
        .args(["-O2", "-fPIC", "-shared"])
        .arg(&src_c)
        .args(["-lm", "-o"])
        .arg(&out_so)
        .status()
        .expect("failed to invoke C compiler for ABI test");
    assert!(status.success(), "ABI reference shared library failed to compile");

    let backend = MojoBackend::load(&out_so).expect("MojoBackend::load should succeed");
    assert!(backend.has_accelerated_rms());
    assert!(backend.has_accelerated_similarity());
    assert_eq!(backend.custom_kernels().len(), 5);
    assert_eq!(backend.custom_kernels()[0].name, "Mojo AGC Gain");
    assert_eq!(backend.custom_kernels()[1].name, "Mojo 3D Sobel Fault");
    assert_eq!(backend.custom_kernels()[2].name, "Mojo Sweetness (DHI)");
    assert_eq!(backend.custom_kernels()[3].name, "Mojo Bilateral Denoise");
    assert_eq!(backend.custom_kernels()[4].name, "Mojo Spectral Sharpen");

    let vol = generate_synthetic_volume(&SyntheticConfig {
        n_il: 14,
        n_xl: 14,
        n_z: 48,
        ..Default::default()
    });
    let full_brick = vol.read_brick(vol.survey().full_sampling());

    // Accelerated built-in similarity must match RustCpuBackend closely.
    let sim_kind = AttributeKind::Similarity {
        il_stepout: 1,
        xl_stepout: 1,
        z_half_window: 4,
    };
    let rust_sim = RustCpuBackend.compute_brick(&full_brick, &sim_kind, 4.0);
    let mojo_sim = backend.compute_brick(&full_brick, &sim_kind, 4.0);
    for (a, b) in rust_sim.data.iter().zip(mojo_sim.data.iter()) {
        assert!((a - b).abs() < 1e-4, "similarity mismatch: rust={a} mojo={b}");
    }

    // Run every custom kernel through AttributeEngine & verify finite non-trivial outputs.
    let kernels = backend.custom_kernels().to_vec();
    let mut engine = AttributeEngine::new(Box::new(backend), 32);
    for k in &kernels {
        let kind = k.to_attribute_kind(None);
        let slice = engine.get_slice(&vol, &kind, SliceAxis::Inline, 7);
        assert_eq!((slice.width, slice.height), (14, 48));
        assert!(
            slice.values.iter().all(|v| v.is_finite()),
            "non-finite value in custom kernel '{}'",
            k.name
        );
        assert!(
            slice.max > slice.min,
            "degenerate output in custom kernel '{}'",
            k.name
        );
    }

    // Changing a custom parameter must invalidate cache key and alter output.
    let k0_low = kernels[0].to_attribute_kind(Some([16.0, 0.3, 0.04, 0.0]));
    let k0_high = kernels[0].to_attribute_kind(Some([16.0, 1.5, 0.04, 0.0]));
    let s_low = engine.get_slice(&vol, &k0_low, SliceAxis::Inline, 7);
    let s_high = engine.get_slice(&vol, &k0_high, SliceAxis::Inline, 7);
    assert!(s_high.p98_abs > s_low.p98_abs * 2.0);

    let _ = std::fs::remove_file(&out_so);
}

/// Reproducible synthetic 128³ (~2.1M voxel) throughput benchmark harness for release builds:
/// `cargo test --release -p seis-attrib --test engine_tests bench_seistect_hot_paths_128_cube -- --ignored --nocapture`
#[test]
#[ignore = "throughput benchmark; run explicitly in --release with --ignored --nocapture"]
fn bench_seistect_hot_paths_128_cube() {
    use seis_attrib::{
        ComputeBackend, DipConfig, GsdMode, RustCpuBackend, compute_gsd_brick,
        compute_gsd_rgb_fused_bricks, compute_sobel_3d, compute_structure_tensor_dip,
        compute_structure_tensor_slopes_brick,
    };
    use seis_io::BrickedVolume;
    use std::time::Instant;

    let vol = generate_synthetic_volume(&SyntheticConfig {
        n_il: 128,
        n_xl: 128,
        n_z: 128,
        ..Default::default()
    });
    let brick = vol.read_brick(vol.survey().full_sampling());
    let mvox = (brick.data.len() as f64) / 1e6;
    let cpu = RustCpuBackend;

    let t = Instant::now();
    let _sw = cpu.compute_brick(&brick, &AttributeKind::Sweetness, 4.0);
    let sw_ms = t.elapsed().as_secs_f64() * 1000.0;

    let t = Instant::now();
    let _gsd = compute_gsd_brick(&brick, 4.0, 22.0, 3.0, 0.0, GsdMode::Convolution, 0.5);
    let gsd_ms = t.elapsed().as_secs_f64() * 1000.0;

    let t = Instant::now();
    let _rgb = compute_gsd_rgb_fused_bricks(
        &brick,
        4.0,
        [15.0, 28.0, 45.0],
        3.0,
        0.0,
        GsdMode::Convolution,
        0.5,
    );
    let rgb_ms = t.elapsed().as_secs_f64() * 1000.0;

    let t = Instant::now();
    let _dip = compute_structure_tensor_dip(&brick, &DipConfig::default());
    let dip_ms = t.elapsed().as_secs_f64() * 1000.0;

    let t = Instant::now();
    let _slopes = compute_structure_tensor_slopes_brick(&brick, &DipConfig::default());
    let slp_ms = t.elapsed().as_secs_f64() * 1000.0;

    let t = Instant::now();
    let _sobel = compute_sobel_3d(&brick, 3);
    let sobel_ms = t.elapsed().as_secs_f64() * 1000.0;

    let tmp = std::env::temp_dir().join(format!(
        "seistect_bench_128_{}.sbrk",
        std::process::id()
    ));
    let t = Instant::now();
    BrickedVolume::write_from_store(&tmp, &vol, 64).unwrap();
    let write_ms = t.elapsed().as_secs_f64() * 1000.0;

    let bv = BrickedVolume::open(&tmp).unwrap();
    let t = Instant::now();
    let _sl = bv.read_slice(SliceAxis::Inline, 64);
    let cold_sl_ms = t.elapsed().as_secs_f64() * 1000.0;
    let t = Instant::now();
    let _sl2 = bv.read_slice(SliceAxis::Inline, 65);
    let warm_sl_ms = t.elapsed().as_secs_f64() * 1000.0;
    drop(bv);
    let _ = std::fs::remove_file(&tmp);

    println!("\n=== SeisTect 128^3 ({mvox:.2} MVox) Release Benchmark ===");
    println!("  Fused Sweetness      : {sw_ms:7.2} ms  ({:.1} MVox/s)", mvox / (sw_ms * 1e-3));
    println!("  FFT GSD (22 Hz)      : {gsd_ms:7.2} ms  ({:.1} MVox/s)", mvox / (gsd_ms * 1e-3));
    println!("  Fused 1-FFT RGB (3x) : {rgb_ms:7.2} ms  ({:.1} MVox/s)", mvox / (rgb_ms * 1e-3));
    println!("  GST Dip Full (6 vol) : {dip_ms:7.2} ms  ({:.1} MVox/s)", mvox / (dip_ms * 1e-3));
    println!("  GST Slopes (3 vol)   : {slp_ms:7.2} ms  ({:.1} MVox/s)", mvox / (slp_ms * 1e-3));
    println!("  Sobel 3D (O(1) pref) : {sobel_ms:7.2} ms  ({:.1} MVox/s)", mvox / (sobel_ms * 1e-3));
    println!("  .sbrk v2 Write + LOD : {write_ms:7.2} ms");
    println!("  .sbrk Inline Cold    : {cold_sl_ms:7.2} ms | Warm (+1): {warm_sl_ms:6.3} ms");
}
