use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use seis_core::{TrcKeyZSampling, VolumeBrick};
use seis_io::{BrickedVolume, BrickedVolumeWriter, VolumeStore};

use crate::backend::ComputeBackend;
use crate::dip::{
    DipConfig, compute_structure_tensor_dip, compute_structure_tensor_slopes_brick,
    dip_steered_median_filter,
};
use crate::spec::AttributeKind;

/// Five `mmap`-backed `.sbrk` volumes produced by out-of-core streaming GST Dip analysis.
pub struct BrickedGstDipSet {
    pub dip_il: BrickedVolume,
    pub dip_xl: BrickedVolume,
    pub dip_magnitude: BrickedVolume,
    pub coherence: BrickedVolume,
    pub chaos: BrickedVolume,
}

fn trim_sub_brick(
    src: &VolumeBrick,
    il_off: usize,
    xl_off: usize,
    z_off: usize,
    n_il: usize,
    n_xl: usize,
    n_z: usize,
) -> VolumeBrick {
    let mut out = VolumeBrick::zeros(n_il, n_xl, n_z);
    for i in 0..n_il {
        for x in 0..n_xl {
            let src_trc = src.trace(il_off + i, xl_off + x);
            let dst_trc = out.trace_mut(i, x);
            dst_trc.copy_from_slice(&src_trc[z_off..z_off + n_z]);
        }
    }
    out
}

fn set_progress_range(
    progress_pct: Option<&AtomicU32>,
    done: usize,
    total: usize,
    pct_start: u32,
    pct_end: u32,
) {
    if let Some(p) = progress_pct {
        let span = pct_end.saturating_sub(pct_start);
        let pct = if total == 0 {
            pct_end
        } else {
            pct_start + ((done.saturating_mul(span as usize)) / total).min(span as usize) as u32
        };
        p.store(pct.min(100), Ordering::Relaxed);
    }
}

/// Out-of-core brick-by-brick attribute computation streaming directly into a `64^3` `.sbrk` file.
///
/// Peak RAM stays bounded to a single halo-padded brick (or a single `(64 x 64 x n_z)` column slab
/// for full-Z FFT attributes like Envelope, Sweetness, Bandpass, RAI, and GSD) instead of allocating
/// the full 3D cube in memory.
#[allow(clippy::too_many_arguments)]
pub fn compute_attribute_to_sbrk(
    store: &dyn VolumeStore,
    backend: &Arc<dyn ComputeBackend>,
    kind: &AttributeKind,
    dt_ms: f32,
    out_path: impl AsRef<Path>,
    brick_dim: usize,
    cancel: Option<&AtomicBool>,
    progress_pct: Option<&AtomicU32>,
) -> Result<BrickedVolume, String> {
    let survey = store.survey().clone();
    let mut writer =
        BrickedVolumeWriter::create(out_path, survey.clone(), brick_dim).map_err(|e| e.to_string())?;
    let (bi_n, bx_n, bz_n) = writer.brick_counts();
    let total_bricks = writer.total_bricks().max(1);
    let (il_pad, xl_pad, z_pad) = kind.stepout();
    let full_z = kind.needs_full_z();
    let mut done_bricks = 0usize;
    set_progress_range(progress_pct, 0, total_bricks, 0, 85);

    for bi in 0..bi_n {
        for bx in 0..bx_n {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                writer.abort();
                return Err("Cancelled".into());
            }

            if full_z {
                // Compute the entire vertical Z column `(bi, bx, 0..n_z)` once so FFTs are never repeated
                // across vertical `bz` bricks.
                let first_samp = writer.brick_sampling(bi, bx, 0);
                let col_target = TrcKeyZSampling {
                    il_start: first_samp.il_start,
                    il_end: first_samp.il_end,
                    xl_start: first_samp.xl_start,
                    xl_end: first_samp.xl_end,
                    z_start: 0,
                    z_end: survey.n_z(),
                };
                let mut req = col_target.expanded(il_pad, xl_pad, 0, &survey);
                req.z_start = 0;
                req.z_end = survey.n_z();

                let input_col = store.read_brick(req);
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    writer.abort();
                    return Err("Cancelled".into());
                }
                let computed_col = backend.compute_brick(&input_col, kind, dt_ms);

                let il_off = col_target.il_start - req.il_start;
                let xl_off = col_target.xl_start - req.xl_start;
                for bz in 0..bz_n {
                    let samp = writer.brick_sampling(bi, bx, bz);
                    let trimmed = trim_sub_brick(
                        &computed_col,
                        il_off,
                        xl_off,
                        samp.z_start,
                        samp.n_il(),
                        samp.n_xl(),
                        samp.n_z(),
                    );
                    writer
                        .write_brick(bi, bx, bz, &trimmed)
                        .map_err(|e| e.to_string())?;
                    done_bricks += 1;
                    set_progress_range(progress_pct, done_bricks, total_bricks, 0, 85);
                }
            } else {
                for bz in 0..bz_n {
                    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                        writer.abort();
                        return Err("Cancelled".into());
                    }
                    let samp = writer.brick_sampling(bi, bx, bz);
                    let req = samp.expanded(il_pad, xl_pad, z_pad, &survey);
                    let input_sub = store.read_brick(req);
                    let computed = backend.compute_brick(&input_sub, kind, dt_ms);
                    let trimmed = trim_sub_brick(
                        &computed,
                        samp.il_start - req.il_start,
                        samp.xl_start - req.xl_start,
                        samp.z_start - req.z_start,
                        samp.n_il(),
                        samp.n_xl(),
                        samp.n_z(),
                    );
                    writer
                        .write_brick(bi, bx, bz, &trimmed)
                        .map_err(|e| e.to_string())?;
                    done_bricks += 1;
                    set_progress_range(progress_pct, done_bricks, total_bricks, 0, 85);
                }
            }
        }
    }

    set_progress_range(progress_pct, total_bricks, total_bricks, 0, 85);
    writer
        .finish_with_progress(cancel, progress_pct, 85, 100)
        .map_err(|e| e.to_string())
}

/// Out-of-core streaming 3D Gradient Structure Tensor Dip & Coherence computation writing all 5
/// output cubes (`dip_il`, `dip_xl`, `dip_mag`, `coherence`, `chaos`) directly to `.sbrk` files
/// in a single brick-by-brick pass.
#[allow(clippy::too_many_arguments)]
pub fn compute_gst_dip_set_to_sbrk(
    store: &dyn VolumeStore,
    cfg: &DipConfig,
    out_paths: [&Path; 5],
    brick_dim: usize,
    cancel: Option<&AtomicBool>,
    progress_pct: Option<&AtomicU32>,
) -> Result<BrickedGstDipSet, String> {
    let survey = store.survey().clone();
    let mut w_il = BrickedVolumeWriter::create(out_paths[0], survey.clone(), brick_dim)
        .map_err(|e| e.to_string())?;
    let mut w_xl = BrickedVolumeWriter::create(out_paths[1], survey.clone(), brick_dim)
        .map_err(|e| e.to_string())?;
    let mut w_mag = BrickedVolumeWriter::create(out_paths[2], survey.clone(), brick_dim)
        .map_err(|e| e.to_string())?;
    let mut w_coh = BrickedVolumeWriter::create(out_paths[3], survey.clone(), brick_dim)
        .map_err(|e| e.to_string())?;
    let mut w_ch = BrickedVolumeWriter::create(out_paths[4], survey.clone(), brick_dim)
        .map_err(|e| e.to_string())?;

    let (bi_n, bx_n, bz_n) = w_il.brick_counts();
    let total_bricks = w_il.total_bricks().max(1);
    // 2 separable box-filter passes + 1st-order central difference gradient => exact halo = 2*r + 1 (pad +2 for safety)
    let pad_xy = cfg.smooth_xy * 2 + 2;
    let pad_z = cfg.smooth_z * 2 + 2;
    let mut done_bricks = 0usize;
    set_progress_range(progress_pct, 0, total_bricks, 0, 80);

    for bi in 0..bi_n {
        for bx in 0..bx_n {
            for bz in 0..bz_n {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    w_il.abort();
                    w_xl.abort();
                    w_mag.abort();
                    w_coh.abort();
                    w_ch.abort();
                    return Err("Cancelled".into());
                }
                let samp = w_il.brick_sampling(bi, bx, bz);
                let req = samp.expanded(pad_xy, pad_xy, pad_z, &survey);
                let input_sub = store.read_brick(req);
                let dip = compute_structure_tensor_dip(&input_sub, cfg);
                let il_off = samp.il_start - req.il_start;
                let xl_off = samp.xl_start - req.xl_start;
                let z_off = samp.z_start - req.z_start;
                let (ni, nx, nz) = (samp.n_il(), samp.n_xl(), samp.n_z());

                w_il.write_brick(bi, bx, bz, &trim_sub_brick(&dip.dip_il, il_off, xl_off, z_off, ni, nx, nz))
                    .map_err(|e| e.to_string())?;
                w_xl.write_brick(bi, bx, bz, &trim_sub_brick(&dip.dip_xl, il_off, xl_off, z_off, ni, nx, nz))
                    .map_err(|e| e.to_string())?;
                w_mag.write_brick(bi, bx, bz, &trim_sub_brick(&dip.dip_magnitude, il_off, xl_off, z_off, ni, nx, nz))
                    .map_err(|e| e.to_string())?;
                w_coh.write_brick(bi, bx, bz, &trim_sub_brick(&dip.coherence, il_off, xl_off, z_off, ni, nx, nz))
                    .map_err(|e| e.to_string())?;
                w_ch.write_brick(bi, bx, bz, &trim_sub_brick(&dip.chaos, il_off, xl_off, z_off, ni, nx, nz))
                    .map_err(|e| e.to_string())?;

                done_bricks += 1;
                set_progress_range(progress_pct, done_bricks, total_bricks, 0, 80);
            }
        }
    }

    // Finalize all 5 independent LOD pyramids in parallel across threads (5x speedup on finish)!
    set_progress_range(progress_pct, total_bricks, total_bricks, 0, 80);
    let (r_il, r_xl, r_mag, r_coh, r_ch) = std::thread::scope(|s| {
        let h_il = s.spawn(|| w_il.finish_with_progress(cancel, None, 0, 100));
        let h_xl = s.spawn(|| w_xl.finish_with_progress(cancel, None, 0, 100));
        let h_mag = s.spawn(|| w_mag.finish_with_progress(cancel, None, 0, 100));
        let h_coh = s.spawn(|| w_coh.finish_with_progress(cancel, None, 0, 100));
        let r_ch = w_ch.finish_with_progress(cancel, progress_pct, 80, 100);
        (
            h_il.join().expect("dip_il finish thread panicked"),
            h_xl.join().expect("dip_xl finish thread panicked"),
            h_mag.join().expect("dip_mag finish thread panicked"),
            h_coh.join().expect("coherence finish thread panicked"),
            r_ch,
        )
    });
    let dip_il = r_il.map_err(|e| e.to_string())?;
    let dip_xl = r_xl.map_err(|e| e.to_string())?;
    let dip_magnitude = r_mag.map_err(|e| e.to_string())?;
    let coherence = r_coh.map_err(|e| e.to_string())?;
    let chaos = r_ch.map_err(|e| e.to_string())?;
    Ok(BrickedGstDipSet {
        dip_il,
        dip_xl,
        dip_magnitude,
        coherence,
        chaos,
    })
}

/// Out-of-core brick-by-brick Dip-Steered Median filter streaming directly to `.sbrk`.
pub fn compute_dip_steered_median_to_sbrk(
    store: &dyn VolumeStore,
    radius_xy: usize,
    out_path: impl AsRef<Path>,
    brick_dim: usize,
    cancel: Option<&AtomicBool>,
    progress_pct: Option<&AtomicU32>,
) -> Result<BrickedVolume, String> {
    let survey = store.survey().clone();
    let mut writer =
        BrickedVolumeWriter::create(out_path, survey.clone(), brick_dim).map_err(|e| e.to_string())?;
    let (bi_n, bx_n, bz_n) = writer.brick_counts();
    let total_bricks = writer.total_bricks().max(1);
    let dip_cfg = DipConfig::default();
    let pad_xy = radius_xy + dip_cfg.smooth_xy * 2 + 2;
    let pad_z = (radius_xy * 3).max(dip_cfg.smooth_z * 2 + 2);
    let mut done_bricks = 0usize;
    set_progress_range(progress_pct, 0, total_bricks, 0, 85);

    for bi in 0..bi_n {
        for bx in 0..bx_n {
            for bz in 0..bz_n {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    writer.abort();
                    return Err("Cancelled".into());
                }
                let samp = writer.brick_sampling(bi, bx, bz);
                let req = samp.expanded(pad_xy, pad_xy, pad_z, &survey);
                let input_sub = store.read_brick(req);
                let dip = compute_structure_tensor_slopes_brick(&input_sub, &dip_cfg);
                let filtered =
                    dip_steered_median_filter(&input_sub, &dip.dip_il, &dip.dip_xl, radius_xy);
                let trimmed = trim_sub_brick(
                    &filtered,
                    samp.il_start - req.il_start,
                    samp.xl_start - req.xl_start,
                    samp.z_start - req.z_start,
                    samp.n_il(),
                    samp.n_xl(),
                    samp.n_z(),
                );
                writer
                    .write_brick(bi, bx, bz, &trimmed)
                    .map_err(|e| e.to_string())?;
                done_bricks += 1;
                set_progress_range(progress_pct, done_bricks, total_bricks, 0, 85);
            }
        }
    }

    set_progress_range(progress_pct, total_bricks, total_bricks, 0, 85);
    writer
        .finish_with_progress(cancel, progress_pct, 85, 100)
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::RustCpuBackend;
    use seis_io::{SyntheticConfig, generate_synthetic_volume};

    #[test]
    fn streaming_attribute_to_sbrk_matches_full_cube_for_halo_and_full_z_attributes() {
        let vol = generate_synthetic_volume(&SyntheticConfig {
            n_il: 26,
            n_xl: 22,
            n_z: 48,
            ..Default::default()
        });
        let full_in = vol.read_brick(vol.survey().full_sampling());
        let dt_ms = vol.survey().z.step;
        let backend: Arc<dyn ComputeBackend> = Arc::new(RustCpuBackend);
        let prog = AtomicU32::new(0);

        let kinds = [
            AttributeKind::Envelope,
            AttributeKind::RmsEnergy { half_window: 4 },
            AttributeKind::Bandpass {
                low_hz: 10.0,
                high_hz: 45.0,
            },
            AttributeKind::Similarity {
                il_stepout: 1,
                xl_stepout: 1,
                z_half_window: 3,
            },
            AttributeKind::Sobel { z_half_window: 2 },
        ];

        for (idx, kind) in kinds.iter().enumerate() {
            let expected = backend.compute_brick(&full_in, kind, dt_ms);
            let out_path = std::env::temp_dir().join(format!(
                "seistect_stream_attr_{}_{idx}.sbrk",
                std::process::id()
            ));
            let streamed = compute_attribute_to_sbrk(
                &vol,
                &backend,
                kind,
                dt_ms,
                &out_path,
                16,
                None,
                Some(&prog),
            )
            .expect("stream attribute to .sbrk");
            assert_eq!(prog.load(Ordering::Relaxed), 100);
            let actual = streamed.read_brick(streamed.survey().full_sampling());
            assert_eq!(expected.data.len(), actual.data.len());
            let mut max_err = 0.0f32;
            for (&a, &b) in expected.data.iter().zip(actual.data.iter()) {
                max_err = max_err.max((a - b).abs());
            }
            assert!(
                max_err < 1e-4,
                "streaming mismatch for {kind:?}: max_err={max_err}"
            );
            drop(streamed);
            let _ = std::fs::remove_file(&out_path);
        }
    }

    #[test]
    fn streaming_gst_dip_to_sbrk_matches_full_cube() {
        let vol = generate_synthetic_volume(&SyntheticConfig {
            n_il: 24,
            n_xl: 22,
            n_z: 40,
            ..Default::default()
        });
        let cfg = DipConfig {
            smooth_xy: 1,
            smooth_z: 2,
            max_dip: 3.0,
        };
        let full_in = vol.read_brick(vol.survey().full_sampling());
        let expected = compute_structure_tensor_dip(&full_in, &cfg);

        let base = std::env::temp_dir().join(format!("seistect_stream_gst_{}", std::process::id()));
        let paths = [
            base.with_extension("il.sbrk"),
            base.with_extension("xl.sbrk"),
            base.with_extension("mag.sbrk"),
            base.with_extension("coh.sbrk"),
            base.with_extension("ch.sbrk"),
        ];
        let path_refs: [&Path; 5] = [
            &paths[0], &paths[1], &paths[2], &paths[3], &paths[4],
        ];
        let streamed =
            compute_gst_dip_set_to_sbrk(&vol, &cfg, path_refs, 16, None, None).expect("gst stream");
        let got_mag = streamed.dip_magnitude.read_brick(vol.survey().full_sampling());
        let got_coh = streamed.coherence.read_brick(vol.survey().full_sampling());

        let max_mag_err = expected
            .dip_magnitude
            .data
            .iter()
            .zip(got_mag.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_coh_err = expected
            .coherence
            .data
            .iter()
            .zip(got_coh.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        assert!(max_mag_err < 1e-3, "dip_mag err={max_mag_err}");
        assert!(max_coh_err < 1e-3, "coherence err={max_coh_err}");

        drop(streamed);
        for p in &paths {
            let _ = std::fs::remove_file(p);
        }
    }
}
