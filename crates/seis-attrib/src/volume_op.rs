use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Instant;

use seis_core::{TrcKeyZSampling, VolumeBrick};
use seis_io::{InMemoryVolume, VolumeRole, VolumeStore};

use crate::backend::{ComputeBackend, RustCpuBackend};
use crate::dip::{DipConfig, compute_structure_tensor_dip, dip_steered_median_filter};
use crate::spec::AttributeKind;
use crate::spectral::GsdMode;
use crate::streaming::{
    compute_attribute_to_sbrk, compute_dip_steered_median_to_sbrk, compute_gst_dip_set_to_sbrk,
};

/// Unified parameter bag for all 19 SeisTect 3D seismic attribute & structural operators.
/// Shared by the headless agent kernel, live GPUI async job runner, and Command Palette popovers.
#[derive(Debug, Clone, Default)]
pub struct VolumeOpParams {
    pub operator: String,
    pub output_name: Option<String>,
    pub half_window: Option<usize>,
    pub low_hz: Option<f32>,
    pub high_hz: Option<f32>,
    pub freq_hz: Option<f32>,
    pub cycles: Option<f32>,
    pub phase_deg: Option<f32>,
    pub correlation: Option<bool>,
    pub max_filter_len: Option<f32>,
    pub il_stepout: Option<usize>,
    pub xl_stepout: Option<usize>,
    pub radius_xy: Option<usize>,
    pub smooth_xy: Option<usize>,
    pub smooth_z: Option<usize>,
    pub max_dip: Option<f32>,
}

/// Strongly-typed resolved operator parsed from [`VolumeOpParams`].
#[derive(Debug, Clone)]
pub enum ResolvedVolumeOp {
    GstDipSet {
        config: DipConfig,
        base_name: String,
    },
    DipSteeredMedian {
        radius_xy: usize,
        out_name: String,
    },
    SingleAttribute {
        kind: AttributeKind,
        role: VolumeRole,
        out_name: String,
    },
}

/// Single output volume produced by [`execute_volume_op`].
pub struct ComputedVolumeOutput {
    pub name: String,
    pub role: VolumeRole,
    pub storage_label: String,
    pub provenance: String,
    pub store: Arc<dyn VolumeStore>,
    pub sbrk_path: Option<PathBuf>,
    pub default_colormap: &'static str,
    pub symmetric: bool,
}

/// Full result returned by [`execute_volume_op`].
pub struct VolumeOpResult {
    pub operator_label: String,
    pub outputs: Vec<ComputedVolumeOutput>,
    pub elapsed_ms: f32,
}

fn sanitize_filename(name: &str) -> String {
    let clean: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if clean.is_empty() {
        "attr_vol".to_string()
    } else {
        clean
    }
}

pub fn derive_volume_prefix(input_name: &str) -> String {
    if input_name.contains("F3") {
        "F3".to_string()
    } else {
        input_name
            .split('(')
            .next()
            .unwrap_or("Seis")
            .trim()
            .replace(' ', "_")
    }
}

/// Parse & validate a [`VolumeOpParams`] request into a [`ResolvedVolumeOp`] with consistent
/// parameter clamping, role selection, and default naming.
pub fn resolve_volume_op(
    params: &VolumeOpParams,
    input_name: &str,
) -> Result<ResolvedVolumeOp, String> {
    let op_lc = params.operator.trim().to_ascii_lowercase();
    let pfx = derive_volume_prefix(input_name);
    let custom_name = params
        .output_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);

    if op_lc == "gst_dip_set" || op_lc == "dip_set" || op_lc == "gst_dip" {
        let sxy = params.smooth_xy.unwrap_or(2).clamp(1, 8);
        let sz = params.smooth_z.unwrap_or(4).clamp(1, 16);
        let md = params.max_dip.unwrap_or(3.0).clamp(0.5, 10.0);
        let base_name = custom_name.unwrap_or_else(|| format!("{pfx}_GST_{sxy}x{sz}"));
        return Ok(ResolvedVolumeOp::GstDipSet {
            config: DipConfig {
                smooth_xy: sxy,
                smooth_z: sz,
                max_dip: md,
            },
            base_name,
        });
    }

    if op_lc == "dip_steered_median" || op_lc == "dip_filter" {
        let r = params.radius_xy.unwrap_or(1).clamp(1, 3);
        let out_name = custom_name.unwrap_or_else(|| format!("{pfx}_DipMedian_r{r}"));
        return Ok(ResolvedVolumeOp::DipSteeredMedian {
            radius_xy: r,
            out_name,
        });
    }

    let (kind, default_suffix, role) = match op_lc.as_str() {
        "envelope" => (
            AttributeKind::Envelope,
            "Envelope".to_string(),
            VolumeRole::Attribute,
        ),
        "rms" | "rms_energy" => {
            let hw = params.half_window.unwrap_or(6).clamp(1, 64);
            (
                AttributeKind::RmsEnergy { half_window: hw },
                format!("RMS_w{hw}"),
                VolumeRole::Attribute,
            )
        }
        "sweetness" => (
            AttributeKind::Sweetness,
            "Sweetness".to_string(),
            VolumeRole::Attribute,
        ),
        "rai" | "relative_acoustic_impedance" => {
            let lc = params.low_hz.unwrap_or(6.0).clamp(2.0, 25.0);
            (
                AttributeKind::RelativeAcousticImpedance { low_cut_hz: lc },
                format!("RAI_{lc:.0}Hz"),
                VolumeRole::Attribute,
            )
        }
        "gsd" | "spectral" => {
            let f = params.freq_hz.unwrap_or(20.0).clamp(2.0, 125.0);
            let c = params.cycles.unwrap_or(3.0).clamp(1.0, 20.0);
            let ph = params.phase_deg.unwrap_or(0.0).clamp(-180.0, 180.0);
            let corr = params.correlation.unwrap_or(false);
            let m = if corr {
                GsdMode::Correlation
            } else {
                GsdMode::Convolution
            };
            let mf = params.max_filter_len.unwrap_or(0.5).clamp(0.0, 2.0);
            let tag = if corr { "Corr" } else { "Conv" };
            (
                AttributeKind::Gsd {
                    freq_hz: f,
                    cycles: c,
                    phase_deg: ph,
                    mode: m,
                    max_filter_len: mf,
                },
                format!("GSD_{f:.0}Hz_{c:.0}c_{tag}"),
                VolumeRole::Attribute,
            )
        }
        "bandpass" | "bp" => {
            let lo = params.low_hz.unwrap_or(10.0).clamp(1.0, 120.0);
            let hi = params.high_hz.unwrap_or(45.0).clamp(lo + 2.0, 125.0);
            (
                AttributeKind::Bandpass {
                    low_hz: lo,
                    high_hz: hi,
                },
                format!("BP_{lo:.0}_{hi:.0}Hz"),
                VolumeRole::Attribute,
            )
        }
        "inst_freq" | "instantaneous_frequency" => (
            AttributeKind::InstantaneousFrequency,
            "InstFreq".to_string(),
            VolumeRole::Attribute,
        ),
        "inst_phase" | "instantaneous_phase" => (
            AttributeKind::InstantaneousPhase,
            "InstPhase".to_string(),
            VolumeRole::Attribute,
        ),
        "apparent_polarity" | "polarity" => (
            AttributeKind::ApparentPolarity,
            "AppPolarity".to_string(),
            VolumeRole::Attribute,
        ),
        "deriv1" | "first_derivative" => (
            AttributeKind::FirstDerivative,
            "Deriv1".to_string(),
            VolumeRole::Attribute,
        ),
        "deriv2" | "second_derivative" => (
            AttributeKind::SecondDerivative,
            "Deriv2".to_string(),
            VolumeRole::Attribute,
        ),
        "similarity" | "coherence" => {
            let il = params.il_stepout.unwrap_or(1).clamp(1, 4);
            let xl = params.xl_stepout.unwrap_or(1).clamp(1, 4);
            let zw = params.half_window.unwrap_or(6).clamp(1, 32);
            (
                AttributeKind::Similarity {
                    il_stepout: il,
                    xl_stepout: xl,
                    z_half_window: zw,
                },
                format!("Sim_{il}x{xl}x{zw}"),
                VolumeRole::StructureCoherence,
            )
        }
        "dip_guided_variance" | "dip_var" => {
            let r = params.radius_xy.unwrap_or(1).clamp(1, 2);
            let zw = params.half_window.unwrap_or(4).clamp(1, 24);
            (
                AttributeKind::DipGuidedVariance {
                    radius_xy: r,
                    z_half_window: zw,
                },
                format!("DipVar_r{r}_w{zw}"),
                VolumeRole::StructureCoherence,
            )
        }
        "sobel" | "sobel_3d" => {
            let zw = params.half_window.unwrap_or(2).clamp(0, 16);
            (
                AttributeKind::Sobel { z_half_window: zw },
                format!("Sobel_w{zw}"),
                VolumeRole::StructureCoherence,
            )
        }
        "chaos" => {
            let sxy = params.smooth_xy.unwrap_or(2).clamp(1, 8);
            let sz = params.smooth_z.unwrap_or(4).clamp(1, 16);
            (
                AttributeKind::Chaos {
                    smooth_xy: sxy,
                    smooth_z: sz,
                },
                format!("Chaos_{sxy}x{sz}"),
                VolumeRole::Attribute,
            )
        }
        "curv_pos" | "curvature_pos" => {
            let sxy = params.smooth_xy.unwrap_or(2).clamp(1, 8);
            let sz = params.smooth_z.unwrap_or(2).clamp(1, 16);
            (
                AttributeKind::CurvatureMostPos {
                    smooth_xy: sxy,
                    smooth_z: sz,
                },
                format!("CurvPos_{sxy}x{sz}"),
                VolumeRole::Attribute,
            )
        }
        "curv_neg" | "curvature_neg" => {
            let sxy = params.smooth_xy.unwrap_or(2).clamp(1, 8);
            let sz = params.smooth_z.unwrap_or(2).clamp(1, 16);
            (
                AttributeKind::CurvatureMostNeg {
                    smooth_xy: sxy,
                    smooth_z: sz,
                },
                format!("CurvNeg_{sxy}x{sz}"),
                VolumeRole::Attribute,
            )
        }
        other => {
            return Err(format!(
                "Unknown operator '{other}'. Supported: envelope, rms, sweetness, rai, gsd, bandpass, inst_freq, inst_phase, apparent_polarity, deriv1, deriv2, similarity, dip_guided_variance, sobel, chaos, curv_pos, curv_neg, dip_steered_median, gst_dip_set"
            ));
        }
    };

    let out_name = custom_name.unwrap_or_else(|| format!("{pfx}_{default_suffix}"));
    Ok(ResolvedVolumeOp::SingleAttribute {
        kind,
        role,
        out_name,
    })
}

/// Execute any resolved 3D volume operator, streaming brick-by-brick to `.sbrk` on disk whenever
/// `sbrk_dir` is provided (keeping peak RAM bounded even on multi-GB surveys), or computing
/// directly into memory when `sbrk_dir` is `None`.
#[allow(clippy::too_many_arguments)]
pub fn execute_volume_op(
    store: &dyn VolumeStore,
    input_name: &str,
    resolved: &ResolvedVolumeOp,
    backend: Option<Arc<dyn ComputeBackend>>,
    sbrk_dir: Option<&Path>,
    brick_dim: usize,
    cancel: Option<&AtomicBool>,
    progress_pct: Option<&AtomicU32>,
) -> Result<VolumeOpResult, String> {
    let t0 = Instant::now();
    let survey = store.survey().clone();
    let dt_ms = survey.z.step.max(1.0);
    let backend: Arc<dyn ComputeBackend> =
        backend.unwrap_or_else(|| Arc::new(RustCpuBackend));

    if let Some(dir) = sbrk_dir {
        let _ = std::fs::create_dir_all(dir);
    }

    match resolved {
        ResolvedVolumeOp::GstDipSet { config, base_name } => {
            let prov = format!(
                "GST ({}x{}) from {input_name}",
                config.smooth_xy, config.smooth_z
            );
            let outputs = if let Some(dir) = sbrk_dir {
                let stem = sanitize_filename(base_name);
                let paths = [
                    dir.join(format!("{stem}_DipIL.sbrk")),
                    dir.join(format!("{stem}_DipXL.sbrk")),
                    dir.join(format!("{stem}_DipMag.sbrk")),
                    dir.join(format!("{stem}_Coherence.sbrk")),
                    dir.join(format!("{stem}_Chaos.sbrk")),
                ];
                let path_refs: [&Path; 5] = [
                    paths[0].as_path(),
                    paths[1].as_path(),
                    paths[2].as_path(),
                    paths[3].as_path(),
                    paths[4].as_path(),
                ];
                let set = compute_gst_dip_set_to_sbrk(
                    store,
                    config,
                    path_refs,
                    brick_dim,
                    cancel,
                    progress_pct,
                )?;
                let lbl = format!("MMAP {brick_dim}³ GST");
                vec![
                    ComputedVolumeOutput {
                        name: format!("{base_name}_DipIL"),
                        role: VolumeRole::DipInline,
                        storage_label: lbl.clone(),
                        provenance: prov.clone(),
                        store: Arc::new(set.dip_il),
                        sbrk_path: Some(paths[0].clone()),
                        default_colormap: VolumeRole::DipInline.default_colormap().name(),
                        symmetric: VolumeRole::DipInline.is_symmetric(),
                    },
                    ComputedVolumeOutput {
                        name: format!("{base_name}_DipXL"),
                        role: VolumeRole::DipCrossline,
                        storage_label: lbl.clone(),
                        provenance: prov.clone(),
                        store: Arc::new(set.dip_xl),
                        sbrk_path: Some(paths[1].clone()),
                        default_colormap: VolumeRole::DipCrossline.default_colormap().name(),
                        symmetric: VolumeRole::DipCrossline.is_symmetric(),
                    },
                    ComputedVolumeOutput {
                        name: format!("{base_name}_DipMag"),
                        role: VolumeRole::DipMagnitude,
                        storage_label: lbl.clone(),
                        provenance: prov.clone(),
                        store: Arc::new(set.dip_magnitude),
                        sbrk_path: Some(paths[2].clone()),
                        default_colormap: VolumeRole::DipMagnitude.default_colormap().name(),
                        symmetric: VolumeRole::DipMagnitude.is_symmetric(),
                    },
                    ComputedVolumeOutput {
                        name: format!("{base_name}_Coherence"),
                        role: VolumeRole::StructureCoherence,
                        storage_label: lbl.clone(),
                        provenance: prov.clone(),
                        store: Arc::new(set.coherence),
                        sbrk_path: Some(paths[3].clone()),
                        default_colormap: VolumeRole::StructureCoherence.default_colormap().name(),
                        symmetric: VolumeRole::StructureCoherence.is_symmetric(),
                    },
                    ComputedVolumeOutput {
                        name: format!("{base_name}_Chaos"),
                        role: VolumeRole::Attribute,
                        storage_label: lbl,
                        provenance: prov,
                        store: Arc::new(set.chaos),
                        sbrk_path: Some(paths[4].clone()),
                        default_colormap: "Inferno",
                        symmetric: false,
                    },
                ]
            } else {
                if let Some(p) = progress_pct {
                    p.store(15, Ordering::Relaxed);
                }
                let in_brick = store.read_brick(TrcKeyZSampling::full(&survey));
                let dip = compute_structure_tensor_dip(&in_brick, config);
                if let Some(p) = progress_pct {
                    p.store(100, Ordering::Relaxed);
                }
                let make = |suffix: &str, role: VolumeRole, brick: VolumeBrick| ComputedVolumeOutput {
                    name: format!("{base_name}_{suffix}"),
                    role,
                    storage_label: "RAM GST".to_string(),
                    provenance: prov.clone(),
                    store: Arc::new(InMemoryVolume::new(survey.clone(), brick)),
                    sbrk_path: None,
                    default_colormap: role.default_colormap().name(),
                    symmetric: role.is_symmetric(),
                };
                vec![
                    make("DipIL", VolumeRole::DipInline, dip.dip_il),
                    make("DipXL", VolumeRole::DipCrossline, dip.dip_xl),
                    make("DipMag", VolumeRole::DipMagnitude, dip.dip_magnitude),
                    make("Coherence", VolumeRole::StructureCoherence, dip.coherence),
                    make("Chaos", VolumeRole::Attribute, dip.chaos),
                ]
            };

            Ok(VolumeOpResult {
                operator_label: "gst_dip_set".to_string(),
                outputs,
                elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
            })
        }

        ResolvedVolumeOp::DipSteeredMedian {
            radius_xy,
            out_name,
        } => {
            let prov = format!("Dip-Steered Median (r={radius_xy}) from {input_name}");
            let output = if let Some(dir) = sbrk_dir {
                let path = dir.join(format!("{}.sbrk", sanitize_filename(out_name)));
                let bv = compute_dip_steered_median_to_sbrk(
                    store,
                    *radius_xy,
                    &path,
                    brick_dim,
                    cancel,
                    progress_pct,
                )?;
                ComputedVolumeOutput {
                    name: out_name.clone(),
                    role: VolumeRole::Attribute,
                    storage_label: format!("MMAP {brick_dim}³ DSM"),
                    provenance: prov,
                    store: Arc::new(bv),
                    sbrk_path: Some(path),
                    default_colormap: VolumeRole::SeismicRaw.default_colormap().name(),
                    symmetric: true,
                }
            } else {
                if let Some(p) = progress_pct {
                    p.store(20, Ordering::Relaxed);
                }
                let in_brick = store.read_brick(TrcKeyZSampling::full(&survey));
                let dip = compute_structure_tensor_dip(&in_brick, &DipConfig::default());
                let filtered =
                    dip_steered_median_filter(&in_brick, &dip.dip_il, &dip.dip_xl, *radius_xy);
                if let Some(p) = progress_pct {
                    p.store(100, Ordering::Relaxed);
                }
                ComputedVolumeOutput {
                    name: out_name.clone(),
                    role: VolumeRole::Attribute,
                    storage_label: "RAM DSM".to_string(),
                    provenance: prov,
                    store: Arc::new(InMemoryVolume::new(survey, filtered)),
                    sbrk_path: None,
                    default_colormap: VolumeRole::SeismicRaw.default_colormap().name(),
                    symmetric: true,
                }
            };
            Ok(VolumeOpResult {
                operator_label: "dip_steered_median".to_string(),
                outputs: vec![output],
                elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
            })
        }

        ResolvedVolumeOp::SingleAttribute {
            kind,
            role,
            out_name,
        } => {
            let prov = format!("{} from {input_name}", kind.display_name());
            let output = if let Some(dir) = sbrk_dir {
                let path = dir.join(format!("{}.sbrk", sanitize_filename(out_name)));
                let bv = compute_attribute_to_sbrk(
                    store,
                    &backend,
                    kind,
                    dt_ms,
                    &path,
                    brick_dim,
                    cancel,
                    progress_pct,
                )?;
                ComputedVolumeOutput {
                    name: out_name.clone(),
                    role: *role,
                    storage_label: format!("MMAP {brick_dim}³ ATTR"),
                    provenance: prov,
                    store: Arc::new(bv),
                    sbrk_path: Some(path),
                    default_colormap: kind.default_colormap().name(),
                    symmetric: kind.is_symmetric(),
                }
            } else {
                if let Some(p) = progress_pct {
                    p.store(25, Ordering::Relaxed);
                }
                let in_brick = store.read_brick(TrcKeyZSampling::full(&survey));
                let out_brick = backend.compute_brick(&in_brick, kind, dt_ms);
                if let Some(p) = progress_pct {
                    p.store(100, Ordering::Relaxed);
                }
                ComputedVolumeOutput {
                    name: out_name.clone(),
                    role: *role,
                    storage_label: "RAM ATTR".to_string(),
                    provenance: prov,
                    store: Arc::new(InMemoryVolume::new(survey, out_brick)),
                    sbrk_path: None,
                    default_colormap: kind.default_colormap().name(),
                    symmetric: kind.is_symmetric(),
                }
            };
            Ok(VolumeOpResult {
                operator_label: kind.display_name().to_string(),
                outputs: vec![output],
                elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
            })
        }
    }
}
