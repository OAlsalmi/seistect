//! Milestone 4: **Stage-Cached 8-Stage Self-Improving Seismic Interpretation Orchestrator**.
//!
//! Chains SeisTect's Pure-Mojo ABI v3 & Rust geophysical algorithms across 3 physical domains
//! (`Original` -> `Unfaulted` -> `Flattened/Wheeler` -> `Original`) with explicit stage caching,
//! quantitative cross-algorithm oracles, composite quality scoring `Q ∈ [0, 100]`, deterministic
//! parameter self-tuning, and strict monotonic rollback whenever an adjustment regresses.
//!
//! Pipeline Stages:
//! - **Stage 0 (Original):** Spectrum QC + Hann-windowed `kx-ky` Footprint Audit/Notch + Hale SOF Diffusion
//! - **Stage 1 (Original):** 3D GST Dip/Coherence/Chaos + Reflector Convergence + 360° FaultLikelihood + Wu & Fomel OSV + Wu & Hale Unconformity Likelihood
//! - **Stage 2 (Original):** Falsification-gated Salt Mask + Hale Fault Skinning + Fault Oracle + Wu & Hale 3D DTW Throw & Unfaulting
//! - **Stage 3 (Original):** Polarity-independent Unconformity Ridge Extraction + Unconformity Truncation Oracle
//! - **Stage 4 (Original/Unfaulted):** Unconformity-bounded Multi-Horizon Pure-Mojo MHE Stack + Cutoffs & Heave Polygons
//! - **Stage 5 (Original -> Flattened):** Horizon- & Fault-Constrained Global RGT Flattening + RGT Oracle
//! - **Stage 6 (Flattened Stratal):** Flattened Sweetness + Curvature + Multi-Scale Frangi Vesselness -> Closed Bank-to-Bank Channel Polygons + Channel Oracle -> Exact `RGT⁻¹` Unwarp
//! - **Stage 7 (Original):** Fault-Aware Closures + Gated Gas DHIs + Global Framework Oracle + Composite Score `Q`

use std::collections::HashSet;

use rayon::prelude::*;
use seis_attrib::{
    AmplitudeSpectrum, DipConfig, FaultLikelihoodKernel, FootprintAudit, SeismicFaciesResult,
    UnconformityLikelihoodSet, compute_amplitude_spectrum, compute_curvature_3d,
    compute_fault_osv_brick, compute_footprint_suppress_brick, compute_frangi_vesselness_brick,
    compute_gas_chimney_brick, compute_local_chaos_texture_brick, compute_seismic_facies_clusters,
    compute_sof_diffusion_brick, compute_structure_tensor_dip,
    compute_unconformity_likelihood_brick, detect_acquisition_footprint_score,
};
use seis_core::{SurvInfo, VolumeBrick};
use seis_interp::{
    AutoStratigraphyConfig, ChannelDetectParams, DhiDetectContext, FaultExtractParams,
    FaultOracleReport, FaultSurface, FlattenedChannelDetection, FlattenedChannelInputs, Geobody3D,
    GeologicalStructure, Horizon3D, HorizonOracleReport, OrientedFaultInputs, Polygon3D,
    PolygonalFaultTierReport, RgtOracleReport, RgtUnitsMode, SequenceStratigraphyReport,
    StratigraphicFrameworkOracleReport, StratigraphyInputs, UnconformityOracleReport,
    UnfaultConfig, UnfaultResult, WellBore, WellHorizonTieReport, analyze_clinoforms_and_wheeler,
    auto_interpret_stratigraphy, detect_carbonate_mounds, detect_channels_flattened,
    detect_gas_chimneys, detect_gas_dhi_anomalies_gated, detect_horizon_closures_with_faults,
    detect_mtc_slumps, detect_polygonal_fault_tiers, detect_salt_diapirs,
    detect_unconformity_horizons, extract_fault_skins, extract_fault_surfaces_oriented,
    intersect_fault_with_horizon, promote_facies_sequence_boundaries, tie_horizons_to_wells,
    verify_rgt_oracle, verify_stratigraphic_framework_oracle, verify_unconformity_oracle,
};
use seis_ops::{
    BackendPolicy, BrickView, BrickViewMut, ExecContext, KernelCtx, OpError, OperatorRegistry,
    ParamMap, ParamValue, ProgressScope,
};
use serde::{Deserialize, Serialize};

use crate::extra_ops::{
    compute_reflector_convergence_from_dip, compute_sweetness_brick, eval_brick_kernel_in_mem,
};
use crate::phase3_ops::{
    MheAnchorHint, MheStackConfig, extract_mhe_horizon_stack_recon, solve_rgt_rust_fallback,
    unfault_volume_with_mojo_or_rust,
};

fn default_max_chimneys() -> usize {
    3
}

fn default_max_mtcs() -> usize {
    3
}

fn default_max_mounds() -> usize {
    3
}

/// Tunable parameter state for all 8 stages of the self-improving recipe.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecipeParams {
    // Scope gates
    pub include_surfaces: bool,
    pub include_faults: bool,
    pub include_channels: bool,
    pub include_salt_dhi: bool,
    pub include_closures: bool,

    // Stage 0: Adaptive Conditioning
    pub enable_conditioning: bool,
    pub enable_footprint_notch: bool,
    pub footprint_strength: f32,
    pub sof_sigma: f32,
    pub sof_ep_power: f32,

    // Stage 1: Orientation & Discontinuities
    pub fl_strike_steps: usize,
    pub fl_dip_steps: usize,
    pub osv_patch_radius: usize,
    pub osv_seed_min: f32,
    pub ul_sigma_xy: f32,
    pub ul_sigma_z: f32,
    pub ul_sat_angle_deg: f32,

    // Stage 2: Fault Skins, Salt, Gas Chimneys & Unfaulting
    pub max_faults: usize,
    pub fault_min_dip_deg: f32,
    pub fault_min_cross_angle_deg: f32,
    pub enable_unfaulting: bool,
    pub max_throw_samples: usize,
    #[serde(default = "default_max_chimneys")]
    pub max_chimneys: usize,

    // Stage 3: Unconformities
    pub max_unconformities: usize,
    pub min_unconformity_discordance_deg: f32,

    // Stage 4: Multi-Horizon MHE Stack
    pub use_mhe_stack: bool,
    pub max_horizons: usize,
    pub mhe_max_shift_um: usize,
    pub mhe_ex_iters: usize,

    // Stage 5: Constrained Global RGT Flattening
    pub enable_rgt_flatten: bool,
    pub rgt_horizon_weight: f32,
    pub rgt_cg_iters: usize,

    // Stage 6: Flattened Frangi Channels, MTC Slumps & Carbonate Mounds
    pub max_channels: usize,
    pub channel_sigma_threshold: f32,
    pub frangi_sigma_min: f32,
    pub frangi_sigma_max: f32,
    #[serde(default = "default_max_mtcs")]
    pub max_mtcs: usize,
    #[serde(default = "default_max_mounds")]
    pub max_mounds: usize,

    // Stage 7: Salt / Gas DHIs / Closures
    pub max_salts: usize,
    pub max_gas: usize,
    pub max_closures: usize,

    // Self-improvement budget
    pub self_improve_passes: usize,
}

impl Default for RecipeParams {
    fn default() -> Self {
        Self {
            include_surfaces: true,
            include_faults: true,
            include_channels: true,
            include_salt_dhi: true,
            include_closures: true,
            enable_conditioning: true,
            enable_footprint_notch: false,
            footprint_strength: 0.75,
            sof_sigma: 1.4,
            sof_ep_power: 4.0,
            fl_strike_steps: 8,
            fl_dip_steps: 5,
            osv_patch_radius: 5,
            osv_seed_min: 0.14,
            ul_sigma_xy: 2.5,
            ul_sigma_z: 5.5,
            ul_sat_angle_deg: 20.0,
            max_faults: 12,
            fault_min_dip_deg: 28.0,
            fault_min_cross_angle_deg: 24.0,
            enable_unfaulting: true,
            max_throw_samples: 16,
            max_chimneys: default_max_chimneys(),
            max_unconformities: 2,
            min_unconformity_discordance_deg: 5.0,
            use_mhe_stack: true,
            max_horizons: 7,
            mhe_max_shift_um: 10,
            mhe_ex_iters: 10,
            enable_rgt_flatten: true,
            rgt_horizon_weight: 0.85,
            rgt_cg_iters: 40,
            max_channels: 4,
            channel_sigma_threshold: 1.55,
            frangi_sigma_min: 1.0,
            frangi_sigma_max: 3.5,
            max_mtcs: default_max_mtcs(),
            max_mounds: default_max_mounds(),
            max_salts: 3,
            max_gas: 4,
            max_closures: 2,
            self_improve_passes: 2,
        }
    }
}

/// Audit record for one Tier-1 self-improvement iteration (including rollback telemetry).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelfTuneRecord {
    pub pass_idx: usize,
    pub rule_id: String,
    pub rerun_from_stage: u8,
    pub diagnosis: String,
    pub action: String,
    pub score_before: f32,
    pub score_after: f32,
    pub accepted: bool,
    pub rolled_back: bool,
}

/// Complete best-scoring output bundle from [`run_self_improving_recipe`].
pub struct SelfImprovingRecipeOutput {
    pub params: RecipeParams,
    pub composite_score_q: f32,
    pub passes_executed: usize,
    pub tune_history: Vec<SelfTuneRecord>,
    pub used_mojo_stages: Vec<String>,
    pub spec: AmplitudeSpectrum,
    pub footprint_audit: FootprintAudit,
    pub conditioned_seismic: VolumeBrick,
    pub dip_il: VolumeBrick,
    pub dip_xl: VolumeBrick,
    pub dip_mag: VolumeBrick,
    pub coherence: VolumeBrick,
    pub osv_score: Option<VolumeBrick>,
    pub ul_likelihood: Option<VolumeBrick>,
    pub chimney_likelihood: Option<VolumeBrick>,
    pub chaos_texture: Option<VolumeBrick>,
    pub sweetness: Option<VolumeBrick>,
    pub kneg: Option<VolumeBrick>,
    pub unfault_res: Option<UnfaultResult>,
    pub rgt_map: Option<VolumeBrick>,
    pub flattened_seismic: Option<VolumeBrick>,
    pub rgt_oracle: Option<RgtOracleReport>,
    pub accepted_faults: Vec<(FaultSurface, GeologicalStructure, FaultOracleReport)>,
    pub rejected_fault_diagnostics: Vec<String>,
    pub salts: Vec<(Geobody3D, GeologicalStructure)>,
    pub gas_chimneys: Vec<(Geobody3D, GeologicalStructure)>,
    pub unconformity_oracles: Vec<UnconformityOracleReport>,
    pub horizons: Vec<Horizon3D>,
    pub horizon_oracles: Vec<HorizonOracleReport>,
    pub unconformity_count: usize,
    pub healed_dropouts: usize,
    pub heave_polygons: Vec<Polygon3D>,
    pub well_ties: Option<WellHorizonTieReport>,
    pub polygonal_tiers: Vec<PolygonalFaultTierReport>,
    pub polygonal_structures: Vec<GeologicalStructure>,
    pub sequence_stratigraphy: Option<SequenceStratigraphyReport>,
    pub clinoform_structures: Vec<GeologicalStructure>,
    pub flattened_channels: Vec<FlattenedChannelDetection>,
    pub mtc_slumps: Vec<(Geobody3D, GeologicalStructure)>,
    pub carbonate_mounds: Vec<(Geobody3D, Polygon3D, GeologicalStructure)>,
    pub facies_result: Option<SeismicFaciesResult>,
    pub closures: Vec<(Polygon3D, GeologicalStructure)>,
    pub gas: Vec<(Geobody3D, GeologicalStructure)>,
    pub framework: StratigraphicFrameworkOracleReport,
}

/// Stage-cached intermediate state enabling fast partial re-runs from any stage `0..=7`.
#[derive(Default)]
struct RecipeStageCache {
    // Stage 0
    s_cond: Option<VolumeBrick>,
    spec: Option<AmplitudeSpectrum>,
    footprint_audit: Option<FootprintAudit>,

    // Stage 1
    dip_il: Option<VolumeBrick>,
    dip_xl: Option<VolumeBrick>,
    dip_mag: Option<VolumeBrick>,
    coherence: Option<VolumeBrick>,
    rc_brick: Option<VolumeBrick>,
    fl_raw: Option<VolumeBrick>,
    fl_strike: Option<VolumeBrick>,
    fl_dip: Option<VolumeBrick>,
    osv_score: Option<VolumeBrick>,
    osv_strike: Option<VolumeBrick>,
    osv_dip: Option<VolumeBrick>,
    ul_set: Option<UnconformityLikelihoodSet>,
    chimney_likelihood: Option<VolumeBrick>,
    chaos_texture: Option<VolumeBrick>,

    // Stage 2
    accepted_faults: Option<Vec<(FaultSurface, GeologicalStructure, FaultOracleReport)>>,
    rejected_fault_diagnostics: Vec<String>,
    salts: Option<Vec<(Geobody3D, GeologicalStructure)>>,
    gas_chimneys: Option<Vec<(Geobody3D, GeologicalStructure)>>,
    unfault_res: Option<Option<UnfaultResult>>,

    // Stage 3
    unconformities: Option<Vec<Horizon3D>>,
    unconformity_oracles: Vec<UnconformityOracleReport>,

    // Stage 4
    horizons: Option<Vec<Horizon3D>>,
    horizon_oracles: Vec<HorizonOracleReport>,
    unconformity_count: usize,
    healed_dropouts: usize,
    heave_polygons: Vec<Polygon3D>,
    well_ties: Option<WellHorizonTieReport>,

    // Stage 5
    rgt_map: Option<Option<VolumeBrick>>,
    flattened_seismic: Option<Option<VolumeBrick>>,
    rgt_oracle: Option<Option<RgtOracleReport>>,
    polygonal_tiers: Vec<PolygonalFaultTierReport>,
    polygonal_structures: Vec<GeologicalStructure>,
    sequence_stratigraphy: Option<SequenceStratigraphyReport>,
    clinoform_structures: Vec<GeologicalStructure>,

    // Stage 6
    sweetness: Option<Option<VolumeBrick>>,
    kneg: Option<Option<VolumeBrick>>,
    flattened_channels: Option<Vec<FlattenedChannelDetection>>,
    mtc_slumps: Option<Vec<(Geobody3D, GeologicalStructure)>>,
    carbonate_mounds: Option<Vec<(Geobody3D, Polygon3D, GeologicalStructure)>>,

    // Stage 7
    facies_result: Option<SeismicFaciesResult>,
    closures: Option<Vec<(Polygon3D, GeologicalStructure)>>,
    gas: Option<Vec<(Geobody3D, GeologicalStructure)>>,
    framework: Option<StratigraphicFrameworkOracleReport>,
    composite_q: f32,
}

impl RecipeStageCache {
    fn invalidate_from(&mut self, stage: u8) {
        if stage == 0 {
            self.s_cond = None;
            self.spec = None;
            self.footprint_audit = None;
        }
        if stage <= 1 {
            self.dip_il = None;
            self.dip_xl = None;
            self.dip_mag = None;
            self.coherence = None;
            self.rc_brick = None;
            self.fl_raw = None;
            self.fl_strike = None;
            self.fl_dip = None;
            self.osv_score = None;
            self.osv_strike = None;
            self.osv_dip = None;
            self.ul_set = None;
            self.chimney_likelihood = None;
            self.chaos_texture = None;
        }
        if stage <= 2 {
            self.accepted_faults = None;
            self.rejected_fault_diagnostics.clear();
            self.salts = None;
            self.gas_chimneys = None;
            self.unfault_res = None;
        }
        if stage <= 3 {
            self.unconformities = None;
            self.unconformity_oracles.clear();
        }
        if stage <= 4 {
            self.horizons = None;
            self.horizon_oracles.clear();
            self.unconformity_count = 0;
            self.healed_dropouts = 0;
            self.heave_polygons.clear();
            self.well_ties = None;
        }
        if stage <= 5 {
            self.rgt_map = None;
            self.flattened_seismic = None;
            self.rgt_oracle = None;
            self.polygonal_tiers.clear();
            self.polygonal_structures.clear();
            self.sequence_stratigraphy = None;
            self.clinoform_structures.clear();
        }
        if stage <= 6 {
            self.sweetness = None;
            self.kneg = None;
            self.flattened_channels = None;
            self.mtc_slumps = None;
            self.carbonate_mounds = None;
        }
        if stage <= 7 {
            self.facies_result = None;
            self.closures = None;
            self.gas = None;
            self.framework = None;
        }
    }
}

/// Evaluate a registered `BrickKernel` via `OperatorRegistry` (preferring Pure-Mojo when mounted!),
/// falling back to `None` if unavailable.
fn try_eval_registry_brick(
    ops: Option<&OperatorRegistry>,
    op_id: &str,
    policy: BackendPolicy,
    inputs: &[&VolumeBrick],
    params: &ParamMap,
    survey: &SurvInfo,
    ctx: &ExecContext,
) -> Option<(Vec<VolumeBrick>, bool)> {
    let reg = ops?;
    let k = reg.resolve_brick_kernel(op_id, policy).ok()?;
    let is_mojo = k.backend_kind() == seis_ops::BackendKind::MojoCpu;
    let prep = k.prepare_erased(params, survey).ok()?;
    let first = *inputs.first()?;
    let n_out = k.descriptor().outputs.len().max(1);
    let mut outs: Vec<VolumeBrick> = (0..n_out)
        .map(|_| VolumeBrick::zeros(first.layout.n_il, first.layout.n_xl, first.layout.n_z))
        .collect();
    let in_views: Vec<BrickView<'_>> = inputs.iter().map(|b| BrickView::from_brick(b)).collect();
    let mut out_views: Vec<BrickViewMut<'_>> =
        outs.iter_mut().map(BrickViewMut::from_brick).collect();
    let scope = ctx.scope(0.0, 1.0, op_id);
    let kctx = KernelCtx {
        cancel: &ctx.cancel,
        progress: &scope,
        spacing: survey.kernel_spacing(),
    };
    k.eval_tile_erased(prep.as_ref(), &in_views, &mut out_views, &kctx)
        .ok()?;
    Some((outs, is_mojo))
}

/// Fast Rust 8-tap / linear column resampling for Stage 5 flattening (`S_src(U⁻¹(z_flat))`).
fn resample_flattened_from_rgt_rust(seismic: &VolumeBrick, rgt_idx: &VolumeBrick) -> VolumeBrick {
    let (n_il, n_xl, n_z) = (seismic.layout.n_il, seismic.layout.n_xl, seismic.layout.n_z);
    let sil = n_xl * n_z;
    let mut flat = vec![0.0f32; n_il * sil];
    flat.par_chunks_mut(sil).enumerate().for_each(|(il, slab)| {
        for xl in 0..n_xl {
            let src = seismic.trace(il, xl);
            let rtr = rgt_idx.trace(il, xl);
            let off = xl * n_z;
            let u_min = rtr[0];
            let u_max = rtr[n_z - 1];
            let mut k = 0usize;
            for zf in 0..n_z {
                let t = zf as f32;
                if t < u_min || t > u_max {
                    slab[off + zf] = 0.0;
                    continue;
                }
                while k + 1 < n_z - 1 && rtr[k + 1] < t {
                    k += 1;
                }
                let denom = (rtr[k + 1] - rtr[k]).max(1e-6);
                let frac = ((t - rtr[k]) / denom).clamp(0.0, 1.0);
                let z0 = k;
                let z1 = (k + 1).min(n_z - 1);
                let v = src[z0] * (1.0 - frac) + src[z1] * frac;
                slab[off + zf] = if v.is_finite() { v } else { 0.0 };
            }
        }
    });
    VolumeBrick::from_vec(n_il, n_xl, n_z, flat)
}

/// Compute composite multi-oracle quality score `Q ∈ [0.0, 100.0]`.
pub fn compute_composite_score_q(
    framework: &StratigraphicFrameworkOracleReport,
    unconformity_oracles: &[UnconformityOracleReport],
    unfault_res: Option<&UnfaultResult>,
    rgt_oracle: Option<&RgtOracleReport>,
    channels: &[FlattenedChannelDetection],
) -> f32 {
    let horizons_failed = framework
        .horizons_total
        .saturating_sub(framework.horizons_passed)
        .max(framework.horizon_reports.iter().filter(|r| !r.passed).count());
    let h_pass_ratio = if framework.horizons_total > 0 {
        (framework.horizons_total.saturating_sub(horizons_failed)) as f32
            / framework.horizons_total as f32
    } else {
        1.0
    };
    let fw_sc = if horizons_failed > 0 {
        (framework.framework_score.clamp(0.0, 1.0) * (0.45 + 0.55 * h_pass_ratio)).clamp(0.0, 1.0)
    } else {
        framework.framework_score.clamp(0.0, 1.0)
    };
    let fault_sc = if framework.fault_reports.is_empty() {
        1.0
    } else {
        framework
            .fault_reports
            .iter()
            .map(|r| if r.passed { r.quality_score } else { 0.0 })
            .sum::<f32>()
            / framework.fault_reports.len() as f32
    };
    let unconf_sc = if unconformity_oracles.is_empty() {
        0.82
    } else {
        unconformity_oracles
            .iter()
            .map(|u| if u.passed { u.quality_score } else { 0.1 })
            .sum::<f32>()
            / unconformity_oracles.len() as f32
    };
    let unfault_sc = match unfault_res {
        Some(u) if u.oracle.faults_evaluated > 0 => u.oracle.quality_score.clamp(0.0, 1.0),
        _ => 0.72,
    };
    let rgt_sc = rgt_oracle
        .map(|r| r.quality_score.clamp(0.0, 1.0))
        .unwrap_or(1.0);
    let chan_sc = if channels.is_empty() {
        0.85 // neutral if no channels present
    } else {
        let sum: f32 = channels
            .iter()
            .map(|c| {
                let pen = if c.oracle.footprint_suspect { 0.40 } else { 0.0 };
                (c.oracle.quality_score - pen).clamp(0.0, 1.0)
            })
            .sum();
        sum / channels.len() as f32
    };

    let mut raw = 0.35 * fw_sc
        + 0.15 * fault_sc
        + 0.10 * unconf_sc
        + 0.15 * unfault_sc
        + 0.15 * rgt_sc
        + 0.10 * chan_sc;
    if horizons_failed > 0 {
        raw -= (0.045 * horizons_failed as f32).min(0.22);
    }
    if !framework.passed {
        // A failed global framework oracle must incur an honest penalty and cannot score >= 75.
        let contra_pen = 0.10 + (0.05 * framework.contradictions.len() as f32).min(0.20);
        raw = (raw - contra_pen).min(0.72);
    }
    (raw * 100.0).clamp(0.0, 100.0)
}

/// Derive volume-agnostic stratigraphic seed anchors `(il, xl, z_idx)` from whatever well
/// formation markers exist in the workspace (zero formation-name hardcoding).
///
/// Markers sharing the same normalized name across multiple wells are grouped so each unique
/// formation top yields a single representative interior well anchor (preventing duplicate seeds
/// on dipping reflectors across a multi-well survey).
fn extract_well_anchor_hints(wells: &[WellBore], survey: &SurvInfo) -> Vec<MheAnchorHint> {
    if wells.is_empty() || survey.n_z() < 8 {
        return Vec::new();
    }
    let z_step = survey.z.step.max(1e-5);
    let n_il_f = survey.n_il() as f32;
    let n_xl_f = survey.n_xl() as f32;
    let n_z_max = (survey.n_z().saturating_sub(3)) as f32;
    let mid_il = 0.5 * n_il_f;
    let mid_xl = 0.5 * n_xl_f;

    let mut by_marker: std::collections::BTreeMap<String, Vec<(f32, f32, f32)>> =
        std::collections::BTreeMap::new();
    for (wi, w) in wells.iter().enumerate() {
        if w.trajectory.is_empty() || w.markers.is_empty() {
            continue;
        }
        for (mi, m) in w.markers.iter().enumerate() {
            if !m.z_value.is_finite() {
                continue;
            }
            let z_idx = (m.z_value - survey.z.start) / z_step;
            if z_idx < 2.0 || z_idx > n_z_max {
                continue;
            }
            let Some(&nearest) = w.trajectory.iter().min_by(|a, b| {
                (a[2] - z_idx)
                    .abs()
                    .total_cmp(&(b[2] - z_idx).abs())
            }) else {
                continue;
            };
            let (il_f, xl_f) = (nearest[0], nearest[1]);
            if !il_f.is_finite()
                || !xl_f.is_finite()
                || il_f < 1.0
                || il_f >= n_il_f - 1.0
                || xl_f < 1.0
                || xl_f >= n_xl_f - 1.0
            {
                continue;
            }
            let key = {
                let norm = m.name.trim().to_ascii_lowercase();
                if norm.is_empty() {
                    format!("__anon_{wi}_{mi}")
                } else {
                    norm
                }
            };
            by_marker.entry(key).or_default().push((il_f, xl_f, z_idx));
        }
    }

    let mut hints: Vec<MheAnchorHint> = Vec::with_capacity(by_marker.len());
    for mut pts in by_marker.into_values() {
        // Choose the most interior well penetration (furthest from survey edges) so MHE propagates
        // outward cleanly in all 4 directions without edge truncation bias.
        pts.sort_by(|a, b| {
            let da = ((a.0 - mid_il) / n_il_f.max(1.0)).hypot((a.1 - mid_xl) / n_xl_f.max(1.0));
            let db = ((b.0 - mid_il) / n_il_f.max(1.0)).hypot((b.1 - mid_xl) / n_xl_f.max(1.0));
            da.total_cmp(&db)
        });
        let (il, xl, z) = pts[0];
        hints.push(MheAnchorHint {
            il: Some(il),
            xl: Some(xl),
            z,
        });
    }
    hints.sort_by(|a, b| a.z.total_cmp(&b.z));
    hints
}

/// Evaluate all cached stages `0..=7` lazily (recomputing only invalidated `None` stages).
#[allow(clippy::too_many_arguments)]
fn evaluate_cached_stages(
    raw_recon: &VolumeBrick,
    survey: &SurvInfo,
    existing_faults: &[FaultSurface],
    wells: &[WellBore],
    params: &RecipeParams,
    ops: Option<&OperatorRegistry>,
    policy: BackendPolicy,
    start_structure_id: usize,
    start_geobody_id: usize,
    cache: &mut RecipeStageCache,
    used_mojo: &mut HashSet<String>,
    ctx: &ExecContext,
) -> Result<(), OpError> {
    let (n_il, n_xl, n_z) = (
        raw_recon.layout.n_il,
        raw_recon.layout.n_xl,
        raw_recon.layout.n_z,
    );

    // -------------------------------------------------------------------------
    // STAGE 0: Signal Audit + Acquisition Footprint Notch + Hale SOF Diffusion
    // -------------------------------------------------------------------------
    if cache.s_cond.is_none() {
        ctx.check_cancelled()?;
        let spec = compute_amplitude_spectrum(raw_recon, survey.z.step.max(1.0));
        let fp_audit = detect_acquisition_footprint_score(raw_recon);
        let apply_fp = params.enable_footprint_notch
            || (params.enable_conditioning && fp_audit.footprint_detected);
        let fp_strength = if params.enable_footprint_notch {
            params.footprint_strength
        } else {
            fp_audit.recommended_strength
        };
        let after_fp = if apply_fp && fp_strength > 0.05 {
            compute_footprint_suppress_brick(raw_recon, fp_strength, 0.12, 3.0)
        } else {
            raw_recon.clone()
        };

        let s_cond = if params.enable_conditioning && params.sof_sigma > 0.3 {
            let sof_p = ParamMap::new()
                .with("sigma", ParamValue::Float(params.sof_sigma))
                .with("ep_power", ParamValue::Float(params.sof_ep_power))
                .with("cg_iters", ParamValue::Int(12));
            if let Some((mut outs, is_mojo)) = try_eval_registry_brick(
                ops,
                "seis.attrib.sof_diffusion",
                policy,
                &[&after_fp],
                &sof_p,
                survey,
                ctx,
            ) && !outs.is_empty()
            {
                if is_mojo {
                    used_mojo.insert("Stage0:SOF_Diffusion".into());
                }
                outs.remove(0)
            } else {
                compute_sof_diffusion_brick(&after_fp, None, params.sof_sigma, params.sof_ep_power, 12)
            }
        } else {
            after_fp
        };

        cache.spec = Some(spec);
        cache.footprint_audit = Some(fp_audit);
        cache.s_cond = Some(s_cond);
    }
    let s_cond = cache.s_cond.as_ref().unwrap();
    let spec = cache.spec.as_ref().unwrap();

    // -------------------------------------------------------------------------
    // STAGE 1: Orientation, 360° FaultLikelihood + OSV, Unconformity Likelihood
    // -------------------------------------------------------------------------
    if cache.dip_il.is_none() {
        ctx.check_cancelled()?;
        let gst_p = ParamMap::new()
            .with("smooth_xy", ParamValue::Int(2))
            .with("smooth_z", ParamValue::Int(4))
            .with("max_dip", ParamValue::Float(3.0));
        let (dip_il, dip_xl, dip_mag, coh) = if let Some((mut outs, is_mojo)) =
            try_eval_registry_brick(
                ops,
                "seis.attrib.gst_dip_set",
                policy,
                &[s_cond],
                &gst_p,
                survey,
                ctx,
            ) && outs.len() >= 4
        {
            if is_mojo {
                used_mojo.insert("Stage1:GST_Dip".into());
            }
            let c = outs.remove(3);
            let dm = outs.remove(2);
            let dx = outs.remove(1);
            let di = outs.remove(0);
            (di, dx, dm, c)
        } else {
            let d = compute_structure_tensor_dip(s_cond, &DipConfig::default());
            (d.dip_il, d.dip_xl, d.dip_magnitude, d.coherence)
        };
        let rc_brick = compute_reflector_convergence_from_dip(&dip_il, &dip_xl);

        // 360° Right-Hand-Rule Fault Likelihood + Wu & Fomel OSV
        let need_fl = params.include_faults || params.include_surfaces;
        let (fl_raw, fl_strike, fl_dip, osv_score, osv_strike, osv_dip) = if need_fl {
            let fl_params = ParamMap::new()
                .with(
                    "min_dip_deg",
                    ParamValue::Float(params.fault_min_dip_deg.clamp(25.0, 60.0)),
                )
                .with("max_dip_deg", ParamValue::Float(87.0))
                .with("strike_steps", ParamValue::Int(params.fl_strike_steps as i64))
                .with("dip_steps", ParamValue::Int(params.fl_dip_steps as i64))
                .with("thin", ParamValue::Bool(false));
            if let Ok(mut flv) = eval_brick_kernel_in_mem(
                &FaultLikelihoodKernel::new(),
                &[s_cond],
                &fl_params,
                survey,
                ctx,
            ) && flv.len() >= 3
            {
                let fd = flv.remove(2);
                let fs = flv.remove(1);
                let fl = flv.remove(0);

                let osv_p = ParamMap::new()
                    .with("patch_radius", ParamValue::Int(params.osv_patch_radius as i64))
                    .with("normal_radius", ParamValue::Int(2))
                    .with("seed_min", ParamValue::Float(params.osv_seed_min))
                    .with("seed_spacing", ParamValue::Int(3))
                    .with("thin", ParamValue::Bool(true));
                let (osc, ost, odp) = if let Some((mut outs, is_mojo)) = try_eval_registry_brick(
                    ops,
                    "seis.attrib.fault_osv",
                    policy,
                    &[&fl, &fs, &fd],
                    &osv_p,
                    survey,
                    ctx,
                ) && outs.len() >= 3
                {
                    if is_mojo {
                        used_mojo.insert("Stage1:Fault_OSV".into());
                    }
                    let dp = outs.remove(2);
                    let st = outs.remove(1);
                    let sc = outs.remove(0);
                    (sc, st, dp)
                } else {
                    let r = compute_fault_osv_brick(
                        &fl,
                        &fs,
                        &fd,
                        params.osv_patch_radius,
                        2,
                        params.osv_seed_min,
                        3,
                        true,
                    );
                    (r.score, r.strike_deg, r.dip_deg)
                };
                (Some(fl), Some(fs), Some(fd), Some(osc), Some(ost), Some(odp))
            } else {
                (None, None, None, None, None, None)
            }
        } else {
            (None, None, None, None, None, None)
        };

        // Wu & Hale (2015) Asymmetric Unconformity Likelihood
        let ul_set = if params.include_surfaces && params.max_unconformities > 0 {
            let ul_p = ParamMap::new()
                .with("sigma_xy", ParamValue::Float(params.ul_sigma_xy))
                .with("sigma_z", ParamValue::Float(params.ul_sigma_z))
                .with("sat_angle_deg", ParamValue::Float(params.ul_sat_angle_deg))
                .with("power", ParamValue::Float(1.5));
            if let Some((mut outs, is_mojo)) = try_eval_registry_brick(
                ops,
                "seis.attrib.unconformity_likelihood",
                policy,
                &[s_cond],
                &ul_p,
                survey,
                ctx,
            ) && outs.len() >= 3
            {
                if is_mojo {
                    used_mojo.insert("Stage1:Unconformity_Likelihood".into());
                }
                let ang = outs.remove(2);
                let th = outs.remove(1);
                let ul = outs.remove(0);
                Some(UnconformityLikelihoodSet {
                    likelihood: ul,
                    thinned: th,
                    discordance_deg: ang,
                })
            } else {
                Some(compute_unconformity_likelihood_brick(
                    s_cond,
                    survey,
                    params.ul_sigma_xy,
                    params.ul_sigma_z,
                    params.ul_sat_angle_deg,
                    1.5,
                ))
            }
        } else {
            None
        };

        // 3D Gas Chimney Likelihood (Mojo Op 14 / Rust fallback)
        let chimney_likelihood = if params.include_salt_dhi && params.max_chimneys > 0 {
            ctx.check_cancelled()?;
            let gc_p = ParamMap::new()
                .with("z_half", ParamValue::Int(8))
                .with("ring_radius", ParamValue::Int(4));
            if let Some((mut outs, is_mojo)) = try_eval_registry_brick(
                ops,
                "seis.attrib.gas_chimney",
                policy,
                &[s_cond],
                &gc_p,
                survey,
                ctx,
            ) && !outs.is_empty()
            {
                if is_mojo {
                    used_mojo.insert("Stage1:Gas_Chimney".into());
                }
                Some(outs.remove(0))
            } else {
                Some(compute_gas_chimney_brick(s_cond, 8, 4))
            }
        } else {
            None
        };

        // 3D Local Chaos & Texture (Mojo Op 15 / Rust fallback; feeds MTC slumps & 3D Seismic Facies)
        ctx.check_cancelled()?;
        let chaos_p = ParamMap::new()
            .with("r_xy", ParamValue::Int(2))
            .with("r_z", ParamValue::Int(3));
        let chaos_texture = if let Some((mut outs, is_mojo)) = try_eval_registry_brick(
            ops,
            "seis.attrib.local_chaos_texture",
            policy,
            &[s_cond],
            &chaos_p,
            survey,
            ctx,
        ) && !outs.is_empty()
        {
            if is_mojo {
                used_mojo.insert("Stage1:Local_Chaos_Texture".into());
            }
            Some(outs.remove(0))
        } else {
            Some(compute_local_chaos_texture_brick(s_cond, 2, 3))
        };

        cache.dip_il = Some(dip_il);
        cache.dip_xl = Some(dip_xl);
        cache.dip_mag = Some(dip_mag);
        cache.coherence = Some(coh);
        cache.rc_brick = Some(rc_brick);
        cache.fl_raw = fl_raw;
        cache.fl_strike = fl_strike;
        cache.fl_dip = fl_dip;
        cache.osv_score = osv_score;
        cache.osv_strike = osv_strike;
        cache.osv_dip = osv_dip;
        cache.ul_set = ul_set;
        cache.chimney_likelihood = chimney_likelihood;
        cache.chaos_texture = chaos_texture;
    }

    let dip_il = cache.dip_il.as_ref().unwrap();
    let dip_xl = cache.dip_xl.as_ref().unwrap();
    let dip_mag = cache.dip_mag.as_ref().unwrap();
    let coh = cache.coherence.as_ref().unwrap();
    let rc_brick = cache.rc_brick.as_ref().unwrap();

    // -------------------------------------------------------------------------
    // STAGE 2: Salt Diapir Mask + Hale Fault Skinning + Wu & Hale 3D Unfaulting
    // -------------------------------------------------------------------------
    let mut next_st = start_structure_id;
    let mut next_gb = start_geobody_id;
    if cache.accepted_faults.is_none() {
        ctx.check_cancelled()?;
        let mut accepted = Vec::new();
        let mut rejected_diag = Vec::new();
        if params.include_faults && params.max_faults > 0 {
            let mut f_in = OrientedFaultInputs::new(s_cond);
            f_in.coherence = Some(coh);
            f_in.dip_il = Some(dip_il);
            f_in.dip_xl = Some(dip_xl);
            f_in.min_dip_deg = params.fault_min_dip_deg;
            f_in.min_bedding_cross_angle_deg = params.fault_min_cross_angle_deg;
            if let (Some(osc), Some(ost), Some(odp)) = (
                cache.osv_score.as_ref(),
                cache.osv_strike.as_ref(),
                cache.osv_dip.as_ref(),
            ) {
                f_in.fault_likelihood = Some(osc);
                f_in.fault_strike_deg = Some(ost);
                f_in.fault_dip_deg = Some(odp);
                let f_params = FaultExtractParams {
                    max_faults: params.max_faults,
                    start_structure_id: next_st,
                    volume_label: "OSV Fault Skinning".into(),
                    ..Default::default()
                };
                let skin_res = extract_fault_skins(&f_in, survey, &f_params);
                accepted = skin_res.accepted;
                rejected_diag = skin_res.rejected_diagnostics;
                if accepted.len() < params.max_faults.min(2) {
                    // Supplement with oriented PCA fault extraction on raw FL when OSV skins are sparse
                    f_in.fault_likelihood = cache.fl_raw.as_ref();
                    f_in.fault_strike_deg = cache.fl_strike.as_ref();
                    f_in.fault_dip_deg = cache.fl_dip.as_ref();
                    let orient_res = extract_fault_surfaces_oriented(
                        &f_in,
                        survey,
                        &FaultExtractParams {
                            max_faults: params.max_faults,
                            start_structure_id: next_st + accepted.len(),
                            volume_label: "Oriented Fault Likelihood".into(),
                            ..Default::default()
                        },
                    );
                    for (mut flt, mut st, rep) in orient_res.accepted {
                        if accepted.len() >= params.max_faults {
                            break;
                        }
                        let too_close = accepted.iter().any(|(_, existing_st, _)| {
                            let di = existing_st.focus_grid[0] as f32 - st.focus_grid[0] as f32;
                            let dx = existing_st.focus_grid[1] as f32 - st.focus_grid[1] as f32;
                            di.hypot(dx) < 6.0
                        });
                        if !too_close {
                            let idx_f = accepted.len() + 1;
                            let nm = format!("Fault {idx_f}");
                            flt.name = nm.clone();
                            st.name = nm.clone();
                            st.id = next_st + accepted.len();
                            for m in &mut st.members {
                                if let seis_interp::GeometryRef::Fault(fnm) = m {
                                    *fnm = nm.clone();
                                }
                            }
                            accepted.push((flt, st, rep));
                        }
                    }
                    if accepted.is_empty() {
                        rejected_diag.extend(orient_res.rejected_diagnostics);
                    }
                }
            } else {
                let orient_res = extract_fault_surfaces_oriented(
                    &f_in,
                    survey,
                    &FaultExtractParams {
                        max_faults: params.max_faults,
                        start_structure_id: next_st,
                        ..Default::default()
                    },
                );
                accepted = orient_res.accepted;
                rejected_diag = orient_res.rejected_diagnostics;
            }
        }
        next_st += accepted.len();

        let salts = if params.include_salt_dhi && params.max_salts > 0 {
            detect_salt_diapirs(
                s_cond,
                Some(coh),
                Some(dip_mag),
                survey,
                36,
                params.max_salts,
                next_gb,
                next_st,
            )
        } else {
            Vec::new()
        };
        let salt_bodies_s2: Vec<Geobody3D> = salts.iter().map(|(gb, _)| gb.clone()).collect();
        let gas_chimneys = if params.include_salt_dhi && params.max_chimneys > 0 {
            detect_gas_chimneys(
                s_cond,
                cache.chimney_likelihood.as_ref(),
                Some(coh),
                None,
                &salt_bodies_s2,
                survey,
                params.max_chimneys,
                next_gb + salts.len(),
                next_st + salts.len(),
            )
        } else {
            Vec::new()
        };

        // Wu & Hale (2016) 3D Fault Throw + Unfaulting when verified faults exist!
        let active_faults: Vec<FaultSurface> = if !accepted.is_empty() {
            accepted.iter().map(|(f, _, _)| f.clone()).collect()
        } else {
            existing_faults.to_vec()
        };
        let unfault_opt = if params.enable_unfaulting && !active_faults.is_empty() {
            let ucfg = UnfaultConfig {
                max_throw_samples: params.max_throw_samples,
                cg_iters: 180,
                ..Default::default()
            };
            match unfault_volume_with_mojo_or_rust(
                s_cond,
                &active_faults,
                Some(dip_il),
                Some(dip_xl),
                survey,
                &ucfg,
                ops,
                policy,
                ctx,
            ) {
                Ok((ures, used_m)) => {
                    if used_m {
                        used_mojo.insert("Stage2:Unfault_3D".into());
                    }
                    Some(ures)
                }
                Err(OpError::Cancelled) => return Err(OpError::Cancelled),
                Err(_) => None,
            }
        } else {
            None
        };

        cache.accepted_faults = Some(accepted);
        cache.rejected_fault_diagnostics = rejected_diag;
        cache.salts = Some(salts);
        cache.gas_chimneys = Some(gas_chimneys);
        cache.unfault_res = Some(unfault_opt);
    }

    let accepted_faults = cache.accepted_faults.as_ref().unwrap();
    let salts = cache.salts.as_ref().unwrap();
    let gas_chimneys = cache.gas_chimneys.as_ref().unwrap();
    let salt_bodies: Vec<Geobody3D> = salts.iter().map(|(gb, _)| gb.clone()).collect();
    let mut salt_and_chimney_bodies = salt_bodies.clone();
    salt_and_chimney_bodies.extend(gas_chimneys.iter().map(|(gb, _)| gb.clone()));
    let recon_faults: Vec<FaultSurface> = if !accepted_faults.is_empty() {
        accepted_faults.iter().map(|(f, _, _)| f.clone()).collect()
    } else {
        existing_faults.to_vec()
    };
    next_st = start_structure_id + accepted_faults.len() + salts.len() + gas_chimneys.len();
    next_gb = start_geobody_id + salts.len() + gas_chimneys.len();

    // -------------------------------------------------------------------------
    // STAGE 3: Polarity-Independent Unconformity Surfaces + Unconformity Oracle
    // -------------------------------------------------------------------------
    if cache.unconformities.is_none() {
        ctx.check_cancelled()?;
        let mut unconfs = Vec::new();
        let mut u_oracles = Vec::new();
        if params.include_surfaces && params.max_unconformities > 0 && params.max_horizons > 0 {
            let mut ucfg = AutoStratigraphyConfig::default();
            ucfg.max_unconformities = params.max_unconformities;
            ucfg.max_horizons = params.max_horizons;
            ucfg.min_unconformity_discordance_deg = params.min_unconformity_discordance_deg;
            ucfg.dominant_freq_hz = (spec.dominant_freq_hz > 2.0).then_some(spec.dominant_freq_hz);
            let strat_in = StratigraphyInputs {
                seismic: s_cond,
                dip_il: Some(dip_il),
                dip_xl: Some(dip_xl),
                coherence: Some(coh),
                fault_likelihood: cache.osv_score.as_ref().or(cache.fl_raw.as_ref()),
                reflector_convergence: Some(rc_brick),
                unconformity_likelihood: cache.ul_set.as_ref().map(|u| &u.likelihood),
                faults: &recon_faults,
                exclude_geobodies: &salt_and_chimney_bodies,
            };
            unconfs = detect_unconformity_horizons(&strat_in, survey, &ucfg);
            for u in &unconfs {
                u_oracles.push(verify_unconformity_oracle(
                    u,
                    s_cond,
                    Some(dip_il),
                    Some(dip_xl),
                    cache.ul_set.as_ref().map(|x| &x.likelihood),
                    survey,
                    params.min_unconformity_discordance_deg,
                ));
            }
        }
        cache.unconformities = Some(unconfs);
        cache.unconformity_oracles = u_oracles;
    }
    let unconfs = cache.unconformities.as_ref().unwrap();

    // -------------------------------------------------------------------------
    // STAGE 4: Unconformity-Bounded Multi-Horizon MHE Stack (or Stratigraphy)
    // -------------------------------------------------------------------------
    if cache.horizons.is_none() {
        ctx.check_cancelled()?;
        let mut horizons = Vec::new();
        let mut h_oracles = Vec::new();
        let mut heave_polys = Vec::new();
        let mut unconf_cnt = unconfs.len();
        let mut healed = 0usize;

        if params.include_surfaces && params.max_horizons > 0 {
            let want_conf = params.max_horizons.saturating_sub(unconfs.len());
            if params.use_mhe_stack && want_conf > 0 {
                // Auto-size MHE DTW lag to cover the largest detected fault throw!
                let max_est_throw = cache
                    .unfault_res
                    .as_ref()
                    .and_then(|o| o.as_ref())
                    .map(|u| {
                        u.throw_field
                            .summaries
                            .iter()
                            .map(|s| s.max_abs_throw_samples)
                            .fold(0.0f32, f32::max)
                    })
                    .unwrap_or(0.0);
                let um_auto = ((max_est_throw * 1.3).ceil() as usize)
                    .max(params.mhe_max_shift_um)
                    .clamp(6, 32);

                let anchor_hints = extract_well_anchor_hints(wells, survey);
                let mcfg = MheStackConfig {
                    num_horizons: want_conf,
                    use_multigrid: true,
                    max_shift_um: um_auto,
                    ex_iters: params.mhe_ex_iters,
                    dominant_freq_hz: (spec.dominant_freq_hz > 2.0)
                        .then_some(spec.dominant_freq_hz),
                    anchor_hints,
                    ..Default::default()
                };
                let mres = extract_mhe_horizon_stack_recon(
                    s_cond,
                    dip_il,
                    dip_xl,
                    coh,
                    unconfs,
                    &recon_faults,
                    &salt_and_chimney_bodies,
                    survey,
                    &mcfg,
                    ops,
                    policy,
                    ctx,
                )?;
                if mres.used_mojo_mhe {
                    used_mojo.insert("Stage4:MHE_Stack".into());
                }
                horizons = mres.horizons;
                h_oracles = mres.oracle_reports;
                heave_polys = mres.heave_polygons;
                unconf_cnt = mres.unconformity_count;
            } else {
                let mut scfg = AutoStratigraphyConfig::default();
                scfg.max_horizons = params.max_horizons;
                scfg.max_unconformities = params.max_unconformities;
                scfg.min_unconformity_discordance_deg = params.min_unconformity_discordance_deg;
                scfg.dominant_freq_hz =
                    (spec.dominant_freq_hz > 2.0).then_some(spec.dominant_freq_hz);
                let strat_in = StratigraphyInputs {
                    seismic: s_cond,
                    dip_il: Some(dip_il),
                    dip_xl: Some(dip_xl),
                    coherence: Some(coh),
                    fault_likelihood: cache.osv_score.as_ref().or(cache.fl_raw.as_ref()),
                    reflector_convergence: Some(rc_brick),
                    unconformity_likelihood: cache.ul_set.as_ref().map(|u| &u.likelihood),
                    faults: &recon_faults,
                    exclude_geobodies: &salt_bodies,
                };
                let sr = auto_interpret_stratigraphy(&strat_in, survey, &scfg);
                horizons = sr.horizons;
                h_oracles = sr.oracle_reports;
                unconf_cnt = sr.unconformity_count;
                healed = sr.healed_dropout_cells_total;
                for flt in &recon_faults {
                    for hor in &horizons {
                        if let Some(cut) = intersect_fault_with_horizon(flt, hor, survey)
                            && let Some(poly) = cut.to_polygon_3d(flt.color)
                        {
                            heave_polys.push(poly);
                        }
                    }
                }
            }
        }
        let well_ties = (!wells.is_empty())
            .then(|| tie_horizons_to_wells(&horizons, wells, survey, 60.0));
        cache.horizons = Some(horizons);
        cache.horizon_oracles = h_oracles;
        cache.unconformity_count = unconf_cnt;
        cache.healed_dropouts = healed;
        cache.heave_polygons = heave_polys;
        cache.well_ties = well_ties;
    }

    let horizons = cache.horizons.as_ref().unwrap();
    next_st += horizons.len();

    // -------------------------------------------------------------------------
    // STAGE 5: Salt-Masked Global RGT Flattening + Polygonal Fault Tiers + Wheeler / Clinoforms
    // -------------------------------------------------------------------------
    if cache.rgt_map.is_none() {
        ctx.check_cancelled()?;
        let (rgt_opt_owned, flat_opt_owned, rgt_rep_owned) =
            if params.enable_rgt_flatten && n_il >= 6 && n_xl >= 6 && n_z >= 12 {
                // Prepare horizon mean-Z targets sorted shallow -> deep
                let mut hor_targets: Vec<(&Horizon3D, f32)> = horizons
                    .iter()
                    .filter_map(|h| {
                        let mut sum = 0.0f64;
                        let mut c = 0usize;
                        for &z in h.z_grid.iter() {
                            if z.is_finite() {
                                sum += z as f64;
                                c += 1;
                            }
                        }
                        (c >= 12).then(|| (h, (sum / c as f64) as f32))
                    })
                    .collect();
                hor_targets.sort_by(|a, b| a.1.total_cmp(&b.1));

                // Build voxel-level salt mask so chaotic salt dips never pull host horizons
                // and RGT interpolates smoothly across diapir interiors.
                let salt_mask_vec = if !salt_bodies.is_empty() {
                    let mut m = vec![false; n_il * n_xl * n_z];
                    for gb in &salt_bodies {
                        for [gi, gx, gz] in &gb.voxels {
                            let (i, x, z) = (gi as usize, gx as usize, gz as usize);
                            if i < n_il && x < n_xl && z < n_z {
                                m[(i * n_xl + x) * n_z + z] = true;
                            }
                        }
                    }
                    Some(m)
                } else {
                    None
                };

                let scope5 = ProgressScope::root(ctx.progress.clone(), "Stage 5: Constrained RGT");
                // Do NOT project deep-only faults as full-column 2D walls (which freezes shallow
                // unfaulted strata above deep faults and causes vertical seams in RGT/Flattened views);
                // `hor_targets` + dip slopes already honor structural offsets cleanly per Z level.
                let rgt_brick = solve_rgt_rust_fallback(
                    dip_il,
                    dip_xl,
                    &hor_targets,
                    None,
                    salt_mask_vec.as_deref(),
                    params.rgt_cg_iters.clamp(12, 80),
                    params.rgt_horizon_weight,
                    [1, 1, 1],
                    ctx,
                    &scope5,
                )?;
                let flat_seis = resample_flattened_from_rgt_rust(s_cond, &rgt_brick);
                let rgt_rep = verify_rgt_oracle(&rgt_brick, horizons, survey);
                (Some(rgt_brick), Some(flat_seis), Some(rgt_rep))
            } else {
                (None, None, None)
            };

        let (polygonal_tiers, polygonal_structures) =
            if let Some(osv_or_fl) = cache.osv_score.as_ref().or(cache.fl_raw.as_ref()) {
                detect_polygonal_fault_tiers(
                    osv_or_fl,
                    rgt_opt_owned.as_ref(),
                    s_cond,
                    survey,
                    next_st,
                )
            } else {
                (Vec::new(), Vec::new())
            };

        let (sequence_stratigraphy, clinoform_structures) = if let Some(ref rgt) = rgt_opt_owned {
            let (rep, sts) = analyze_clinoforms_and_wheeler(
                s_cond,
                dip_il,
                dip_xl,
                rgt,
                unconfs,
                survey,
                next_st + polygonal_structures.len(),
            );
            (Some(rep), sts)
        } else {
            (None, Vec::new())
        };

        cache.rgt_map = Some(rgt_opt_owned);
        cache.flattened_seismic = Some(flat_opt_owned);
        cache.rgt_oracle = Some(rgt_rep_owned);
        cache.polygonal_tiers = polygonal_tiers;
        cache.polygonal_structures = polygonal_structures;
        cache.sequence_stratigraphy = sequence_stratigraphy;
        cache.clinoform_structures = clinoform_structures;
    }

    next_st += cache.polygonal_structures.len() + cache.clinoform_structures.len();

    // -------------------------------------------------------------------------
    // STAGE 6: Flattened-Domain Frangi Vesselness + Closed Channel Polygons + Unflatten
    // -------------------------------------------------------------------------
    if cache.flattened_channels.is_none() {
        ctx.check_cancelled()?;
        let orig_sweet = if params.include_channels {
            Some(compute_sweetness_brick(s_cond, survey.z.step.max(1.0)))
        } else {
            None
        };
        let orig_kneg = if params.include_channels {
            Some(compute_curvature_3d(dip_il, dip_xl, 1, 1).most_negative)
        } else {
            None
        };

        let channels = if params.include_channels && params.max_channels > 0 {
            let flat_seis_opt = cache.flattened_seismic.as_ref().and_then(|o| o.as_ref());
            let rgt_opt = cache.rgt_map.as_ref().and_then(|o| o.as_ref());
            let (work_seis, work_sweet, work_kneg, work_coh, map_back_rgt) =
                if let (Some(fs), Some(rgt)) = (flat_seis_opt, rgt_opt) {
                    let f_sw = compute_sweetness_brick(fs, survey.z.step.max(1.0));
                    let f_dip = compute_structure_tensor_dip(fs, &DipConfig::default());
                    let f_kn = compute_curvature_3d(&f_dip.dip_il, &f_dip.dip_xl, 1, 1).most_negative;
                    (fs, f_sw, f_kn, f_dip.coherence, Some(rgt))
                } else {
                    (
                        s_cond,
                        orig_sweet.clone().unwrap_or_else(|| compute_sweetness_brick(s_cond, survey.z.step.max(1.0))),
                        orig_kneg.clone().unwrap_or_else(|| compute_curvature_3d(dip_il, dip_xl, 1, 1).most_negative),
                        coh.clone(),
                        None,
                    )
                };

            // Multi-Scale 2D Frangi Vesselness on flattened stratal Sweetness (Mojo Op 13 / Rust fallback)
            let fv_p = ParamMap::new()
                .with("sigma_min", ParamValue::Float(params.frangi_sigma_min))
                .with("sigma_max", ParamValue::Float(params.frangi_sigma_max))
                .with("num_scales", ParamValue::Int(4))
                .with("beta", ParamValue::Float(0.5))
                .with("detect_bright", ParamValue::Bool(true));
            let frangi_v = if let Some((mut outs, is_mojo)) = try_eval_registry_brick(
                ops,
                "seis.attrib.frangi_vesselness",
                policy,
                &[&work_sweet],
                &fv_p,
                survey,
                ctx,
            ) && !outs.is_empty()
            {
                if is_mojo {
                    used_mojo.insert("Stage6:Frangi_Vesselness".into());
                }
                outs.remove(0)
            } else {
                compute_frangi_vesselness_brick(
                    &work_sweet,
                    params.frangi_sigma_min,
                    params.frangi_sigma_max,
                    4,
                    0.5,
                    true,
                )
                .vesselness
            };

            let ch_in = FlattenedChannelInputs {
                flattened_seismic: work_seis,
                flattened_sweetness: Some(&work_sweet),
                flattened_vesselness: Some(&frangi_v),
                flattened_coherence: Some(&work_coh),
                flattened_kneg: Some(&work_kneg),
                rgt_map: map_back_rgt,
                rgt_units: RgtUnitsMode::SampleIndex,
                unfault_map: None,
                exclude_geobodies: if map_back_rgt.is_none() {
                    &salt_bodies
                } else {
                    &[]
                },
            };
            let ch_params = ChannelDetectParams {
                sigma_threshold: params.channel_sigma_threshold,
                max_channels: params.max_channels,
                start_geobody_id: next_gb,
                start_structure_id: next_st,
                ..Default::default()
            };
            detect_channels_flattened(&ch_in, survey, &ch_params)
        } else {
            Vec::new()
        };

        let mtc_gb_start = next_gb + channels.len();
        let mtc_st_start = next_st + channels.len();
        let mtc_slumps = if params.max_mtcs > 0 {
            detect_mtc_slumps(
                s_cond,
                Some(coh),
                cache.chaos_texture.as_ref(),
                &salt_and_chimney_bodies,
                survey,
                params.max_mtcs,
                mtc_gb_start,
                mtc_st_start,
            )
        } else {
            Vec::new()
        };
        let mound_gb_start = mtc_gb_start + mtc_slumps.len();
        let mound_st_start = mtc_st_start + mtc_slumps.len();
        let carbonate_mounds = if params.max_mounds > 0 && !horizons.is_empty() {
            detect_carbonate_mounds(
                s_cond,
                horizons,
                Some(coh),
                &salt_bodies,
                survey,
                params.max_mounds,
                mound_gb_start,
                mound_st_start,
            )
        } else {
            Vec::new()
        };

        cache.sweetness = Some(orig_sweet);
        cache.kneg = Some(orig_kneg);
        cache.flattened_channels = Some(channels);
        cache.mtc_slumps = Some(mtc_slumps);
        cache.carbonate_mounds = Some(carbonate_mounds);
    }

    let channels = cache.flattened_channels.as_ref().unwrap();
    let mtc_cnt = cache.mtc_slumps.as_ref().map_or(0, Vec::len);
    let mound_cnt = cache.carbonate_mounds.as_ref().map_or(0, Vec::len);
    next_gb += channels.len() + mtc_cnt + mound_cnt;
    next_st += channels.len() + mtc_cnt + mound_cnt;

    // -------------------------------------------------------------------------
    // STAGE 7: 3D Seismic Facies Clustering, Sequence-Boundary Promotion, Closures, DHIs & Oracle Q
    // -------------------------------------------------------------------------
    if cache.framework.is_none() {
        ctx.check_cancelled()?;
        let rgt_opt = cache.rgt_map.as_ref().and_then(|o| o.as_ref());
        let facies_result = compute_seismic_facies_clusters(
            s_cond,
            Some(coh),
            Some(dip_mag),
            cache.chaos_texture.as_ref(),
            rgt_opt,
            survey,
            6,
            20,
        );

        // Paraconformity / regional sequence-boundary certification: when a conformable horizon
        // separates distinct 3D seismic facies packages with acoustic/texture contrast + subtle
        // angular discordance (`>= 2.2°`), promote it to `SurfaceKind::OnlapBase` (volume-agnostic!).
        if params.include_surfaces
            && params.max_unconformities > 0
            && facies_result.num_classes >= 2
            && let Some(horizons_mut) = cache.horizons.as_mut()
        {
            let existing_unconfs = horizons_mut
                .iter()
                .filter(|h| h.surface_kind.is_unconformity())
                .count();
            let promo_budget = params.max_unconformities.saturating_sub(existing_unconfs);
            if promo_budget > 0 {
                let promoted = promote_facies_sequence_boundaries(
                    horizons_mut,
                    &facies_result.facies_volume,
                    coh,
                    cache.chaos_texture.as_ref(),
                    dip_il,
                    dip_xl,
                    cache.ul_set.as_ref().map(|u| &u.likelihood),
                    survey,
                    promo_budget,
                );
                for rep in promoted {
                    if !cache
                        .unconformity_oracles
                        .iter()
                        .any(|u| u.horizon_name == rep.horizon_name)
                    {
                        cache.unconformity_oracles.push(rep);
                    }
                }
                cache.unconformity_count = horizons_mut
                    .iter()
                    .filter(|h| h.surface_kind.is_unconformity())
                    .count();
            }
        }

        let horizons_s7 = cache.horizons.as_ref().unwrap();
        let mut closures = Vec::new();
        if params.include_closures && params.max_closures > 0 {
            for hor in horizons_s7 {
                if hor.pick_count() >= 25 {
                    let found = detect_horizon_closures_with_faults(
                        hor,
                        &recon_faults,
                        survey,
                        1.2,
                        10,
                        params.max_closures,
                        next_st,
                    );
                    next_st += found.len();
                    closures.extend(found);
                }
            }
            // Keep the highest-confidence / best-defined traps across the stack (max 8 total)
            // so multi-horizon 3D views stay legible instead of piling dozens of overlapping slabs.
            let global_cap = (params.max_closures * 4).clamp(4, 12);
            if closures.len() > global_cap {
                closures.sort_by(|a, b| b.1.confidence.total_cmp(&a.1.confidence));
                closures.truncate(global_cap);
            }
        }
        let closure_polys: Vec<Polygon3D> = closures.iter().map(|(p, _)| p.clone()).collect();
        let dhi_ctx = DhiDetectContext {
            dip_il: Some(dip_il),
            dip_xl: Some(dip_xl),
            closures: &closure_polys,
            include_hard_lithology: false,
        };
        let gas = if params.include_salt_dhi && params.max_gas > 0 {
            detect_gas_dhi_anomalies_gated(
                s_cond,
                None,
                None,
                &dhi_ctx,
                survey,
                2.2,
                18,
                params.max_gas,
                next_gb,
                next_st,
            )
        } else {
            Vec::new()
        };

        let framework = verify_stratigraphic_framework_oracle(
            &recon_faults,
            horizons_s7,
            s_cond,
            Some(dip_il),
            Some(dip_xl),
            survey,
            &[],
        );
        let q = compute_composite_score_q(
            &framework,
            &cache.unconformity_oracles,
            cache.unfault_res.as_ref().and_then(|o| o.as_ref()),
            cache.rgt_oracle.as_ref().and_then(|o| o.as_ref()),
            channels,
        );
        cache.facies_result = Some(facies_result);
        cache.closures = Some(closures);
        cache.gas = Some(gas);
        cache.framework = Some(framework);
        cache.composite_q = q;
    }

    Ok(())
}

/// Snapshot of the highest-scoring state across Tier-1 self-improvement iterations (for rollback).
fn snapshot_from_cache(
    cache: &RecipeStageCache,
    params: &RecipeParams,
    passes_executed: usize,
    tune_history: Vec<SelfTuneRecord>,
    used_mojo: &HashSet<String>,
) -> SelfImprovingRecipeOutput {
    let mut mojo_vec: Vec<String> = used_mojo.iter().cloned().collect();
    mojo_vec.sort();
    SelfImprovingRecipeOutput {
        params: params.clone(),
        composite_score_q: cache.composite_q,
        passes_executed,
        tune_history,
        used_mojo_stages: mojo_vec,
        spec: cache.spec.clone().unwrap(),
        footprint_audit: cache.footprint_audit.clone().unwrap(),
        conditioned_seismic: cache.s_cond.clone().unwrap(),
        dip_il: cache.dip_il.clone().unwrap(),
        dip_xl: cache.dip_xl.clone().unwrap(),
        dip_mag: cache.dip_mag.clone().unwrap(),
        coherence: cache.coherence.clone().unwrap(),
        osv_score: cache.osv_score.clone(),
        ul_likelihood: cache.ul_set.as_ref().map(|u| u.likelihood.clone()),
        chimney_likelihood: cache.chimney_likelihood.clone(),
        chaos_texture: cache.chaos_texture.clone(),
        sweetness: cache.sweetness.clone().flatten(),
        kneg: cache.kneg.clone().flatten(),
        unfault_res: cache.unfault_res.clone().flatten(),
        rgt_map: cache.rgt_map.clone().flatten(),
        flattened_seismic: cache.flattened_seismic.clone().flatten(),
        rgt_oracle: cache.rgt_oracle.clone().flatten(),
        accepted_faults: cache.accepted_faults.clone().unwrap_or_default(),
        rejected_fault_diagnostics: cache.rejected_fault_diagnostics.clone(),
        salts: cache.salts.clone().unwrap_or_default(),
        gas_chimneys: cache.gas_chimneys.clone().unwrap_or_default(),
        unconformity_oracles: cache.unconformity_oracles.clone(),
        horizons: cache.horizons.clone().unwrap_or_default(),
        horizon_oracles: cache.horizon_oracles.clone(),
        unconformity_count: cache.unconformity_count,
        healed_dropouts: cache.healed_dropouts,
        heave_polygons: cache.heave_polygons.clone(),
        well_ties: cache.well_ties.clone(),
        polygonal_tiers: cache.polygonal_tiers.clone(),
        polygonal_structures: cache.polygonal_structures.clone(),
        sequence_stratigraphy: cache.sequence_stratigraphy.clone(),
        clinoform_structures: cache.clinoform_structures.clone(),
        flattened_channels: cache.flattened_channels.clone().unwrap_or_default(),
        mtc_slumps: cache.mtc_slumps.clone().unwrap_or_default(),
        carbonate_mounds: cache.carbonate_mounds.clone().unwrap_or_default(),
        facies_result: cache.facies_result.clone(),
        closures: cache.closures.clone().unwrap_or_default(),
        gas: cache.gas.clone().unwrap_or_default(),
        framework: cache.framework.clone().unwrap(),
    }
}

/// Compute the 98th percentile of positive live interior Unconformity Likelihood values
/// (excluding top/bottom mute guards) to detect missed localized angular unconformities.
fn ul_interior_p98(ul: &VolumeBrick, seismic: &VolumeBrick) -> f32 {
    let (n_il, n_xl, n_z) = (ul.layout.n_il, ul.layout.n_xl, ul.layout.n_z);
    if n_il < 6
        || n_xl < 6
        || n_z < 16
        || seismic.layout.n_il != n_il
        || seismic.layout.n_xl != n_xl
        || seismic.layout.n_z != n_z
    {
        return 0.0;
    }
    let il_step = (n_il / 24).max(1);
    let xl_step = (n_xl / 24).max(1);
    let mut sq = 0.0f64;
    let mut cnt = 0usize;
    for il in (0..n_il).step_by(il_step) {
        for xl in (0..n_xl).step_by(xl_step) {
            for &v in seismic.trace(il, xl) {
                if v.is_finite() && v.abs() > 1e-6 {
                    sq += (v as f64) * (v as f64);
                    cnt += 1;
                }
            }
        }
    }
    if cnt == 0 {
        return 0.0;
    }
    let live_floor = 0.03 * (sq / cnt as f64).sqrt().max(1e-6) as f32;
    let guard = (n_z / 30).clamp(4, 14);
    let z_max_int = n_z.saturating_sub(5);
    let mut vals = Vec::new();
    for il in (2..n_il.saturating_sub(2)).step_by(il_step) {
        for xl in (2..n_xl.saturating_sub(2)).step_by(xl_step) {
            let trc = seismic.trace(il, xl);
            let mut first_live = n_z;
            let mut last_live = 0usize;
            for (z, &v) in trc.iter().enumerate() {
                if v.is_finite() && v.abs() > live_floor {
                    if first_live == n_z {
                        first_live = z;
                    }
                    last_live = z;
                }
            }
            if first_live < n_z {
                let lo = first_live.saturating_add(guard).max(4);
                let hi = last_live.saturating_sub(guard).min(z_max_int);
                if lo <= hi {
                    for z in lo..=hi {
                        let v = ul.get(il, xl, z);
                        if v.is_finite() && v > 1e-4 {
                            vals.push(v);
                        }
                    }
                }
            }
        }
    }
    if vals.is_empty() {
        return 0.0;
    }
    let idx = (((vals.len() - 1) as f64) * 0.98).round() as usize;
    let (_, p98_ref, _) = vals.select_nth_unstable_by(idx, |a, b| a.total_cmp(b));
    *p98_ref
}

/// Diagnose the single highest-priority quantitative inconsistency in `cache` and propose a
/// targeted parameter patch + earliest stage to invalidate.
fn diagnose_and_propose_patch(
    cache: &RecipeStageCache,
    params: &RecipeParams,
    tried_rules: &HashSet<&'static str>,
) -> Option<(&'static str, u8, String, String, RecipeParams)> {
    let fw = cache.framework.as_ref()?;
    let channels = cache.flattened_channels.as_ref()?;
    let fp_audit = cache.footprint_audit.as_ref()?;

    // Rule 1: Acquisition footprint suspected on channels or spectrum -> enable kx-ky notch (Stage 0)
    let chan_fp = channels.iter().any(|c| c.oracle.footprint_suspect);
    if !tried_rules.contains("footprint_notch")
        && (chan_fp || (fp_audit.footprint_detected && !params.enable_footprint_notch))
    {
        let mut p = params.clone();
        p.enable_footprint_notch = true;
        p.footprint_strength = (p.footprint_strength.max(0.80)).clamp(0.5, 0.92);
        return Some((
            "footprint_notch",
            0,
            format!(
                "Acquisition footprint detected (axis ratio {:.1}x, channel_fp={chan_fp})",
                fp_audit.peak_axis_ratio
            ),
            format!(
                "Enable kx-ky footprint notch (strength={:.2}) and re-run from Stage 0",
                p.footprint_strength
            ),
            p,
        ));
    }

    let n_acc_f = cache.accepted_faults.as_ref().map_or(0, |v| v.len());
    let n_rej_f = cache.rejected_fault_diagnostics.len();

    // Rule 2: Fault collapse (< 2 accepted faults despite >= 8 rejected candidates) ->
    // relax OSV seed threshold & widen OSV voting patch radius and re-run from Stage 1!
    if !tried_rules.contains("recover_collapsed_faults")
        && params.include_faults
        && params.max_faults >= 2
        && n_acc_f < 2
        && n_rej_f >= 8
    {
        let mut p = params.clone();
        p.osv_seed_min = (p.osv_seed_min * 0.65).clamp(0.06, 0.12);
        p.osv_patch_radius = (p.osv_patch_radius + 2).min(9);
        return Some((
            "recover_collapsed_faults",
            1,
            format!(
                "Fault extraction collapsed ({n_acc_f} accepted vs {n_rej_f} rejected candidates)"
            ),
            format!(
                "Relax OSV seed_min -> {:.3}, widen osv_patch_radius -> {} and re-run from Stage 1",
                p.osv_seed_min, p.osv_patch_radius
            ),
            p,
        ));
    }

    // Rule 2b: Strong interior UL ridge peaks present but 0 unconformities extracted ->
    // relax angular discordance threshold to recover localized angular truncations (Stage 3)
    if !tried_rules.contains("recover_localized_unconformity")
        && params.include_surfaces
        && params.max_unconformities > 0
        && cache.unconformities.as_ref().is_some_and(|u| u.is_empty())
        && params.min_unconformity_discordance_deg > 3.5
        && let (Some(ul_set), Some(s_cond)) = (cache.ul_set.as_ref(), cache.s_cond.as_ref())
    {
        let p98 = ul_interior_p98(&ul_set.likelihood, s_cond);
        if p98 >= 0.18 {
            let mut p = params.clone();
            p.min_unconformity_discordance_deg =
                (params.min_unconformity_discordance_deg - 1.5).max(3.5);
            return Some((
                "recover_localized_unconformity",
                3,
                format!(
                    "Strong interior UL peaks (p98={p98:.2}) but 0 unconformities passed oracle"
                ),
                format!(
                    "Relax min_unconformity_discordance_deg -> {:.1}° and re-run from Stage 3",
                    p.min_unconformity_discordance_deg
                ),
                p,
            ));
        }
    }

    // Rule 3: Unfaulting throw healing underperformed -> widen DTW throw search & MHE lag (Stage 2)
    if !tried_rules.contains("widen_fault_throw")
        && let Some(Some(ref ures)) = cache.unfault_res
        && ures.oracle.faults_evaluated > 0
        && (!ures.oracle.passed || ures.oracle.residual_lag_samples > 1.5)
        && params.max_throw_samples < 32
    {
        let mut p = params.clone();
        p.max_throw_samples = (p.max_throw_samples + 8).min(32);
        p.mhe_max_shift_um = (p.mhe_max_shift_um + 6).min(32);
        return Some((
            "widen_fault_throw",
            2,
            format!(
                "Unfaulting oracle weak (corr_after={:.2}, residual_lag={:.1} samp)",
                ures.oracle.median_corr_after, ures.oracle.residual_lag_samples
            ),
            format!(
                "Widen DTW max_throw={} & MHE max_shift_um={} and re-run from Stage 2",
                p.max_throw_samples, p.mhe_max_shift_um
            ),
            p,
        ));
    }

    // Rule 4: Low horizon correlation or excessive fault shard rejections -> strengthen SOF Diffusion (Stage 0)
    let mean_h_corr = if fw.horizon_reports.is_empty() {
        1.0
    } else {
        fw.horizon_reports
            .iter()
            .map(|r| r.mean_neighbor_corr)
            .sum::<f32>()
            / fw.horizon_reports.len() as f32
    };
    let noisy_faults = n_rej_f >= 4 && n_rej_f > n_acc_f * 2;
    if !tried_rules.contains("boost_sof_diffusion")
        && params.enable_conditioning
        && (mean_h_corr < 0.62 || noisy_faults)
        && params.sof_sigma < 2.8
    {
        let mut p = params.clone();
        p.sof_sigma = (p.sof_sigma + 0.8).min(3.0);
        return Some((
            "boost_sof_diffusion",
            0,
            format!(
                "Low reflector continuity / noisy fault shards (mean horizon r={mean_h_corr:.2}, rejected_faults={n_rej_f})"
            ),
            format!(
                "Increase Hale SOF Diffusion sigma -> {:.1} and re-run from Stage 0",
                p.sof_sigma
            ),
            p,
        ));
    }

    // Rule 4: Weak/false unconformity failed oracle -> tighten discordance threshold (Stage 3)
    if !tried_rules.contains("tighten_unconformity")
        && cache.unconformity_oracles.iter().any(|u| !u.passed)
        && params.min_unconformity_discordance_deg < 12.0
    {
        let mut p = params.clone();
        p.min_unconformity_discordance_deg = (p.min_unconformity_discordance_deg + 2.0).min(12.0);
        return Some((
            "tighten_unconformity",
            3,
            "Candidate unconformity failed angular truncation oracle".into(),
            format!(
                "Tighten min_unconformity_discordance_deg -> {:.1}° and re-run from Stage 3",
                p.min_unconformity_discordance_deg
            ),
            p,
        ));
    }

    // Rule 5: RGT horizon flatness poor -> increase MHE horizon density & pin weight (Stage 4)
    if !tried_rules.contains("densify_rgt_horizons")
        && let Some(Some(ref rgt_rep)) = cache.rgt_oracle
        && (!rgt_rep.passed || rgt_rep.quality_score < 0.78)
        && params.include_surfaces
        && params.max_horizons < 10
    {
        let mut p = params.clone();
        p.max_horizons = (p.max_horizons + 2).min(10);
        p.rgt_horizon_weight = (p.rgt_horizon_weight + 0.4).min(2.0);
        p.rgt_cg_iters = (p.rgt_cg_iters + 20).min(80);
        return Some((
            "densify_rgt_horizons",
            4,
            format!(
                "RGT flatness score {:.0}% below target (mono_viol={:.2}%)",
                rgt_rep.quality_score * 100.0,
                rgt_rep.monotonicity_violation_pct
            ),
            format!(
                "Add +2 MHE horizons (max={}) & boost RGT pin weight -> {:.2} from Stage 4",
                p.max_horizons, p.rgt_horizon_weight
            ),
            p,
        ));
    }

    // Rule 6: Channels enabled but 0 passed gates -> relax channel threshold & widen Frangi scales (Stage 6 only!)
    if !tried_rules.contains("retune_frangi_channels")
        && params.include_channels
        && params.max_channels > 0
        && channels.is_empty()
        && params.channel_sigma_threshold > 1.25
    {
        let mut p = params.clone();
        p.channel_sigma_threshold = (p.channel_sigma_threshold - 0.25).max(1.20);
        p.frangi_sigma_max = (p.frangi_sigma_max + 1.0).min(5.5);
        return Some((
            "retune_frangi_channels",
            6,
            "0 flattened channels detected under default strictness".into(),
            format!(
                "Retune Stage 6 channel sigma -> {:.2}, Frangi sigma_max -> {:.1}",
                p.channel_sigma_threshold, p.frangi_sigma_max
            ),
            p,
        ));
    }

    None
}

/// Run the full **8-Stage Stage-Cached Self-Improving Interpretation Recipe** with Tier-1
/// quantitative cross-algorithm feedback loops and strict monotonic score-gated rollback!
#[allow(clippy::too_many_arguments)]
pub fn run_self_improving_recipe(
    raw_recon: &VolumeBrick,
    survey: &SurvInfo,
    existing_faults: &[FaultSurface],
    initial_params: RecipeParams,
    ops: Option<&OperatorRegistry>,
    policy: BackendPolicy,
    start_structure_id: usize,
    start_geobody_id: usize,
    ctx: &ExecContext,
) -> Result<SelfImprovingRecipeOutput, OpError> {
    run_self_improving_recipe_with_wells(
        raw_recon,
        survey,
        existing_faults,
        &[],
        initial_params,
        ops,
        policy,
        start_structure_id,
        start_geobody_id,
        ctx,
    )
}

/// Run the full **8-Stage Stage-Cached Self-Improving Interpretation Recipe** with optional
/// loaded wellbores (in recon grid coordinates) for automated Stage-4 well-to-horizon tie calibration.
#[allow(clippy::too_many_arguments)]
pub fn run_self_improving_recipe_with_wells(
    raw_recon: &VolumeBrick,
    survey: &SurvInfo,
    existing_faults: &[FaultSurface],
    wells: &[WellBore],
    initial_params: RecipeParams,
    ops: Option<&OperatorRegistry>,
    policy: BackendPolicy,
    start_structure_id: usize,
    start_geobody_id: usize,
    ctx: &ExecContext,
) -> Result<SelfImprovingRecipeOutput, OpError> {
    let mut cache = RecipeStageCache::default();
    let mut used_mojo: HashSet<String> = HashSet::new();
    let mut active_params = initial_params.clone();
    let mut tune_history: Vec<SelfTuneRecord> = Vec::new();
    let mut tried_rules: HashSet<&'static str> = HashSet::new();

    // Pass 0: Baseline full 8-stage execution
    let s0 = ctx.scope(0.0, 0.72, "Pass 0: 8-Stage 3-Domain Interpretation");
    evaluate_cached_stages(
        raw_recon,
        survey,
        existing_faults,
        wells,
        &active_params,
        ops,
        policy,
        start_structure_id,
        start_geobody_id,
        &mut cache,
        &mut used_mojo,
        ctx,
    )?;
    s0.finish();

    let mut best_q = cache.composite_q;
    let mut best_snapshot = snapshot_from_cache(&cache, &active_params, 1, Vec::new(), &used_mojo);
    let mut passes_executed = 1usize;

    // Tier-1 Deterministic Self-Improvement Loop (cached partial re-runs + rollback guard!)
    let max_passes = active_params.self_improve_passes.min(4);
    for pass_idx in 1..=max_passes {
        ctx.check_cancelled()?;
        // Already visually & quantitatively rock-solid (and no unresolved footprint/missing-channel diagnostic) -> stop early!
        let chan_fp = best_snapshot
            .flattened_channels
            .iter()
            .any(|c| c.oracle.footprint_suspect);
        let fp_unresolved = chan_fp
            || cache.footprint_audit.as_ref().is_some_and(|fp| {
                fp.footprint_detected
                    && !active_params.enable_footprint_notch
                    && !active_params.enable_conditioning
            });
        let chan_missing = active_params.include_channels
            && active_params.max_channels > 0
            && best_snapshot.flattened_channels.is_empty();
        let unconf_recoverable = active_params.include_surfaces
            && active_params.max_unconformities > 0
            && active_params.min_unconformity_discordance_deg > 3.5
            && cache.unconformities.as_ref().is_some_and(|u| u.is_empty())
            && cache
                .ul_set
                .as_ref()
                .zip(cache.s_cond.as_ref())
                .is_some_and(|(ul, sc)| ul_interior_p98(&ul.likelihood, sc) >= 0.22);
        if best_q >= 94.0
            && best_snapshot.framework.passed
            && best_snapshot.framework.contradictions.is_empty()
            && !fp_unresolved
            && !chan_missing
            && !unconf_recoverable
        {
            break;
        }
        let Some((rule_id, rerun_stage, diagnosis, action, candidate_params)) =
            diagnose_and_propose_patch(&cache, &active_params, &tried_rules)
        else {
            break;
        };
        tried_rules.insert(rule_id);

        let p_start = 0.72 + 0.25 * ((pass_idx - 1) as f32 / max_passes.max(1) as f32);
        let p_end = 0.72 + 0.25 * (pass_idx as f32 / max_passes.max(1) as f32);
        let sp = ctx.scope(
            p_start,
            p_end,
            format!("Self-Improve Pass {pass_idx}: Stage {rerun_stage}..7 ({rule_id})"),
        );

        let score_before = best_q;
        cache.invalidate_from(rerun_stage);
        evaluate_cached_stages(
            raw_recon,
            survey,
            existing_faults,
            wells,
            &candidate_params,
            ops,
            policy,
            start_structure_id,
            start_geobody_id,
            &mut cache,
            &mut used_mojo,
            ctx,
        )?;
        sp.finish();
        passes_executed += 1;

        let score_after = cache.composite_q;
        let base_faults = best_snapshot.accepted_faults.len();
        let cand_faults = cache.accepted_faults.as_ref().map_or(0, Vec::len);
        let fault_collapsed = base_faults >= 4 && cand_faults * 2 <= base_faults;
        let improved = score_after > best_q + 0.25 && !fault_collapsed;
        tune_history.push(SelfTuneRecord {
            pass_idx,
            rule_id: rule_id.to_string(),
            rerun_from_stage: rerun_stage,
            diagnosis,
            action,
            score_before,
            score_after,
            accepted: improved,
            rolled_back: !improved,
        });

        if improved {
            best_q = score_after;
            active_params = candidate_params;
            best_snapshot = snapshot_from_cache(
                &cache,
                &active_params,
                passes_executed,
                tune_history.clone(),
                &used_mojo,
            );
        } else {
            // Monotonic Rollback: restore previous winning params and mark invalidated stages cleanly
            // (keep `best_snapshot` authoritative as our return value!)
            cache.composite_q = best_q;
        }
    }

    best_snapshot.passes_executed = passes_executed;
    best_snapshot.tune_history = tune_history;
    Ok(best_snapshot)
}

#[cfg(test)]
mod auto_recipe_qc_tests {
    use super::*;
    use seis_interp::{FaultThrowField, UnfaultingOracleReport};

    fn make_framework(passed: bool, h_passed: usize, h_total: usize) -> StratigraphicFrameworkOracleReport {
        StratigraphicFrameworkOracleReport {
            fault_reports: Vec::new(),
            horizon_reports: Vec::new(),
            cross_fault_correlations: Vec::new(),
            faults_passed: 2,
            faults_total: 2,
            horizons_passed: h_passed,
            horizons_total: h_total,
            framework_score: 0.84,
            passed,
            contradictions: Vec::new(),
            warnings: Vec::new(),
        }
    }

    #[test]
    fn composite_q_honestly_penalizes_failed_framework_and_failed_horizons() {
        let q_pass = compute_composite_score_q(&make_framework(true, 6, 6), &[], None, None, &[]);
        let q_fail = compute_composite_score_q(&make_framework(false, 4, 6), &[], None, None, &[]);
        assert!(
            q_pass > 85.0,
            "Passing framework should score cleanly high (got {q_pass:.1})"
        );
        assert!(
            q_fail <= 72.0 && q_fail + 18.0 < q_pass,
            "Failed framework with 2 failed horizons must be honestly penalized (pass={q_pass:.1}, fail={q_fail:.1})"
        );
    }

    #[test]
    fn fault_collapse_rule_fires_before_widen_fault_throw() {
        let mut cache = RecipeStageCache::default();
        cache.framework = Some(make_framework(false, 5, 6));
        cache.flattened_channels = Some(Vec::new());
        cache.footprint_audit = Some(FootprintAudit {
            footprint_detected: false,
            inline_stripe_ratio: 1.0,
            crossline_stripe_ratio: 1.1,
            peak_axis_ratio: 1.1,
            recommended_strength: 0.0,
        });
        // 0 accepted (< 2) and 10 rejected (>= 8), PLUS weak unfaulting oracle
        cache.accepted_faults = Some(Vec::new());
        cache.rejected_fault_diagnostics = (0..10).map(|i| format!("rej {i}")).collect();
        cache.unfault_res = Some(Some(UnfaultResult {
            unfaulted_seismic: VolumeBrick::zeros(2, 2, 2),
            unfault_map: VolumeBrick::zeros(2, 2, 2),
            throw_field: FaultThrowField {
                n_il: 2,
                n_xl: 2,
                n_z: 2,
                fault_mask: vec![0.0; 8],
                pairs: Vec::new(),
                summaries: Vec::new(),
            },
            oracle: UnfaultingOracleReport {
                faults_evaluated: 1,
                median_corr_before: 0.4,
                median_corr_after: 0.45,
                corr_gain: 0.05,
                residual_lag_samples: 3.0,
                monotonicity_violation_pct: 0.0,
                quality_score: 0.4,
                passed: false,
                diagnostics: Vec::new(),
            },
        }));

        let params = RecipeParams::default();
        let tried = HashSet::new();
        let (rule_id, stage, _, _, next_p) =
            diagnose_and_propose_patch(&cache, &params, &tried).expect("rule must fire");
        assert_eq!(rule_id, "recover_collapsed_faults");
        assert_eq!(stage, 1);
        assert!(next_p.osv_seed_min < params.osv_seed_min);
        assert!(next_p.osv_patch_radius > params.osv_patch_radius);
    }

    #[test]
    fn recover_localized_unconformity_rule_fires_on_strong_interior_ul_peaks() {
        let mut cache = RecipeStageCache::default();
        cache.framework = Some(make_framework(true, 6, 6));
        cache.flattened_channels = Some(Vec::new());
        cache.footprint_audit = Some(FootprintAudit {
            footprint_detected: false,
            inline_stripe_ratio: 1.0,
            crossline_stripe_ratio: 1.0,
            peak_axis_ratio: 1.0,
            recommended_strength: 0.0,
        });
        cache.accepted_faults = Some(Vec::new());
        cache.unconformities = Some(Vec::new());

        let (n_il, n_xl, n_z) = (12, 12, 32);
        let mut seis = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut ul = VolumeBrick::zeros(n_il, n_xl, n_z);
        for il in 0..n_il {
            for xl in 0..n_xl {
                for z in 0..n_z {
                    seis.set(il, xl, z, ((z as f32) * 0.5).sin());
                    let v = if z == 16 { 0.42 } else { 0.02 };
                    ul.set(il, xl, z, v);
                }
            }
        }
        cache.s_cond = Some(seis);
        cache.ul_set = Some(UnconformityLikelihoodSet {
            likelihood: ul.clone(),
            thinned: ul.clone(),
            discordance_deg: ul,
        });

        let params = RecipeParams::default();
        let tried = HashSet::new();
        let (rule_id, stage, _, _, next_p) =
            diagnose_and_propose_patch(&cache, &params, &tried).expect("rule must fire");
        assert_eq!(rule_id, "recover_localized_unconformity");
        assert_eq!(stage, 3);
        assert!(
            (next_p.min_unconformity_discordance_deg - 3.5).abs() < 1e-4,
            "Expected min_unconformity_discordance_deg relaxed from 5.0 to 3.5, got {}",
            next_p.min_unconformity_discordance_deg
        );
    }

    #[test]
    fn salt_masked_rgt_prevents_chaotic_salt_dips_from_pulling_host_strata() {
        let (n_il, n_xl, n_z) = (12, 12, 24);
        let mut p_il = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut p_xl = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut salt_mask = vec![false; n_il * n_xl * n_z];
        // Flat host strata (dip = 0), chaotic steep salt plug in center [4..8, 4..8, 8..20]
        for il in 4..8 {
            for xl in 4..8 {
                for z in 8..20 {
                    salt_mask[(il * n_xl + xl) * n_z + z] = true;
                    p_il.set(il, xl, z, if (il + z) % 2 == 0 { 2.8 } else { -2.8 });
                    p_xl.set(il, xl, z, if (xl + z) % 2 == 0 { -2.6 } else { 2.6 });
                }
            }
        }
        let ctx = ExecContext::default();
        let scope = ProgressScope::root(ctx.progress.clone(), "SaltMaskTest");
        let rgt = solve_rgt_rust_fallback(
            &p_il,
            &p_xl,
            &[],
            None,
            Some(&salt_mask),
            30,
            0.85,
            [1, 1, 1],
            &ctx,
            &scope,
        )
        .expect("salt-masked RGT succeeds");

        // Host voxels right at the salt flank (il=3, xl=5, z=14) must remain flat (rgt ~= z = 14.0)!
        let flank_val = rgt.get(3, 5, 14);
        assert!(
            (flank_val - 14.0).abs() < 0.15,
            "Host flank RGT must remain flat without salt pull (got {flank_val:.3})"
        );
        // Salt interior must remain strictly monotonic and smooth (no vertical tears!)
        for il in 4..8 {
            for xl in 4..8 {
                for z in 1..n_z {
                    assert!(
                        rgt.get(il, xl, z) > rgt.get(il, xl, z - 1),
                        "Salt interior RGT must stay strictly monotonic at ({il},{xl},{z})"
                    );
                }
            }
        }
    }

    #[test]
    fn well_anchor_mhe_seeding_ties_dipping_reflector_without_hardcoded_names() {
        let (n_il, n_xl, n_z) = (20, 20, 48);
        let survey = SurvInfo {
            name: "AnisoDipWellTest".into(),
            inline: seis_core::RangeStep::new(100, 119, 1),
            crossline: seis_core::RangeStep::new(200, 219, 1),
            z: seis_core::ZRange::new(0.0, 4.0, n_z),
            z_domain: seis_core::ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 12.5,
            crossline_bin_size: 18.75,
            azimuth_deg: 35.0,
        };
        let ricker = |dz: f32, w: f32| -> f32 {
            let u = dz / w;
            (1.0 - 2.0 * u * u) * (-(u * u)).exp()
        };
        let mut seis = VolumeBrick::zeros(n_il, n_xl, n_z);
        // Three dipping reflectors; well pierces middle reflector at (il=9, xl=11)
        let target_z_at = |il: usize, xl: usize| 22.0 + 0.18 * (il as f32 - 9.0) + 0.14 * (xl as f32 - 11.0);
        for il in 0..n_il {
            for xl in 0..n_xl {
                let z_mid = target_z_at(il, xl);
                for z in 0..n_z {
                    let zf = z as f32;
                    let v = 0.85 * ricker(zf - (z_mid - 11.0), 1.8)
                        + 1.05 * ricker(zf - z_mid, 1.8)
                        + 0.90 * ricker(zf - (z_mid + 12.0), 1.8);
                    seis.set(il, xl, z, v);
                }
            }
        }
        let dip = compute_structure_tensor_dip(&seis, &DipConfig::default());
        let well = WellBore {
            name: "WILDCAT-A1".into(),
            color: [1.0, 0.9, 0.2, 1.0],
            visible: true,
            trajectory: (0..n_z).map(|z| [9.0, 11.0, z as f32]).collect(),
            z_values: (0..n_z).map(|z| z as f32 * 4.0).collect(),
            logs: Vec::new(),
            markers: vec![seis_interp::WellMarker {
                name: "Arbitrary Marker X".into(),
                z_value: (target_z_at(9, 11) + 0.35) * 4.0,
                color: [1.0, 0.8, 0.2, 1.0],
            }],
        };
        let hints = extract_well_anchor_hints(&[well], &survey);
        assert_eq!(hints.len(), 1);
        let cfg = MheStackConfig {
            num_horizons: 3,
            anchor_hints: hints,
            ..Default::default()
        };
        let ctx = ExecContext::default();
        let res = extract_mhe_horizon_stack_recon(
            &seis,
            &dip.dip_il,
            &dip.dip_xl,
            &dip.coherence,
            &[],
            &[],
            &[],
            &survey,
            &cfg,
            None,
            BackendPolicy::Force(seis_ops::BackendKind::RustCpu),
            &ctx,
        )
        .expect("mhe stack");
        let min_err_at_well = res
            .horizons
            .iter()
            .filter_map(|h| h.get(9, 11).map(|z| (z - target_z_at(9, 11)).abs()))
            .fold(f32::INFINITY, f32::min);
        assert!(
            min_err_at_well <= 1.0,
            "Well-anchored MHE horizon must tie dipping reflector at well within 1.0 sample (got {min_err_at_well:.3})"
        );
    }
}
