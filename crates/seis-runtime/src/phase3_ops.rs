use std::f32::consts::PI;
use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;
use rustfft::{FftPlanner, num_complex::Complex};
use seis_attrib::{
    AttributeKind, ComputeBackend, DipConfig, RustCpuBackend, compute_structure_tensor_dip,
    compute_structure_tensor_slopes_brick,
};
use seis_core::{
    BrickLayout, ColormapPreset, FaultMask2DView, Grid2D, SurvInfo, TrcKeyZSampling, VolumeBrick,
};
use seis_interp::{
    FaultExtractParams, Horizon3D, RgtOracleReport, WellBore, build_continuous_fault_barriers,
    compute_well_tie_oracle, extract_fault_surfaces,
};
use seis_io::{DEFAULT_BRICK_DIM, InMemoryVolume, VolumeId, VolumeRole, VolumeStore};
use seis_ops::{
    BrickView, BrickViewMut, DisplayHints, EnumChoice, ExecContext, ExecutionHint, JobClass,
    KernelCtx, OpError, OperatorCategory, OperatorDescriptor, OperatorId, OperatorRegistry,
    OutputStorage, ParamMap, ParamSpec, ParamValue, PortKind, PortSpec, ProgressScope, SafetyTier,
    SbrkOutputGuard,
};
use serde_json::json;

use crate::operator::{ExecutionPlan, InputBinding, Operator, OperatorRequest, RuntimeCatalog};
use crate::workspace::{DeltaVolumeOutput, UiCommitHints, WorkspaceDelta, WorkspaceReadView};

fn resolve_vol<'a>(
    req: &OperatorRequest,
    ws: &'a WorkspaceReadView,
    port_key: &str,
    default_role: Option<VolumeRole>,
) -> Result<&'a seis_io::VolumeEntry, OpError> {
    if let Some(b) = req.inputs.get(port_key) {
        match b {
            InputBinding::Volume { id } => {
                return ws
                    .volume_by_id(VolumeId(*id))
                    .ok_or_else(|| OpError::MissingInput(format!("{port_key} (id={id})")));
            }
            InputBinding::VolumeName { name } => {
                return ws
                    .volume_by_name(name)
                    .ok_or_else(|| OpError::MissingInput(format!("{port_key} ('{name}')")));
            }
            _ => {}
        }
    }
    if let Some(role) = default_role
        && let Some(e) = ws.volume_by_role(role)
    {
        return Ok(e);
    }
    ws.active_volume()
        .or_else(|| ws.primary_raw_volume())
        .ok_or_else(|| OpError::MissingInput(port_key.into()))
}

fn cosine_band(f: f32, lo: f32, hi: f32) -> f32 {
    let lt = (lo * 0.25).clamp(1.5, 6.0);
    let ht = ((hi - lo) * 0.15).clamp(2.0, 10.0);
    let wl = if f <= (lo - lt).max(0.0) {
        0.0
    } else if f < lo {
        let t = (f - (lo - lt).max(0.0)) / (lo - (lo - lt).max(0.0)).max(1e-5);
        0.5 * (1.0 - (PI * t).cos())
    } else {
        1.0
    };
    let wh = if f >= hi + ht {
        0.0
    } else if f > hi {
        let t = (f - hi) / ht.max(1e-5);
        0.5 * (1.0 + (PI * t).cos())
    } else {
        1.0
    };
    (wl * wh).clamp(0.0, 1.0)
}

fn estimate_well_ai_slope(wells: &[WellBore], dt_sec: f32, low_hz: f32, high_hz: f32) -> Option<(f32, usize)> {
    let mut slopes = Vec::new();
    let mut planner = FftPlanner::<f32>::new();
    for w in wells {
        let ai_curve = w
            .logs
            .iter()
            .find(|c| {
                let n = c.name.to_ascii_uppercase();
                n == "AI" || n == "IMP" || n == "IMPEDANCE"
            })
            .map(|c| c.values.clone())
            .or_else(|| {
                let vp = w.logs.iter().find(|c| {
                    let n = c.name.to_ascii_uppercase();
                    n.contains("VP") || n.contains("VEL") || n == "DT" || n == "SONIC"
                })?;
                let rho = w.logs.iter().find(|c| {
                    let n = c.name.to_ascii_uppercase();
                    n.contains("RHOB") || n.contains("DEN") || n == "RHO"
                });
                let is_dt = vp.name.to_ascii_uppercase() == "DT"
                    || vp.name.to_ascii_uppercase().contains("SONIC");
                let n = vp.values.len();
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let v = vp.values[i];
                    let r = rho.and_then(|c| c.values.get(i).copied()).unwrap_or(2.35);
                    if v.is_finite() && v > 1e-3 && r.is_finite() && r > 0.5 {
                        let vel = if is_dt { 304_800.0 / v } else { v };
                        out.push(vel * r);
                    }
                }
                Some(out)
            });
        let Some(vals) = ai_curve else {
            continue;
        };
        let clean: Vec<f32> = vals
            .into_iter()
            .filter(|v| v.is_finite() && *v > 1e-3)
            .map(|v| v.ln())
            .collect();
        if clean.len() < 16 {
            continue;
        }
        let mean: f32 = clean.iter().sum::<f32>() / clean.len() as f32;
        let nfft = clean.len().next_power_of_two().max(64);
        let fft = planner.plan_fft_forward(nfft);
        let mut buf = vec![Complex::new(0.0f32, 0.0); nfft];
        for (i, &v) in clean.iter().enumerate() {
            buf[i] = Complex::new(v - mean, 0.0);
        }
        fft.process(&mut buf);
        let df = 1.0 / (nfft as f32 * dt_sec.max(1e-5));
        let half = nfft / 2;
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for (k, c) in buf.iter().enumerate().take(half + 1).skip(1) {
            let f = k as f32 * df;
            if f >= low_hz && f <= high_hz {
                let mag = c.norm();
                if mag > 1e-9 {
                    xs.push(f.ln() as f64);
                    ys.push(mag.ln() as f64);
                }
            }
        }
        if xs.len() >= 4 {
            let n = xs.len() as f64;
            let mx: f64 = xs.iter().sum::<f64>() / n;
            let my: f64 = ys.iter().sum::<f64>() / n;
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for (&x, &y) in xs.iter().zip(ys.iter()) {
                num += (x - mx) * (y - my);
                den += (x - mx) * (x - mx);
            }
            if den > 1e-9 {
                let alpha = (num / den) as f32;
                if alpha.is_finite() {
                    slopes.push(alpha.clamp(-1.5, -0.3));
                }
            }
        }
    }
    if slopes.is_empty() {
        None
    } else {
        let mean = slopes.iter().sum::<f32>() / slopes.len() as f32;
        Some((mean, slopes.len()))
    }
}

fn extract_sub_brick(brick: &VolumeBrick, samp: TrcKeyZSampling) -> VolumeBrick {
    let n_il = samp.n_il();
    let n_xl = samp.n_xl();
    let n_z = samp.n_z();
    let mut sub = VolumeBrick::zeros(n_il, n_xl, n_z);
    for il in 0..n_il {
        for xl in 0..n_xl {
            let src = &brick.trace(samp.il_start + il, samp.xl_start + xl)[samp.z_start..samp.z_end];
            sub.trace_mut(il, xl).copy_from_slice(src);
        }
    }
    sub
}

fn write_brick_to_storage(
    brick: VolumeBrick,
    survey: seis_core::SurvInfo,
    stem: &str,
    ctx: &ExecContext,
) -> Result<(Arc<dyn VolumeStore>, Option<std::path::PathBuf>, String), OpError> {
    match &ctx.storage {
        OutputStorage::BrickedDir { dir, brick_dim } => {
            std::fs::create_dir_all(dir)?;
            let safe: String = stem
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
                .collect();
            let path = dir.join(format!("{safe}.sbrk"));
            let mut guard = SbrkOutputGuard::create(&path, survey.clone(), *brick_dim)?;
            let (nbi, nbx, nbz) = guard.brick_counts();
            for bi in 0..nbi {
                for bx in 0..nbx {
                    for bz in 0..nbz {
                        ctx.check_cancelled()?;
                        let samp = guard.brick_sampling(bi, bx, bz);
                        let sub = extract_sub_brick(&brick, samp);
                        guard.write_brick(bi, bx, bz, &sub)?;
                    }
                }
            }
            let fin_scope = ctx.scope(0.95, 1.0, format!("Building {stem} LOD pyramid"));
            let vol = guard.finish(&ctx.cancel, &fin_scope)?;
            Ok((
                Arc::new(vol),
                Some(path),
                format!("MMAP {brick_dim}³ SBRK"),
            ))
        }
        OutputStorage::InMemory => Ok((
            Arc::new(InMemoryVolume::new(survey, brick)),
            None,
            "RAM".to_string(),
        )),
    }
}

/// Out-of-core vertical column sink streaming `tile_dim × tile_dim × n_z` columns directly
/// into an `.sbrk` bricked volume (via RAII [`SbrkOutputGuard`]) or an in-memory [`VolumeBrick`].
enum ColumnSink {
    Bricked {
        guard: SbrkOutputGuard,
        path: std::path::PathBuf,
        brick_dim: usize,
        survey: seis_core::SurvInfo,
    },
    InMemory {
        survey: seis_core::SurvInfo,
        brick: VolumeBrick,
        tile_dim: usize,
    },
}

impl ColumnSink {
    fn create(
        survey: seis_core::SurvInfo,
        stem: &str,
        storage: &OutputStorage,
    ) -> Result<Self, OpError> {
        match storage {
            OutputStorage::BrickedDir { dir, brick_dim } => {
                std::fs::create_dir_all(dir)?;
                let safe: String = stem
                    .chars()
                    .map(|c| {
                        if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                            c
                        } else {
                            '_'
                        }
                    })
                    .collect();
                let path = dir.join(format!("{safe}.sbrk"));
                let eff_dim = (*brick_dim).clamp(16, 128);
                let guard = SbrkOutputGuard::create(&path, survey.clone(), eff_dim)?;
                Ok(Self::Bricked {
                    guard,
                    path,
                    brick_dim: eff_dim,
                    survey,
                })
            }
            OutputStorage::InMemory => {
                let brick = VolumeBrick::zeros(survey.n_il(), survey.n_xl(), survey.n_z());
                Ok(Self::InMemory {
                    survey,
                    brick,
                    tile_dim: DEFAULT_BRICK_DIM,
                })
            }
        }
    }

    fn column_counts(&self) -> (usize, usize) {
        match self {
            Self::Bricked { guard, .. } => {
                let (nbi, nbx, _) = guard.brick_counts();
                (nbi, nbx)
            }
            Self::InMemory {
                survey, tile_dim, ..
            } => (
                survey.n_il().div_ceil(*tile_dim),
                survey.n_xl().div_ceil(*tile_dim),
            ),
        }
    }

    fn column_sampling(&self, bi: usize, bx: usize) -> TrcKeyZSampling {
        match self {
            Self::Bricked { guard, survey, .. } => {
                let bs = guard.brick_sampling(bi, bx, 0);
                TrcKeyZSampling {
                    il_start: bs.il_start,
                    il_end: bs.il_end,
                    xl_start: bs.xl_start,
                    xl_end: bs.xl_end,
                    z_start: 0,
                    z_end: survey.n_z(),
                }
            }
            Self::InMemory {
                survey, tile_dim, ..
            } => TrcKeyZSampling {
                il_start: bi * *tile_dim,
                il_end: ((bi + 1) * *tile_dim).min(survey.n_il()),
                xl_start: bx * *tile_dim,
                xl_end: ((bx + 1) * *tile_dim).min(survey.n_xl()),
                z_start: 0,
                z_end: survey.n_z(),
            },
        }
    }

    fn write_column(
        &mut self,
        bi: usize,
        bx: usize,
        col_samp: TrcKeyZSampling,
        col_brick: &VolumeBrick,
    ) -> Result<(), OpError> {
        match self {
            Self::Bricked { guard, .. } => {
                let (_, _, nbz) = guard.brick_counts();
                for bz in 0..nbz {
                    let bsamp = guard.brick_sampling(bi, bx, bz);
                    let local = TrcKeyZSampling {
                        il_start: 0,
                        il_end: col_samp.n_il(),
                        xl_start: 0,
                        xl_end: col_samp.n_xl(),
                        z_start: bsamp.z_start,
                        z_end: bsamp.z_end,
                    };
                    let sub = extract_sub_brick(col_brick, local);
                    guard.write_brick(bi, bx, bz, &sub)?;
                }
                Ok(())
            }
            Self::InMemory { brick, .. } => {
                for il in 0..col_samp.n_il() {
                    for xl in 0..col_samp.n_xl() {
                        brick
                            .trace_mut(col_samp.il_start + il, col_samp.xl_start + xl)
                            .copy_from_slice(col_brick.trace(il, xl));
                    }
                }
                Ok(())
            }
        }
    }

    fn finish(
        self,
        ctx: &ExecContext,
        scope: &ProgressScope,
    ) -> Result<(Arc<dyn VolumeStore>, Option<std::path::PathBuf>, String), OpError> {
        match self {
            Self::Bricked {
                guard,
                path,
                brick_dim,
                ..
            } => {
                let vol = guard.finish(&ctx.cancel, scope)?;
                Ok((
                    Arc::new(vol),
                    Some(path),
                    format!("MMAP {brick_dim}³ SBRK"),
                ))
            }
            Self::InMemory { survey, brick, .. } => {
                scope.finish();
                Ok((
                    Arc::new(InMemoryVolume::new(survey, brick)),
                    None,
                    "RAM".to_string(),
                ))
            }
        }
    }
}

fn storage_tile_dim(storage: &OutputStorage) -> usize {
    match storage {
        OutputStorage::BrickedDir { brick_dim, .. } => (*brick_dim).clamp(16, 128),
        OutputStorage::InMemory => DEFAULT_BRICK_DIM,
    }
}

// =================================================================================================
// 1. Seismic Colored Inversion (Lancaster & Whitcombe 2000) (`seis.attrib.colored_inversion`)
// =================================================================================================

pub struct ColoredInversionOperator {
    descriptor: OperatorDescriptor,
}

impl ColoredInversionOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.attrib.colored_inversion"),
                version: 1,
                name: "Seismic Colored Inversion (SCI)".into(),
                category: OperatorCategory::Conditioning,
                description: "Lancaster & Whitcombe (2000) fast −90° well-calibrated spectral shaping converting reflectivity to relative acoustic impedance.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Seismic").optional_port()],
                outputs: vec![PortSpec::volume_styled(
                    "relative_ai",
                    "Relative AI (SCI)",
                    VolumeRole::Attribute,
                    ColormapPreset::SeismicRwb,
                    true,
                )],
                params: vec![
                    ParamSpec::float("low_hz", "Low Cut", 8.0, 1.0, 60.0).with_unit("Hz"),
                    ParamSpec::float("high_hz", "High Cut", 65.0, 10.0, 125.0).with_unit("Hz"),
                    ParamSpec::float("impedance_slope", "Default AI Slope α", -0.85, -1.6, -0.2),
                    ParamSpec::bool("calibrate_from_wells", "Calibrate Slope from Wells", true),
                    ParamSpec::float("prewhite_pct", "Stabilization %", 5.0, 0.5, 50.0)
                        .with_unit("%")
                        .advanced(),
                ],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints {
                    colormap: ColormapPreset::SeismicRwb,
                    symmetric: true,
                    role: VolumeRole::Attribute,
                    accent_hex: Some(0x38bdf8),
                },
                aliases: vec!["colored_inversion".into(), "sci".into()],
                doc: None,
            },
        }
    }
}

impl Default for ColoredInversionOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for ColoredInversionOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &OperatorRequest, ws: &WorkspaceReadView) -> Result<(), OpError> {
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let _ = resolve_vol(req, ws, "seismic", Some(VolumeRole::SeismicRaw))?;
        if ws.survey.n_z() < 4 {
            return Err(OpError::Validation(
                "Colored Inversion requires at least 4 vertical Z samples".into(),
            ));
        }
        let low_hz = p.get_f32("low_hz", 8.0);
        let high_hz = p.get_f32("high_hz", 65.0);
        if low_hz >= high_hz {
            return Err(OpError::Validation(format!(
                "low_hz ({low_hz:.1} Hz) must be strictly less than high_hz ({high_hz:.1} Hz)"
            )));
        }
        let nyquist = 500.0 / ws.survey.z.step.max(0.5);
        if low_hz >= nyquist {
            return Err(OpError::Validation(format!(
                "low_hz ({low_hz:.1} Hz) exceeds survey Nyquist ({nyquist:.1} Hz)"
            )));
        }
        Ok(())
    }

    fn plan(
        &self,
        _req: &OperatorRequest,
        ws: &WorkspaceReadView,
    ) -> Result<ExecutionPlan, OpError> {
        let (n_il, n_xl, n_z) = (ws.survey.n_il(), ws.survey.n_xl(), ws.survey.n_z());
        let tile = DEFAULT_BRICK_DIM;
        let col_vox = (tile.min(n_il)) * (tile.min(n_xl)) * n_z;
        let n_cols = n_il.div_ceil(tile) * n_xl.div_ceil(tile);
        Ok(ExecutionPlan {
            estimated_ram_bytes: (col_vox as u64) * 4 * 3,
            use_sbrk_streaming: true,
            total_work_units: Some(n_cols as u64),
            summary: format!(
                "Out-of-core column-streamed Colored Inversion ({n_cols} vertical {tile}×{tile}×{n_z} column tiles)"
            ),
        })
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let low_hz = p.get_f32("low_hz", 8.0);
        let high_hz = p.get_f32("high_hz", 65.0).max(low_hz + 4.0);
        let default_alpha = p.get_f32("impedance_slope", -0.85);
        let cal_wells = p.get_bool("calibrate_from_wells", true);
        let prewhite = (p.get_f32("prewhite_pct", 5.0) * 0.01).clamp(0.005, 0.5);

        let vol = resolve_vol(req, ws, "seismic", Some(VolumeRole::SeismicRaw))?;
        let survey = ws.survey.clone();
        let (n_il, n_xl, n_z) = (survey.n_il(), survey.n_xl(), survey.n_z());
        let dt_sec = survey.z.step.max(0.5) * 0.001;

        let s1 = ctx.scope(
            0.0,
            0.20,
            format!("Calibrating SCI spectrum from {}", vol.meta.name),
        );
        ctx.check_cancelled()?;
        let (alpha, wells_used) = if cal_wells {
            estimate_well_ai_slope(&ws.wells, dt_sec, low_hz, high_hz).unwrap_or((default_alpha, 0))
        } else {
            (default_alpha, 0)
        };

        let nfft = n_z.max(2).next_power_of_two();
        let half = nfft / 2;
        let df = 1.0 / (nfft as f32 * dt_sec.max(1e-5));
        let mut planner = FftPlanner::<f32>::new();
        let fft_fwd = planner.plan_fft_forward(nfft);
        let fft_inv = planner.plan_fft_inverse(nfft);

        // Estimate average seismic amplitude spectrum from a strided 2D subset of traces (≤ 256 traces,
        // ~1 MB RAM even on multi-GB surveys like Poseidon!).
        let step_il = (n_il / 16).max(1);
        let step_xl = (n_xl / 16).max(1);
        let mut cal_traces: Vec<Vec<f32>> = Vec::with_capacity(256);
        let mut mean_spec = vec![0.0f64; half + 1];
        let mut tmp_buf = vec![Complex::new(0.0f32, 0.0); nfft];
        let mut in_sq_sum = 0.0f64;
        for il in (0..n_il).step_by(step_il) {
            ctx.check_cancelled()?;
            for xl in (0..n_xl).step_by(step_xl) {
                let tr_brick = vol.store.read_brick(TrcKeyZSampling {
                    il_start: il,
                    il_end: il + 1,
                    xl_start: xl,
                    xl_end: xl + 1,
                    z_start: 0,
                    z_end: n_z,
                });
                let tr = tr_brick.trace(0, 0);
                for z in 0..n_z {
                    let v = if tr[z].is_finite() { tr[z] } else { 0.0 };
                    tmp_buf[z] = Complex::new(v, 0.0);
                    in_sq_sum += (v as f64) * (v as f64);
                }
                for slot in &mut tmp_buf[n_z..nfft] {
                    *slot = Complex::new(0.0, 0.0);
                }
                fft_fwd.process(&mut tmp_buf);
                for k in 0..=half {
                    mean_spec[k] += tmp_buf[k].norm() as f64;
                }
                cal_traces.push(tr.to_vec());
            }
        }
        let spec_cnt = cal_traces.len().max(1);
        let mut s_seis = vec![0.0f32; half + 1];
        let mut s_max = 0.0f32;
        for k in 0..=half {
            let v = (mean_spec[k] / spec_cnt as f64) as f32;
            s_seis[k] = v;
            if v > s_max {
                s_max = v;
            }
        }
        // Build the single Lancaster & Whitcombe −90° spectral shaping filter O(f).
        let f_ref = ((low_hz + high_hz) * 0.5).max(1.0);
        let stab = s_max * prewhite + 1e-12;
        let mut op_filter = vec![Complex::new(0.0f32, 0.0); nfft];
        for k in 1..=half {
            let f = k as f32 * df;
            let band = cosine_band(f, low_hz, high_hz);
            let target_ai = (f / f_ref).powf(alpha);
            let mag = (band * target_ai) / (s_seis[k] + stab);
            // −90° phase shift: multiply positive freqs by −i, negative conjugate freqs by +i.
            op_filter[k] = Complex::new(0.0, -mag);
            if k < half {
                op_filter[nfft - k] = Complex::new(0.0, mag);
            }
        }
        // Pre-calibrate global RMS scale factor on the strided traces so streaming writes match
        // input seismic RMS in a single out-of-core pass!
        let inv_nfft = 1.0 / nfft as f32;
        let mut out_sq_sum = 0.0f64;
        for tr in &cal_traces {
            for z in 0..n_z {
                tmp_buf[z] = Complex::new(if tr[z].is_finite() { tr[z] } else { 0.0 }, 0.0);
            }
            for slot in &mut tmp_buf[n_z..nfft] {
                *slot = Complex::new(0.0, 0.0);
            }
            fft_fwd.process(&mut tmp_buf);
            for k in 0..nfft {
                tmp_buf[k] *= op_filter[k];
            }
            fft_inv.process(&mut tmp_buf);
            for slot in &tmp_buf[..n_z] {
                let v = slot.re * inv_nfft;
                if v.is_finite() {
                    out_sq_sum += (v as f64) * (v as f64);
                }
            }
        }
        if in_sq_sum > 1e-12 && out_sq_sum > 1e-12 {
            let scale = (in_sq_sum / out_sq_sum).sqrt() as f32;
            for c in &mut op_filter {
                *c *= scale;
            }
        }
        drop(cal_traces);
        s1.finish();

        let out_name = req
            .output_name
            .clone()
            .unwrap_or_else(|| format!("Relative AI (SCI α={alpha:.2})"));
        let mut sink = ColumnSink::create(survey.clone(), &out_name, &ctx.storage)?;
        let (nbi, nbx) = sink.column_counts();
        let total_cols = (nbi * nbx).max(1) as u64;

        let s2 = ctx.scope(0.20, 0.90, "Streaming Colored Inversion operator");
        let cancel = &ctx.cancel;
        let mut done_cols = 0u64;
        for bi in 0..nbi {
            for bx in 0..nbx {
                ctx.check_cancelled()?;
                let col_samp = sink.column_sampling(bi, bx);
                let in_col = vol.store.read_brick(col_samp);
                let mut out_data = vec![0.0f32; in_col.data.len()];
                out_data
                    .par_chunks_mut(n_z)
                    .enumerate()
                    .try_for_each(|(ti, dst)| -> Result<(), OpError> {
                        if ti % 64 == 0 && cancel.is_cancelled() {
                            return Err(OpError::Cancelled);
                        }
                        let src = &in_col.data[ti * n_z..(ti + 1) * n_z];
                        let mut buf = vec![Complex::new(0.0f32, 0.0); nfft];
                        for z in 0..n_z {
                            buf[z] = Complex::new(if src[z].is_finite() { src[z] } else { 0.0 }, 0.0);
                        }
                        fft_fwd.process(&mut buf);
                        for k in 0..nfft {
                            buf[k] *= op_filter[k];
                        }
                        fft_inv.process(&mut buf);
                        for z in 0..n_z {
                            let v = buf[z].re * inv_nfft;
                            dst[z] = if v.is_finite() { v } else { 0.0 };
                        }
                        Ok(())
                    })?;
                let out_col = VolumeBrick {
                    layout: in_col.layout,
                    data: out_data,
                };
                sink.write_column(bi, bx, col_samp, &out_col)?;
                done_cols += 1;
                s2.set_units(done_cols, total_cols);
            }
        }
        s2.finish();

        let s3 = ctx.scope(0.90, 1.0, "Finalizing Relative AI volume");
        let (store, sbrk_path, storage_label) = sink.finish(ctx, &s3)?;

        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        delta.upsert_volumes.push(DeltaVolumeOutput {
            port_key: "relative_ai".into(),
            name: out_name.clone(),
            role: VolumeRole::Attribute,
            storage_label,
            provenance: format!("Colored Inversion α={alpha:.2} ({wells_used} well(s), {low_hz:.0}-{high_hz:.0} Hz)"),
            store,
            sbrk_path,
            default_colormap: ColormapPreset::SeismicRwb,
            symmetric: true,
        });
        delta.elapsed_ms = ms;
        delta.provenance_summary = format!(
            "Colored Inversion '{out_name}': α={alpha:.2} ({wells_used} well(s), {ms:.0} ms)"
        );
        delta.ui_hints = UiCommitHints {
            activate_volume_index: req.activate_output.then_some(0),
            toast_message: Some(delta.provenance_summary.clone()),
            canvas_summary: Some(format!("Colored Inversion α={alpha:.2} ({ms:.0} ms)")),
            ..Default::default()
        };
        delta.report_json = json!({
            "name": out_name,
            "calibrated_slope_alpha": alpha,
            "wells_used": wells_used,
            "band_hz": [low_hz, high_hz],
            "streamed_columns": done_cols,
            "elapsed_ms": ms,
        });
        Ok(delta)
    }
}

// =================================================================================================
// 2. Ant Tracking Swarm Fault Extraction (Pedersen et al. 2002) (`seis.detect.ant_tracking`)
// =================================================================================================

pub struct AntTrackingOperator {
    descriptor: OperatorDescriptor,
}

impl AntTrackingOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.detect.ant_tracking"),
                version: 1,
                name: "Ant Tracking (Swarm Fault Extraction)".into(),
                category: OperatorCategory::Structural,
                description: "Pedersen et al. (2002) virtual pheromone swarm connecting planar 3D fault ridges into an Ant-Track volume and optional FaultSurfaces.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Coherence / Fault Likelihood").optional_port()],
                outputs: vec![
                    PortSpec::volume_styled(
                        "ant_track",
                        "Ant Track Pheromone",
                        VolumeRole::StructureCoherence,
                        ColormapPreset::Turbo,
                        false,
                    ),
                    PortSpec {
                        key: "faults".into(),
                        label: "Extracted Faults".into(),
                        kind: PortKind::FaultSet,
                        optional: true,
                        default_role: None,
                        default_colormap: None,
                        symmetric: None,
                    },
                ],
                params: vec![
                    ParamSpec::int("num_ants", "Virtual Ants", 1600, 100, 20_000),
                    ParamSpec::int("max_steps", "Max Steps / Ant", 40, 8, 128),
                    ParamSpec::int("min_track_len", "Min Track Length", 8, 4, 64),
                    ParamSpec::float("deviation_deg", "Cone Deviation", 25.0, 5.0, 55.0).with_unit("deg"),
                    ParamSpec::bool("invert_coherence", "Invert Coherence (Low=Fault)", true),
                    ParamSpec::bool("extract_faults", "Auto-Extract 3D Fault Surfaces", true),
                    ParamSpec::int("max_faults", "Max Fault Surfaces", 6, 1, 20),
                ],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints {
                    colormap: ColormapPreset::Turbo,
                    symmetric: false,
                    role: VolumeRole::StructureCoherence,
                    accent_hex: Some(0xf43f5e),
                },
                aliases: vec!["ant_tracking".into(), "ant_track".into()],
                doc: None,
            },
        }
    }
}

impl Default for AntTrackingOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for AntTrackingOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &OperatorRequest, ws: &WorkspaceReadView) -> Result<(), OpError> {
        let _ = req.params.resolve_against(&self.descriptor.params)?;
        if req.inputs.contains_key("seismic") {
            let _ = resolve_vol(req, ws, "seismic", None)?;
        } else if ws.volume_by_role(VolumeRole::StructureCoherence).is_none()
            && ws.primary_raw_volume().is_none()
            && ws.active_volume().is_none()
        {
            return Err(OpError::MissingInput("coherence or seismic volume".into()));
        }
        if ws.survey.n_il() < 3 || ws.survey.n_xl() < 3 || ws.survey.n_z() < 3 {
            return Err(OpError::Validation(
                "Ant Tracking requires a 3D volume of at least 3×3×3 samples".into(),
            ));
        }
        Ok(())
    }

    fn plan(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
    ) -> Result<ExecutionPlan, OpError> {
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let num_ants = p.get_usize("num_ants", 1600).clamp(100, 20_000);
        let n_vox = ws.survey.n_il() * ws.survey.n_xl() * ws.survey.n_z();
        Ok(ExecutionPlan {
            estimated_ram_bytes: (n_vox as u64) * 4 * 3,
            use_sbrk_streaming: false,
            total_work_units: Some(num_ants as u64),
            summary: format!(
                "Global 3D pheromone swarm ({num_ants} ants over {}×{}×{})",
                ws.survey.n_il(),
                ws.survey.n_xl(),
                ws.survey.n_z()
            ),
        })
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let num_ants = p.get_usize("num_ants", 1600).clamp(100, 20_000);
        let max_steps = p.get_usize("max_steps", 40).clamp(8, 128);
        let min_len = p.get_usize("min_track_len", 8).clamp(4, 64);
        let cos_cone = p.get_f32("deviation_deg", 25.0).clamp(5.0, 55.0).to_radians().cos();
        let invert = p.get_bool("invert_coherence", true);
        let extract_faults = p.get_bool("extract_faults", true);
        let max_faults = p.get_usize("max_faults", 6).clamp(1, 20);

        let full_survey = ws.survey.clone();
        let s1 = ctx.scope(0.0, 0.25, "Preparing discontinuity field for Ant Tracking");
        let (brick, eval_survey, recon_strides, src_is_coh) = if req.inputs.contains_key("seismic") {
            let v = resolve_vol(req, ws, "seismic", None)?;
            let r = crate::extra_ops::read_recon_volume(v.store.as_ref(), &full_survey, 4_200_000, ctx)?;
            (r.brick, r.survey, r.strides, invert)
        } else if let Some(coh) = ws.volume_by_role(VolumeRole::StructureCoherence) {
            let r = crate::extra_ops::read_recon_volume(coh.store.as_ref(), &full_survey, 4_200_000, ctx)?;
            let inv_flag = !coh.meta.name.to_ascii_lowercase().contains("likelihood")
                && !coh.meta.name.to_ascii_lowercase().contains("enhanced")
                && invert;
            (r.brick, r.survey, r.strides, inv_flag)
        } else {
            let raw = resolve_vol(req, ws, "seismic", Some(VolumeRole::SeismicRaw))?;
            let r = crate::extra_ops::read_recon_volume(raw.store.as_ref(), &full_survey, 4_200_000, ctx)?;
            let dip = compute_structure_tensor_dip(&r.brick, &DipConfig::default());
            (dip.coherence, r.survey, r.strides, true)
        };
        ctx.check_cancelled()?;
        s1.finish();

        let (n_il, n_xl, n_z) = (brick.layout.n_il, brick.layout.n_xl, brick.layout.n_z);
        let n_vox = n_il * n_xl * n_z;
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &v in &brick.data {
            if v.is_finite() {
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
        }
        let span = (max_v - min_v).max(1e-6);
        let mut disc = vec![0.0f32; n_vox];
        for (i, &v) in brick.data.iter().enumerate() {
            let n = if v.is_finite() {
                ((v - min_v) / span).clamp(0.0, 1.0)
            } else {
                0.0
            };
            disc[i] = if src_is_coh { 1.0 - n } else { n };
        }

        // Gather candidate seed voxels above 75th-percentile discontinuity (deterministic stride).
        let mut seeds: Vec<(f32, usize, usize, usize)> = Vec::new();
        let seed_stride = ((n_vox / (num_ants * 6).max(1)).max(1)) as usize;
        for idx in (0..n_vox).step_by(seed_stride) {
            let d = disc[idx];
            if d >= 0.35 {
                let il = idx / (n_xl * n_z);
                let rem = idx % (n_xl * n_z);
                let xl = rem / n_z;
                let z = rem % n_z;
                seeds.push((d, il, xl, z));
            }
        }
        seeds.sort_by(|a, b| b.0.total_cmp(&a.0));
        seeds.truncate(num_ants);

        // Precompute 26-neighborhood unit direction vectors.
        let mut dirs: Vec<(isize, isize, isize, [f32; 3])> = Vec::with_capacity(26);
        for di in -1isize..=1 {
            for dx in -1isize..=1 {
                for dz in -1isize..=1 {
                    if di == 0 && dx == 0 && dz == 0 {
                        continue;
                    }
                    let norm = ((di * di + dx * dx + dz * dz) as f32).sqrt();
                    dirs.push((di, dx, dz, [di as f32 / norm, dx as f32 / norm, dz as f32 / norm]));
                }
            }
        }

        let s2 = ctx.scope(0.25, 0.78, format!("Simulating {} Ant-Tracking agents", seeds.len()));
        let mut pheromone = vec![0.0f32; n_vox];
        let mut accepted_tracks = 0usize;
        let idx_of = |il: usize, xl: usize, z: usize| (il * n_xl + xl) * n_z + z;

        for (ai, &(_score, s_il, s_xl, s_z)) in seeds.iter().enumerate() {
            if ai % 128 == 0 {
                ctx.check_cancelled()?;
                s2.set_units(ai as u64, seeds.len().max(1) as u64);
            }
            // Pick initial steepest-fault heading from 26-neighbors favoring vertical/dipping steps.
            let mut best_init = None;
            let mut best_val = 0.25f32;
            for &(di, dx, dz, u) in &dirs {
                if dz == 0 && (di == 0 || dx == 0) {
                    continue;
                }
                let ni = s_il as isize + di;
                let nx = s_xl as isize + dx;
                let nz = s_z as isize + dz;
                if ni < 0 || nx < 0 || nz < 0 || ni >= n_il as isize || nx >= n_xl as isize || nz >= n_z as isize {
                    continue;
                }
                let id = idx_of(ni as usize, nx as usize, nz as usize);
                let val = disc[id] + 0.25 * pheromone[id].min(2.0);
                if val > best_val {
                    best_val = val;
                    best_init = Some(u);
                }
            }
            let Some(init_dir) = best_init else {
                continue;
            };

            // Trace forward & backward from seed to form a contiguous fault segment.
            let mut path: Vec<usize> = vec![idx_of(s_il, s_xl, s_z)];
            for sign in [1.0f32, -1.0f32] {
                let mut cur = [s_il as isize, s_xl as isize, s_z as isize];
                let mut heading = [init_dir[0] * sign, init_dir[1] * sign, init_dir[2] * sign];
                let mut illegal = 0usize;
                for _ in 0..(max_steps / 2) {
                    let mut best_next: Option<(isize, isize, isize, [f32; 3], f32)> = None;
                    for &(di, dx, dz, u) in &dirs {
                        let dot = u[0] * heading[0] + u[1] * heading[1] + u[2] * heading[2];
                        if dot < cos_cone {
                            continue;
                        }
                        let ni = cur[0] + di;
                        let nx = cur[1] + dx;
                        let nz = cur[2] + dz;
                        if ni < 0 || nx < 0 || nz < 0 || ni >= n_il as isize || nx >= n_xl as isize || nz >= n_z as isize {
                            continue;
                        }
                        let id = idx_of(ni as usize, nx as usize, nz as usize);
                        let sc = disc[id] + 0.35 * pheromone[id].min(3.0);
                        if best_next.as_ref().is_none_or(|b| sc > b.4) {
                            best_next = Some((ni, nx, nz, u, sc));
                        }
                    }
                    let Some((ni, nx, nz, u, sc)) = best_next else {
                        break;
                    };
                    if sc < 0.25 {
                        illegal += 1;
                        if illegal > 2 {
                            break;
                        }
                    } else {
                        illegal = 0;
                    }
                    cur = [ni, nx, nz];
                    // Smoothly blend heading to keep tracks planar.
                    let hx = 0.7 * heading[0] + 0.3 * u[0];
                    let hy = 0.7 * heading[1] + 0.3 * u[1];
                    let hz = 0.7 * heading[2] + 0.3 * u[2];
                    let hn = (hx * hx + hy * hy + hz * hz).sqrt().max(1e-6);
                    heading = [hx / hn, hy / hn, hz / hn];
                    path.push(idx_of(ni as usize, nx as usize, nz as usize));
                }
            }

            if path.len() >= min_len {
                accepted_tracks += 1;
                let deposit = (path.len() as f32 / max_steps as f32).clamp(0.25, 1.5);
                for &vox in &path {
                    pheromone[vox] += deposit;
                }
            }
        }
        let max_p = pheromone.iter().copied().fold(0.0f32, f32::max).max(1e-6);
        for v in &mut pheromone {
            *v = (*v / max_p).sqrt().clamp(0.0, 1.0);
        }
        s2.finish();

        let s3 = ctx.scope(0.78, 1.0, "Saving Ant-Track volume & extracting faults");
        let ant_brick = VolumeBrick {
            layout: brick.layout,
            data: pheromone,
        };

        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        let mut extracted_count = 0usize;
        if extract_faults && accepted_tracks > 0 {
            // extract_fault_surfaces expects coherence-like low=fault volume -> invert pheromone.
            let inv_coh = VolumeBrick {
                layout: ant_brick.layout,
                data: ant_brick.data.iter().map(|&v| 1.0 - v).collect(),
            };
            let found = extract_fault_surfaces(
                &inv_coh,
                &eval_survey,
                &FaultExtractParams {
                    max_faults,
                    start_structure_id: ws.next_structure_id(),
                    ..Default::default()
                },
            );
            extracted_count = found.len();
            for (mut f, mut st) in found {
                crate::extra_ops::lift_fault_to_full(&mut f, recon_strides, &full_survey);
                crate::extra_ops::lift_structure_to_full(&mut st, recon_strides, &full_survey);
                delta.upsert_faults.push(f);
                delta.upsert_structures.push(st);
            }
        }

        let out_name = req
            .output_name
            .clone()
            .unwrap_or_else(|| "Ant Track Pheromone".to_string());
        if recon_strides == [1, 1, 1] {
            let (store, sbrk_path, storage_label) =
                write_brick_to_storage(ant_brick, full_survey, &out_name, ctx)?;
            delta.upsert_volumes.push(DeltaVolumeOutput {
                port_key: "ant_track".into(),
                name: out_name.clone(),
                role: VolumeRole::StructureCoherence,
                storage_label,
                provenance: format!("Ant Tracking ({accepted_tracks} tracks, {extracted_count} faults)"),
                store,
                sbrk_path,
                default_colormap: ColormapPreset::Turbo,
                symmetric: false,
            });
        }
        s3.finish();

        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        delta.elapsed_ms = ms;
        delta.provenance_summary = format!(
            "Ant Tracking: {accepted_tracks} planar tracks, {extracted_count} fault surface(s) ({ms:.0} ms)"
        );
        delta.ui_hints = UiCommitHints {
            activate_volume_index: req.activate_output.then_some(0),
            toast_message: Some(delta.provenance_summary.clone()),
            canvas_summary: Some(format!("Ant Tracking ({extracted_count} faults, {ms:.0} ms)")),
            reveal_new_interp_objects: extracted_count > 0,
            ..Default::default()
        };
        delta.report_json = json!({
            "name": out_name,
            "ants_launched": seeds.len(),
            "accepted_tracks": accepted_tracks,
            "extracted_faults": extracted_count,
            "elapsed_ms": ms,
        });
        Ok(delta)
    }
}

// =================================================================================================
// 3. Smooth Dynamic Time Warping (SDTW) Automated Well-Tie (`seis.interp.dtw_well_tie`)
// =================================================================================================

pub struct DtwWellTieOperator {
    descriptor: OperatorDescriptor,
}

impl DtwWellTieOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.interp.dtw_well_tie"),
                version: 1,
                name: "Smooth DTW Automated Well-Tie".into(),
                category: OperatorCategory::WellLogs,
                description: "Hale (2013) Smooth Dynamic Time Warping finding the globally optimal non-stationary stretch/squeeze time-depth shift curve between synthetic and 3D seismic.".into(),
                safety_tier: SafetyTier::ReadOnly,
                job_class: JobClass::InteractiveFast,
                inputs: vec![PortSpec {
                    key: "well".into(),
                    label: "Well".into(),
                    kind: PortKind::Well,
                    optional: true,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                outputs: vec![PortSpec {
                    key: "report".into(),
                    label: "SDTW Tie Report".into(),
                    kind: PortKind::ReportJson,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                params: vec![
                    ParamSpec::string("well_name", "Well Name", "", true),
                    ParamSpec::float("wavelet_hz", "Ricker Wavelet", 28.0, 8.0, 80.0).with_unit("Hz"),
                    ParamSpec::int("max_lag_samples", "Max Lag Bound", 16, 2, 64).with_unit("samples"),
                    ParamSpec::float("max_strain", "Max Strain (1/b)", 0.25, 0.05, 0.6),
                ],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints::default(),
                aliases: vec!["dtw_well_tie".into(), "sdtw_well_tie".into()],
                doc: None,
            },
        }
    }
}

impl Default for DtwWellTieOperator {
    fn default() -> Self {
        Self::new()
    }
}

fn normalize_trace(x: &[f32]) -> Vec<f32> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let var = x
        .iter()
        .map(|&v| {
            let d = v as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / n as f64;
    let std = var.sqrt().max(1e-12);
    x.iter().map(|&v| ((v as f64 - mean) / std) as f32).collect()
}

fn corr_1d(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n < 3 {
        return 0.0;
    }
    let ma = a[..n].iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let mb = b[..n].iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let mut num = 0.0f64;
    let mut da = 0.0f64;
    let mut db = 0.0f64;
    for i in 0..n {
        let xa = a[i] as f64 - ma;
        let xb = b[i] as f64 - mb;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
    }
    let den = (da * db).sqrt();
    if den > 1e-12 {
        (num / den).clamp(-1.0, 1.0) as f32
    } else {
        0.0
    }
}

impl Operator for DtwWellTieOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &OperatorRequest, ws: &WorkspaceReadView) -> Result<(), OpError> {
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let wname = p.get_str("well_name", "");
        let found = if !wname.trim().is_empty() {
            ws.well_by_name(wname)
        } else {
            ws.wells.first()
        };
        if found.is_none() {
            return Err(OpError::MissingInput("well".into()));
        }
        if ws.primary_raw_volume().is_none() {
            return Err(OpError::MissingInput("seismic".into()));
        }
        if ws.survey.n_z() < 8 {
            return Err(OpError::Validation(
                "DTW Well-Tie requires at least 8 vertical Z samples".into(),
            ));
        }
        Ok(())
    }

    fn plan(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
    ) -> Result<ExecutionPlan, OpError> {
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let max_lag = p.get_usize("max_lag_samples", 16).clamp(2, 64);
        let n_z = ws.survey.n_z();
        Ok(ExecutionPlan {
            estimated_ram_bytes: ((n_z * (2 * max_lag + 1) * 16) as u64).max(65_536),
            use_sbrk_streaming: true,
            total_work_units: Some(n_z as u64),
            summary: format!(
                "Localized well-corridor SDTW alignment (n_z={n_z}, ±{max_lag} samples)"
            ),
        })
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let wname = p.get_str("well_name", "");
        let well = if !wname.trim().is_empty() {
            ws.well_by_name(wname)
        } else {
            ws.wells.first()
        }
        .ok_or_else(|| OpError::MissingInput("well".into()))?;
        let wavelet_hz = p.get_f32("wavelet_hz", 28.0).clamp(8.0, 80.0);
        let max_lag = p.get_usize("max_lag_samples", 16).clamp(2, 64);
        let max_strain = p.get_f32("max_strain", 0.25).clamp(0.05, 0.6);

        let s1 = ctx.scope(
            0.0,
            0.35,
            format!("Sampling seismic along well '{}' & synthetic seismogram", well.name),
        );
        let raw = ws
            .primary_raw_volume()
            .ok_or_else(|| OpError::MissingInput("seismic".into()))?;
        // Read ONLY the minimal (il, xl) bounding corridor traversed by the well trajectory so
        // multi-GB volumes like Poseidon never load into RAM!
        let max_il = ws.survey.n_il().saturating_sub(1);
        let max_xl = ws.survey.n_xl().saturating_sub(1);
        let (il_min, il_max, xl_min, xl_max) = if well.trajectory.is_empty() {
            (0, max_il.min(1), 0, max_xl.min(1))
        } else {
            let mut i0 = max_il;
            let mut i1 = 0usize;
            let mut x0 = max_xl;
            let mut x1 = 0usize;
            for pt in &well.trajectory {
                let il = pt[0].round().clamp(0.0, max_il as f32) as usize;
                let xl = pt[1].round().clamp(0.0, max_xl as f32) as usize;
                i0 = i0.min(il);
                i1 = i1.max(il);
                x0 = x0.min(xl);
                x1 = x1.max(xl);
            }
            (i0, i1, x0, x1)
        };
        let sub_samp = TrcKeyZSampling {
            il_start: il_min,
            il_end: (il_max + 1).min(ws.survey.n_il()),
            xl_start: xl_min,
            xl_end: (xl_max + 1).min(ws.survey.n_xl()),
            z_start: 0,
            z_end: ws.survey.n_z(),
        };
        let brick = raw.store.read_brick(sub_samp);
        ctx.check_cancelled()?;
        let mut local_well = well.clone();
        for pt in &mut local_well.trajectory {
            pt[0] -= il_min as f32;
            pt[1] -= xl_min as f32;
        }
        let base_tie = compute_well_tie_oracle(&local_well, &brick, &ws.survey, wavelet_hz);
        s1.finish();

        let s2 = ctx.scope(
            0.35,
            1.0,
            format!("Solving Smooth DTW alignment for '{}'", well.name),
        );
        let n = base_tie.synthetic_trace.len().min(base_tie.seismic_trace.len());
        if n < 8 {
            return Err(OpError::Validation(format!(
                "Well '{}' has insufficient overlap ({n} samples) for SDTW well-tie",
                well.name
            )));
        }

        let syn = normalize_trace(&base_tie.synthetic_trace[..n]);
        let seis = normalize_trace(&base_tie.seismic_trace[..n]);
        let unwarped_corr = corr_1d(&syn, &seis);

        // Hale (2013) Smooth Dynamic Time Warping: coarse knot stride b = round(1 / max_strain).
        let b = (1.0 / max_strain).round().clamp(1.0, 20.0) as usize;
        let lags = 2 * max_lag + 1;
        let mut knots: Vec<usize> = (0..n).step_by(b).collect();
        if *knots.last().unwrap_or(&0) != n - 1 {
            knots.push(n - 1);
        }
        let nk = knots.len();
        let err_at = |i: usize, l_idx: usize| -> f32 {
            let lag = l_idx as isize - max_lag as isize;
            let j = (i as isize + lag).clamp(0, (n - 1) as isize) as usize;
            let d = syn[i] - seis[j];
            d * d
        };

        let mut dp = vec![f32::INFINITY; nk * lags];
        let mut back = vec![0usize; nk * lags];
        for l in 0..lags {
            dp[l] = err_at(knots[0], l);
        }
        for k in 1..nk {
            ctx.check_cancelled()?;
            let i_prev = knots[k - 1];
            let i_cur = knots[k];
            let span_i = (i_cur - i_prev).max(1);
            for l in 0..lags {
                let mut best_cost = f32::INFINITY;
                let mut best_pl = l;
                for dl in [-1isize, 0, 1] {
                    let pl_i = l as isize + dl;
                    if pl_i < 0 || pl_i >= lags as isize {
                        continue;
                    }
                    let pl = pl_i as usize;
                    // Accumulate linearly interpolated lag misfit across samples in (i_prev, i_cur].
                    let mut seg_err = 0.0f32;
                    for s in 1..=span_i {
                        let frac = s as f32 / span_i as f32;
                        let lag_f = (pl as f32 - max_lag as f32) * (1.0 - frac)
                            + (l as f32 - max_lag as f32) * frac;
                        let ii = i_prev + s;
                        let jf = (ii as f32 + lag_f).clamp(0.0, (n - 1) as f32);
                        let j0 = jf.floor() as usize;
                        let j1 = (j0 + 1).min(n - 1);
                        let f = jf - j0 as f32;
                        let sv = seis[j0] * (1.0 - f) + seis[j1] * f;
                        let d = syn[ii] - sv;
                        seg_err += d * d;
                    }
                    // Tiny L2 smoothness tie-breaker favoring smaller shifts when misfits tie.
                    let penalty = 0.01 * (dl * dl) as f32;
                    let total = dp[(k - 1) * lags + pl] + seg_err + penalty;
                    if total < best_cost {
                        best_cost = total;
                        best_pl = pl;
                    }
                }
                dp[k * lags + l] = best_cost;
                back[k * lags + l] = best_pl;
            }
        }

        // Backtrack globally optimal smooth lag curve.
        let mut best_end_l = 0usize;
        let mut best_end_cost = f32::INFINITY;
        for l in 0..lags {
            let c = dp[(nk - 1) * lags + l];
            if c < best_end_cost {
                best_end_cost = c;
                best_end_l = l;
            }
        }
        let mut knot_lags = vec![0.0f32; nk];
        let mut cur_l = best_end_l;
        for k in (0..nk).rev() {
            knot_lags[k] = cur_l as f32 - max_lag as f32;
            cur_l = back[k * lags + cur_l];
        }

        // Interpolate per-sample shift curve and warped seismic alignment.
        let mut lag_curve = vec![0.0f32; n];
        for k in 0..(nk - 1) {
            let i0 = knots[k];
            let i1 = knots[k + 1];
            let span = (i1 - i0).max(1) as f32;
            for i in i0..=i1 {
                let t = (i - i0) as f32 / span;
                lag_curve[i] = knot_lags[k] * (1.0 - t) + knot_lags[k + 1] * t;
            }
        }
        let mut warped_seis = vec![0.0f32; n];
        for i in 0..n {
            let jf = (i as f32 + lag_curve[i]).clamp(0.0, (n - 1) as f32);
            let j0 = jf.floor() as usize;
            let j1 = (j0 + 1).min(n - 1);
            let f = jf - j0 as f32;
            warped_seis[i] = seis[j0] * (1.0 - f) + seis[j1] * f;
        }
        let warped_corr = corr_1d(&syn, &warped_seis);
        let dt = ws.survey.z.step.max(0.5);
        let mean_shift_z = (lag_curve.iter().sum::<f32>() / n as f32) * dt;
        let min_shift_z = lag_curve.iter().copied().fold(f32::INFINITY, f32::min) * dt;
        let max_shift_z = lag_curve.iter().copied().fold(f32::NEG_INFINITY, f32::max) * dt;
        let max_stretch_pct = lag_curve
            .windows(2)
            .map(|w| (w[1] - w[0]).abs() * 100.0)
            .fold(0.0f32, f32::max);
        let step_out = (n / 32).max(1);
        let sampled_curve: Vec<[f32; 2]> = (0..n)
            .step_by(step_out)
            .map(|i| [ws.survey.z.start + i as f32 * dt, lag_curve[i] * dt])
            .collect();
        s2.finish();

        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        delta.elapsed_ms = ms;
        delta.provenance_summary = format!(
            "SDTW Well-Tie '{}': r {:.2} -> {:.2} (mean shift {:+.1} {}, max stretch {:.1}%, {ms:.0} ms)",
            well.name,
            unwarped_corr,
            warped_corr,
            mean_shift_z,
            ws.survey.z_domain.unit_label(),
            max_stretch_pct
        );
        delta.ui_hints.toast_message = Some(delta.provenance_summary.clone());
        delta.report_json = json!({
            "well_name": well.name,
            "wavelet_hz": wavelet_hz,
            "samples_used": n,
            "unwarped_corr": unwarped_corr,
            "constant_lag_best_corr": base_tie.best_corr,
            "warped_corr": warped_corr,
            "corr_improvement": warped_corr - unwarped_corr,
            "mean_shift_z": mean_shift_z,
            "min_shift_z": min_shift_z,
            "max_shift_z": max_shift_z,
            "max_stretch_pct": max_stretch_pct,
            "z_unit": ws.survey.z_domain.unit_label(),
            "shift_curve_z_vs_dz": sampled_curve,
            "elapsed_ms": ms,
        });
        Ok(delta)
    }
}

// =================================================================================================
// Shared Out-of-Core Feature Source & Symmetric Jacobi Eigensolver (for PCA & SOM Facies)
// =================================================================================================

enum FeatureSource {
    ExistingVolumes(Vec<(String, Arc<dyn VolumeStore>)>),
    AutoDerived {
        raw: Arc<dyn VolumeStore>,
        dt_ms: f32,
    },
}

impl FeatureSource {
    fn resolve(ws: &WorkspaceReadView, use_existing: bool) -> Result<Self, OpError> {
        let survey = &ws.survey;
        let (n_il, n_xl, n_z) = (survey.n_il(), survey.n_xl(), survey.n_z());
        if use_existing {
            let matching: Vec<(String, Arc<dyn VolumeStore>)> = ws
                .volumes
                .iter()
                .filter(|v| {
                    let s = v.store.survey();
                    s.n_il() == n_il && s.n_xl() == n_xl && s.n_z() == n_z
                })
                .take(8)
                .map(|v| (v.meta.name.clone(), v.store.clone()))
                .collect();
            if matching.len() >= 3 {
                return Ok(Self::ExistingVolumes(matching));
            }
        }
        let raw = ws
            .primary_raw_volume()
            .ok_or_else(|| OpError::MissingInput("seismic".into()))?;
        Ok(Self::AutoDerived {
            raw: raw.store.clone(),
            dt_ms: survey.z.step.max(1.0),
        })
    }

    fn feature_names(&self) -> Vec<String> {
        match self {
            Self::ExistingVolumes(vols) => vols.iter().map(|(n, _)| n.clone()).collect(),
            Self::AutoDerived { .. } => vec![
                "Raw Amplitude".into(),
                "Envelope".into(),
                "InstFreq".into(),
                "Similarity".into(),
                "Chaos".into(),
            ],
        }
    }

    fn feature_count(&self) -> usize {
        match self {
            Self::ExistingVolumes(vols) => vols.len(),
            Self::AutoDerived { .. } => 5,
        }
    }

    /// Extract all `k` feature arrays for a single full-Z vertical column `core_samp`,
    /// automatically reading halo padding for spatial attributes and trimming back cleanly
    /// so tiled boundaries are seamless.
    fn extract_column(
        &self,
        core_samp: TrcKeyZSampling,
        survey: &seis_core::SurvInfo,
        ctx: &ExecContext,
    ) -> Result<Vec<Vec<f32>>, OpError> {
        match self {
            Self::ExistingVolumes(vols) => {
                let mut cols = Vec::with_capacity(vols.len());
                for (_, store) in vols {
                    ctx.check_cancelled()?;
                    cols.push(store.read_brick(core_samp).data);
                }
                Ok(cols)
            }
            Self::AutoDerived { raw, dt_ms } => {
                // Halo of 4 traces covers Similarity (1) + GST Dip smooth_xy (2) + finite diff (1).
                let padded = core_samp.expanded(4, 4, 0, survey);
                let brick = raw.read_brick(padded);
                let backend = RustCpuBackend;
                ctx.check_cancelled()?;

                let env = backend.compute_brick(&brick, &AttributeKind::Envelope, *dt_ms);
                ctx.check_cancelled()?;
                let freq =
                    backend.compute_brick(&brick, &AttributeKind::InstantaneousFrequency, *dt_ms);
                ctx.check_cancelled()?;
                let sim = backend.compute_brick(
                    &brick,
                    &AttributeKind::Similarity {
                        il_stepout: 1,
                        xl_stepout: 1,
                        z_half_window: 4,
                    },
                    *dt_ms,
                );
                ctx.check_cancelled()?;
                let dip = compute_structure_tensor_dip(&brick, &DipConfig::default());
                ctx.check_cancelled()?;

                if padded == core_samp {
                    Ok(vec![
                        brick.data,
                        env.data,
                        freq.data,
                        sim.data,
                        dip.chaos.data,
                    ])
                } else {
                    let trim = TrcKeyZSampling {
                        il_start: core_samp.il_start - padded.il_start,
                        il_end: core_samp.il_end - padded.il_start,
                        xl_start: core_samp.xl_start - padded.xl_start,
                        xl_end: core_samp.xl_end - padded.xl_start,
                        z_start: 0,
                        z_end: survey.n_z(),
                    };
                    Ok(vec![
                        extract_sub_brick(&brick, trim).data,
                        extract_sub_brick(&env, trim).data,
                        extract_sub_brick(&freq, trim).data,
                        extract_sub_brick(&sim, trim).data,
                        extract_sub_brick(&dip.chaos, trim).data,
                    ])
                }
            }
        }
    }
}

/// Exact cyclic Jacobi eigensolver for a small symmetric `k × k` covariance matrix.
/// Returns `(eigenvalues_desc, eigenvectors_as_columns)`.
fn jacobi_eigen_symmetric(mat: &[f64], k: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let mut a = mat.to_vec();
    let mut v = vec![0.0f64; k * k];
    for i in 0..k {
        v[i * k + i] = 1.0;
    }
    for _ in 0..(k * k * 12).max(32) {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = 0.0f64;
        for i in 0..k {
            for j in (i + 1)..k {
                let val = a[i * k + j].abs();
                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off < 1e-12 {
            break;
        }
        let app = a[p * k + p];
        let aqq = a[q * k + q];
        let apq = a[p * k + q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p * k + p] = app - t * apq;
        a[q * k + q] = aqq + t * apq;
        a[p * k + q] = 0.0;
        a[q * k + p] = 0.0;
        for r in 0..k {
            if r != p && r != q {
                let arp = a[r * k + p];
                let arq = a[r * k + q];
                let np = c * arp - s * arq;
                let nq = s * arp + c * arq;
                a[r * k + p] = np;
                a[p * k + r] = np;
                a[r * k + q] = nq;
                a[q * k + r] = nq;
            }
            let vrp = v[r * k + p];
            let vrq = v[r * k + q];
            v[r * k + p] = c * vrp - s * vrq;
            v[r * k + q] = s * vrp + c * vrq;
        }
    }

    let mut pairs: Vec<(f64, Vec<f64>)> = (0..k)
        .map(|j| {
            let col = (0..k).map(|r| v[r * k + j]).collect();
            (a[j * k + j].max(0.0), col)
        })
        .collect();
    pairs.sort_by(|x, y| y.0.total_cmp(&x.0));
    let vals = pairs.iter().map(|x| x.0).collect();
    let vecs = pairs.into_iter().map(|x| x.1).collect();
    (vals, vecs)
}

// =================================================================================================
// 4. Multi-Attribute PCA (Principal Component Analysis) (`seis.ml.pca`)
// =================================================================================================

pub struct MultiAttribPcaOperator {
    descriptor: OperatorDescriptor,
}

impl MultiAttribPcaOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.ml.pca"),
                version: 1,
                name: "Multi-Attribute PCA (PC1–PC3)".into(),
                category: OperatorCategory::MachineLearning,
                description: "Compresses correlated seismic attribute volumes into 3 orthogonal Principal Component cubes capturing dominant geological variance.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Seismic").optional_port()],
                outputs: vec![
                    PortSpec::volume_styled("pc1", "PCA PC1", VolumeRole::Attribute, ColormapPreset::SeismicRwb, true),
                    PortSpec::volume_styled("pc2", "PCA PC2", VolumeRole::Attribute, ColormapPreset::SeismicRwb, true),
                    PortSpec::volume_styled("pc3", "PCA PC3", VolumeRole::Attribute, ColormapPreset::SeismicRwb, true),
                ],
                params: vec![
                    ParamSpec::int("n_components", "Principal Components", 3, 1, 3),
                    ParamSpec::bool("use_existing_volumes", "Use Existing Workspace Volumes (≥3)", true),
                ],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints {
                    colormap: ColormapPreset::SeismicRwb,
                    symmetric: true,
                    role: VolumeRole::Attribute,
                    accent_hex: Some(0xa855f7),
                },
                aliases: vec!["pca".into(), "multi_attribute_pca".into()],
                doc: None,
            },
        }
    }
}

impl Default for MultiAttribPcaOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for MultiAttribPcaOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &OperatorRequest, ws: &WorkspaceReadView) -> Result<(), OpError> {
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let use_existing = p.get_bool("use_existing_volumes", true);
        let _ = FeatureSource::resolve(ws, use_existing)?;
        if ws.survey.n_il() < 2 || ws.survey.n_xl() < 2 || ws.survey.n_z() < 4 {
            return Err(OpError::Validation(
                "Multi-Attribute PCA requires a volume of at least 2×2×4 samples".into(),
            ));
        }
        Ok(())
    }

    fn plan(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
    ) -> Result<ExecutionPlan, OpError> {
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let use_existing = p.get_bool("use_existing_volumes", true);
        let src = FeatureSource::resolve(ws, use_existing)?;
        let k = src.feature_count();
        let (n_il, n_xl, n_z) = (ws.survey.n_il(), ws.survey.n_xl(), ws.survey.n_z());
        let tile = DEFAULT_BRICK_DIM;
        let col_vox = (tile.min(n_il) + 8) * (tile.min(n_xl) + 8) * n_z;
        let n_cols = n_il.div_ceil(tile) * n_xl.div_ceil(tile);
        Ok(ExecutionPlan {
            estimated_ram_bytes: (col_vox as u64) * 4 * (k as u64 + 2),
            use_sbrk_streaming: true,
            total_work_units: Some((n_cols * 2) as u64),
            summary: format!(
                "Out-of-core two-pass PCA ({k} features, {n_cols} vertical {tile}×{tile}×{n_z} tiles)"
            ),
        })
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let n_comp = p.get_usize("n_components", 3).clamp(1, 3);
        let use_existing = p.get_bool("use_existing_volumes", true);

        let survey = ws.survey.clone();
        let (n_il, n_xl, n_z) = (survey.n_il(), survey.n_xl(), survey.n_z());
        let source = FeatureSource::resolve(ws, use_existing)?;
        let feat_names = source.feature_names();
        let k = source.feature_count();
        let out_k = n_comp.min(k);

        let tile_dim = storage_tile_dim(&ctx.storage);
        let nbi = n_il.div_ceil(tile_dim);
        let nbx = n_xl.div_ceil(tile_dim);
        let total_cols = (nbi * nbx).max(1) as u64;

        // Pass 1: Stream vertical columns to accumulate exact global mean, variance, and
        // correlation matrix without holding the full 3D feature stack in RAM!
        let s1 = ctx.scope(
            0.0,
            0.44,
            format!("Pass 1/2: Streaming {k}×{k} covariance across {total_cols} tile(s)"),
        );
        let mut sum = vec![0.0f64; k];
        let mut cross = vec![0.0f64; k * k];
        let mut n_valid = 0u64;
        let mut cached_single_tile: Option<Vec<Vec<f32>>> = None;
        let mut done_cols = 0u64;

        for bi in 0..nbi {
            for bx in 0..nbx {
                ctx.check_cancelled()?;
                let col_samp = TrcKeyZSampling {
                    il_start: bi * tile_dim,
                    il_end: ((bi + 1) * tile_dim).min(n_il),
                    xl_start: bx * tile_dim,
                    xl_end: ((bx + 1) * tile_dim).min(n_xl),
                    z_start: 0,
                    z_end: n_z,
                };
                let cols = source.extract_column(col_samp, &survey, ctx)?;
                let n_local = cols[0].len();
                let mut local_sum = vec![0.0f64; k];
                let mut local_cross = vec![0.0f64; k * k];
                let mut local_valid = 0u64;
                for vi in 0..n_local {
                    let mut all_finite = true;
                    for f in 0..k {
                        if !cols[f][vi].is_finite() {
                            all_finite = false;
                            break;
                        }
                    }
                    if !all_finite {
                        continue;
                    }
                    local_valid += 1;
                    for i in 0..k {
                        let xi = cols[i][vi] as f64;
                        local_sum[i] += xi;
                        for j in i..k {
                            local_cross[i * k + j] += xi * (cols[j][vi] as f64);
                        }
                    }
                }
                n_valid += local_valid;
                for i in 0..k {
                    sum[i] += local_sum[i];
                    for j in i..k {
                        cross[i * k + j] += local_cross[i * k + j];
                    }
                }
                if nbi == 1 && nbx == 1 {
                    cached_single_tile = Some(cols);
                }
                done_cols += 1;
                s1.set_units(done_cols, total_cols);
            }
        }
        s1.finish();

        let s2 = ctx.scope(0.44, 0.50, format!("Solving {k}×{k} PCA eigenproblem"));
        let denom = n_valid.max(1) as f64;
        let mean: Vec<f64> = sum.iter().map(|&s| s / denom).collect();
        let std_dev: Vec<f64> = (0..k)
            .map(|i| {
                let var = (cross[i * k + i] / denom - mean[i] * mean[i]).max(0.0);
                var.sqrt().max(1e-9)
            })
            .collect();
        let mut corr = vec![0.0f64; k * k];
        for i in 0..k {
            corr[i * k + i] = 1.0;
            for j in (i + 1)..k {
                let cov_ij = cross[i * k + j] / denom - mean[i] * mean[j];
                let r = (cov_ij / (std_dev[i] * std_dev[j])).clamp(-1.0, 1.0);
                corr[i * k + j] = r;
                corr[j * k + i] = r;
            }
        }
        let (evals, evecs) = jacobi_eigen_symmetric(&corr, k);
        let total_var: f64 = evals.iter().sum::<f64>().max(1e-12);
        let ratios: Vec<f32> = evals[..out_k]
            .iter()
            .map(|&e| (e / total_var) as f32)
            .collect();
        let weights_f32: Vec<Vec<f32>> = (0..out_k)
            .map(|c| evecs[c].iter().map(|&v| v as f32).collect())
            .collect();
        let mean_f32: Vec<f32> = mean.iter().map(|&m| m as f32).collect();
        let inv_std_f32: Vec<f32> = std_dev.iter().map(|&s| (1.0 / s) as f32).collect();
        s2.finish();

        // Pass 2: Stream columns once through all `out_k` output sinks (PC1..PC3).
        let mut sinks = Vec::with_capacity(out_k);
        for c in 0..out_k {
            sinks.push(ColumnSink::create(
                survey.clone(),
                &format!("pca_pc{}", c + 1),
                &ctx.storage,
            )?);
        }
        let s3 = ctx.scope(
            0.50,
            0.92,
            format!("Pass 2/2: Projecting {out_k} Principal Component cube(s)"),
        );
        let mut proj_done = 0u64;
        for bi in 0..nbi {
            for bx in 0..nbx {
                ctx.check_cancelled()?;
                let col_samp = sinks[0].column_sampling(bi, bx);
                let cols = if let Some(cached) = cached_single_tile.take() {
                    cached
                } else {
                    source.extract_column(col_samp, &survey, ctx)?
                };
                let col_layout =
                    BrickLayout::contiguous(col_samp.n_il(), col_samp.n_xl(), col_samp.n_z());
                let n_local = col_layout.len();
                for c in 0..out_k {
                    ctx.check_cancelled()?;
                    let w = &weights_f32[c];
                    let mut pc_data = vec![0.0f32; n_local];
                    pc_data.par_iter_mut().enumerate().for_each(|(vi, dst)| {
                        let mut acc = 0.0f32;
                        for f in 0..k {
                            let raw_v = cols[f][vi];
                            let z = if raw_v.is_finite() {
                                ((raw_v - mean_f32[f]) * inv_std_f32[f]).clamp(-6.0, 6.0)
                            } else {
                                0.0
                            };
                            acc += z * w[f];
                        }
                        *dst = acc;
                    });
                    let col_brick = VolumeBrick {
                        layout: col_layout,
                        data: pc_data,
                    };
                    sinks[c].write_column(bi, bx, col_samp, &col_brick)?;
                }
                proj_done += 1;
                s3.set_units(proj_done, total_cols);
            }
        }
        s3.finish();

        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        let fin_span = 0.08 / out_k.max(1) as f32;
        for (c, sink) in sinks.into_iter().enumerate() {
            let fs = ctx.scope(
                0.92 + c as f32 * fin_span,
                (0.92 + (c + 1) as f32 * fin_span).min(1.0),
                format!("Finalizing PCA PC{}", c + 1),
            );
            let (store, sbrk_path, storage_label) = sink.finish(ctx, &fs)?;
            let out_name = format!("PCA PC{} ({:.1}% var)", c + 1, ratios[c] * 100.0);
            delta.upsert_volumes.push(DeltaVolumeOutput {
                port_key: format!("pc{}", c + 1),
                name: out_name,
                role: VolumeRole::Attribute,
                storage_label,
                provenance: format!("PCA PC{} over [{}]", c + 1, feat_names.join(", ")),
                store,
                sbrk_path,
                default_colormap: ColormapPreset::SeismicRwb,
                symmetric: true,
            });
        }

        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        let cum_pct: f32 = ratios.iter().sum::<f32>() * 100.0;
        delta.elapsed_ms = ms;
        delta.provenance_summary = format!(
            "Multi-Attribute PCA ({k} inputs -> {out_k} PCs capturing {cum_pct:.1}% variance, {ms:.0} ms)"
        );
        delta.ui_hints = UiCommitHints {
            activate_volume_index: req.activate_output.then_some(0),
            toast_message: Some(delta.provenance_summary.clone()),
            canvas_summary: Some(format!("PCA {out_k} PCs ({cum_pct:.1}% var)")),
            ..Default::default()
        };
        delta.report_json = json!({
            "input_features": feat_names,
            "explained_variance_ratios": ratios,
            "cumulative_variance_pct": cum_pct,
            "streamed_columns": total_cols,
            "elapsed_ms": ms,
        });
        Ok(delta)
    }
}

// =================================================================================================
// 5. Unsupervised Seismic Facies Classification (SOM / K-Means) (`seis.ml.seismic_facies`)
// =================================================================================================

pub struct SeismicFaciesOperator {
    descriptor: OperatorDescriptor,
}

impl SeismicFaciesOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.ml.seismic_facies"),
                version: 1,
                name: "Seismic Facies Classification (SOM / K-Means)".into(),
                category: OperatorCategory::MachineLearning,
                description: "Kohonen Self-Organizing Map (SOM) or K-Means++ clustering multi-attribute volumes into topologically ordered depositional facies classes.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Seismic").optional_port()],
                outputs: vec![PortSpec::volume_styled(
                    "facies",
                    "Seismic Facies",
                    VolumeRole::Attribute,
                    ColormapPreset::Spectrum,
                    false,
                )],
                params: vec![
                    ParamSpec::enumeration(
                        "method",
                        "Clustering Method",
                        "som",
                        vec![
                            EnumChoice::new("som", "Self-Organizing Map (SOM)"),
                            EnumChoice::new("kmeans", "K-Means++"),
                        ],
                    ),
                    ParamSpec::int("num_classes", "Facies Classes", 6, 2, 16),
                    ParamSpec::int("iterations", "Training Epochs", 20, 5, 100),
                    ParamSpec::bool("use_existing_volumes", "Use Existing Workspace Volumes (≥3)", true),
                ],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints {
                    colormap: ColormapPreset::Spectrum,
                    symmetric: false,
                    role: VolumeRole::Attribute,
                    accent_hex: Some(0xec4899),
                },
                aliases: vec!["seismic_facies".into(), "som_facies".into(), "kmeans_facies".into()],
                doc: None,
            },
        }
    }
}

impl Default for SeismicFaciesOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for SeismicFaciesOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &OperatorRequest, ws: &WorkspaceReadView) -> Result<(), OpError> {
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let use_existing = p.get_bool("use_existing_volumes", true);
        let _ = FeatureSource::resolve(ws, use_existing)?;
        if ws.survey.n_il() < 2 || ws.survey.n_xl() < 2 || ws.survey.n_z() < 4 {
            return Err(OpError::Validation(
                "Seismic Facies Classification requires a volume of at least 2×2×4 samples".into(),
            ));
        }
        Ok(())
    }

    fn plan(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
    ) -> Result<ExecutionPlan, OpError> {
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let use_existing = p.get_bool("use_existing_volumes", true);
        let src = FeatureSource::resolve(ws, use_existing)?;
        let k = src.feature_count();
        let (n_il, n_xl, n_z) = (ws.survey.n_il(), ws.survey.n_xl(), ws.survey.n_z());
        let tile = DEFAULT_BRICK_DIM;
        let col_vox = (tile.min(n_il) + 8) * (tile.min(n_xl) + 8) * n_z;
        let n_cols = n_il.div_ceil(tile) * n_xl.div_ceil(tile);
        Ok(ExecutionPlan {
            estimated_ram_bytes: (col_vox as u64) * 4 * (k as u64 + 2) + 512 * 1024,
            use_sbrk_streaming: true,
            total_work_units: Some((n_cols * 2) as u64),
            summary: format!(
                "Out-of-core two-pass Seismic Facies ({k} features, {n_cols} vertical {tile}×{tile}×{n_z} tiles)"
            ),
        })
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let method = p.get_str("method", "som").to_string();
        let n_classes = p.get_usize("num_classes", 6).clamp(2, 16);
        let epochs = p.get_usize("iterations", 20).clamp(5, 100);
        let use_existing = p.get_bool("use_existing_volumes", true);

        let survey = ws.survey.clone();
        let (n_il, n_xl, n_z) = (survey.n_il(), survey.n_xl(), survey.n_z());
        let n_vox = n_il * n_xl * n_z;
        let source = FeatureSource::resolve(ws, use_existing)?;
        let feat_names = source.feature_names();
        let k = source.feature_count();

        let tile_dim = storage_tile_dim(&ctx.storage);
        let nbi = n_il.div_ceil(tile_dim);
        let nbx = n_xl.div_ceil(tile_dim);
        let total_cols = (nbi * nbx).max(1) as u64;
        let sample_stride = (n_vox / 16_000).max(1);

        // Pass 1: Stream columns to compute exact feature mean/std AND collect ≤16k strided
        // training sample vectors in tiny RAM.
        let s1 = ctx.scope(
            0.0,
            0.38,
            format!("Pass 1/2: Streaming feature stats & samples across {total_cols} tile(s)"),
        );
        let mut sum = vec![0.0f64; k];
        let mut sum_sq = vec![0.0f64; k];
        let mut cnt = vec![0u64; k];
        let mut raw_samples: Vec<Vec<f32>> = Vec::with_capacity(16_384);
        let mut cached_single_tile: Option<Vec<Vec<f32>>> = None;
        let mut done_cols = 0u64;

        for bi in 0..nbi {
            for bx in 0..nbx {
                ctx.check_cancelled()?;
                let col_samp = TrcKeyZSampling {
                    il_start: bi * tile_dim,
                    il_end: ((bi + 1) * tile_dim).min(n_il),
                    xl_start: bx * tile_dim,
                    xl_end: ((bx + 1) * tile_dim).min(n_xl),
                    z_start: 0,
                    z_end: n_z,
                };
                let cols = source.extract_column(col_samp, &survey, ctx)?;
                let col_il = col_samp.n_il();
                let col_xl = col_samp.n_xl();
                for f in 0..k {
                    for &v in &cols[f] {
                        if v.is_finite() {
                            let vd = v as f64;
                            sum[f] += vd;
                            sum_sq[f] += vd * vd;
                            cnt[f] += 1;
                        }
                    }
                }
                // Collect deterministic global-strided training vectors across the 3D survey.
                for lil in 0..col_il {
                    let g_il = col_samp.il_start + lil;
                    for lxl in 0..col_xl {
                        let g_xl = col_samp.xl_start + lxl;
                        let local_base = (lil * col_xl + lxl) * n_z;
                        let global_base = (g_il * n_xl + g_xl) * n_z;
                        let rem = global_base % sample_stride;
                        let first_z = if rem == 0 { 0 } else { sample_stride - rem };
                        let mut z = first_z;
                        while z < n_z {
                            let lvi = local_base + z;
                            raw_samples.push((0..k).map(|f| cols[f][lvi]).collect());
                            z += sample_stride;
                        }
                    }
                }
                if nbi == 1 && nbx == 1 {
                    cached_single_tile = Some(cols);
                }
                done_cols += 1;
                s1.set_units(done_cols, total_cols);
            }
        }
        let mean_f32: Vec<f32> = (0..k)
            .map(|f| (sum[f] / cnt[f].max(1) as f64) as f32)
            .collect();
        let inv_std_f32: Vec<f32> = (0..k)
            .map(|f| {
                let m = sum[f] / cnt[f].max(1) as f64;
                let var = (sum_sq[f] / cnt[f].max(1) as f64 - m * m).max(0.0);
                (1.0 / var.sqrt().max(1e-9)) as f32
            })
            .collect();
        if raw_samples.is_empty() {
            raw_samples.push(vec![0.0; k]);
        }
        let samples: Vec<Vec<f32>> = raw_samples
            .into_iter()
            .map(|mut v| {
                for f in 0..k {
                    v[f] = if v[f].is_finite() {
                        ((v[f] - mean_f32[f]) * inv_std_f32[f]).clamp(-6.0, 6.0)
                    } else {
                        0.0
                    };
                }
                v
            })
            .collect();
        let n_samp = samples.len().max(1);
        s1.finish();

        let s2 = ctx.scope(
            0.38,
            0.62,
            format!("Training {method} ({n_classes} facies classes)"),
        );
        // Deterministic K-Means++ / spread seeding from sample quantiles.
        let mut weights: Vec<Vec<f32>> = Vec::with_capacity(n_classes);
        weights.push(samples[0].clone());
        while weights.len() < n_classes {
            let mut best_idx = 0usize;
            let mut best_d2 = -1.0f32;
            for (si, x) in samples.iter().enumerate() {
                let d2 = weights
                    .iter()
                    .map(|w| {
                        x.iter()
                            .zip(w.iter())
                            .map(|(&a, &b)| (a - b) * (a - b))
                            .sum::<f32>()
                    })
                    .fold(f32::INFINITY, f32::min);
                if d2 > best_d2 {
                    best_d2 = d2;
                    best_idx = si;
                }
            }
            weights.push(samples[best_idx].clone());
        }

        if method == "som" {
            // 1D topological Kohonen SOM chain so neighboring facies IDs represent similar geology.
            let sigma0 = (n_classes as f32 * 0.5).max(1.0);
            for ep in 0..epochs {
                ctx.check_cancelled()?;
                let frac = ep as f32 / epochs.max(1) as f32;
                let lr = 0.35 * (0.05f32 / 0.35f32).powf(frac);
                let sigma = (sigma0 * (0.4f32 / sigma0).powf(frac)).max(0.35);
                let two_sig2 = 2.0 * sigma * sigma;

                let mut num = vec![vec![0.0f64; k]; n_classes];
                let mut den = vec![0.0f64; n_classes];
                for x in &samples {
                    let mut bmu = 0usize;
                    let mut best_d2 = f32::INFINITY;
                    for (ci, w) in weights.iter().enumerate() {
                        let d2: f32 = x
                            .iter()
                            .zip(w.iter())
                            .map(|(&a, &b)| (a - b) * (a - b))
                            .sum();
                        if d2 < best_d2 {
                            best_d2 = d2;
                            bmu = ci;
                        }
                    }
                    for ci in 0..n_classes {
                        let gd = (ci as f32 - bmu as f32).abs();
                        let h = (-gd * gd / two_sig2).exp() as f64;
                        den[ci] += h;
                        for f in 0..k {
                            num[ci][f] += h * (x[f] as f64);
                        }
                    }
                }
                for ci in 0..n_classes {
                    if den[ci] > 1e-9 {
                        for f in 0..k {
                            let target = (num[ci][f] / den[ci]) as f32;
                            weights[ci][f] = weights[ci][f] * (1.0 - lr) + target * lr;
                        }
                    }
                }
                s2.set_units((ep + 1) as u64, epochs as u64);
            }
        } else {
            // K-Means Lloyd updates
            for ep in 0..epochs {
                ctx.check_cancelled()?;
                let mut sums = vec![vec![0.0f64; k]; n_classes];
                let mut cnts = vec![0usize; n_classes];
                for x in &samples {
                    let mut bmu = 0usize;
                    let mut best_d2 = f32::INFINITY;
                    for (ci, w) in weights.iter().enumerate() {
                        let d2: f32 = x
                            .iter()
                            .zip(w.iter())
                            .map(|(&a, &b)| (a - b) * (a - b))
                            .sum();
                        if d2 < best_d2 {
                            best_d2 = d2;
                            bmu = ci;
                        }
                    }
                    cnts[bmu] += 1;
                    for f in 0..k {
                        sums[bmu][f] += x[f] as f64;
                    }
                }
                for ci in 0..n_classes {
                    if cnts[ci] > 0 {
                        for f in 0..k {
                            weights[ci][f] = (sums[ci][f] / cnts[ci] as f64) as f32;
                        }
                    }
                }
                s2.set_units((ep + 1) as u64, epochs as u64);
            }
        }
        s2.finish();

        // Pass 2: Stream columns once to classify every voxel directly into ColumnSink.
        let out_name = req
            .output_name
            .clone()
            .unwrap_or_else(|| format!("Seismic Facies ({} × {n_classes})", method.to_uppercase()));
        let mut sink = ColumnSink::create(survey.clone(), &out_name, &ctx.storage)?;
        let s3 = ctx.scope(
            0.62,
            0.93,
            format!("Pass 2/2: Classifying 3D facies across {total_cols} tile(s)"),
        );
        let mut counts = vec![0usize; n_classes];
        let mut cls_done = 0u64;
        for bi in 0..nbi {
            for bx in 0..nbx {
                ctx.check_cancelled()?;
                let col_samp = sink.column_sampling(bi, bx);
                let cols = if let Some(cached) = cached_single_tile.take() {
                    cached
                } else {
                    source.extract_column(col_samp, &survey, ctx)?
                };
                let col_layout =
                    BrickLayout::contiguous(col_samp.n_il(), col_samp.n_xl(), col_samp.n_z());
                let mut facies_data = vec![0.0f32; col_layout.len()];
                facies_data.par_iter_mut().enumerate().for_each(|(vi, dst)| {
                    let mut bmu = 0usize;
                    let mut best_d2 = f32::INFINITY;
                    for (ci, w) in weights.iter().enumerate() {
                        let mut d2 = 0.0f32;
                        for f in 0..k {
                            let raw_v = cols[f][vi];
                            let z = if raw_v.is_finite() {
                                ((raw_v - mean_f32[f]) * inv_std_f32[f]).clamp(-6.0, 6.0)
                            } else {
                                0.0
                            };
                            let diff = z - w[f];
                            d2 += diff * diff;
                        }
                        if d2 < best_d2 {
                            best_d2 = d2;
                            bmu = ci;
                        }
                    }
                    *dst = (bmu + 1) as f32;
                });
                for &c in &facies_data {
                    let idx = (c as usize).saturating_sub(1).min(n_classes - 1);
                    counts[idx] += 1;
                }
                let col_brick = VolumeBrick {
                    layout: col_layout,
                    data: facies_data,
                };
                sink.write_column(bi, bx, col_samp, &col_brick)?;
                cls_done += 1;
                s3.set_units(cls_done, total_cols);
            }
        }
        s3.finish();

        let s4 = ctx.scope(0.93, 1.0, "Finalizing Seismic Facies volume");
        let (store, sbrk_path, storage_label) = sink.finish(ctx, &s4)?;

        let class_pcts: Vec<f32> = counts
            .iter()
            .map(|&c| (c as f32 / n_vox.max(1) as f32) * 100.0)
            .collect();

        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        delta.upsert_volumes.push(DeltaVolumeOutput {
            port_key: "facies".into(),
            name: out_name.clone(),
            role: VolumeRole::Attribute,
            storage_label,
            provenance: format!(
                "{} {n_classes}-class facies over [{}]",
                method.to_uppercase(),
                feat_names.join(", ")
            ),
            store,
            sbrk_path,
            default_colormap: ColormapPreset::Spectrum,
            symmetric: false,
        });
        delta.elapsed_ms = ms;
        delta.provenance_summary = format!(
            "Seismic Facies ({}, {n_classes} classes, {n_samp} training samples, {ms:.0} ms)",
            method.to_uppercase()
        );
        delta.ui_hints = UiCommitHints {
            activate_volume_index: req.activate_output.then_some(0),
            toast_message: Some(delta.provenance_summary.clone()),
            canvas_summary: Some(format!("Facies ({n_classes} classes, {ms:.0} ms)")),
            ..Default::default()
        };
        delta.report_json = json!({
            "name": out_name,
            "method": method,
            "num_classes": n_classes,
            "input_features": feat_names,
            "class_voxel_counts": counts,
            "class_percentages": class_pcts,
            "streamed_columns": total_cols,
            "elapsed_ms": ms,
        });
        Ok(delta)
    }
}

// =================================================================================================
// 6. Memory-Bounded Mojo-Accelerated Wu & Hale Global RGT / Flattener (`seis.rgt.multi_horizon_rgt`)
// =================================================================================================

/// Choose balanced `(s_il, s_xl, s_z)` decimation strides so the global Wu & Hale PCG solver grid
/// stays strictly within `max_solver_ram_mb` (9× `f32` grids worst-case = 36 bytes/voxel), while
/// preserving 1:1 full resolution whenever the survey fits in budget!
pub fn compute_solver_grid_strides(
    n_il: usize,
    n_xl: usize,
    n_z: usize,
    max_solver_ram_mb: usize,
) -> ([usize; 3], [usize; 3], u64) {
    let budget_bytes = (max_solver_ram_mb.clamp(128, 4096) as u64) * 1024 * 1024;
    let bytes_per_voxel: u64 = 36; // p_il, p_xl, wp, eff_wp, rgt, res, d, q, z_buf
    let max_voxels = (budget_bytes / bytes_per_voxel).max(64);

    let mut s = [1usize, 1usize, 1usize];
    let dims = [n_il.max(1), n_xl.max(1), n_z.max(1)];
    let min_grid = [3usize.min(dims[0]), 3usize.min(dims[1]), 4usize.min(dims[2])];

    loop {
        let g = [
            dims[0].div_ceil(s[0]),
            dims[1].div_ceil(s[1]),
            dims[2].div_ceil(s[2]),
        ];
        let vox = (g[0] as u64)
            .saturating_mul(g[1] as u64)
            .saturating_mul(g[2] as u64);
        if vox <= max_voxels {
            return (s, g, vox.saturating_mul(bytes_per_voxel));
        }
        // Pick the axis with largest effective extent (slight preference to decimate lateral axes
        // first because structural shifts are laterally smoother than high-freq vertical sampling).
        let mut best_axis = None;
        let mut best_score = 0.0f64;
        for ax in 0..3 {
            let next_g = dims[ax].div_ceil(s[ax] + 1);
            if next_g < min_grid[ax] {
                continue;
            }
            let weight = if ax < 2 { 1.35 } else { 1.0 };
            let score = (g[ax] as f64) * weight;
            if score > best_score {
                best_score = score;
                best_axis = Some(ax);
            }
        }
        match best_axis {
            Some(ax) => s[ax] += 1,
            None => return (s, g, vox.saturating_mul(bytes_per_voxel)),
        }
    }
}

fn downsample_horizon_grid(
    hor: &Horizon3D,
    g_il: usize,
    g_xl: usize,
    s_il: usize,
    s_xl: usize,
    s_z: usize,
    g_z: usize,
) -> Grid2D {
    let mut grid = Grid2D::empty_nan(g_il, g_xl);
    let max_gz = (g_z.saturating_sub(1)) as f32;
    for gi in 0..g_il {
        let il = (gi * s_il).min(hor.n_il.saturating_sub(1));
        for gx in 0..g_xl {
            let xl = (gx * s_xl).min(hor.n_xl.saturating_sub(1));
            if let Some(z) = hor.get(il, xl) {
                grid.values[gi * g_xl + gx] = (z / s_z as f32).clamp(0.0, max_gz);
            }
        }
    }
    grid
}

fn trilinear_upsample_rgt_column(
    rgt_g: &VolumeBrick,
    il_start: usize,
    il_end: usize,
    xl_start: usize,
    xl_end: usize,
    n_z: usize,
    strides: [usize; 3],
) -> VolumeBrick {
    let ni = il_end - il_start;
    let nx = xl_end - xl_start;
    let mut out = VolumeBrick::zeros(ni, nx, n_z);
    let g_il = rgt_g.layout.n_il;
    let g_xl = rgt_g.layout.n_xl;
    let g_z = rgt_g.layout.n_z;

    if strides == [1, 1, 1] && g_z == n_z {
        for li in 0..ni {
            for lx in 0..nx {
                let src = rgt_g.trace(il_start + li, xl_start + lx);
                out.trace_mut(li, lx).copy_from_slice(src);
            }
        }
        return out;
    }

    let z_scale = if g_z > 1 {
        (n_z.saturating_sub(1) as f32) / ((g_z - 1) as f32)
    } else {
        1.0
    };
    let inv_si = 1.0 / (strides[0] as f32);
    let inv_sx = 1.0 / (strides[1] as f32);
    let inv_sz = 1.0 / (strides[2] as f32);
    let max_gi = (g_il.saturating_sub(1)) as f32;
    let max_gx = (g_xl.saturating_sub(1)) as f32;
    let max_gz = (g_z.saturating_sub(1)) as f32;

    out.data
        .par_chunks_mut(n_z)
        .enumerate()
        .for_each(|(tr_idx, dst)| {
            let li = tr_idx / nx;
            let lx = tr_idx % nx;
            let fi = ((il_start + li) as f32 * inv_si).clamp(0.0, max_gi);
            let fx = ((xl_start + lx) as f32 * inv_sx).clamp(0.0, max_gx);
            let i0 = fi.floor() as usize;
            let i1 = (i0 + 1).min(g_il - 1);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(g_xl - 1);
            let wi = fi - i0 as f32;
            let wx = fx - x0 as f32;
            let w00 = (1.0 - wi) * (1.0 - wx);
            let w10 = wi * (1.0 - wx);
            let w01 = (1.0 - wi) * wx;
            let w11 = wi * wx;

            let t00 = rgt_g.trace(i0, x0);
            let t10 = rgt_g.trace(i1, x0);
            let t01 = rgt_g.trace(i0, x1);
            let t11 = rgt_g.trace(i1, x1);

            for z in 0..n_z {
                let fz = (z as f32 * inv_sz).clamp(0.0, max_gz);
                let z0 = fz.floor() as usize;
                let z1 = (z0 + 1).min(g_z - 1);
                let wz = fz - z0 as f32;
                let v0 = w00 * t00[z0] + w10 * t10[z0] + w01 * t01[z0] + w11 * t11[z0];
                let v1 = w00 * t00[z1] + w10 * t10[z1] + w01 * t01[z1] + w11 * t11[z1];
                dst[z] = (v0 * (1.0 - wz) + v1 * wz) * z_scale;
            }
        });
    out
}

fn resample_column_rust_fallback(
    seis_col: &VolumeBrick,
    rgt_in: &VolumeBrick,
) -> (VolumeBrick, VolumeBrick) {
    let n_il = seis_col.layout.n_il;
    let n_xl = seis_col.layout.n_xl;
    let n_z = seis_col.layout.n_z;
    let mut flat = VolumeBrick::zeros(n_il, n_xl, n_z);
    let mut rgt_out = rgt_in.clone();

    rgt_out
        .data
        .par_chunks_mut(n_z)
        .zip(flat.data.par_chunks_mut(n_z))
        .enumerate()
        .for_each(|(ti, (rgt_tr, flat_tr))| {
            let seis_tr = &seis_col.data[ti * n_z..(ti + 1) * n_z];
            if !rgt_tr[0].is_finite() {
                rgt_tr[0] = 0.0;
            }
            for z in 1..n_z {
                if !rgt_tr[z].is_finite() {
                    rgt_tr[z] = z as f32;
                }
                if rgt_tr[z] <= rgt_tr[z - 1] + 1e-3 {
                    rgt_tr[z] = rgt_tr[z - 1] + 1e-3;
                }
            }
            let t_min = rgt_tr[0];
            let t_max = rgt_tr[n_z - 1];
            let span = (t_max - t_min).max(1e-5);
            let scale = (n_z.saturating_sub(1) as f32) / span;
            for v in rgt_tr.iter_mut() {
                *v = (*v - t_min) * scale;
            }

            let mut z_cursor = 0usize;
            for tau in 0..n_z {
                let t_target = tau as f32;
                while z_cursor + 1 < n_z && rgt_tr[z_cursor + 1] < t_target {
                    z_cursor += 1;
                }
                let z0 = z_cursor;
                let z1 = (z0 + 1).min(n_z - 1);
                let denom = (rgt_tr[z1] - rgt_tr[z0]).max(1e-6);
                let f = ((t_target - rgt_tr[z0]) / denom).clamp(0.0, 1.0);
                flat_tr[tau] = seis_tr[z0] * (1.0 - f) + seis_tr[z1] * f;
            }
        });
    (flat, rgt_out)
}

fn compose_monotone_rgt_inplace(u_prev: &mut VolumeBrick, du: &VolumeBrick) {
    let n_z = u_prev.layout.n_z;
    let max_z = (n_z.saturating_sub(1)) as f32;
    u_prev
        .data
        .par_chunks_mut(n_z)
        .enumerate()
        .for_each(|(ti, prev_tr)| {
            let du_tr = &du.data[ti * n_z..(ti + 1) * n_z];
            for v in prev_tr.iter_mut() {
                let u = v.clamp(0.0, max_z);
                let i0 = (u.floor() as usize).min(n_z - 1);
                let i1 = (i0 + 1).min(n_z - 1);
                let f = (u - i0 as f32).clamp(0.0, 1.0);
                *v = du_tr[i0] * (1.0 - f) + du_tr[i1] * f;
            }
            for z in 1..n_z {
                if prev_tr[z] <= prev_tr[z - 1] + 1e-3 {
                    prev_tr[z] = prev_tr[z - 1] + 1e-3;
                }
            }
            let t0 = prev_tr[0];
            let span = (prev_tr[n_z - 1] - t0).max(1e-5);
            let scale = max_z / span;
            for v in prev_tr.iter_mut() {
                *v = (*v - t0) * scale;
            }
        });
}

fn solve_rgt_rust_fallback(
    p_il: &VolumeBrick,
    p_xl: &VolumeBrick,
    hors_coarse: &[(&Horizon3D, f32)],
    fault_wall: Option<&[bool]>,
    iters: usize,
    h_weight: f32,
    strides: [usize; 3],
    ctx: &ExecContext,
    scope: &ProgressScope,
) -> Result<VolumeBrick, OpError> {
    let (n_il, n_xl, n_z) = (p_il.layout.n_il, p_il.layout.n_xl, p_il.layout.n_z);
    let n_vox = n_il * n_xl * n_z;
    let mut rgt = vec![0.0f32; n_vox];
    let mut pin_target = vec![f32::NAN; n_vox];
    let idx_of = |il: usize, xl: usize, z: usize| (il * n_xl + xl) * n_z + z;
    let max_z = (n_z.saturating_sub(1)) as f32;

    for il in 0..n_il {
        let full_il = (il * strides[0]).min(
            hors_coarse
                .first()
                .map(|(h, _)| h.n_il.saturating_sub(1))
                .unwrap_or(0),
        );
        for xl in 0..n_xl {
            let full_xl = (xl * strides[1]).min(
                hors_coarse
                    .first()
                    .map(|(h, _)| h.n_xl.saturating_sub(1))
                    .unwrap_or(0),
            );
            let mut knots: Vec<(f32, f32)> = Vec::with_capacity(hors_coarse.len() + 2);
            knots.push((0.0, 0.0));
            for &(h, mean_z_c) in hors_coarse {
                if let Some(zh) = h.get(full_il, full_xl) {
                    let zc = (zh / strides[2] as f32).clamp(0.0, max_z);
                    if knots
                        .last()
                        .is_none_or(|last| zc > last.0 + 0.25 && mean_z_c > last.1 + 0.25)
                    {
                        knots.push((zc, mean_z_c));
                    }
                    let zi = zc.round().clamp(0.0, max_z) as usize;
                    pin_target[idx_of(il, xl, zi)] = mean_z_c;
                }
            }
            knots.push((max_z, max_z));

            for z in 0..n_z {
                let zf = z as f32;
                let mut seg = 0usize;
                while seg + 1 < knots.len() && knots[seg + 1].0 < zf {
                    seg += 1;
                }
                let (z0, t0_k) = knots[seg];
                let (z1, t1_k) = knots[(seg + 1).min(knots.len() - 1)];
                let frac = if (z1 - z0).abs() > 1e-5 {
                    ((zf - z0) / (z1 - z0)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                rgt[idx_of(il, xl, z)] = t0_k + frac * (t1_k - t0_k);
            }
        }
    }

    let mut next_rgt = rgt.clone();
    let stride_il = n_xl * n_z;
    for it in 0..iters {
        ctx.check_cancelled()?;
        next_rgt
            .par_chunks_mut(stride_il)
            .enumerate()
            .for_each(|(il, plane)| {
                for xl in 0..n_xl {
                    let blocked_self = fault_wall.is_some_and(|w| w[il * n_xl + xl]);
                    let off = xl * n_z;
                    for z in 0..n_z {
                        let id = il * stride_il + off + z;
                        let cur = rgt[id];
                        if blocked_self {
                            plane[off + z] = cur;
                            continue;
                        }
                        let pd = p_il.data[id];
                        let qd = p_xl.data[id];
                        let mut sum = 0.0f32;
                        let mut w_sum = 0.0f32;
                        for (di, dx) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                            let ni = il as isize + di;
                            let nx = xl as isize + dx;
                            if ni < 0 || nx < 0 || ni >= n_il as isize || nx >= n_xl as isize {
                                continue;
                            }
                            let (ui, ux) = (ni as usize, nx as usize);
                            if fault_wall.is_some_and(|w| w[ui * n_xl + ux]) {
                                continue;
                            }
                            let zf = (z as f32 + pd * di as f32 + qd * dx as f32).clamp(0.0, max_z);
                            let z0 = zf.floor() as usize;
                            let z1 = (z0 + 1).min(n_z - 1);
                            let f = zf - z0 as f32;
                            let nb =
                                rgt[idx_of(ui, ux, z0)] * (1.0 - f) + rgt[idx_of(ui, ux, z1)] * f;
                            sum += nb;
                            w_sum += 1.0;
                        }
                        let mut updated = if w_sum > 0.0 {
                            0.5 * cur + 0.5 * (sum / w_sum)
                        } else {
                            cur
                        };
                        let pin = pin_target[id];
                        if pin.is_finite() {
                            updated = updated * (1.0 - h_weight) + pin * h_weight;
                        }
                        plane[off + z] = updated;
                    }
                }
            });
        std::mem::swap(&mut rgt, &mut next_rgt);
        scope.set_units((it + 1) as u64, iters as u64);
    }

    rgt.par_chunks_mut(n_z).for_each(|tr| {
        for z in 1..n_z {
            if tr[z] <= tr[z - 1] + 1e-3 {
                tr[z] = tr[z - 1] + 1e-3;
            }
        }
        let t_min = tr[0];
        let span = (tr[n_z - 1] - t_min).max(1e-5);
        let scale = max_z / span;
        for v in tr.iter_mut() {
            *v = (*v - t_min) * scale;
        }
    });

    Ok(VolumeBrick {
        layout: p_il.layout,
        data: rgt,
    })
}

fn build_inline_rgt_oracle(
    total_steps: usize,
    violations: usize,
    active_horizons: &[&Horizon3D],
    hor_rgt_vals: Vec<Vec<f32>>,
    survey: &SurvInfo,
) -> RgtOracleReport {
    let mut horizon_flatness_std_z = Vec::new();
    for (h, vals) in active_horizons.iter().zip(hor_rgt_vals.into_iter()) {
        if vals.len() >= 2 {
            let mean = vals.iter().sum::<f32>() / vals.len() as f32;
            let var = vals
                .iter()
                .map(|v| (v - mean) * (v - mean))
                .sum::<f32>()
                / vals.len() as f32;
            horizon_flatness_std_z.push((h.name.clone(), var.sqrt()));
        }
    }
    let violation_pct = if total_steps > 0 {
        (violations as f32 / total_steps as f32) * 100.0
    } else {
        0.0
    };
    let avg_std = if horizon_flatness_std_z.is_empty() {
        0.0
    } else {
        horizon_flatness_std_z.iter().map(|(_, s)| *s).sum::<f32>()
            / horizon_flatness_std_z.len() as f32
    };
    let z_span = (survey.n_z().max(1) as f32) * 0.05;
    let flatness_pen = (avg_std / z_span.max(1.0)).clamp(0.0, 0.5);
    let mono_pen = (violation_pct / 5.0).clamp(0.0, 0.5);
    let quality_score = (1.0 - flatness_pen - mono_pen).clamp(0.0, 1.0);
    let passed = violation_pct < 1.0 && quality_score >= 0.65;
    let mut diagnostics = Vec::new();
    diagnostics.push(format!(
        "RGT monotonicity violations: {violation_pct:.3}% ({violations}/{total_steps})"
    ));
    for (name, sd) in &horizon_flatness_std_z {
        diagnostics.push(format!("Horizon '{name}' flatness σ_τ = {sd:.2} samples"));
    }
    RgtOracleReport {
        monotonicity_violation_pct: violation_pct,
        horizon_flatness_std_z,
        quality_score,
        passed,
        diagnostics,
    }
}

pub struct MultiHorizonRgtOperator {
    descriptor: OperatorDescriptor,
    ops_registry: Option<Arc<OperatorRegistry>>,
}

impl MultiHorizonRgtOperator {
    pub fn new() -> Self {
        Self::build(None)
    }

    pub fn with_registry(ops: Arc<OperatorRegistry>) -> Self {
        Self::build(Some(ops))
    }

    fn build(ops_registry: Option<Arc<OperatorRegistry>>) -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.rgt.multi_horizon_rgt"),
                version: 2,
                name: "Wu & Hale Global 3D RGT & Flattener".into(),
                category: OperatorCategory::Flattening,
                description: "Memory-bounded out-of-core Wu & Hale (2015) / Wu (2022) global 3D RGT flattener accelerated by Pure Mojo ABI v3 SIMD kernels (zero Python), constrained by visible horizons, fault walls, and optional unconformity barriers.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Seismic").optional_port()],
                outputs: vec![
                    PortSpec::volume_styled("flattened", "Wu & Hale Flattened", VolumeRole::Flattened, ColormapPreset::ArStandard, true),
                    PortSpec::volume_styled("rgt", "Wu & Hale RGT", VolumeRole::RelativeGeologicTime, ColormapPreset::Spectrum, false),
                ],
                params: vec![
                    ParamSpec::enumeration(
                        "method",
                        "Flattening Method",
                        "hale_wu2015",
                        vec![
                            EnumChoice::new("hale_wu2015", "Wu & Hale (2015) PCG"),
                            EnumChoice::new("wu2022_iterative", "Wu (2022) Iterative"),
                        ],
                    ),
                    ParamSpec::float("sigma1", "Vertical Smooth σ₁", 6.0, 1.0, 20.0),
                    ParamSpec::float("sigma2", "Lateral Smooth σ₂", 6.0, 1.0, 20.0),
                    ParamSpec::int("smooth_iterations", "Max PCG Iterations", 60, 5, 300),
                    ParamSpec::int("wu_passes", "Wu 2022 Passes", 2, 1, 5),
                    ParamSpec::float("horizon_weight", "Horizon Constraint Weight", 0.85, 0.0, 2.0),
                    ParamSpec::bool("use_active_horizon_barrier", "Unconformity Barrier (Active Hor)", false),
                    ParamSpec::int("max_solver_ram_mb", "Solver RAM Budget (MB)", 1024, 128, 4096),
                    ParamSpec::bool("open_wheeler", "Open Wheeler View", false),
                ],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints {
                    colormap: ColormapPreset::Spectrum,
                    symmetric: false,
                    role: VolumeRole::RelativeGeologicTime,
                    accent_hex: Some(0xf59e0b),
                },
                aliases: vec![
                    "multi_horizon_rgt".into(),
                    "horizon_cube_rgt".into(),
                    "wu_hale_flatten".into(),
                ],
                doc: None,
            },
            ops_registry,
        }
    }
}

impl Default for MultiHorizonRgtOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for MultiHorizonRgtOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &OperatorRequest, ws: &WorkspaceReadView) -> Result<(), OpError> {
        let _ = req.params.resolve_against(&self.descriptor.params)?;
        let _ = resolve_vol(req, ws, "seismic", Some(VolumeRole::SeismicRaw))?;
        if ws.survey.n_il() < 3 || ws.survey.n_xl() < 3 || ws.survey.n_z() < 4 {
            return Err(OpError::Validation(
                "Wu & Hale Global RGT requires a volume of at least 3×3×4 samples".into(),
            ));
        }
        Ok(())
    }

    fn plan(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
    ) -> Result<ExecutionPlan, OpError> {
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let iters = p.get_usize("smooth_iterations", 60).clamp(5, 300);
        let max_ram_mb = p.get_usize("max_solver_ram_mb", 1024).clamp(128, 4096);
        let (strides, g, est_bytes) = compute_solver_grid_strides(
            ws.survey.n_il(),
            ws.survey.n_xl(),
            ws.survey.n_z(),
            max_ram_mb,
        );
        let streaming_overhead = 96 * 1024 * 1024u64;
        let has_mojo = self.ops_registry.as_ref().is_some_and(|reg| {
            reg.resolve_global_plugin("mojo.rgt.wu_hale_solve", req.backend_policy)
                .is_ok()
        });
        Ok(ExecutionPlan {
            estimated_ram_bytes: est_bytes.saturating_add(streaming_overhead),
            use_sbrk_streaming: true,
            total_work_units: Some(iters as u64),
            summary: format!(
                "{} Wu & Hale RGT on {}×{}×{} (solver grid {}×{}×{}, stride {}×{}×{}, est {:.0} MB, .sbrk streaming)",
                if has_mojo { "Mojo ABI v3" } else { "Rust CPU" },
                ws.survey.n_il(),
                ws.survey.n_xl(),
                ws.survey.n_z(),
                g[0],
                g[1],
                g[2],
                strides[0],
                strides[1],
                strides[2],
                (est_bytes as f64) / (1024.0 * 1024.0),
            ),
        })
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let method = p.get_str("method", "hale_wu2015").to_string();
        let sigma1 = p.get_f32("sigma1", 6.0).clamp(1.0, 20.0);
        let sigma2 = p.get_f32("sigma2", 6.0).clamp(1.0, 20.0);
        let iters = p.get_usize("smooth_iterations", 60).clamp(5, 300);
        let wu_passes = if method.eq_ignore_ascii_case("wu2022_iterative") {
            p.get_usize("wu_passes", 2).clamp(1, 5)
        } else {
            1
        };
        let h_weight = p.get_f32("horizon_weight", 0.85).clamp(0.0, 2.0);
        let use_barrier = p.get_bool("use_active_horizon_barrier", false);
        let max_ram_mb = p.get_usize("max_solver_ram_mb", 1024).clamp(128, 4096);
        let open_wheeler = p.get_bool("open_wheeler", false);

        let raw = resolve_vol(req, ws, "seismic", Some(VolumeRole::SeismicRaw))?;
        let survey = ws.survey.clone();
        let (n_il, n_xl, n_z) = (survey.n_il(), survey.n_xl(), survey.n_z());
        let (strides, [g_il, g_xl, g_z], _) =
            compute_solver_grid_strides(n_il, n_xl, n_z, max_ram_mb);
        let [s_il, s_xl, s_z] = strides;

        // Resolve optional Pure Mojo ABI v3 building-block kernels from registry (respecting BackendPolicy!)
        let mojo_slopes_kernel = self.ops_registry.as_ref().and_then(|reg| {
            reg.resolve_brick_kernel("seis.attrib.local_slopes_3d", req.backend_policy)
                .ok()
        });
        let mojo_solver_op = self.ops_registry.as_ref().and_then(|reg| {
            reg.resolve_global_plugin("mojo.rgt.wu_hale_solve", req.backend_policy)
                .ok()
        });
        let mojo_resampler_kernel = self.ops_registry.as_ref().and_then(|reg| {
            reg.resolve_brick_kernel("mojo.rgt.resample_column", req.backend_policy)
                .ok()
        });
        let using_mojo_solver = mojo_solver_op.is_some();

        // -----------------------------------------------------------------------------------------
        // Stage 1 (0%..35%): Stream local 3D slopes directly into the RAM-budgeted solver grid!
        //   Never holds full-res seismic or full-res GST cubes in RAM!
        // -----------------------------------------------------------------------------------------
        let s1 = ctx.scope(
            0.0,
            0.35,
            format!(
                "Streaming 3D slopes -> {}×{}×{} solver grid ({})",
                g_il,
                g_xl,
                g_z,
                if mojo_slopes_kernel.is_some() {
                    "Mojo ABI v3"
                } else {
                    "Rust CPU"
                }
            ),
        );

        let mut p_il_g = VolumeBrick::zeros(g_il, g_xl, g_z);
        let mut p_xl_g = VolumeBrick::zeros(g_il, g_xl, g_z);
        let mut wp_g = VolumeBrick::zeros(g_il, g_xl, g_z);
        let mut coarse_seis: Option<VolumeBrick> =
            (wu_passes > 1).then(|| VolumeBrick::zeros(g_il, g_xl, g_z));

        let existing_dip_il = ws.volume_by_role(VolumeRole::DipInline).filter(|v| {
            let s = v.store.survey();
            s.n_il() == n_il && s.n_xl() == n_xl && s.n_z() == n_z
        });
        let existing_dip_xl = ws.volume_by_role(VolumeRole::DipCrossline).filter(|v| {
            let s = v.store.survey();
            s.n_il() == n_il && s.n_xl() == n_xl && s.n_z() == n_z
        });
        let existing_coh = ws.volume_by_role(VolumeRole::StructureCoherence).filter(|v| {
            let s = v.store.survey();
            s.n_il() == n_il && s.n_xl() == n_xl && s.n_z() == n_z
        });
        let reused_workspace_dip = existing_dip_il.is_some() && existing_dip_xl.is_some();

        let tile_dim = match &ctx.storage {
            OutputStorage::BrickedDir { brick_dim, .. } => (*brick_dim).clamp(32, 128),
            OutputStorage::InMemory => DEFAULT_BRICK_DIM,
        };
        let spacing = [
            survey.crossline_bin_size,
            survey.inline_bin_size,
            survey.z.step.max(1e-3),
        ];

        if let (Some(dil_vol), Some(dxl_vol)) = (existing_dip_il, existing_dip_xl) {
            let nbi = n_il.div_ceil(tile_dim);
            let nbx = n_xl.div_ceil(tile_dim);
            let total_cols = (nbi * nbx).max(1) as u64;
            let mut done = 0u64;
            for bi in 0..nbi {
                let il0 = bi * tile_dim;
                let il1 = (il0 + tile_dim).min(n_il);
                for bx in 0..nbx {
                    ctx.check_cancelled()?;
                    let xl0 = bx * tile_dim;
                    let xl1 = (xl0 + tile_dim).min(n_xl);
                    let col_req = TrcKeyZSampling {
                        il_start: il0,
                        il_end: il1,
                        xl_start: xl0,
                        xl_end: xl1,
                        z_start: 0,
                        z_end: n_z,
                    };
                    let b_il = dil_vol.store.read_brick(col_req);
                    let b_xl = dxl_vol.store.read_brick(col_req);
                    let b_coh = existing_coh.map(|c| c.store.read_brick(col_req));
                    let b_raw = coarse_seis.as_ref().map(|_| raw.store.read_brick(col_req));

                    let gi0 = il0.div_ceil(s_il);
                    let gx0 = xl0.div_ceil(s_xl);
                    let mut gi = gi0;
                    while gi < g_il && gi * s_il < il1 {
                        let li = gi * s_il - il0;
                        let mut gx = gx0;
                        while gx < g_xl && gx * s_xl < xl1 {
                            let lx = gx * s_xl - xl0;
                            let til = b_il.trace(li, lx);
                            let txl = b_xl.trace(li, lx);
                            let tcoh = b_coh.as_ref().map(|c| c.trace(li, lx));
                            let traw = b_raw.as_ref().map(|r| r.trace(li, lx));
                            let dst_il = p_il_g.trace_mut(gi, gx);
                            let dst_xl = p_xl_g.trace_mut(gi, gx);
                            let dst_wp = wp_g.trace_mut(gi, gx);
                            for gz in 0..g_z {
                                let z = (gz * s_z).min(n_z - 1);
                                dst_il[gz] = til[z];
                                dst_xl[gz] = txl[z];
                                let ep = tcoh.map(|t| t[z]).unwrap_or(0.85).clamp(0.0, 1.0);
                                dst_wp[gz] = (ep * ep).max(0.05);
                            }
                            if let (Some(cs), Some(tr)) = (coarse_seis.as_mut(), traw) {
                                let dst_s = cs.trace_mut(gi, gx);
                                for gz in 0..g_z {
                                    dst_s[gz] = tr[(gz * s_z).min(n_z - 1)];
                                }
                            }
                            gx += 1;
                        }
                        gi += 1;
                    }
                    done += 1;
                    s1.set_units(done, total_cols);
                }
            }
        } else {
            // Stream 64³ halo bricks out-of-core through Mojo ABI v3 (or Rust) tiled GST!
            let dip_cfg = DipConfig::default();
            let pad_xy = dip_cfg.smooth_xy * 2 + 2;
            let pad_z = dip_cfg.smooth_z * 2 + 2;
            let slope_params = ParamMap::new()
                .with("smooth_xy", ParamValue::Int(dip_cfg.smooth_xy as i64))
                .with("smooth_z", ParamValue::Int(dip_cfg.smooth_z as i64))
                .with("max_dip", ParamValue::Float(dip_cfg.max_dip));
            let prepared_mojo = match mojo_slopes_kernel.as_ref() {
                Some(k) => Some(k.prepare_erased(&slope_params, &survey)?),
                None => None,
            };

            let nbi = n_il.div_ceil(tile_dim);
            let nbx = n_xl.div_ceil(tile_dim);
            let nbz = n_z.div_ceil(tile_dim);
            let total_tiles = (nbi * nbx * nbz).max(1) as u64;
            let mut done = 0u64;

            for bi in 0..nbi {
                let il0 = bi * tile_dim;
                let il1 = (il0 + tile_dim).min(n_il);
                for bx in 0..nbx {
                    let xl0 = bx * tile_dim;
                    let xl1 = (xl0 + tile_dim).min(n_xl);
                    for bz in 0..nbz {
                        ctx.check_cancelled()?;
                        let z0 = bz * tile_dim;
                        let z1 = (z0 + tile_dim).min(n_z);

                        // Skip brick if no strided solver-grid point falls inside it!
                        let gi0 = il0.div_ceil(s_il);
                        let gx0 = xl0.div_ceil(s_xl);
                        let gz0 = z0.div_ceil(s_z);
                        if gi0 >= g_il
                            || gi0 * s_il >= il1
                            || gx0 >= g_xl
                            || gx0 * s_xl >= xl1
                            || gz0 >= g_z
                            || gz0 * s_z >= z1
                        {
                            done += 1;
                            s1.set_units(done, total_tiles);
                            continue;
                        }

                        let tile = TrcKeyZSampling {
                            il_start: il0,
                            il_end: il1,
                            xl_start: xl0,
                            xl_end: xl1,
                            z_start: z0,
                            z_end: z1,
                        };
                        let req_halo = tile.expanded(pad_xy, pad_xy, pad_z, &survey);
                        let in_sub = raw.store.read_brick(req_halo);
                        ctx.check_cancelled()?;

                        let (t_dil, t_dxl, t_pl) = if let (Some(k), Some(prep)) =
                            (mojo_slopes_kernel.as_ref(), prepared_mojo.as_ref())
                        {
                            let lay = in_sub.layout;
                            let mut o0 = VolumeBrick::zeros(lay.n_il, lay.n_xl, lay.n_z);
                            let mut o1 = VolumeBrick::zeros(lay.n_il, lay.n_xl, lay.n_z);
                            let mut o2 = VolumeBrick::zeros(lay.n_il, lay.n_xl, lay.n_z);
                            let in_v = [BrickView::from_brick(&in_sub)];
                            let mut out_v = [
                                BrickViewMut::from_brick(&mut o0),
                                BrickViewMut::from_brick(&mut o1),
                                BrickViewMut::from_brick(&mut o2),
                            ];
                            let kctx = KernelCtx {
                                cancel: &ctx.cancel,
                                progress: &s1,
                                spacing,
                            };
                            k.eval_tile_erased(prep.as_ref(), &in_v, &mut out_v, &kctx)?;
                            (o0, o1, o2)
                        } else {
                            let sl = compute_structure_tensor_slopes_brick(&in_sub, &dip_cfg);
                            (sl.dip_il, sl.dip_xl, sl.planarity)
                        };

                        let mut gi = gi0;
                        while gi < g_il && gi * s_il < il1 {
                            let li = gi * s_il - req_halo.il_start;
                            let mut gx = gx0;
                            while gx < g_xl && gx * s_xl < xl1 {
                                let lx = gx * s_xl - req_halo.xl_start;
                                let til = t_dil.trace(li, lx);
                                let txl = t_dxl.trace(li, lx);
                                let tpl = t_pl.trace(li, lx);
                                let tin = in_sub.trace(li, lx);
                                let dst_il = p_il_g.trace_mut(gi, gx);
                                let dst_xl = p_xl_g.trace_mut(gi, gx);
                                let dst_wp = wp_g.trace_mut(gi, gx);
                                let mut gz = gz0;
                                while gz < g_z && gz * s_z < z1 {
                                    let lz = gz * s_z - req_halo.z_start;
                                    dst_il[gz] = til[lz];
                                    dst_xl[gz] = txl[lz];
                                    let ep = tpl[lz].clamp(0.0, 1.0);
                                    dst_wp[gz] = (ep * ep).max(0.05);
                                    gz += 1;
                                }
                                if let Some(cs) = coarse_seis.as_mut() {
                                    let dst_s = cs.trace_mut(gi, gx);
                                    let mut gz2 = gz0;
                                    while gz2 < g_z && gz2 * s_z < z1 {
                                        let lz = gz2 * s_z - req_halo.z_start;
                                        dst_s[gz2] = tin[lz];
                                        gz2 += 1;
                                    }
                                }
                                gx += 1;
                            }
                            gi += 1;
                        }
                        done += 1;
                        s1.set_units(done, total_tiles);
                    }
                }
            }
        }

        // Scale slopes to solver-grid sample units: p_il_g = (dz/dil)*(s_il/s_z)
        let scale_il = (s_il as f32) / (s_z as f32);
        let scale_xl = (s_xl as f32) / (s_z as f32);
        if (scale_il - 1.0).abs() > 1e-6 {
            p_il_g.data.par_iter_mut().for_each(|v| *v *= scale_il);
        }
        if (scale_xl - 1.0).abs() > 1e-6 {
            p_xl_g.data.par_iter_mut().for_each(|v| *v *= scale_xl);
        }
        s1.finish();
        ctx.check_cancelled()?;

        // -----------------------------------------------------------------------------------------
        // Stage 2 (35%..72%): Wu & Hale PCG Global RGT Solve on Solver Grid (Mojo ABI v3 / Rust)
        // -----------------------------------------------------------------------------------------
        let mut hors: Vec<(&Horizon3D, f32)> = ws
            .horizons
            .iter()
            .filter(|h| h.visible && h.n_il == n_il && h.n_xl == n_xl && h.pick_count() >= 4)
            .map(|h| {
                let mut sum = 0.0f64;
                let mut cnt = 0usize;
                for &z in &h.z_grid {
                    if z.is_finite() {
                        sum += z as f64;
                        cnt += 1;
                    }
                }
                (h, ((sum / cnt.max(1) as f64) as f32) / (s_z as f32))
            })
            .collect();
        hors.sort_by(|a, b| a.1.total_cmp(&b.1));
        let hor_names: Vec<String> = hors.iter().map(|(h, _)| h.name.clone()).collect();

        // Build coarse fault wall mask (u8 & bool) when faults exist
        let fault_wall_bool: Option<Vec<bool>> = if !ws.faults.is_empty() {
            let ref_grid = vec![(n_z as f32) * 0.5; n_il * n_xl];
            let full_wall =
                build_continuous_fault_barriers(n_il, n_xl, &ref_grid, &ws.faults, 3.0, true).wall;
            let mut coarse_wall = vec![false; g_il * g_xl];
            for gi in 0..g_il {
                let il0 = gi * s_il;
                let il1 = (il0 + s_il).min(n_il);
                for gx in 0..g_xl {
                    let xl0 = gx * s_xl;
                    let xl1 = (xl0 + s_xl).min(n_xl);
                    'fscan: for il in il0..il1 {
                        for xl in xl0..xl1 {
                            if full_wall[il * n_xl + xl] {
                                coarse_wall[gi * g_xl + gx] = true;
                                break 'fscan;
                            }
                        }
                    }
                }
            }
            Some(coarse_wall)
        } else {
            None
        };
        let fault_wall_u8: Option<Vec<u8>> = fault_wall_bool
            .as_ref()
            .map(|w| w.iter().map(|&b| u8::from(b)).collect());

        // Optional primary horizon constraint grid & optional active-horizon unconformity barrier
        let pin_grid_opt: Option<Grid2D> = if h_weight > 0.0 {
            hors.get(hors.len() / 2)
                .map(|(h, _)| downsample_horizon_grid(h, g_il, g_xl, s_il, s_xl, s_z, g_z))
        } else {
            None
        };
        let barrier_grid_opt: Option<Grid2D> = if use_barrier {
            ws.active_horizon_ref()
                .filter(|h| h.n_il == n_il && h.n_xl == n_xl && h.pick_count() >= 4)
                .map(|h| downsample_horizon_grid(h, g_il, g_xl, s_il, s_xl, s_z, g_z))
        } else {
            None
        };

        let s2 = ctx.scope(
            0.35,
            0.72,
            format!(
                "Solving Wu & Hale RGT ({}, {} pass{}, {} horizons)",
                if using_mojo_solver {
                    "Mojo ABI v3 PCG"
                } else {
                    "Rust Fallback"
                },
                wu_passes,
                if wu_passes == 1 { "" } else { "es" },
                hors.len()
            ),
        );

        let mut rgt_g: VolumeBrick = if let Some(ref wu_op) = mojo_solver_op {
            let mut opt_grids = Vec::new();
            let empty_grid = Grid2D::empty_nan(g_il, g_xl);
            if let Some(ref pg) = pin_grid_opt {
                opt_grids.push(pg.as_view());
            } else if barrier_grid_opt.is_some() {
                // Slot 0 = horizon pin (empty NaN), slot 1 = unconformity barrier
                opt_grids.push(empty_grid.as_view());
            }
            if let Some(ref bg) = barrier_grid_opt {
                opt_grids.push(bg.as_view());
            }
            let opt_masks: Vec<FaultMask2DView<'_>> = fault_wall_u8
                .as_deref()
                .map(|m| FaultMask2DView::new(g_il, g_xl, m))
                .into_iter()
                .collect();

            let solve_params = ParamMap::new()
                .with("sigma1", ParamValue::Float((sigma1 / s_z as f32).clamp(0.5, 24.0)))
                .with("sigma2", ParamValue::Float((sigma2 / s_xl as f32).clamp(0.5, 24.0)))
                .with("sigma3", ParamValue::Float((sigma2 / s_il as f32).clamp(0.5, 24.0)))
                .with("weight1", ParamValue::Float(0.01))
                .with("horizon_weight", ParamValue::Float(h_weight))
                .with("cg_iters", ParamValue::Int(iters as i64))
                .with("cg_tol", ParamValue::Float(0.01))
                .with("fix_bottom", ParamValue::Bool(barrier_grid_opt.is_none()));

            let sub_ctx = ExecContext::new(
                ctx.cancel.clone(),
                ctx.progress.clone(),
                OutputStorage::InMemory,
            );
            let mut outs = wu_op.execute_global_with_masks(
                &[&p_il_g, &p_xl_g, &wp_g],
                &opt_grids,
                &opt_masks,
                &solve_params,
                &survey,
                &sub_ctx,
            )?;
            outs.pop()
                .ok_or_else(|| OpError::BackendFault {
                    backend: wu_op.label.clone(),
                    code: -2,
                    message: "mojo.rgt.wu_hale_solve returned 0 volumes".into(),
                })?
        } else {
            solve_rgt_rust_fallback(
                &p_il_g,
                &p_xl_g,
                &hors,
                fault_wall_bool.as_deref(),
                iters,
                h_weight,
                strides,
                ctx,
                &s2,
            )?
        };

        // Free Stage 1 slope cubes immediately (reclaiming 3× solver grids before any Wu 2022 pass or Stage 3!)
        drop(p_il_g);
        drop(p_xl_g);
        drop(wp_g);

        // Optional Wu (2022) iterative residual refinement passes on the coarse solver grid!
        if wu_passes > 1
            && let Some(c_seis) = coarse_seis.take()
        {
            let res_cfg = DipConfig {
                smooth_xy: 2,
                smooth_z: 3,
                max_dip: 2.0,
            };
            let res_slope_params = ParamMap::new()
                .with("smooth_xy", ParamValue::Int(res_cfg.smooth_xy as i64))
                .with("smooth_z", ParamValue::Int(res_cfg.smooth_z as i64))
                .with("max_dip", ParamValue::Float(res_cfg.max_dip));

            for pass in 1..wu_passes {
                ctx.check_cancelled()?;
                s2.set_units(pass as u64, wu_passes as u64);
                let (g_flat, _) = resample_column_rust_fallback(&c_seis, &rgt_g);
                let (dp_il, dp_xl, mut dwp) = if let Some(ref k) = mojo_slopes_kernel {
                    let prep = k.prepare_erased(&res_slope_params, &survey)?;
                    let lay = g_flat.layout;
                    let mut o0 = VolumeBrick::zeros(lay.n_il, lay.n_xl, lay.n_z);
                    let mut o1 = VolumeBrick::zeros(lay.n_il, lay.n_xl, lay.n_z);
                    let mut o2 = VolumeBrick::zeros(lay.n_il, lay.n_xl, lay.n_z);
                    let in_v = [BrickView::from_brick(&g_flat)];
                    let mut out_v = [
                        BrickViewMut::from_brick(&mut o0),
                        BrickViewMut::from_brick(&mut o1),
                        BrickViewMut::from_brick(&mut o2),
                    ];
                    let kctx = KernelCtx {
                        cancel: &ctx.cancel,
                        progress: &s2,
                        spacing,
                    };
                    k.eval_tile_erased(prep.as_ref(), &in_v, &mut out_v, &kctx)?;
                    (o0, o1, o2)
                } else {
                    let sl = compute_structure_tensor_slopes_brick(&g_flat, &res_cfg);
                    (sl.dip_il, sl.dip_xl, sl.planarity)
                };
                drop(g_flat);
                dwp.data
                    .par_iter_mut()
                    .for_each(|v| *v = (v.clamp(0.0, 1.0).powi(2)).max(0.05));

                let du = if let Some(ref wu_op) = mojo_solver_op {
                    let opt_masks: Vec<FaultMask2DView<'_>> = fault_wall_u8
                        .as_deref()
                        .map(|m| FaultMask2DView::new(g_il, g_xl, m))
                        .into_iter()
                        .collect();
                    let pass_params = ParamMap::new()
                        .with("sigma1", ParamValue::Float((sigma1 / s_z as f32).clamp(0.5, 24.0)))
                        .with("sigma2", ParamValue::Float((sigma2 / s_xl as f32).clamp(0.5, 24.0)))
                        .with("sigma3", ParamValue::Float((sigma2 / s_il as f32).clamp(0.5, 24.0)))
                        .with("weight1", ParamValue::Float(0.02))
                        .with("horizon_weight", ParamValue::Float(0.0))
                        .with("cg_iters", ParamValue::Int((iters / 2).max(10) as i64))
                        .with("cg_tol", ParamValue::Float(0.015))
                        .with("fix_bottom", ParamValue::Bool(barrier_grid_opt.is_none()));
                    let sub_ctx = ExecContext::new(
                        ctx.cancel.clone(),
                        ctx.progress.clone(),
                        OutputStorage::InMemory,
                    );
                    let mut outs = wu_op.execute_global_with_masks(
                        &[&dp_il, &dp_xl, &dwp],
                        &[],
                        &opt_masks,
                        &pass_params,
                        &survey,
                        &sub_ctx,
                    )?;
                    outs.pop().ok_or_else(|| OpError::BackendFault {
                        backend: wu_op.label.clone(),
                        code: -2,
                        message: "mojo.rgt.wu_hale_solve pass returned 0 volumes".into(),
                    })?
                } else {
                    solve_rgt_rust_fallback(
                        &dp_il,
                        &dp_xl,
                        &[],
                        fault_wall_bool.as_deref(),
                        (iters / 2).max(8),
                        0.0,
                        strides,
                        ctx,
                        &s2,
                    )?
                };
                compose_monotone_rgt_inplace(&mut rgt_g, &du);
            }
        }
        s2.finish();
        ctx.check_cancelled()?;

        // -----------------------------------------------------------------------------------------
        // Stage 3 (72%..95%): Full-Resolution Out-of-Core Streaming Resample (Mojo 8-Tap Sinc!)
        //   Streams 64×64×n_z columns straight into SbrkOutputGuard + inline RGT Oracle!
        // -----------------------------------------------------------------------------------------
        let s3 = ctx.scope(
            0.72,
            0.95,
            format!(
                "Streaming full-res {}×{}×{} flattening ({})",
                n_il,
                n_xl,
                n_z,
                if mojo_resampler_kernel.is_some() {
                    "Mojo 8-Tap Sinc"
                } else {
                    "Rust Linear"
                }
            ),
        );

        let prepared_resampler = match mojo_resampler_kernel.as_ref() {
            Some(k) => Some(k.prepare_erased(&ParamMap::new(), &survey)?),
            None => None,
        };

        let active_horizons: Vec<&Horizon3D> = ws
            .horizons
            .iter()
            .filter(|h| h.n_il == n_il && h.n_xl == n_xl && h.pick_count() >= 10)
            .collect();
        let mut hor_rgt_vals: Vec<Vec<f32>> = vec![Vec::new(); active_horizons.len()];
        let mut total_steps = 0usize;
        let mut violations = 0usize;

        let (flat_store, flat_path, flat_lbl, rgt_store, rgt_path, rgt_lbl): (
            Arc<dyn VolumeStore>,
            Option<std::path::PathBuf>,
            String,
            Arc<dyn VolumeStore>,
            Option<std::path::PathBuf>,
            String,
        ) = match &ctx.storage {
            OutputStorage::BrickedDir { dir, brick_dim } => {
                std::fs::create_dir_all(dir)?;
                let bdim = (*brick_dim).clamp(16, 128);
                let flat_p = dir.join("flattened_wu_hale_rgt.sbrk");
                let rgt_p = dir.join("rgt_wu_hale_rgt.sbrk");
                let mut flat_guard = SbrkOutputGuard::create(&flat_p, survey.clone(), bdim)?;
                let mut rgt_guard = SbrkOutputGuard::create(&rgt_p, survey.clone(), bdim)?;
                let (bi_n, bx_n, bz_n) = flat_guard.brick_counts();
                let total_cols = (bi_n * bx_n).max(1) as u64;
                let mut done_cols = 0u64;

                for bi in 0..bi_n {
                    for bx in 0..bx_n {
                        ctx.check_cancelled()?;
                        let first = flat_guard.brick_sampling(bi, bx, 0);
                        let col_req = TrcKeyZSampling {
                            il_start: first.il_start,
                            il_end: first.il_end,
                            xl_start: first.xl_start,
                            xl_end: first.xl_end,
                            z_start: 0,
                            z_end: n_z,
                        };
                        let seis_col = raw.store.read_brick(col_req);
                        let rgt_up = trilinear_upsample_rgt_column(
                            &rgt_g,
                            col_req.il_start,
                            col_req.il_end,
                            col_req.xl_start,
                            col_req.xl_end,
                            n_z,
                            strides,
                        );
                        let (flat_col, rgt_col) = if let (Some(k), Some(prep)) =
                            (mojo_resampler_kernel.as_ref(), prepared_resampler.as_ref())
                        {
                            let lay = seis_col.layout;
                            let mut f_out = VolumeBrick::zeros(lay.n_il, lay.n_xl, lay.n_z);
                            let mut r_out = VolumeBrick::zeros(lay.n_il, lay.n_xl, lay.n_z);
                            let in_v = [
                                BrickView::from_brick(&seis_col),
                                BrickView::from_brick(&rgt_up),
                            ];
                            let mut out_v = [
                                BrickViewMut::from_brick(&mut f_out),
                                BrickViewMut::from_brick(&mut r_out),
                            ];
                            let kctx = KernelCtx {
                                cancel: &ctx.cancel,
                                progress: &s3,
                                spacing,
                            };
                            k.eval_tile_erased(prep.as_ref(), &in_v, &mut out_v, &kctx)?;
                            (f_out, r_out)
                        } else {
                            resample_column_rust_fallback(&seis_col, &rgt_up)
                        };

                        // Inline RGT Oracle accumulation (zero extra volume read!)
                        let ni = col_req.n_il();
                        let nx = col_req.n_xl();
                        for li in 0..ni {
                            let il = col_req.il_start + li;
                            for lx in 0..nx {
                                let xl = col_req.xl_start + lx;
                                let rtr = rgt_col.trace(li, lx);
                                for z in 1..n_z {
                                    total_steps += 1;
                                    if rtr[z] < rtr[z - 1] - 1e-4 {
                                        violations += 1;
                                    }
                                }
                                for (hi, h) in active_horizons.iter().enumerate() {
                                    if let Some(zh) = h.get(il, xl) {
                                        let zi = (zh.round().clamp(0.0, (n_z - 1) as f32)) as usize;
                                        hor_rgt_vals[hi].push(rtr[zi]);
                                    }
                                }
                            }
                        }

                        for bz in 0..bz_n {
                            ctx.check_cancelled()?;
                            let samp = flat_guard.brick_sampling(bi, bx, bz);
                            let mut f_sub = VolumeBrick::zeros(samp.n_il(), samp.n_xl(), samp.n_z());
                            let mut r_sub = VolumeBrick::zeros(samp.n_il(), samp.n_xl(), samp.n_z());
                            for li in 0..samp.n_il() {
                                for lx in 0..samp.n_xl() {
                                    f_sub
                                        .trace_mut(li, lx)
                                        .copy_from_slice(&flat_col.trace(li, lx)[samp.z_start..samp.z_end]);
                                    r_sub
                                        .trace_mut(li, lx)
                                        .copy_from_slice(&rgt_col.trace(li, lx)[samp.z_start..samp.z_end]);
                                }
                            }
                            flat_guard.write_brick(bi, bx, bz, &f_sub)?;
                            rgt_guard.write_brick(bi, bx, bz, &r_sub)?;
                        }
                        done_cols += 1;
                        s3.set_units(done_cols, total_cols);
                    }
                }
                s3.finish();

                let s4_flat = ctx.scope(0.95, 0.975, "Finalizing Flattened .sbrk LOD pyramid");
                let fv = flat_guard.finish(&ctx.cancel, &s4_flat)?;
                let s4_rgt = ctx.scope(0.975, 1.0, "Finalizing RGT .sbrk LOD pyramid");
                let rv = rgt_guard.finish(&ctx.cancel, &s4_rgt)?;
                let tag = if using_mojo_solver {
                    format!("MMAP {bdim}³ Mojo")
                } else {
                    format!("MMAP {bdim}³ RGT")
                };
                (
                    Arc::new(fv),
                    Some(flat_p),
                    tag.clone(),
                    Arc::new(rv),
                    Some(rgt_p),
                    tag,
                )
            }
            OutputStorage::InMemory => {
                let seis_full = raw.store.read_brick(TrcKeyZSampling::full(&survey));
                let rgt_up = trilinear_upsample_rgt_column(&rgt_g, 0, n_il, 0, n_xl, n_z, strides);
                let (flat_brick, rgt_brick) = if let (Some(k), Some(prep)) =
                    (mojo_resampler_kernel.as_ref(), prepared_resampler.as_ref())
                {
                    let lay = seis_full.layout;
                    let mut f_out = VolumeBrick::zeros(lay.n_il, lay.n_xl, lay.n_z);
                    let mut r_out = VolumeBrick::zeros(lay.n_il, lay.n_xl, lay.n_z);
                    let in_v = [
                        BrickView::from_brick(&seis_full),
                        BrickView::from_brick(&rgt_up),
                    ];
                    let mut out_v = [
                        BrickViewMut::from_brick(&mut f_out),
                        BrickViewMut::from_brick(&mut r_out),
                    ];
                    let kctx = KernelCtx {
                        cancel: &ctx.cancel,
                        progress: &s3,
                        spacing,
                    };
                    k.eval_tile_erased(prep.as_ref(), &in_v, &mut out_v, &kctx)?;
                    (f_out, r_out)
                } else {
                    resample_column_rust_fallback(&seis_full, &rgt_up)
                };
                for il in 0..n_il {
                    for xl in 0..n_xl {
                        let rtr = rgt_brick.trace(il, xl);
                        for z in 1..n_z {
                            total_steps += 1;
                            if rtr[z] < rtr[z - 1] - 1e-4 {
                                violations += 1;
                            }
                        }
                        for (hi, h) in active_horizons.iter().enumerate() {
                            if let Some(zh) = h.get(il, xl) {
                                let zi = (zh.round().clamp(0.0, (n_z - 1) as f32)) as usize;
                                hor_rgt_vals[hi].push(rtr[zi]);
                            }
                        }
                    }
                }
                s3.finish();
                let tag = if using_mojo_solver {
                    "RAM Mojo".to_string()
                } else {
                    "RAM RGT".to_string()
                };
                (
                    Arc::new(InMemoryVolume::new(survey.clone(), flat_brick)),
                    None,
                    tag.clone(),
                    Arc::new(InMemoryVolume::new(survey.clone(), rgt_brick)),
                    None,
                    tag,
                )
            }
        };

        drop(prepared_resampler);
        drop(rgt_g);

        let oracle = build_inline_rgt_oracle(
            total_steps,
            violations,
            &active_horizons,
            hor_rgt_vals,
            &survey,
        );
        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        let backend_tag = if using_mojo_solver {
            "Pure Mojo ABI v3"
        } else {
            "Rust CPU (Streaming)"
        };

        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        let prov = format!(
            "Wu & Hale RGT [{backend_tag}] ({method}, {} horizons, grid {g_il}×{g_xl}×{g_z}, stride {s_il}×{s_xl}×{s_z})",
            hor_names.len()
        );
        delta.upsert_volumes = vec![
            DeltaVolumeOutput {
                port_key: "flattened".into(),
                name: format!("Flattened (Wu & Hale · {backend_tag})"),
                role: VolumeRole::Flattened,
                storage_label: flat_lbl,
                provenance: prov.clone(),
                store: flat_store,
                sbrk_path: flat_path,
                default_colormap: ColormapPreset::ArStandard,
                symmetric: true,
            },
            DeltaVolumeOutput {
                port_key: "rgt".into(),
                name: format!("RGT (Wu & Hale · {backend_tag})"),
                role: VolumeRole::RelativeGeologicTime,
                storage_label: rgt_lbl,
                provenance: prov,
                store: rgt_store,
                sbrk_path: rgt_path,
                default_colormap: ColormapPreset::Spectrum,
                symmetric: false,
            },
        ];
        delta.rgt_oracle = Some(oracle.clone());
        delta.elapsed_ms = ms;
        delta.provenance_summary = format!(
            "Wu & Hale RGT [{backend_tag}] ({} horizons, stride {s_il}×{s_xl}×{s_z}, violation {:.2}%, quality {:.2}, {ms:.0} ms)",
            hor_names.len(),
            oracle.monotonicity_violation_pct,
            oracle.quality_score
        );
        delta.ui_hints = UiCommitHints {
            activate_volume_index: req.activate_output.then_some(0),
            toast_message: Some(delta.provenance_summary.clone()),
            canvas_summary: Some(format!("Wu & Hale RGT ({ms:.0} ms)")),
            open_wheeler_tab: open_wheeler,
            ..Default::default()
        };
        delta.report_json = json!({
            "method": method,
            "backend": backend_tag,
            "using_mojo_solver": using_mojo_solver,
            "using_mojo_slopes": mojo_slopes_kernel.is_some(),
            "using_mojo_resampler": mojo_resampler_kernel.is_some(),
            "reused_workspace_dip": reused_workspace_dip,
            "solver_grid": [g_il, g_xl, g_z],
            "strides": strides,
            "ram_budget_mb": max_ram_mb,
            "wu_passes": wu_passes,
            "constrained_horizons": hor_names,
            "smooth_iterations": iters,
            "rgt_oracle": oracle,
            "elapsed_ms": ms,
        });
        Ok(delta)
    }
}

/// Register all 6 Phase-3 quantitative interpretation, fault-swarm, inversion, ML & global RGT
/// Tier-2 [`Operator`]s into `catalog`.
pub fn register_phase3_operators(catalog: &RuntimeCatalog) {
    catalog.register_operator(Arc::new(ColoredInversionOperator::new()));
    catalog.register_operator(Arc::new(AntTrackingOperator::new()));
    catalog.register_operator(Arc::new(DtwWellTieOperator::new()));
    catalog.register_operator(Arc::new(MultiAttribPcaOperator::new()));
    catalog.register_operator(Arc::new(SeismicFaciesOperator::new()));
    catalog.register_operator(Arc::new(MultiHorizonRgtOperator::with_registry(Arc::clone(
        &catalog.ops,
    ))));
}
