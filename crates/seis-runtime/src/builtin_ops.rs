use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Instant;

use rayon::prelude::*;

use seis_attrib::{
    WgpuComputeBackend, register_builtin_attribute_kernels, register_wgpu_attribute_kernels,
};
use seis_core::{ColormapPreset, TrcKeyZSampling, VolumeBrick};
use seis_interp::{
    GridAlgorithm, GridScope, Horizon3D, HorizonGridConfig, HorizonTracker, RgtTransformMapper,
    RgtUnitsMode, SeedPoint, SeismicTrendInputs, TrackEvent, TrackerConfig, TransformDirection,
    build_horizon_rgt_to_sbrk, detect_rgt_is_physical, grid_horizon_seismic_guided,
    intersect_fault_with_horizon, register_builtin_surface_kernels, run_autonomous_discovery_scan,
    transform_fault_rgt, transform_geobody_rgt, transform_horizon_rgt, transform_pointset_rgt,
    transform_polygon_rgt, transform_structure_rgt, verify_horizon_oracle,
};
use seis_io::{DEFAULT_BRICK_DIM, InMemoryVolume, VolumeRole, VolumeStore};
use seis_ops::{
    DisplayHints, EnumChoice, ExecContext, ExecutionHint, JobClass, OpError, OperatorCategory,
    OperatorDescriptor, OperatorId, OperatorRegistry, OutputStorage, ParamSpec, PortKind, PortSpec,
    SafetyTier, SbrkOutputGuard,
};
use serde_json::json;

use crate::operator::{ExecutionPlan, InputBinding, Operator, OperatorRequest, RuntimeCatalog};
use crate::workspace::{DeltaVolumeOutput, UiCommitHints, WorkspaceDelta, WorkspaceReadView};

/// Bridge helper forwarding `ExecContext` cancellation & progress into legacy atomic-based
/// `seis-interp` algorithms cleanly with zero leaks.
pub(crate) fn run_with_atomic_bridge<T, F>(ctx: &ExecContext, stage: &str, f: F) -> Result<T, OpError>
where
    F: FnOnce(&AtomicBool, &AtomicU32) -> Result<T, String>,
{
    let cancel_b = Arc::new(AtomicBool::new(false));
    let prog_u = Arc::new(AtomicU32::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let cb = Arc::clone(&cancel_b);
    let pu = Arc::clone(&prog_u);
    let st = Arc::clone(&stop);
    let tok = ctx.cancel.clone();
    let scope = ctx.scope(0.0, 1.0, stage.to_string());

    let monitor = std::thread::spawn(move || {
        let mut last = u32::MAX;
        while !st.load(Ordering::Relaxed) {
            if tok.is_cancelled() {
                cb.store(true, Ordering::Relaxed);
            }
            let p = pu.load(Ordering::Relaxed);
            if p != last && p <= 100 {
                last = p;
                scope.set_fraction(p as f32 / 100.0);
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
    });

    let res = f(cancel_b.as_ref(), prog_u.as_ref());
    stop.store(true, Ordering::Relaxed);
    let _ = monitor.join();
    ctx.check_cancelled()?;
    res.map_err(OpError::from)
}

pub(crate) fn find_horizon_in_req<'a>(
    req: &OperatorRequest,
    ws: &'a WorkspaceReadView,
) -> Result<&'a Horizon3D, OpError> {
    for b in req.inputs.values() {
        if let InputBinding::Horizon { name } = b {
            return ws
                .horizon_by_name(name)
                .ok_or_else(|| OpError::MissingInput(format!("horizon '{name}'")));
        }
    }
    if let Some(name) = req.params.get("horizon_name").and_then(|v| v.as_str())
        && !name.trim().is_empty()
    {
        return ws
            .horizon_by_name(name)
            .ok_or_else(|| OpError::MissingInput(format!("horizon '{name}'")));
    }
    ws.active_horizon_ref()
        .ok_or_else(|| OpError::MissingInput("horizon".into()))
}

// =================================================================================================
// 1. Fault-Aware Horizon Gridding Operator (`seis.interp.grid_horizon`)
// =================================================================================================

pub struct GridHorizonOperator {
    descriptor: OperatorDescriptor,
}

impl GridHorizonOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.interp.grid_horizon"),
                version: 1,
                name: "Fault-Aware Horizon Gridding".into(),
                category: OperatorCategory::Surface,
                description: "OpendTect/Petrel-grade fault-aware horizon interpolation: Dip-Guided Seismic-Trend Residual Minimum Curvature (follows 3D SteeringCube dip & locks onto continuous reflectors), Tensioned Minimum Curvature, Delaunay TIN, or Fault-Aware IDW.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::InteractiveFast,
                inputs: vec![
                    PortSpec {
                        key: "horizon".into(),
                        label: "Horizon".into(),
                        kind: PortKind::Horizon,
                        optional: true,
                        default_role: None,
                        default_colormap: None,
                        symmetric: None,
                    },
                    PortSpec {
                        key: "polygon".into(),
                        label: "Boundary Polygon".into(),
                        kind: PortKind::Polygon,
                        optional: true,
                        default_role: None,
                        default_colormap: None,
                        symmetric: None,
                    },
                ],
                outputs: vec![PortSpec {
                    key: "horizon".into(),
                    label: "Gridded Horizon".into(),
                    kind: PortKind::Horizon,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                params: vec![
                    ParamSpec::string("horizon_name", "Horizon Name", "", true),
                    ParamSpec::enumeration(
                        "algorithm",
                        "Algorithm",
                        "dip_guided_trend",
                        vec![
                            EnumChoice::new("dip_guided_trend", "Dip-Guided Trend (OpendTect)"),
                            EnumChoice::new("minimum_curvature", "Min Curvature (∇⁴z=0)"),
                            EnumChoice::new("delaunay_tin", "Delaunay TIN"),
                            EnumChoice::new("idw", "Fault-Aware IDW"),
                        ],
                    ),
                    ParamSpec::enumeration(
                        "scope",
                        "Scope",
                        "only_holes",
                        vec![
                            EnumChoice::new("only_holes", "Only Holes"),
                            EnumChoice::new("convex_hull", "Convex Hull"),
                            EnumChoice::new("bounding_box", "Bounding Box"),
                            EnumChoice::new("full_survey", "Full Survey"),
                            EnumChoice::new("inside_polygon", "Inside Polygon"),
                        ],
                    ),
                    ParamSpec::int("max_hole_size", "Max Hole Size (cells, 0=all)", 2500, 0, 500_000),
                    ParamSpec::float("max_search_radius", "Max Search Radius", 48.0, 0.0, 512.0).with_unit("traces"),
                    ParamSpec::float("tension", "Tension", 0.25, 0.05, 0.85),
                    ParamSpec::float("idw_power", "IDW Power", 2.0, 1.0, 6.0).advanced(),
                    ParamSpec::bool("respect_faults", "Respect Fault Barriers", true),
                    ParamSpec::float("max_fault_tear", "Max Fault Tear", 5.5, 0.5, 50.0)
                        .with_unit("samples")
                        .advanced(),
                    ParamSpec::bool("despike_before", "Despike Before Gridding", true),
                    ParamSpec::int("smooth_passes", "Post-Smooth Passes", 0, 0, 10),
                    ParamSpec::bool(
                        "follow_seismic_trend",
                        "Follow 3D Seismic Dip Trend",
                        true,
                    ),
                    ParamSpec::bool(
                        "snap_to_seismic",
                        "Lock to Continuous Reflector",
                        true,
                    ),
                    ParamSpec::float(
                        "min_reflector_corr",
                        "Min Reflector Correlation",
                        0.58,
                        0.35,
                        0.92,
                    )
                    .advanced(),
                    ParamSpec::enumeration(
                        "snap_event",
                        "Snap Event Polarity",
                        "peak",
                        vec![
                            EnumChoice::new("peak", "Peak (+)"),
                            EnumChoice::new("trough", "Trough (-)"),
                            EnumChoice::new("zero_crossing_pos_neg", "Zero Crossing (+/-)"),
                            EnumChoice::new("zero_crossing_neg_pos", "Zero Crossing (-/+)"),
                        ],
                    )
                    .advanced(),
                    ParamSpec::bool("create_copy", "Create Gridded Copy", false).advanced(),
                ],
                execution: ExecutionHint::Surface2D,
                display: DisplayHints {
                    colormap: ColormapPreset::Spectrum,
                    symmetric: false,
                    role: VolumeRole::Custom,
                    accent_hex: Some(0x34d399),
                },
                aliases: vec!["grid_horizon".into()],
                doc: None,
            },
        }
    }
}

impl Default for GridHorizonOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for GridHorizonOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &OperatorRequest, ws: &WorkspaceReadView) -> Result<(), OpError> {
        let _ = req.params.resolve_against(&self.descriptor.params)?;
        let _ = find_horizon_in_req(req, ws)?;
        Ok(())
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let mut hor = find_horizon_in_req(req, ws)?.clone();
        let create_copy = p.get_bool("create_copy", false);
        if create_copy {
            hor.name = format!("{} (Gridded)", hor.name);
        }
        let h_name = hor.name.clone();

        let max_hole_raw = p.get_usize("max_hole_size", 2500);
        let snap_event = match p.get_str("snap_event", "peak") {
            "trough" => TrackEvent::Trough,
            "zero_crossing" | "zero_crossing_pos_neg" => TrackEvent::ZeroCrossingPosNeg,
            "zero_crossing_neg_pos" => TrackEvent::ZeroCrossingNegPos,
            _ => TrackEvent::Peak,
        };
        let algo = GridAlgorithm::parse(p.get_str("algorithm", "dip_guided_trend"));
        let follow_trend = p.get_bool("follow_seismic_trend", true)
            || algo == GridAlgorithm::DipGuidedTrend;
        let cfg = HorizonGridConfig {
            algorithm: algo,
            scope: GridScope::parse(p.get_str("scope", "only_holes")),
            max_hole_size: (max_hole_raw > 0).then_some(max_hole_raw),
            max_search_radius: p.get_f32("max_search_radius", 48.0),
            tension: p.get_f32("tension", 0.25),
            idw_power: p.get_f32("idw_power", 2.0),
            respect_faults: p.get_bool("respect_faults", true),
            max_fault_tear: p.get_f32("max_fault_tear", 5.5),
            despike_before: p.get_bool("despike_before", true),
            smooth_passes: p.get_usize("smooth_passes", 0),
            follow_seismic_trend: follow_trend,
            snap_to_seismic: p.get_bool("snap_to_seismic", true),
            snap_event,
            min_reflector_corr: p.get_f32("min_reflector_corr", 0.58),
        };

        let poly = req.inputs.get("polygon").and_then(|b| match b {
            InputBinding::Polygon { name } => ws.polygon_by_name(name),
            _ => None,
        });

        let full_ok = ws.survey.total_samples() <= 24_000_000;
        let need_brick = (cfg.snap_to_seismic || cfg.follow_seismic_trend || full_ok) && full_ok;
        let brick_opt = if need_brick {
            ws.primary_raw_volume()
                .map(|v| v.store.read_brick(TrcKeyZSampling::full(&ws.survey)))
        } else {
            None
        };
        let dip_il_opt = if cfg.follow_seismic_trend && full_ok {
            ws.volume_by_role(VolumeRole::DipInline)
                .map(|v| v.store.read_brick(TrcKeyZSampling::full(&ws.survey)))
        } else {
            None
        };
        let dip_xl_opt = if cfg.follow_seismic_trend && full_ok {
            ws.volume_by_role(VolumeRole::DipCrossline)
                .map(|v| v.store.read_brick(TrcKeyZSampling::full(&ws.survey)))
        } else {
            None
        };
        let coh_opt = if (cfg.follow_seismic_trend || cfg.snap_to_seismic) && full_ok {
            ws.volume_by_role(VolumeRole::StructureCoherence)
                .map(|v| v.store.read_brick(TrcKeyZSampling::full(&ws.survey)))
        } else {
            None
        };
        let trend_in = SeismicTrendInputs {
            seismic: brick_opt.as_ref(),
            dip_il: dip_il_opt.as_ref(),
            dip_xl: dip_xl_opt.as_ref(),
            coherence: coh_opt.as_ref(),
        };

        let report = run_with_atomic_bridge(ctx, &format!("Gridding {h_name}"), |cb, pu| {
            grid_horizon_seismic_guided(
                &mut hor,
                &ws.survey,
                &ws.faults,
                poly,
                trend_in,
                &cfg,
                Some(cb),
                Some(pu),
            )
        })?;
        let oracle = brick_opt
            .as_ref()
            .map(|b| verify_horizon_oracle(&hor, b, &ws.survey, &ws.wells, &ws.horizons));
        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;

        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        delta.upsert_horizons.push(hor);
        delta.horizon_oracle = oracle.clone();
        delta.elapsed_ms = elapsed_ms;
        let trend_tag = if report.trend_guided {
            format!(
                " · trend-guided (r={:.2}, {} reflector-locked)",
                report.mean_reflector_corr, report.snapped_cells
            )
        } else {
            String::new()
        };
        delta.provenance_summary = format!(
            "Gridded '{h_name}' via {} ({}): +{} cells ({:.1}% coverage, {} fault barriers{trend_tag}, {elapsed_ms:.0} ms)",
            report.algorithm,
            report.scope,
            report.cells_filled,
            report.coverage_after_pct,
            report.active_fault_barriers
        );
        delta.ui_hints = UiCommitHints {
            select_horizon_name: Some(h_name.clone()),
            toast_message: Some(delta.provenance_summary.clone()),
            canvas_summary: Some(format!(
                "Gridded {h_name} (+{} cells · {:.1}%)",
                report.cells_filled, report.coverage_after_pct
            )),
            ..Default::default()
        };
        delta.report_json = json!({
            "execution_mode": "live_desktop",
            "created_copy": create_copy,
            "report": &report,
            "oracle": &oracle,
            "horizon_name": report.horizon_name,
            "algorithm": report.algorithm,
            "scope": report.scope,
            "cells_filled": report.cells_filled,
            "coverage_after_pct": report.coverage_after_pct,
            "elapsed_ms": elapsed_ms,
        });
        Ok(delta)
    }
}

// =================================================================================================
// 2. Fault-Constrained Horizon Tracker Operator (`seis.interp.track_horizon`)
// =================================================================================================

pub struct TrackHorizonOperator {
    descriptor: OperatorDescriptor,
}

impl TrackHorizonOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.interp.track_horizon"),
                version: 1,
                name: "Fault-Constrained Horizon Tracker".into(),
                category: OperatorCategory::Surface,
                description: "Auto-tracks a 3D seismic horizon from a seed pick while stopping cleanly against continuous 3D fault planes.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::InteractiveFast,
                inputs: vec![PortSpec::volume("seismic", "Seismic").optional_port()],
                outputs: vec![PortSpec {
                    key: "horizon".into(),
                    label: "Tracked Horizon".into(),
                    kind: PortKind::Horizon,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                params: vec![
                    ParamSpec::string("name", "Horizon Name", "Horizon_1", false),
                    ParamSpec::int("seed_il", "Seed Inline", 32, 0, 100_000),
                    ParamSpec::int("seed_xl", "Seed Crossline", 32, 0, 100_000),
                    ParamSpec::float("seed_z", "Seed Z Sample", 64.0, 0.0, 100_000.0),
                    ParamSpec::float("min_correlation", "Min Correlation", 0.55, 0.0, 0.99),
                    ParamSpec::enumeration(
                        "event",
                        "Event Polarity",
                        "peak",
                        vec![
                            EnumChoice::new("peak", "Peak (+)"),
                            EnumChoice::new("trough", "Trough (-)"),
                            EnumChoice::new("zero_crossing", "Zero Crossing"),
                        ],
                    ),
                ],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints::default(),
                aliases: vec!["track_horizon".into(), "seed_and_track_horizon".into()],
                doc: None,
            },
        }
    }
}

impl Default for TrackHorizonOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for TrackHorizonOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let name = p.get_str("name", "Horizon_1").to_string();
        let seed_il = p.get_usize("seed_il", 0).min(ws.survey.n_il().saturating_sub(1));
        let seed_xl = p.get_usize("seed_xl", 0).min(ws.survey.n_xl().saturating_sub(1));
        let seed_z = p
            .get_f32("seed_z", 0.0)
            .clamp(0.0, ws.survey.n_z().saturating_sub(1) as f32);
        let min_corr = p.get_f32("min_correlation", 0.55);
        let event = match p.get_str("event", "peak") {
            "trough" => TrackEvent::Trough,
            "zero_crossing" | "zero_crossing_pos_neg" => TrackEvent::ZeroCrossingPosNeg,
            "zero_crossing_neg_pos" => TrackEvent::ZeroCrossingNegPos,
            _ => TrackEvent::Peak,
        };

        let load_scope = ctx.scope(0.0, 0.35, format!("Loading volume for tracking {name}"));
        let store = ws
            .primary_raw_volume()
            .ok_or_else(|| OpError::MissingInput("seismic".into()))?
            .store
            .clone();
        let recon = crate::extra_ops::read_recon_volume(store.as_ref(), &ws.survey, 12_000_000, ctx)?;
        let strides = recon.strides;
        ctx.check_cancelled()?;
        load_scope.finish();

        let track_scope = ctx.scope(0.35, 0.9, format!("Tracking {name}"));
        let cfg = TrackerConfig {
            event,
            min_correlation: min_corr,
            ..Default::default()
        };
        let r_seed_il = (seed_il / strides[0]).min(recon.survey.n_il().saturating_sub(1));
        let r_seed_xl = (seed_xl / strides[1]).min(recon.survey.n_xl().saturating_sub(1));
        let r_seed_z = (seed_z / strides[2] as f32).clamp(0.0, recon.survey.n_z().saturating_sub(1) as f32);
        let snapped_r = HorizonTracker::snap_seed(&recon.brick, r_seed_il, r_seed_xl, r_seed_z, &cfg);
        let snapped = (snapped_r * strides[2] as f32).clamp(0.0, ws.survey.n_z().saturating_sub(1) as f32);

        let mut eval_hor = if strides == [1, 1, 1] {
            ws.horizon_by_name(&name).cloned().unwrap_or_else(|| {
                Horizon3D::new(&name, ws.survey.n_il(), ws.survey.n_xl(), [0.22, 0.85, 0.62, 1.0])
            })
        } else {
            ws.horizon_by_name(&name)
                .map(|h| crate::extra_ops::downsample_horizon_to_recon(h, strides, &recon.survey))
                .unwrap_or_else(|| {
                    Horizon3D::new(
                        &name,
                        recon.survey.n_il(),
                        recon.survey.n_xl(),
                        [0.22, 0.85, 0.62, 1.0],
                    )
                })
        };
        eval_hor.seeds.push(SeedPoint {
            il_idx: r_seed_il,
            xl_idx: r_seed_xl,
            z_idx: snapped_r,
        });
        let eval_faults: Vec<seis_interp::FaultSurface> = if strides == [1, 1, 1] {
            ws.faults.clone()
        } else {
            ws.faults
                .iter()
                .map(|f| {
                    let mut fc = f.clone();
                    for st in &mut fc.sticks {
                        for pt in &mut st.points {
                            pt[0] /= strides[0] as f32;
                            pt[1] /= strides[1] as f32;
                            pt[2] /= strides[2] as f32;
                        }
                    }
                    fc
                })
                .collect()
        };
        let tracked =
            HorizonTracker::track_from_seeds_with_faults(&recon.brick, &mut eval_hor, &eval_faults, &cfg);
        ctx.check_cancelled()?;
        track_scope.finish();

        let qc_scope = ctx.scope(0.9, 1.0, format!("Verifying {name} oracle"));
        let eval_others: Vec<Horizon3D> = if strides == [1, 1, 1] {
            ws.horizons.clone()
        } else {
            ws.horizons
                .iter()
                .map(|h| crate::extra_ops::downsample_horizon_to_recon(h, strides, &recon.survey))
                .collect()
        };
        let oracle = verify_horizon_oracle(&eval_hor, &recon.brick, &recon.survey, &ws.wells, &eval_others);
        let hor = crate::extra_ops::lift_horizon_to_full(eval_hor, strides, &ws.survey);
        qc_scope.finish();

        let pick_count = hor.pick_count();
        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;

        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        delta.upsert_horizons.push(hor);
        delta.horizon_oracle = Some(oracle.clone());
        delta.elapsed_ms = elapsed_ms;
        delta.provenance_summary = format!(
            "Tracked horizon '{name}' ({pick_count} picks, oracle={:.0}%, {elapsed_ms:.0} ms)",
            oracle.quality_score * 100.0
        );
        delta.ui_hints = UiCommitHints {
            select_horizon_name: Some(name.clone()),
            focus_grid: Some([seed_il, seed_xl, snapped.round().max(0.0) as usize]),
            toast_message: Some(delta.provenance_summary.clone()),
            canvas_summary: Some(format!("Tracked {name} ({pick_count} picks)")),
            ..Default::default()
        };
        delta.report_json = json!({
            "name": name,
            "horizon": name,
            "snapped_seed_z": snapped,
            "pick_count": pick_count,
            "tracked_count": tracked,
            "total_picks": pick_count,
            "oracle": oracle,
            "elapsed_ms": elapsed_ms,
        });
        Ok(delta)
    }
}

// =================================================================================================
// 3. 3D Fault-Horizon Cutoffs Operator (`seis.interp.fault_cutoffs`)
// =================================================================================================

pub struct FaultCutoffsOperator {
    descriptor: OperatorDescriptor,
}

impl FaultCutoffsOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.interp.fault_cutoffs"),
                version: 1,
                name: "3D Fault–Horizon Cutoffs & Heave Polygons".into(),
                category: OperatorCategory::Structural,
                description: "Intersects continuous 3D fault meshes against a horizon surface to compute throw, heave, kinematic style, and optional closed fault polygons.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::InteractiveFast,
                inputs: vec![PortSpec {
                    key: "horizon".into(),
                    label: "Horizon".into(),
                    kind: PortKind::Horizon,
                    optional: true,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                outputs: vec![PortSpec {
                    key: "report".into(),
                    label: "Cutoff Metrics".into(),
                    kind: PortKind::ReportJson,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                params: vec![
                    ParamSpec::string("horizon_name", "Horizon Name", "", true),
                    ParamSpec::string("fault_name", "Fault Name (blank=all visible)", "", true)
                        .advanced(),
                    ParamSpec::bool("save_polygons", "Save Closed Heave Polygons", true),
                ],
                execution: ExecutionHint::Surface2D,
                display: DisplayHints::default(),
                aliases: vec!["fault_horizon_cutoffs".into(), "fault_cutoffs".into()],
                doc: None,
            },
        }
    }
}

impl Default for FaultCutoffsOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for FaultCutoffsOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &OperatorRequest, ws: &WorkspaceReadView) -> Result<(), OpError> {
        let _ = req.params.resolve_against(&self.descriptor.params)?;
        let _ = find_horizon_in_req(req, ws)?;
        Ok(())
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let hor = find_horizon_in_req(req, ws)?;
        let save_polygons = p.get_bool("save_polygons", true);
        let fname = p.get_str("fault_name", "");
        let target_faults: Vec<&seis_interp::FaultSurface> = if !fname.trim().is_empty() {
            vec![
                ws.fault_by_name(fname)
                    .ok_or_else(|| OpError::MissingInput(format!("Fault '{fname}' not found")))?,
            ]
        } else {
            ws.faults.iter().filter(|f| f.visible).collect()
        };

        let scope = ctx.scope(0.0, 1.0, format!("Intersecting faults with {}", hor.name));
        let mut cutoffs = Vec::new();
        let mut new_polys = Vec::new();
        let mut saved_polygons = Vec::new();
        let total = target_faults.len().max(1);
        for (i, fault) in target_faults.iter().enumerate() {
            ctx.check_cancelled()?;
            if let Some(c) = intersect_fault_with_horizon(fault, hor, &ws.survey) {
                if save_polygons && let Some(poly) = c.to_polygon_3d(fault.color) {
                    saved_polygons.push(poly.name.clone());
                    new_polys.push(poly);
                }
                cutoffs.push(c);
            }
            scope.set_units((i + 1) as u64, total as u64);
        }
        scope.finish();
        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;

        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        let poly_count = new_polys.len();
        delta.upsert_polygons = new_polys;
        delta.elapsed_ms = elapsed_ms;
        delta.provenance_summary = if cutoffs.is_empty() {
            format!("No visible 3D fault planes intersect '{}'", hor.name)
        } else {
            format!(
                "Computed {} fault cutoff(s) on '{}' ({poly_count} heave polygon(s), {elapsed_ms:.0} ms)",
                cutoffs.len(),
                hor.name
            )
        };
        delta.ui_hints = UiCommitHints {
            toast_message: Some(delta.provenance_summary.clone()),
            canvas_summary: Some(format!("{} fault cutoffs on {}", cutoffs.len(), hor.name)),
            reveal_new_interp_objects: poly_count > 0,
            ..Default::default()
        };
        delta.report_json = json!({
            "execution_mode": "live_desktop",
            "horizon": hor.name,
            "horizon_name": hor.name,
            "cutoff_count": cutoffs.len(),
            "polygons_created": poly_count,
            "saved_polygons": saved_polygons,
            "cutoffs": cutoffs,
            "elapsed_ms": elapsed_ms,
        });
        Ok(delta)
    }
}

// =================================================================================================
// 4. Out-of-Core Horizon RGT & Flattening Operator (`seis.rgt.build_horizon_rgt`)
// =================================================================================================

pub struct BuildHorizonRgtOperator {
    descriptor: OperatorDescriptor,
}

impl BuildHorizonRgtOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.rgt.build_horizon_rgt"),
                version: 1,
                name: "Build Horizon-Guided Flattened + RGT (.sbrk)".into(),
                category: OperatorCategory::Flattening,
                description: "Streams a reference-horizon flattened seismic cube and monotonic Relative Geologic Time (RGT) cube out-of-core to .sbrk with inline RGT Oracle verification.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![
                    PortSpec::volume("seismic", "Seismic").optional_port(),
                    PortSpec {
                        key: "horizon".into(),
                        label: "Reference Horizon".into(),
                        kind: PortKind::Horizon,
                        optional: true,
                        default_role: None,
                        default_colormap: None,
                        symmetric: None,
                    },
                ],
                outputs: vec![
                    PortSpec::volume_styled("flattened", "Flattened", VolumeRole::Flattened, ColormapPreset::ArStandard, true),
                    PortSpec::volume_styled("rgt", "RGT", VolumeRole::RelativeGeologicTime, ColormapPreset::Spectrum, false),
                ],
                params: vec![
                    ParamSpec::string("horizon_name", "Reference Horizon", "", true),
                    ParamSpec::bool("open_wheeler", "Open Wheeler View", false),
                ],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints {
                    colormap: ColormapPreset::Spectrum,
                    symmetric: false,
                    role: VolumeRole::RelativeGeologicTime,
                    accent_hex: Some(0xf59e0b),
                },
                aliases: vec!["build_horizon_rgt".into()],
                doc: None,
            },
        }
    }
}

impl Default for BuildHorizonRgtOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for BuildHorizonRgtOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &OperatorRequest, ws: &WorkspaceReadView) -> Result<(), OpError> {
        let _ = req.params.resolve_against(&self.descriptor.params)?;
        let _ = find_horizon_in_req(req, ws)?;
        Ok(())
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let open_wheeler = p.get_bool("open_wheeler", false);
        let ref_hor = find_horizon_in_req(req, ws)?;
        let primary = ws
            .primary_raw_volume()
            .ok_or_else(|| OpError::MissingInput("seismic".into()))?;
        let dir = match &ctx.storage {
            OutputStorage::BrickedDir { dir, .. } => dir.clone(),
            OutputStorage::InMemory => std::env::temp_dir().join("seistect_rgt_tmp"),
        };
        std::fs::create_dir_all(&dir)?;
        let brick_dim = match &ctx.storage {
            OutputStorage::BrickedDir { brick_dim, .. } => *brick_dim,
            OutputStorage::InMemory => DEFAULT_BRICK_DIM,
        };
        let safe: String = ref_hor
            .name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
            .collect();
        let flat_path = dir.join(format!("flattened_{safe}.sbrk"));
        let rgt_path = dir.join(format!("rgt_{safe}.sbrk"));
        struct FileCleanupGuard(Option<std::path::PathBuf>);
        impl Drop for FileCleanupGuard {
            fn drop(&mut self) {
                if let Some(p) = self.0.take() {
                    let _ = std::fs::remove_file(p);
                }
            }
        }
        let mut flat_guard = FileCleanupGuard(Some(flat_path.clone()));
        let mut rgt_guard = FileCleanupGuard(Some(rgt_path.clone()));

        let res = run_with_atomic_bridge(ctx, &format!("Flattening on {}", ref_hor.name), |cb, pu| {
            build_horizon_rgt_to_sbrk(
                primary.store.as_ref(),
                ref_hor,
                &ws.horizons,
                &flat_path,
                &rgt_path,
                brick_dim,
                Some(cb),
                Some(pu),
            )
        })?;
        flat_guard.0 = None;
        rgt_guard.0 = None;
        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;

        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        let prov = format!("Horizon RGT ({}) from {}", ref_hor.name, primary.meta.name);
        delta.upsert_volumes = vec![
            DeltaVolumeOutput {
                port_key: "flattened".into(),
                name: format!("Flattened ({})", ref_hor.name),
                role: VolumeRole::Flattened,
                storage_label: format!("MMAP {brick_dim}³ RGT"),
                provenance: prov.clone(),
                store: Arc::new(res.flattened),
                sbrk_path: Some(flat_path),
                default_colormap: ColormapPreset::ArStandard,
                symmetric: true,
            },
            DeltaVolumeOutput {
                port_key: "rgt".into(),
                name: format!("RGT ({})", ref_hor.name),
                role: VolumeRole::RelativeGeologicTime,
                storage_label: format!("MMAP {brick_dim}³ RGT"),
                provenance: prov,
                store: Arc::new(res.rgt),
                sbrk_path: Some(rgt_path),
                default_colormap: ColormapPreset::Spectrum,
                symmetric: false,
            },
        ];
        delta.elapsed_ms = elapsed_ms;
        delta.provenance_summary = format!(
            "Built Flattened + RGT on '{}' (violation {:.2}%, quality {:.2}, {elapsed_ms:.0} ms)",
            res.reference_horizon, res.report.monotonicity_violation_pct, res.report.quality_score
        );
        delta.ui_hints = UiCommitHints {
            activate_volume_index: req.activate_output.then_some(0),
            toast_message: Some(delta.provenance_summary.clone()),
            canvas_summary: Some(format!("Horizon RGT ({elapsed_ms:.0} ms)")),
            open_wheeler_tab: open_wheeler,
            ..Default::default()
        };
        delta.rgt_oracle = Some(res.report.clone());
        delta.report_json = json!({
            "reference_horizon": res.reference_horizon,
            "rgt_oracle": res.report,
            "elapsed_ms": elapsed_ms,
        });
        Ok(delta)
    }
}

// =================================================================================================
// 4b. Inverse RGT / Unflatten Volume Operator (`seis.rgt.unflatten_volume`)
// =================================================================================================

/// Extract a full-Z sub-column out of a column brick for one `64³` output brick.
fn extract_col_sub_brick(col: &VolumeBrick, z_start: usize, z_end: usize) -> VolumeBrick {
    let n_z = z_end.saturating_sub(z_start);
    let mut out = VolumeBrick::zeros(col.layout.n_il, col.layout.n_xl, n_z);
    for il in 0..col.layout.n_il {
        for xl in 0..col.layout.n_xl {
            let src = col.trace(il, xl);
            out.trace_mut(il, xl)
                .copy_from_slice(&src[z_start..z_end]);
        }
    }
    out
}

const UNFLAT_SINC_NSINC: usize = 513;
const UNFLAT_SINC_LSINC: usize = 8;

/// 513-phase × 8-tap Blackman-windowed sinc lookup table matching `mojo/rgt_math.mojo`
/// so inverse RGT unflattening preserves sharp seismic wavelet fidelity.
fn build_blackman_sinc_table() -> Vec<f32> {
    let mut table = vec![0.0f32; UNFLAT_SINC_NSINC * UNFLAT_SINC_LSINC];
    let half = (UNFLAT_SINC_LSINC / 2) as f64;
    let pi = std::f64::consts::PI;
    for ks in 0..UNFLAT_SINC_NSINC {
        let frac = ks as f64 / (UNFLAT_SINC_NSINC - 1) as f64;
        let mut tmp = [0.0f64; UNFLAT_SINC_LSINC];
        let mut wsum = 0.0f64;
        for k in 0..UNFLAT_SINC_LSINC {
            let x = (k as isize - (UNFLAT_SINC_LSINC as isize / 2 - 1)) as f64 - frac;
            let sinc_v = if x.abs() < 1e-10 {
                1.0
            } else {
                let px = pi * x;
                px.sin() / px
            };
            let u = (x + half) / (UNFLAT_SINC_LSINC as f64);
            let win = if (0.0..=1.0).contains(&u) {
                0.42 - 0.5 * (2.0 * pi * u).cos() + 0.08 * (4.0 * pi * u).cos()
            } else {
                0.0
            };
            let v = sinc_v * win;
            tmp[k] = v;
            wsum += v;
        }
        let inv = if wsum.abs() > 1e-12 { 1.0 / wsum } else { 1.0 };
        for k in 0..UNFLAT_SINC_LSINC {
            table[ks * UNFLAT_SINC_LSINC + k] = (tmp[k] * inv) as f32;
        }
    }
    table
}

fn resolve_explicit_volume<'a>(
    req: &OperatorRequest,
    ws: &'a WorkspaceReadView,
    port_key: &str,
) -> Result<Option<&'a seis_io::VolumeEntry>, OpError> {
    let Some(b) = req.inputs.get(port_key) else {
        return Ok(None);
    };
    match b {
        InputBinding::Volume { id } => ws
            .volume_by_id(seis_io::VolumeId(*id))
            .map(Some)
            .ok_or_else(|| OpError::MissingInput(format!("{port_key} (id={id})"))),
        InputBinding::VolumeName { name } => ws
            .volume_by_name(name)
            .map(Some)
            .ok_or_else(|| OpError::MissingInput(format!("{port_key} ('{name}')"))),
        _ => Err(OpError::Validation(format!(
            "Port '{port_key}' expects a Volume3D binding"
        ))),
    }
}

/// Resolve the target volume to unflatten:
/// - Explicit `"volume"` binding wins.
/// - Otherwise, if the active volume is a Flattened volume or a derived attribute/fault/coherence
///   cube (not `SeismicRaw` / `RelativeGeologicTime`), unflatten the active volume.
/// - If the active volume is `RelativeGeologicTime`, pick its paired Flattened volume.
/// - If the active volume is `SeismicRaw` (already unflattened!), automatically target the latest
///   registered `VolumeRole::Flattened` volume instead of double-warping original seismic!
fn resolve_unflatten_target_volume<'a>(
    req: &OperatorRequest,
    ws: &'a WorkspaceReadView,
) -> Result<&'a seis_io::VolumeEntry, OpError> {
    if let Some(explicit) = resolve_explicit_volume(req, ws, "volume")? {
        return Ok(explicit);
    }
    if let Some(active) = ws.active_volume() {
        match active.meta.role {
            VolumeRole::SeismicRaw => {
                if let Some(flat) = ws.latest_volume_by_role(VolumeRole::Flattened) {
                    return Ok(flat);
                }
            }
            VolumeRole::RelativeGeologicTime => {
                if let Some(flat) = ws.paired_flattened_for(active.meta.id) {
                    return Ok(flat);
                }
            }
            _ => return Ok(active),
        }
    }
    ws.latest_volume_by_role(VolumeRole::Flattened)
        .ok_or_else(|| {
            OpError::MissingInput(
                "No flattened volume or derived flattened-domain attribute found to unflatten."
                    .into(),
            )
        })
}

/// Resolve the RGT volume paired with `paired_with` (or the active volume), matching methodology
/// (Wu & Hale ↔ Wu & Hale, Surface(Hor) ↔ Surface(Hor)) before falling back to the latest RGT.
fn resolve_paired_rgt_volume<'a>(
    req: &OperatorRequest,
    ws: &'a WorkspaceReadView,
    paired_with: Option<seis_io::VolumeId>,
) -> Result<&'a seis_io::VolumeEntry, OpError> {
    if let Some(explicit) = resolve_explicit_volume(req, ws, "rgt")? {
        return Ok(explicit);
    }
    ws.paired_rgt_for(paired_with.unwrap_or(ws.active_volume_id))
        .ok_or_else(|| {
            OpError::MissingInput(
                "No RGT volume found in workspace. Run Flattening / Build Horizon RGT / Wu & Hale RGT first."
                    .into(),
            )
        })
}

/// Inverse warp of a flattened-domain volume back into original structural space using the
/// paired RGT cube (or single-horizon shift field) as the vertical coordinate mapping.
///
/// For every original sample `(il, xl, z)` the operator resamples the flattened input volume at
/// the iso-RGT flat coordinate `u(il, xl, z)`:
/// `A_orig(il, xl, z) = A_flat(il, xl, u)`, `u = RGT(il, xl, z)` (sample-index units) or
/// `u = (RGT - z.start) / z.step` (physical-ms RGT created by `seis.rgt.build_horizon_rgt`).
pub struct UnflattenVolumeOperator {
    descriptor: OperatorDescriptor,
}

impl UnflattenVolumeOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.rgt.unflatten_volume"),
                version: 1,
                name: "Unflatten Volume (Inverse RGT Warp)".into(),
                category: OperatorCategory::Flattening,
                description: "Unflattens any flattened-domain volume (seismic, fault likelihood, coherence, etc.) back into original structural Z geometry by inverse vertical warping through the paired RGT cube / vertical shift field.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![
                    PortSpec::volume("volume", "Flattened Volume").optional_port(),
                    PortSpec::volume("rgt", "RGT Volume").optional_port(),
                ],
                outputs: vec![PortSpec::volume_styled(
                    "unflattened",
                    "Unflattened Volume",
                    VolumeRole::Attribute,
                    ColormapPreset::Turbo,
                    false,
                )],
                params: vec![ParamSpec::enumeration(
                    "rgt_units",
                    "RGT Coordinate Units",
                    "auto",
                    vec![
                        EnumChoice::new("auto", "Auto-detect (physical ms vs sample index)"),
                        EnumChoice::new("sample_index", "Sample index [0..n_z-1]"),
                        EnumChoice::new("physical_z", "Physical Z (ms/m; divided by survey z.step)"),
                    ],
                )],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints {
                    colormap: ColormapPreset::Turbo,
                    symmetric: false,
                    role: VolumeRole::Attribute,
                    accent_hex: Some(0xf59e0b),
                },
                aliases: vec!["unflatten_volume".into(), "unflatten".into()],
                doc: None,
            },
        }
    }
}

impl Default for UnflattenVolumeOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for UnflattenVolumeOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &OperatorRequest, ws: &WorkspaceReadView) -> Result<(), OpError> {
        let _ = req.params.resolve_against(&self.descriptor.params)?;
        let input = resolve_unflatten_target_volume(req, ws)?;
        let rgt = resolve_paired_rgt_volume(req, ws, Some(input.meta.id))?;
        let dims = |s: &seis_core::SurvInfo| (s.n_il(), s.n_xl(), s.n_z());
        let expect = (ws.survey.n_il(), ws.survey.n_xl(), ws.survey.n_z());
        if dims(input.store.survey()) != expect {
            return Err(OpError::Validation(format!(
                "Input volume '{}' geometry does not match active survey",
                input.meta.name
            )));
        }
        if dims(rgt.store.survey()) != expect {
            return Err(OpError::Validation(format!(
                "RGT volume '{}' geometry does not match active survey",
                rgt.meta.name
            )));
        }
        Ok(())
    }

    fn plan(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
    ) -> Result<ExecutionPlan, OpError> {
        let _ = req.params.resolve_against(&self.descriptor.params)?;
        let n_vox = ws.survey.total_samples() as u64;
        Ok(ExecutionPlan {
            estimated_ram_bytes: n_vox.saturating_mul(4).min(128 * 1024 * 1024),
            use_sbrk_streaming: true,
            total_work_units: Some(n_vox),
            summary: format!(
                "Inverse RGT vertical unflatten over {}×{}×{} (streaming columns)",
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
        let rgt_units_choice = p.get_str("rgt_units", "auto");
        let input = resolve_unflatten_target_volume(req, ws)?;
        let rgt_entry = resolve_paired_rgt_volume(req, ws, Some(input.meta.id))?;
        let survey = ws.survey.clone();
        let n_il = survey.n_il();
        let n_xl = survey.n_xl();
        let n_z = survey.n_z();
        let sinc_table = build_blackman_sinc_table();

        // Robustly detect whether RGT values are physical Z (ms/m) vs sample indices [0..n_z-1]
        let stats = rgt_entry.store.stats();
        let units_mode = RgtUnitsMode::parse(rgt_units_choice);
        let rgt_is_physical = detect_rgt_is_physical(stats.min, stats.max, &survey, units_mode);
        let z_step = if survey.z.step.abs() > 1e-9 {
            survey.z.step
        } else {
            1.0
        };
        let z_start = survey.z.start;

        let output_name = req
            .output_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("{} (Unflattened)", input.meta.name));
        let safe_stem: String = output_name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let safe_stem = safe_stem.trim_matches('_');
        let safe_stem = if safe_stem.is_empty() {
            "Unflattened".to_string()
        } else {
            safe_stem.to_string()
        };

        let brick_dim = match &ctx.storage {
            OutputStorage::BrickedDir { brick_dim, .. } => (*brick_dim).clamp(16, 128),
            OutputStorage::InMemory => DEFAULT_BRICK_DIM,
        };
        let nbi = n_il.div_ceil(brick_dim);
        let nbx = n_xl.div_ceil(brick_dim);
        let nbz = n_z.div_ceil(brick_dim);

        let mut guard: Option<SbrkOutputGuard> = None;
        let mut out_path: Option<std::path::PathBuf> = None;
        let mut out_mem: Option<VolumeBrick> = None;
        match &ctx.storage {
            OutputStorage::BrickedDir { dir, .. } => {
                std::fs::create_dir_all(dir)?;
                let path = dir.join(format!("{safe_stem}.sbrk"));
                guard = Some(SbrkOutputGuard::create(&path, survey.clone(), brick_dim)?);
                out_path = Some(path);
            }
            OutputStorage::InMemory => {
                out_mem = Some(VolumeBrick::zeros(n_il, n_xl, n_z));
            }
        }

        let work_scope = ctx.scope(0.1, 0.92, "Unflattening volume through RGT inverse warp");
        let total_cols = (nbi * nbx).max(1) as u64;
        let mut done_cols = 0u64;
        let mut shift_min = f32::INFINITY;
        let mut shift_max = f32::NEG_INFINITY;
        let mut shift_sum = 0.0f64;
        let mut shift_cnt = 0u64;
        let mut clamped_samples = 0u64;

        for bi in 0..nbi {
            for bx in 0..nbx {
                ctx.check_cancelled()?;
                let il_start = bi * brick_dim;
                let il_end = (il_start + brick_dim).min(n_il);
                let xl_start = bx * brick_dim;
                let xl_end = (xl_start + brick_dim).min(n_xl);
                let col_req = TrcKeyZSampling {
                    il_start,
                    il_end,
                    xl_start,
                    xl_end,
                    z_start: 0,
                    z_end: n_z,
                };
                let in_col = input.store.read_brick(col_req);
                let rgt_col = rgt_entry.store.read_brick(col_req);
                let ni = il_end - il_start;
                let nx = xl_end - xl_start;
                let mut out_col = VolumeBrick::zeros(ni, nx, n_z);
                let z_max_f = (n_z.saturating_sub(1)) as f32;
                let nm1 = n_z.saturating_sub(1);
                let half_m1 = (UNFLAT_SINC_LSINC / 2 - 1) as isize;
                let nsinc_m1 = (UNFLAT_SINC_NSINC - 1) as f64;
                let nxum = n_z as isize - UNFLAT_SINC_LSINC as isize;

                // Parallel 8-tap Blackman-sinc inverse RGT resampling across all traces in the column.
                let (c_min, c_max, c_sum, c_cnt, c_clamp) = out_col
                    .data
                    .par_chunks_mut(n_z)
                    .enumerate()
                    .map(|(ti, dst_trc)| {
                        let base = ti * n_z;
                        let src_trc = &in_col.data[base..base + n_z];
                        let rgt_trc = &rgt_col.data[base..base + n_z];
                        let mut l_min = f32::INFINITY;
                        let mut l_max = f32::NEG_INFINITY;
                        let mut l_sum = 0.0f64;
                        let mut l_cnt = 0u64;
                        let mut l_clamp = 0u64;
                        for z in 0..n_z {
                            let r = rgt_trc[z];
                            if !r.is_finite() {
                                dst_trc[z] = 0.0;
                                continue;
                            }
                            let u_raw = if rgt_is_physical {
                                (r - z_start) / z_step
                            } else {
                                r
                            };
                            let (u, clamped) = if u_raw < 0.0 {
                                (0.0, true)
                            } else if u_raw > z_max_f {
                                (z_max_f, true)
                            } else {
                                (u_raw, false)
                            };
                            if clamped {
                                l_clamp += 1;
                            }
                            let ix = u.floor() as isize;
                            let f = (u as f64) - (ix as f64);
                            let ks = ((f * nsinc_m1 + 0.5) as usize).min(UNFLAT_SINC_NSINC - 1);
                            let ao = ks * UNFLAT_SINC_LSINC;
                            let kyu = ix - half_m1;
                            let mut acc = 0.0f32;
                            if kyu >= 0 && kyu <= nxum {
                                let k0 = kyu as usize;
                                for k in 0..UNFLAT_SINC_LSINC {
                                    acc += src_trc[k0 + k] * sinc_table[ao + k];
                                }
                            } else {
                                for k in 0..UNFLAT_SINC_LSINC {
                                    let kk = (kyu + k as isize).clamp(0, nm1 as isize) as usize;
                                    acc += src_trc[kk] * sinc_table[ao + k];
                                }
                            }
                            dst_trc[z] = acc;
                            let sh = (z as f32) - u;
                            if sh < l_min {
                                l_min = sh;
                            }
                            if sh > l_max {
                                l_max = sh;
                            }
                            l_sum += sh as f64;
                            l_cnt += 1;
                        }
                        (l_min, l_max, l_sum, l_cnt, l_clamp)
                    })
                    .reduce(
                        || (f32::INFINITY, f32::NEG_INFINITY, 0.0f64, 0u64, 0u64),
                        |a, b| (a.0.min(b.0), a.1.max(b.1), a.2 + b.2, a.3 + b.3, a.4 + b.4),
                    );
                shift_min = shift_min.min(c_min);
                shift_max = shift_max.max(c_max);
                shift_sum += c_sum;
                shift_cnt += c_cnt;
                clamped_samples += c_clamp;

                if let Some(g) = guard.as_mut() {
                    for bz in 0..nbz {
                        ctx.check_cancelled()?;
                        let bz_start = bz * brick_dim;
                        let bz_end = (bz_start + brick_dim).min(n_z);
                        let sub = extract_col_sub_brick(&out_col, bz_start, bz_end);
                        g.write_brick(bi, bx, bz, &sub)?;
                    }
                } else if let Some(mem) = out_mem.as_mut() {
                    for li in 0..ni {
                        for lx in 0..nx {
                            mem.trace_mut(il_start + li, xl_start + lx)
                                .copy_from_slice(out_col.trace(li, lx));
                        }
                    }
                }
                done_cols += 1;
                work_scope.set_units(done_cols, total_cols);
            }
        }
        work_scope.finish();
        ctx.check_cancelled()?;

        let finish_scope = ctx.scope(0.92, 1.0, "Finalizing unflattened volume LOD pyramid");
        let (store, sbrk_path, storage_label): (
            Arc<dyn VolumeStore>,
            Option<std::path::PathBuf>,
            String,
        ) = if let Some(g) = guard {
            let vol = g.finish(&ctx.cancel, &finish_scope)?;
            (
                Arc::new(vol),
                out_path,
                format!("MMAP {brick_dim}³ SBRK"),
            )
        } else {
            finish_scope.finish();
            let brick =
                out_mem.ok_or_else(|| OpError::Io("Unflatten output buffer missing".into()))?;
            (
                Arc::new(InMemoryVolume::new(survey.clone(), brick)),
                None,
                "RAM".to_string(),
            )
        };

        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
        // Avoid overwriting the active Flattened volume role when unflattening a flattened cube
        let role = if input.meta.role == VolumeRole::Flattened {
            VolumeRole::Attribute
        } else {
            input.meta.role
        };
        let default_colormap = if input.meta.role == VolumeRole::Flattened {
            ColormapPreset::ArStandard
        } else {
            role.default_colormap()
        };
        let symmetric = matches!(input.meta.role, VolumeRole::SeismicRaw | VolumeRole::Flattened);
        let mean_shift = if shift_cnt > 0 {
            (shift_sum / shift_cnt as f64) as f32
        } else {
            0.0
        };
        let shift_min = if shift_min.is_finite() { shift_min } else { 0.0 };
        let shift_max = if shift_max.is_finite() { shift_max } else { 0.0 };
        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        let prov = format!(
            "Inverse RGT unflatten of '{}' using '{}' ({} RGT units)",
            input.meta.name,
            rgt_entry.meta.name,
            if rgt_is_physical { "physical_z" } else { "sample_index" }
        );
        delta.upsert_volumes = vec![DeltaVolumeOutput {
            port_key: "unflattened".into(),
            name: output_name.clone(),
            role,
            storage_label,
            provenance: prov.clone(),
            store,
            sbrk_path,
            default_colormap,
            symmetric,
        }];
        delta.elapsed_ms = elapsed_ms;
        delta.provenance_summary = format!(
            "Unflattened '{}' -> '{}' via '{}' (shift {:+.2}..{:+.2} samples, {:.1} ms)",
            input.meta.name, output_name, rgt_entry.meta.name, shift_min, shift_max, elapsed_ms
        );
        delta.ui_hints = UiCommitHints {
            activate_volume_index: req.activate_output.then_some(0),
            toast_message: Some(delta.provenance_summary.clone()),
            canvas_summary: Some(format!("Unflattened ({elapsed_ms:.0} ms)")),
            ..Default::default()
        };
        delta.report_json = json!({
            "input_volume": input.meta.name,
            "input_volume_id": input.meta.id.0,
            "rgt_volume": rgt_entry.meta.name,
            "rgt_volume_id": rgt_entry.meta.id.0,
            "output_volume": output_name,
            "rgt_units_mode": if rgt_is_physical { "physical_z" } else { "sample_index" },
            "rgt_to_flat_samples_scale": if rgt_is_physical { 1.0 / z_step } else { 1.0 },
            "vertical_shift_samples": {
                "min": shift_min,
                "mean": mean_shift,
                "max": shift_max
            },
            "vertical_shift_ms": {
                "min": shift_min * z_step,
                "mean": mean_shift * z_step,
                "max": shift_max * z_step
            },
            "clamped_boundary_samples": clamped_samples,
            "elapsed_ms": elapsed_ms,
        });
        Ok(delta)
    }
}

// =================================================================================================
// 4c. Flattened ↔ Original Space Interpretation Object Warp (`seis.rgt.transform_objects`)
// =================================================================================================

/// Warps interpretation objects (Horizons, Faults, 3D Geobodies, Polygons, PointSets, and
/// GeologicalStructures) cleanly between **Flattened (Wheeler / Stratal)** space and **Original
/// Structural Space** using the workspace's Relative Geologic Time (RGT) cube.
pub struct TransformObjectsRgtOperator {
    descriptor: OperatorDescriptor,
}

impl TransformObjectsRgtOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.rgt.transform_objects"),
                version: 1,
                name: "Warp Interps (Flattened ↔ Original Space)".into(),
                category: OperatorCategory::Flattening,
                description: "Transforms interpretation objects (Horizons, Faults, watertight 3D Geobodies, Polygons, PointSets, and Structures) between Flattened (Wheeler) space and Original structural space via the paired RGT / shift volume.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::InteractiveFast,
                inputs: vec![PortSpec::volume("rgt", "RGT Volume").optional_port()],
                outputs: vec![PortSpec {
                    key: "report".into(),
                    label: "Transform Report".into(),
                    kind: PortKind::ReportJson,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                params: vec![
                    ParamSpec::enumeration(
                        "direction",
                        "Transform Direction",
                        "flattened_to_original",
                        vec![
                            EnumChoice::new(
                                "flattened_to_original",
                                "Flattened → Original Space (Unflatten)",
                            ),
                            EnumChoice::new(
                                "original_to_flattened",
                                "Original → Flattened Space (Flatten)",
                            ),
                        ],
                    ),
                    ParamSpec::enumeration(
                        "rgt_units",
                        "RGT Coordinate Units",
                        "auto",
                        vec![
                            EnumChoice::new("auto", "Auto-detect (physical ms/m vs sample index)"),
                            EnumChoice::new("sample_index", "Sample index [0..n_z-1]"),
                            EnumChoice::new("physical_z", "Physical Z (ms/m)"),
                        ],
                    ),
                    ParamSpec::string(
                        "object_types",
                        "Object Types (all or comma-separated: horizons,faults,geobodies,polygons,point_sets,structures)",
                        "all",
                        false,
                    ),
                    ParamSpec::string(
                        "object_names",
                        "Optional Object Names (comma-separated; empty = all matching)",
                        "",
                        false,
                    )
                    .advanced(),
                    ParamSpec::bool(
                        "create_copy",
                        "Create Warped Copies (Keep Originals)",
                        false,
                    ),
                ],
                execution: ExecutionHint::Surface2D,
                display: DisplayHints {
                    colormap: ColormapPreset::Turbo,
                    symmetric: false,
                    role: VolumeRole::Custom,
                    accent_hex: Some(0x34d399),
                },
                aliases: vec![
                    "transform_objects_rgt".into(),
                    "unflatten_objects".into(),
                    "unflatten_interps".into(),
                ],
                doc: None,
            },
        }
    }
}

impl Default for TransformObjectsRgtOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for TransformObjectsRgtOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &OperatorRequest, ws: &WorkspaceReadView) -> Result<(), OpError> {
        let _ = req.params.resolve_against(&self.descriptor.params)?;
        let _ = resolve_paired_rgt_volume(req, ws, None)?;
        Ok(())
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let dir = TransformDirection::parse(p.get_str("direction", "flattened_to_original"));
        let units = RgtUnitsMode::parse(p.get_str("rgt_units", "auto"));
        let create_copy = p.get_bool("create_copy", false);
        let types_raw = p.get_str("object_types", "all").to_ascii_lowercase();
        let names_raw = p.get_str("object_names", "").trim().to_string();

        let rgt_entry = resolve_paired_rgt_volume(req, ws, None)?;
        let rgt_store = rgt_entry.store.as_ref();
        let target_seismic = match dir {
            TransformDirection::FlattenedToOriginal => ws.primary_raw_volume().map(|v| v.store.as_ref()),
            TransformDirection::OriginalToFlattened => ws
                .paired_flattened_for(rgt_entry.meta.id)
                .map(|v| v.store.as_ref()),
        };

        let all_types = types_raw.trim().is_empty() || types_raw.contains("all");
        let want_type = |key: &str| all_types || types_raw.contains(key);
        let name_filters: Vec<String> = names_raw
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect();
        let want_name = |name: &str| {
            name_filters.is_empty()
                || name_filters
                    .iter()
                    .any(|f| name.to_ascii_lowercase() == *f)
        };
        let suffix = match dir {
            TransformDirection::FlattenedToOriginal => " (Original)",
            TransformDirection::OriginalToFlattened => " (Flattened)",
        };

        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        let mut stats_out = Vec::new();
        let mut mapper = RgtTransformMapper::new(rgt_store, None, units);
        let scope = ctx.scope(0.0, 1.0, &format!("Warping objects ({})", dir.label()));

        // 1. Horizons (brick-column streamed out-of-core!)
        if want_type("horizon") {
            for h in &ws.horizons {
                ctx.check_cancelled()?;
                if h.pick_count() == 0 || !want_name(&h.name) {
                    continue;
                }
                let (mut warped, st) =
                    transform_horizon_rgt(h, rgt_store, target_seismic, dir, units, DEFAULT_BRICK_DIM);
                if create_copy {
                    warped.name = format!("{}{suffix}", warped.name);
                }
                delta.upsert_horizons.push(warped);
                stats_out.push(st);
            }
        }
        scope.set_fraction(0.35);

        // 2. Faults
        if want_type("fault") {
            for f in &ws.faults {
                ctx.check_cancelled()?;
                if f.sticks.is_empty() || !want_name(&f.name) {
                    continue;
                }
                let (mut warped, st) = transform_fault_rgt(f, &mut mapper, dir);
                if create_copy {
                    warped.name = format!("{}{suffix}", warped.name);
                }
                delta.upsert_faults.push(warped);
                stats_out.push(st);
            }
        }
        scope.set_fraction(0.55);

        // 3. 3D Geobodies (watertight pull-mask warp!)
        if want_type("geobody") || want_type("geobodies") || want_type("body") {
            let mut next_gb_id = ws.next_geobody_id();
            for gb in &ws.geobodies {
                ctx.check_cancelled()?;
                if gb.voxels.is_empty() || !want_name(&gb.name) {
                    continue;
                }
                let (mut warped, st) = transform_geobody_rgt(gb, rgt_store, dir, units);
                if create_copy {
                    warped.id = next_gb_id;
                    next_gb_id += 1;
                    warped.name = format!("{}{suffix}", warped.name);
                }
                delta.upsert_geobodies.push(warped);
                stats_out.push(st);
            }
        }
        scope.set_fraction(0.75);

        // 4. Polygons
        if want_type("polygon") {
            for poly in &ws.polygons {
                ctx.check_cancelled()?;
                if poly.vertices.is_empty() || !want_name(&poly.name) {
                    continue;
                }
                let (mut warped, st) = transform_polygon_rgt(poly, &mut mapper, dir);
                if create_copy {
                    warped.name = format!("{}{suffix}", warped.name);
                }
                delta.upsert_polygons.push(warped);
                stats_out.push(st);
            }
        }

        // 5. PointSets
        if want_type("point") {
            for ps in &ws.point_sets {
                ctx.check_cancelled()?;
                if ps.points.is_empty() || !want_name(&ps.name) {
                    continue;
                }
                let (mut warped, st) = transform_pointset_rgt(ps, &mut mapper, dir);
                if create_copy {
                    warped.name = format!("{}{suffix}", warped.name);
                }
                delta.upsert_point_sets.push(warped);
                stats_out.push(st);
            }
        }

        // 6. GeologicalStructures (keeps callouts, spotlight boxes & focus points aligned!)
        if want_type("structure") && !create_copy {
            for st in &ws.structures {
                ctx.check_cancelled()?;
                if !want_name(&st.name) {
                    continue;
                }
                delta
                    .upsert_structures
                    .push(transform_structure_rgt(st, &mut mapper, dir));
            }
        }
        scope.finish();

        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let total_objs = delta.upsert_horizons.len()
            + delta.upsert_faults.len()
            + delta.upsert_geobodies.len()
            + delta.upsert_polygons.len()
            + delta.upsert_point_sets.len();
        delta.elapsed_ms = elapsed_ms;
        delta.provenance_summary = format!(
            "Warped {total_objs} interpretation object(s) ({}) via '{}' ({:.0} ms)",
            dir.label(),
            rgt_entry.meta.name,
            elapsed_ms
        );
        delta.ui_hints = UiCommitHints {
            toast_message: Some(delta.provenance_summary.clone()),
            canvas_summary: Some(format!("{} · {total_objs} object(s)", dir.label())),
            reveal_new_interp_objects: true,
            ..Default::default()
        };
        delta.report_json = json!({
            "direction": dir.as_str(),
            "rgt_volume": rgt_entry.meta.name,
            "rgt_is_physical": mapper.rgt_is_physical(),
            "created_copy": create_copy,
            "horizons_warped": delta.upsert_horizons.len(),
            "faults_warped": delta.upsert_faults.len(),
            "geobodies_warped": delta.upsert_geobodies.len(),
            "polygons_warped": delta.upsert_polygons.len(),
            "point_sets_warped": delta.upsert_point_sets.len(),
            "structures_warped": delta.upsert_structures.len(),
            "objects": stats_out,
            "elapsed_ms": elapsed_ms,
        });
        Ok(delta)
    }
}

// =================================================================================================
// 5. Autonomous Discovery Scan Operator (`seis.detect.discovery_scan`)
// =================================================================================================

pub struct DiscoveryScanOperator {
    descriptor: OperatorDescriptor,
}

impl DiscoveryScanOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.detect.discovery_scan"),
                version: 1,
                name: "Autonomous Discovery Scan".into(),
                category: OperatorCategory::Detection,
                description: "Scans seismic amplitudes, horizons, and wells to propose ranked geological hypotheses and 3D geobodies.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Seismic").optional_port()],
                outputs: vec![PortSpec {
                    key: "geobodies".into(),
                    label: "Geobodies & Hypotheses".into(),
                    kind: PortKind::Geobodies,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                params: vec![],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints::default(),
                aliases: vec!["discovery_scan".into(), "run_discovery_scan".into()],
                doc: None,
            },
        }
    }
}

impl Default for DiscoveryScanOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for DiscoveryScanOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn execute(
        &self,
        _req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let primary = ws
            .primary_raw_volume()
            .ok_or_else(|| OpError::MissingInput("seismic".into()))?;
        let load_scope = ctx.scope(0.0, 0.35, "Loading seismic for Discovery Scan");
        let recon = crate::extra_ops::read_recon_volume(primary.store.as_ref(), &ws.survey, 4_200_000, ctx)?;
        let strides = recon.strides;
        ctx.check_cancelled()?;
        load_scope.finish();

        let scan_scope = ctx.scope(0.35, 1.0, "Running Autonomous Discovery Scan");
        let eval_horizons: Vec<Horizon3D> = if strides == [1, 1, 1] {
            ws.horizons.clone()
        } else {
            ws.horizons
                .iter()
                .map(|h| crate::extra_ops::downsample_horizon_to_recon(h, strides, &recon.survey))
                .collect()
        };
        let eval_wells: Vec<seis_interp::WellBore> = if strides == [1, 1, 1] {
            ws.wells.clone()
        } else {
            ws.wells
                .iter()
                .map(|w| {
                    let mut wc = w.clone();
                    for pt in &mut wc.trajectory {
                        pt[0] /= strides[0] as f32;
                        pt[1] /= strides[1] as f32;
                        pt[2] /= strides[2] as f32;
                    }
                    wc
                })
                .collect()
        };
        let mut scan = run_autonomous_discovery_scan(
            &recon.brick,
            &recon.survey,
            &eval_horizons,
            &eval_wells,
        );
        if strides != [1, 1, 1] {
            let lim = [
                ws.survey.n_il().saturating_sub(1),
                ws.survey.n_xl().saturating_sub(1),
                ws.survey.n_z().saturating_sub(1),
            ];
            for gb in &mut scan.geobodies {
                crate::extra_ops::lift_geobody_to_full(gb, strides, &ws.survey);
            }
            for hyp in &mut scan.hypotheses {
                for k in 0..3 {
                    hyp.focus_grid[k] = (hyp.focus_grid[k] * strides[k]).min(lim[k]);
                }
            }
        }
        ctx.check_cancelled()?;
        scan_scope.finish();

        let n_hyp = scan.hypotheses.len();
        let n_gb = scan.geobodies.len();
        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;

        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        delta.report_json = json!({
            "hypotheses": &scan.hypotheses,
            "geobody_count": n_gb,
            "elapsed_ms": elapsed_ms,
        });
        delta.replace_geobodies = Some(scan.geobodies);
        delta.replace_hypotheses = Some(scan.hypotheses);
        delta.elapsed_ms = elapsed_ms;
        delta.provenance_summary =
            format!("Emitted {n_hyp} hypotheses + {n_gb} geobodies ({elapsed_ms:.0} ms)");
        delta.ui_hints = UiCommitHints {
            toast_message: Some(delta.provenance_summary.clone()),
            canvas_summary: Some(format!("Discovery Scan ({n_hyp} hyp · {n_gb} bodies)")),
            ..Default::default()
        };
        Ok(delta)
    }
}

/// Build the complete default SeisTect [`RuntimeCatalog`] containing:
/// - All 23 built-in Rust CPU 3D seismic attribute, texture, spectral & structural [`seis_ops::BrickKernel`]s
/// - Optional `wgpu` Compute Shader GPU accelerations under the same canonical IDs
/// - Built-in 2D surface [`seis_ops::GridKernel2D`]s (`despike`, `fault_smooth`)
/// - All 20 Tier-2 structural, interpretation, detection, flattening & QC [`Operator`]s
pub fn build_default_catalog(wgpu_backend: Option<Arc<WgpuComputeBackend>>) -> Arc<RuntimeCatalog> {
    let ops = Arc::new(OperatorRegistry::new());
    register_builtin_attribute_kernels(&ops);
    if let Some(gpu) = wgpu_backend {
        register_wgpu_attribute_kernels(&ops, gpu);
    }
    register_builtin_surface_kernels(&ops);

    let catalog = Arc::new(RuntimeCatalog::new(ops));
    catalog.register_operator(Arc::new(GridHorizonOperator::new()));
    catalog.register_operator(Arc::new(TrackHorizonOperator::new()));
    catalog.register_operator(Arc::new(FaultCutoffsOperator::new()));
    catalog.register_operator(Arc::new(BuildHorizonRgtOperator::new()));
    catalog.register_operator(Arc::new(UnflattenVolumeOperator::new()));
    catalog.register_operator(Arc::new(TransformObjectsRgtOperator::new()));
    catalog.register_operator(Arc::new(DiscoveryScanOperator::new()));
    crate::extra_ops::register_extra_operators(&catalog);
    crate::phase3_ops::register_phase3_operators(&catalog);
    catalog
}

/// Metadata returned when the prebuilt Pure-Mojo ABI v3 shared library (`mojo/libseis_mojo_v3.so`)
/// is automatically discovered and mounted into a [`RuntimeCatalog`].
#[derive(Debug, Clone)]
pub struct MojoAutoMountInfo {
    pub plugin_id: seis_ops::PluginId,
    pub so_path: std::path::PathBuf,
    pub n_brick_kernels: usize,
    pub n_grid_kernels: usize,
    pub n_global_ops: usize,
    pub total_ops: usize,
}

/// Locate a prebuilt Pure-Mojo Plugin ABI v3 shared library (`mojo/libseis_mojo_v3.so`)
/// across `SEISTECT_MOJO_PLUGIN`, an optional `search_root`, the current working directory (and
/// up to 3 parent directories), and the executable directory / repository root.
pub fn detect_prebuilt_mojo_v3_plugin(search_root: Option<&std::path::Path>) -> Option<std::path::PathBuf> {
    if let Ok(env_so) = std::env::var("SEISTECT_MOJO_PLUGIN") {
        let p = std::path::PathBuf::from(env_so.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let mut roots: Vec<std::path::PathBuf> = Vec::new();
    if let Some(sr) = search_root {
        roots.push(sr.to_path_buf());
    }
    if let Ok(cwd) = std::env::current_dir() {
        let mut cur = Some(cwd.as_path());
        for _ in 0..4 {
            if let Some(d) = cur {
                roots.push(d.to_path_buf());
                cur = d.parent();
            }
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join("libseis_mojo_v3.so");
        if sibling.is_file() {
            return Some(sibling);
        }
        let mut cur = Some(dir);
        for _ in 0..4 {
            if let Some(d) = cur {
                roots.push(d.to_path_buf());
                cur = d.parent();
            }
        }
    }
    for root in roots {
        let cand = root.join("mojo").join("libseis_mojo_v3.so");
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

/// Build the default SeisTect [`RuntimeCatalog`] and automatically mount `mojo/libseis_mojo_v3.so`
/// if present, returning `(catalog, mount_info, human_log)`. Shared by desktop GPUI, headless CLI,
/// and `WorkspaceKernel` / MCP so all three entrypoints run identical Rust + Mojo operators.
pub fn build_default_catalog_with_mojo(
    wgpu_backend: Option<Arc<WgpuComputeBackend>>,
    search_root: Option<&std::path::Path>,
) -> (Arc<RuntimeCatalog>, Option<MojoAutoMountInfo>, String) {
    let catalog = build_default_catalog(wgpu_backend);
    if let Some(so_path) = detect_prebuilt_mojo_v3_plugin(search_root) {
        match seis_ops::LoadedPlugin::load(&so_path) {
            Ok(bundle) => {
                let n_brick = bundle.brick_kernels.len();
                let n_grid = bundle.grid_kernels.len();
                let n_global = bundle.global_ops.len();
                let total = n_brick + n_grid + n_global;
                let pid = catalog.ops.mount_plugin(bundle);
                let log = format!(
                    "Auto-mounted Pure Mojo ABI v3 ({total} ops: {n_brick} brick, {n_grid} surface, {n_global} global) from {}",
                    so_path.display()
                );
                let info = MojoAutoMountInfo {
                    plugin_id: pid,
                    so_path,
                    n_brick_kernels: n_brick,
                    n_grid_kernels: n_grid,
                    n_global_ops: n_global,
                    total_ops: total,
                };
                return (catalog, Some(info), log);
            }
            Err(err) => {
                let log = format!("Found {} but failed to mount: {err}", so_path.display());
                return (catalog, None, log);
            }
        }
    }
    (
        catalog,
        None,
        "Prebuilt mojo/libseis_mojo_v3.so not found — using Rust CPU backends".into(),
    )
}
