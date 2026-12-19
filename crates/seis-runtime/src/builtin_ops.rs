use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Instant;

use seis_attrib::{
    WgpuComputeBackend, register_builtin_attribute_kernels, register_wgpu_attribute_kernels,
};
use seis_core::{ColormapPreset, TrcKeyZSampling};
use seis_interp::{
    GridAlgorithm, GridScope, Horizon3D, HorizonGridConfig, HorizonTracker, SeedPoint, TrackEvent,
    TrackerConfig, build_horizon_rgt_to_sbrk, grid_horizon, intersect_fault_with_horizon,
    register_builtin_surface_kernels, run_autonomous_discovery_scan,
};
use seis_io::{DEFAULT_BRICK_DIM, VolumeRole};
use seis_ops::{
    DisplayHints, EnumChoice, ExecContext, ExecutionHint, JobClass, OpError, OperatorCategory,
    OperatorDescriptor, OperatorId, OperatorRegistry, OutputStorage, ParamSpec, PortKind, PortSpec,
    SafetyTier,
};
use serde_json::json;

use crate::operator::{InputBinding, Operator, OperatorRequest, RuntimeCatalog};
use crate::workspace::{DeltaVolumeOutput, UiCommitHints, WorkspaceDelta, WorkspaceReadView};

/// Bridge helper forwarding `ExecContext` cancellation & progress into legacy atomic-based
/// `seis-interp` algorithms cleanly with zero leaks.
fn run_with_atomic_bridge<T, F>(ctx: &ExecContext, stage: &str, f: F) -> Result<T, OpError>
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

fn find_horizon_in_req<'a>(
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
                description: "OpendTect/Petrel-grade horizon interpolation (Tensioned Minimum Curvature, Delaunay TIN, or Fault-Aware IDW) with continuous 3D fault barriers and hole-size control.".into(),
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
                        "minimum_curvature",
                        vec![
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
                    ParamSpec::bool("despike_before", "Despike Before Gridding", true),
                    ParamSpec::int("smooth_passes", "Post-Smooth Passes", 0, 0, 10),
                    ParamSpec::bool("snap_to_seismic", "Snap Filled Cells to Seismic", false),
                ],
                execution: ExecutionHint::Surface2D,
                display: DisplayHints {
                    colormap: ColormapPreset::Spectrum,
                    symmetric: false,
                    role: VolumeRole::Custom,
                    accent_hex: Some(0x34d399),
                },
                aliases: vec!["grid_horizon".into()],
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
        let h_name = hor.name.clone();

        let max_hole_raw = p.get_usize("max_hole_size", 2500);
        let cfg = HorizonGridConfig {
            algorithm: GridAlgorithm::parse(p.get_str("algorithm", "minimum_curvature")),
            scope: GridScope::parse(p.get_str("scope", "only_holes")),
            max_hole_size: (max_hole_raw > 0).then_some(max_hole_raw),
            max_search_radius: p.get_f32("max_search_radius", 48.0),
            tension: p.get_f32("tension", 0.25),
            idw_power: p.get_f32("idw_power", 2.0),
            respect_faults: p.get_bool("respect_faults", true),
            despike_before: p.get_bool("despike_before", true),
            smooth_passes: p.get_usize("smooth_passes", 0),
            snap_to_seismic: p.get_bool("snap_to_seismic", false),
            ..Default::default()
        };

        let poly = req.inputs.get("polygon").and_then(|b| match b {
            InputBinding::Polygon { name } => ws.polygon_by_name(name),
            _ => None,
        });

        let snap_brick = if cfg.snap_to_seismic {
            ws.primary_raw_volume()
                .filter(|v| v.store.survey().total_samples() <= 16_000_000)
                .map(|v| v.store.read_brick(TrcKeyZSampling::full(&ws.survey)))
        } else {
            None
        };

        let report = run_with_atomic_bridge(ctx, &format!("Gridding {h_name}"), |cb, pu| {
            grid_horizon(
                &mut hor,
                &ws.survey,
                &ws.faults,
                poly,
                snap_brick.as_ref(),
                &cfg,
                Some(cb),
                Some(pu),
            )
        })?;
        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;

        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        delta.upsert_horizons.push(hor);
        delta.elapsed_ms = elapsed_ms;
        delta.provenance_summary = format!(
            "Gridded '{h_name}' via {} ({}): +{} cells ({:.1}% coverage, {elapsed_ms:.0} ms)",
            report.algorithm, report.scope, report.cells_filled, report.coverage_after_pct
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
        delta.report_json = serde_json::to_value(&report).unwrap_or_else(|_| json!({ "ok": true }));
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
        let brick = store.read_brick(TrcKeyZSampling::full(&ws.survey));
        ctx.check_cancelled()?;
        load_scope.finish();

        let track_scope = ctx.scope(0.35, 1.0, format!("Tracking {name}"));
        let mut hor = ws
            .horizon_by_name(&name)
            .cloned()
            .unwrap_or_else(|| {
                Horizon3D::new(&name, ws.survey.n_il(), ws.survey.n_xl(), [0.22, 0.85, 0.62, 1.0])
            });
        hor.seeds.push(SeedPoint {
            il_idx: seed_il,
            xl_idx: seed_xl,
            z_idx: seed_z,
        });
        let cfg = TrackerConfig {
            event,
            min_correlation: min_corr,
            ..Default::default()
        };
        let tracked =
            HorizonTracker::track_from_seeds_with_faults(&brick, &mut hor, &ws.faults, &cfg);
        ctx.check_cancelled()?;
        track_scope.finish();

        let pick_count = hor.pick_count();
        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;

        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        delta.upsert_horizons.push(hor);
        delta.elapsed_ms = elapsed_ms;
        delta.provenance_summary = format!(
            "Tracked horizon '{name}' ({tracked} new, {pick_count} total picks, {elapsed_ms:.0} ms)"
        );
        delta.ui_hints = UiCommitHints {
            select_horizon_name: Some(name.clone()),
            focus_grid: Some([seed_il, seed_xl, seed_z.round() as usize]),
            toast_message: Some(delta.provenance_summary.clone()),
            canvas_summary: Some(format!("Tracked {name} ({pick_count} picks)")),
            ..Default::default()
        };
        delta.report_json = json!({
            "horizon": name,
            "tracked_count": tracked,
            "total_picks": pick_count,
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
                    ParamSpec::bool("save_polygons", "Save Closed Heave Polygons", true),
                ],
                execution: ExecutionHint::Surface2D,
                display: DisplayHints::default(),
                aliases: vec!["fault_horizon_cutoffs".into(), "fault_cutoffs".into()],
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

        let scope = ctx.scope(0.0, 1.0, format!("Intersecting faults with {}", hor.name));
        let mut cutoffs = Vec::new();
        let mut new_polys = Vec::new();
        let total = ws.faults.len().max(1);
        for (i, fault) in ws.faults.iter().enumerate() {
            ctx.check_cancelled()?;
            if let Some(c) = intersect_fault_with_horizon(fault, hor, &ws.survey) {
                if save_polygons && let Some(poly) = c.to_polygon_3d(fault.color) {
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
        delta.provenance_summary = format!(
            "Computed {} fault cutoff(s) on '{}' ({poly_count} heave polygon(s), {elapsed_ms:.0} ms)",
            cutoffs.len(),
            hor.name
        );
        delta.ui_hints = UiCommitHints {
            toast_message: Some(delta.provenance_summary.clone()),
            canvas_summary: Some(format!("{} fault cutoffs on {}", cutoffs.len(), hor.name)),
            ..Default::default()
        };
        delta.report_json = json!({
            "horizon": hor.name,
            "cutoff_count": cutoffs.len(),
            "polygons_created": poly_count,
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
                    PortSpec::volume_styled("flattened", "Flattened", VolumeRole::Flattened, ColormapPreset::PetrelRwb, true),
                    PortSpec::volume_styled("rgt", "RGT", VolumeRole::RelativeGeologicTime, ColormapPreset::Spectrum, false),
                ],
                params: vec![ParamSpec::string("horizon_name", "Reference Horizon", "", true)],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints {
                    colormap: ColormapPreset::Spectrum,
                    symmetric: false,
                    role: VolumeRole::RelativeGeologicTime,
                    accent_hex: Some(0xf59e0b),
                },
                aliases: vec!["build_horizon_rgt".into()],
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
        let flat_path = dir.join(format!("Flattened_{safe}.sbrk"));
        let rgt_path = dir.join(format!("RGT_{safe}.sbrk"));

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
                default_colormap: ColormapPreset::PetrelRwb,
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
            ..Default::default()
        };
        delta.report_json = json!({
            "reference_horizon": res.reference_horizon,
            "rgt_oracle": res.report,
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
        let brick = primary.store.read_brick(TrcKeyZSampling::full(&ws.survey));
        ctx.check_cancelled()?;
        load_scope.finish();

        let scan_scope = ctx.scope(0.35, 1.0, "Running Autonomous Discovery Scan");
        let scan = run_autonomous_discovery_scan(&brick, &ws.survey, &ws.horizons, &ws.wells);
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
/// - All 19 built-in Rust CPU 3D seismic attribute & structural [`seis_ops::BrickKernel`]s
/// - Optional `wgpu` Compute Shader GPU accelerations under the same canonical IDs
/// - Built-in 2D surface [`seis_ops::GridKernel2D`]s (`despike`, `fault_smooth`)
/// - All Tier-2 structural/interpretation [`Operator`]s (`grid_horizon`, `track_horizon`,
///   `fault_cutoffs`, `build_horizon_rgt`, `discovery_scan`)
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
    catalog.register_operator(Arc::new(DiscoveryScanOperator::new()));
    catalog
}
