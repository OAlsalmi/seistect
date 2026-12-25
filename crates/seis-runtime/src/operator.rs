use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use seis_core::{FaultMask2DView, Grid2D, TrcKeyZSampling};
use seis_interp::build_continuous_fault_barriers;
use seis_io::{InMemoryVolume, VolumeId, VolumeRole, VolumeStore};
use seis_ops::{
    BackendImpl, BackendKind, BackendPolicy, CatalogEntry, DynBrickKernel, DynGridKernel2D,
    ExecContext, KernelCtx, OpError, OperatorCategory, OperatorDescriptor, OperatorId,
    OperatorRegistry, OutputStorage, ParamMap, PluginGlobalOp, PortKind, SbrkOutputGuard,
    TiledBrickExecutor,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::workspace::{DeltaVolumeOutput, UiCommitHints, WorkspaceDelta, WorkspaceReadView};

/// Concrete workspace reference bound to a named operator input port.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InputBinding {
    Volume { id: usize },
    VolumeName { name: String },
    Horizon { name: String },
    Fault { name: String },
    Polygon { name: String },
    Well { name: String },
}

/// Complete invocation request for any Tier-1 or Tier-2 SeisTect operator.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OperatorRequest {
    pub operator_id: OperatorId,
    #[serde(default)]
    pub inputs: BTreeMap<String, InputBinding>,
    #[serde(default)]
    pub params: ParamMap,
    #[serde(default)]
    pub output_name: Option<String>,
    #[serde(default)]
    pub activate_output: bool,
    #[serde(default)]
    pub backend_policy: BackendPolicy,
}

impl OperatorRequest {
    pub fn new(operator_id: impl Into<OperatorId>) -> Self {
        Self {
            operator_id: operator_id.into(),
            inputs: BTreeMap::new(),
            params: ParamMap::new(),
            output_name: None,
            activate_output: false,
            backend_policy: BackendPolicy::AutoFastest,
        }
    }

    pub fn with_input(mut self, key: impl Into<String>, binding: InputBinding) -> Self {
        self.inputs.insert(key.into(), binding);
        self
    }

    pub fn with_params(mut self, params: ParamMap) -> Self {
        self.params = params;
        self
    }

    pub fn with_output_name(mut self, name: impl Into<String>) -> Self {
        self.output_name = Some(name.into());
        self
    }

    pub fn activate(mut self, activate: bool) -> Self {
        self.activate_output = activate;
        self
    }

    pub fn with_backend_policy(mut self, policy: BackendPolicy) -> Self {
        self.backend_policy = policy;
        self
    }
}

/// Dry-run cost & scheduling estimate returned by [`Operator::plan`].
#[derive(Debug, Clone, Default)]
pub struct ExecutionPlan {
    pub estimated_ram_bytes: u64,
    pub use_sbrk_streaming: bool,
    pub total_work_units: Option<u64>,
    pub summary: String,
}

/// Tier 2 Universal Operator Trait — common execution contract for ALL SeisTect algorithms
/// (attributes, 2D surface kernels, horizon gridding, fault-constrained tracking, 3D flattening/RGT,
/// fault cutoffs, geobodies, discovery scans, and native ABI v3 global Mojo plugins).
pub trait Operator: Send + Sync + 'static {
    fn descriptor(&self) -> &OperatorDescriptor;

    /// Fast synchronous validation before enqueuing a background job.
    fn validate(&self, req: &OperatorRequest, ws: &WorkspaceReadView) -> Result<(), OpError> {
        let _ = req.params.resolve_against(&self.descriptor().params)?;
        let _ = ws;
        Ok(())
    }

    /// Optional cost/streaming plan estimation.
    fn plan(&self, req: &OperatorRequest, ws: &WorkspaceReadView) -> Result<ExecutionPlan, OpError> {
        let _ = (req, ws);
        Ok(ExecutionPlan::default())
    }

    /// Pure off-UI-thread computation returning an atomic [`WorkspaceDelta`] to commit.
    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError>;
}

fn resolve_volume_binding<'a>(
    binding: Option<&InputBinding>,
    port_key: &str,
    ws: &'a WorkspaceReadView,
) -> Result<&'a seis_io::VolumeEntry, OpError> {
    if let Some(b) = binding {
        match b {
            InputBinding::Volume { id } => ws
                .volume_by_id(VolumeId(*id))
                .ok_or_else(|| OpError::MissingInput(format!("{port_key} (volume id {id})"))),
            InputBinding::VolumeName { name } => ws
                .volume_by_name(name)
                .ok_or_else(|| OpError::MissingInput(format!("{port_key} (volume '{name}')"))),
            _ => Err(OpError::Validation(format!(
                "Port '{port_key}' expects a Volume3D binding"
            ))),
        }
    } else {
        // Smart default binding by port semantics.
        match port_key {
            "dip_il" => ws
                .volume_by_role(VolumeRole::DipInline)
                .ok_or_else(|| OpError::MissingInput("dip_il (compute GST Dip first)".into())),
            "dip_xl" => ws
                .volume_by_role(VolumeRole::DipCrossline)
                .ok_or_else(|| OpError::MissingInput("dip_xl (compute GST Dip first)".into())),
            "coherence" => ws
                .volume_by_role(VolumeRole::StructureCoherence)
                .or_else(|| ws.active_volume())
                .ok_or_else(|| OpError::MissingInput("coherence".into())),
            _ => ws
                .active_volume()
                .ok_or_else(|| OpError::MissingInput(port_key.to_string())),
        }
    }
}

fn derive_prefix(input_name: &str) -> String {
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

/// Blanket Tier-2 adapter lifting ANY [`DynBrickKernel`] (Rust, wgpu, or Mojo ABI v3/v1)
/// into a full [`Operator`] with `.sbrk` streaming, cancellation, progress, and `WorkspaceDelta`.
pub struct RegistryBrickOperator {
    kernel: Arc<dyn DynBrickKernel>,
}

impl RegistryBrickOperator {
    pub fn new(kernel: Arc<dyn DynBrickKernel>) -> Self {
        Self { kernel }
    }
}

impl Operator for RegistryBrickOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        self.kernel.descriptor()
    }

    fn validate(&self, req: &OperatorRequest, ws: &WorkspaceReadView) -> Result<(), OpError> {
        let desc = self.kernel.descriptor();
        let resolved = req.params.resolve_against(&desc.params)?;
        let vol_ports: Vec<_> = desc
            .inputs
            .iter()
            .filter(|p| p.kind == PortKind::Volume3D && !p.optional)
            .collect();
        if vol_ports.is_empty() {
            let _ = resolve_volume_binding(req.inputs.get("seismic"), "seismic", ws)?;
        } else {
            for p in vol_ports {
                let _ = resolve_volume_binding(req.inputs.get(&p.key), &p.key, ws)?;
            }
        }
        self.kernel.validate_erased(&resolved, &ws.survey)
    }

    fn plan(&self, req: &OperatorRequest, ws: &WorkspaceReadView) -> Result<ExecutionPlan, OpError> {
        let voxels = ws.survey.total_samples() as u64;
        let out_count = self
            .kernel
            .descriptor()
            .outputs
            .iter()
            .filter(|p| p.kind == PortKind::Volume3D)
            .count()
            .max(1) as u64;
        let total_bytes = voxels.saturating_mul(4).saturating_mul(out_count);
        let _ = req;
        Ok(ExecutionPlan {
            estimated_ram_bytes: total_bytes.min(64 * 1024 * 1024), // bounded by tiled streaming
            use_sbrk_streaming: total_bytes > 16 * 1024 * 1024,
            total_work_units: Some(voxels),
            summary: format!(
                "{} via {} ({} output cube{})",
                self.kernel.descriptor().name,
                self.kernel.backend_label(),
                out_count,
                if out_count == 1 { "" } else { "s" }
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
        let desc = self.kernel.descriptor();
        let resolved = req.params.resolve_against(&desc.params)?;

        let mut stores: Vec<Arc<dyn VolumeStore>> = Vec::new();
        let mut primary_name = String::from("Seismic");
        let vol_ports: Vec<_> = desc
            .inputs
            .iter()
            .filter(|p| p.kind == PortKind::Volume3D)
            .collect();
        if vol_ports.is_empty() {
            let entry = resolve_volume_binding(req.inputs.get("seismic"), "seismic", ws)?;
            primary_name = entry.meta.name.clone();
            stores.push(Arc::clone(&entry.store));
        } else {
            for (idx, p) in vol_ports.iter().enumerate() {
                match resolve_volume_binding(req.inputs.get(&p.key), &p.key, ws) {
                    Ok(entry) => {
                        if idx == 0 {
                            primary_name = entry.meta.name.clone();
                        }
                        stores.push(Arc::clone(&entry.store));
                    }
                    Err(_) if p.optional => {}
                    Err(e) => return Err(e),
                }
            }
        }

        let pfx = derive_prefix(&primary_name);
        let short_tag = desc
            .id
            .as_str()
            .rsplit('.')
            .next()
            .unwrap_or("Attr")
            .to_string();
        let out_base = req
            .output_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("{pfx}_{short_tag}"));

        let streamed = TiledBrickExecutor::execute_volume(
            self.kernel.as_ref(),
            &stores,
            &primary_name,
            &out_base,
            &resolved,
            ctx,
        )?;
        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;

        let out_names: Vec<String> = streamed.iter().map(|o| o.name.clone()).collect();
        let out_ports_json: Vec<serde_json::Value> = streamed
            .iter()
            .map(|o| {
                json!({
                    "port": o.port_key,
                    "name": o.name,
                    "role": format!("{:?}", o.role),
                    "storage": o.storage_label,
                })
            })
            .collect();

        let delta_vols: Vec<DeltaVolumeOutput> =
            streamed.into_iter().map(DeltaVolumeOutput::from).collect();
        let mut delta = WorkspaceDelta::empty(desc.id.clone(), &desc.name, desc.safety_tier);
        delta.upsert_volumes = delta_vols;
        delta.elapsed_ms = elapsed_ms;
        delta.provenance_summary = format!(
            "Computed {} [{}] -> {} ({elapsed_ms:.0} ms)",
            desc.name,
            self.kernel.backend_label(),
            out_names.join(", ")
        );
        delta.ui_hints = UiCommitHints {
            activate_volume_index: req.activate_output.then_some(0),
            activate_volume_role: req
                .activate_output
                .then_some(VolumeRole::StructureCoherence),
            toast_message: Some(format!(
                "Computed {} ({:.0} ms)",
                out_names.join(", "),
                elapsed_ms
            )),
            canvas_summary: Some(format!("{} ({elapsed_ms:.0} ms)", desc.name)),
            ..Default::default()
        };
        delta.report_json = json!({
            "operator_id": desc.id.as_str(),
            "operator_name": desc.name,
            "backend": self.kernel.backend_label(),
            "outputs": out_ports_json,
            "elapsed_ms": elapsed_ms,
        });
        Ok(delta)
    }
}

/// Blanket Tier-2 adapter lifting ANY [`DynGridKernel2D`] (Rust or Mojo ABI v3) into a full [`Operator`]
/// operating on a target `Horizon3D` with optional continuous fault barriers.
pub struct RegistryGridOperator {
    kernel: Arc<dyn DynGridKernel2D>,
}

impl RegistryGridOperator {
    pub fn new(kernel: Arc<dyn DynGridKernel2D>) -> Self {
        Self { kernel }
    }
}

impl Operator for RegistryGridOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        self.kernel.descriptor()
    }

    fn validate(&self, req: &OperatorRequest, ws: &WorkspaceReadView) -> Result<(), OpError> {
        let resolved = req.params.resolve_against(&self.kernel.descriptor().params)?;
        let _ = resolve_horizon(req, ws)?;
        self.kernel.validate_erased(&resolved, &ws.survey)
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let desc = self.kernel.descriptor();
        let resolved = req.params.resolve_against(&desc.params)?;
        let mut horizon = resolve_horizon(req, ws)?.clone();

        let scope = ctx.scope(0.0, 1.0, format!("Running {}", desc.name));
        let in_grid = Grid2D::from_vec(horizon.n_il, horizon.n_xl, horizon.z_grid.to_vec());
        let mut out_grid = Grid2D::empty_nan(horizon.n_il, horizon.n_xl);

        let respect_faults = resolved.get_bool("respect_faults", true);
        let barrier_bytes: Option<Vec<u8>> = if respect_faults && !ws.faults.is_empty() {
            let bf = build_continuous_fault_barriers(
                horizon.n_il,
                horizon.n_xl,
                &horizon.z_grid,
                &ws.faults,
                3.0,
                true,
            );
            Some(bf.wall.into_iter().map(u8::from).collect())
        } else {
            None
        };
        let fault_mask = barrier_bytes
            .as_deref()
            .map(|b| FaultMask2DView::new(horizon.n_il, horizon.n_xl, b));

        let prepared = self.kernel.prepare_erased(&resolved, &ws.survey)?;
        let kctx = KernelCtx {
            cancel: &ctx.cancel,
            progress: &scope,
            spacing: ws.survey.kernel_spacing(),
        };
        self.kernel.eval_grid_erased(
            prepared.as_ref(),
            &[in_grid.as_view()],
            fault_mask,
            &mut [out_grid.as_view_mut()],
            &kctx,
        )?;
        scope.finish();

        let h_name = horizon.name.clone();
        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let is_diagnostic_grid = desc.safety_tier == seis_ops::SafetyTier::ReadOnly;

        let mut delta = WorkspaceDelta::empty(desc.id.clone(), &desc.name, desc.safety_tier);
        delta.elapsed_ms = elapsed_ms;
        if is_diagnostic_grid {
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            let mut sum = 0.0f64;
            let mut sum_sq = 0.0f64;
            let mut count = 0usize;
            for &v in &out_grid.values {
                if v.is_finite() {
                    if v < min_v {
                        min_v = v;
                    }
                    if v > max_v {
                        max_v = v;
                    }
                    sum += v as f64;
                    sum_sq += (v as f64) * (v as f64);
                    count += 1;
                }
            }
            let mean = if count > 0 { (sum / count as f64) as f32 } else { 0.0 };
            let std_dev = if count > 0 {
                ((sum_sq / count as f64) - (mean as f64) * (mean as f64))
                    .max(0.0)
                    .sqrt() as f32
            } else {
                0.0
            };
            if count == 0 {
                min_v = 0.0;
                max_v = 0.0;
            }
            let metric = resolved.get_str("metric", "value").to_string();
            delta.provenance_summary = format!(
                "{} ({metric}) on '{h_name}': {count} cells, mean={mean:.4}, std={std_dev:.4} ({elapsed_ms:.0} ms)",
                desc.name
            );
            delta.ui_hints = UiCommitHints {
                select_horizon_name: Some(h_name.clone()),
                toast_message: Some(delta.provenance_summary.clone()),
                canvas_summary: Some(format!("{} · {h_name}", desc.name)),
                ..Default::default()
            };
            delta.report_json = json!({
                "operator_id": desc.id.as_str(),
                "horizon": h_name,
                "metric": metric,
                "backend": self.kernel.backend_label(),
                "valid_count": count,
                "min": min_v,
                "max": max_v,
                "mean": mean,
                "std": std_dev,
                "elapsed_ms": elapsed_ms,
            });
        } else {
            horizon.snapshot_for_diff();
            horizon.z_grid = out_grid.values.into();
            let diff_stats = horizon.diff_stats(&ws.survey);
            let pick_count = horizon.pick_count();
            delta.upsert_horizons.push(horizon);
            delta.provenance_summary = format!(
                "Applied {} [{}] to horizon '{h_name}' ({pick_count} picks, {elapsed_ms:.0} ms)",
                desc.name,
                self.kernel.backend_label()
            );
            delta.ui_hints = UiCommitHints {
                select_horizon_name: Some(h_name.clone()),
                toast_message: Some(format!("{} applied to '{h_name}' ({elapsed_ms:.0} ms)", desc.name)),
                canvas_summary: Some(format!("{} · {h_name}", desc.name)),
                ..Default::default()
            };
            delta.report_json = json!({
                "operator_id": desc.id.as_str(),
                "horizon": h_name,
                "backend": self.kernel.backend_label(),
                "pick_count": pick_count,
                "diff_stats": diff_stats,
                "elapsed_ms": elapsed_ms,
            });
        }
        Ok(delta)
    }
}

fn resolve_horizon<'a>(
    req: &OperatorRequest,
    ws: &'a WorkspaceReadView,
) -> Result<&'a seis_interp::Horizon3D, OpError> {
    for binding in req.inputs.values() {
        if let InputBinding::Horizon { name } = binding {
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
        .ok_or_else(|| OpError::MissingInput("active horizon".into()))
}

/// Blanket Tier-2 adapter lifting ANY ABI v3 `GlobalVolume` [`PluginGlobalOp`] (e.g. Mojo 3D Flattener)
/// into a full [`Operator`] with `.sbrk` output persistence, cancel, progress, and `WorkspaceDelta`.
pub struct RegistryGlobalPluginOperator {
    plugin_op: Arc<PluginGlobalOp>,
}

impl RegistryGlobalPluginOperator {
    pub fn new(plugin_op: Arc<PluginGlobalOp>) -> Self {
        Self { plugin_op }
    }
}

impl Operator for RegistryGlobalPluginOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.plugin_op.descriptor
    }

    fn validate(&self, req: &OperatorRequest, ws: &WorkspaceReadView) -> Result<(), OpError> {
        let _ = req
            .params
            .resolve_against(&self.plugin_op.descriptor.params)?;
        let _ = resolve_volume_binding(req.inputs.get("seismic"), "seismic", ws)?;
        Ok(())
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let desc = &self.plugin_op.descriptor;
        let resolved = req.params.resolve_against(&desc.params)?;

        let primary = resolve_volume_binding(req.inputs.get("seismic"), "seismic", ws)?;
        let emits_surface_only = desc
            .outputs
            .iter()
            .any(|p| matches!(p.kind, PortKind::Grid2D | PortKind::Horizon))
            && !desc.outputs.iter().any(|p| p.kind == PortKind::Volume3D);

        if emits_surface_only {
            let load_scope = ctx.scope(0.0, 0.2, format!("Loading recon cube for {}", desc.name));
            let recon = crate::extra_ops::read_recon_volume(
                primary.store.as_ref(),
                &ws.survey,
                12_000_000,
                ctx,
            )?;
            let strides = recon.strides;
            ctx.check_cancelled()?;
            load_scope.finish();

            let r_il = recon.survey.n_il();
            let r_xl = recon.survey.n_xl();
            let r_z = recon.survey.n_z();
            let mut seeds_grid = Grid2D::empty_nan(r_il, r_xl);
            let mut seed_pts: Vec<seis_interp::SeedPoint> = Vec::new();
            let src_hor = resolve_horizon(req, ws).ok();
            if let Some(h) = src_hor {
                if !h.seeds.is_empty() {
                    for s in &h.seeds {
                        let ri = (s.il_idx / strides[0]).min(r_il.saturating_sub(1));
                        let rx = (s.xl_idx / strides[1]).min(r_xl.saturating_sub(1));
                        let rz = (s.z_idx / strides[2] as f32).clamp(0.0, (r_z.saturating_sub(1)) as f32);
                        seeds_grid.values[ri * r_xl + rx] = rz;
                        seed_pts.push(*s);
                    }
                } else {
                    let mut picks: Vec<(usize, usize, f32)> = Vec::new();
                    for il in 0..h.n_il {
                        for xl in 0..h.n_xl {
                            let z = h.z_grid[il * h.n_xl + xl];
                            if z.is_finite() {
                                picks.push((il, xl, z));
                            }
                        }
                    }
                    let step = (picks.len() / 64).max(1);
                    for &(il, xl, z) in picks.iter().step_by(step) {
                        let ri = (il / strides[0]).min(r_il.saturating_sub(1));
                        let rx = (xl / strides[1]).min(r_xl.saturating_sub(1));
                        let rz = (z / strides[2] as f32).clamp(0.0, (r_z.saturating_sub(1)) as f32);
                        seeds_grid.values[ri * r_xl + rx] = rz;
                        seed_pts.push(seis_interp::SeedPoint {
                            il_idx: il,
                            xl_idx: xl,
                            z_idx: z,
                        });
                    }
                }
            }
            if seed_pts.is_empty() {
                // Default center seed when invoked directly from Mojo Studio without an existing horizon
                let ci = r_il / 2;
                let cx = r_xl / 2;
                let cz = (r_z / 2) as f32;
                seeds_grid.values[ci * r_xl + cx] = cz;
                seed_pts.push(seis_interp::SeedPoint {
                    il_idx: (ci * strides[0]).min(ws.survey.n_il().saturating_sub(1)),
                    xl_idx: (cx * strides[1]).min(ws.survey.n_xl().saturating_sub(1)),
                    z_idx: (cz * strides[2] as f32).clamp(0.0, (ws.survey.n_z().saturating_sub(1)) as f32),
                });
            }

            let solve_ctx = ExecContext::new(
                ctx.cancel.clone(),
                ctx.progress.clone(),
                ctx.storage.clone(),
            );
            let mut out_grids = self.plugin_op.execute_global_surface(
                &[&recon.brick],
                &[seeds_grid.as_view()],
                &[],
                &resolved,
                &recon.survey,
                &solve_ctx,
            )?;
            let g_out = out_grids.pop().ok_or_else(|| OpError::BackendFault {
                backend: self.plugin_op.label.clone(),
                code: -2,
                message: format!("{} returned 0 surface grids", desc.id),
            })?;

            let out_name = req
                .output_name
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
                .or_else(|| src_hor.map(|h| format!("{} (MHE)", h.name)))
                .unwrap_or_else(|| "MHE Horizon".to_string());
            let mut hor = seis_interp::Horizon3D::new(
                out_name.clone(),
                r_il,
                r_xl,
                src_hor.map(|h| h.color).unwrap_or([0.22, 0.88, 0.62, 1.0]),
            );
            hor.z_grid = g_out.values.into();
            hor.ensure_metadata_grids();
            for p in &mut hor.provenance_grid {
                *p = seis_interp::PickProvenance::Tracked;
            }
            for s in &seed_pts {
                hor.seeds.push(seis_interp::SeedPoint {
                    il_idx: (s.il_idx / strides[0]).min(r_il.saturating_sub(1)),
                    xl_idx: (s.xl_idx / strides[1]).min(r_xl.saturating_sub(1)),
                    z_idx: (s.z_idx / strides[2] as f32).clamp(0.0, (r_z.saturating_sub(1)) as f32),
                });
            }
            let mut hor = crate::extra_ops::lift_horizon_to_full(hor, strides, &ws.survey);
            hor.seeds = seed_pts;
            if let Ok(draped) = crate::extra_ops::extract_horizon_attribute_streaming_store(
                primary.store.as_ref(),
                &ws.survey,
                &hor,
                seis_interp::HorizonAttrMode::Amplitude,
                ctx,
            ) {
                hor.draped_attr = draped.values.into();
            }
            let pick_count = hor.pick_count();
            let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
            let mut delta = WorkspaceDelta::empty(desc.id.clone(), &desc.name, desc.safety_tier);
            delta.upsert_horizons.push(hor);
            delta.elapsed_ms = elapsed_ms;
            delta.provenance_summary = format!(
                "{} [{}] -> '{}' ({pick_count} picks, {elapsed_ms:.0} ms)",
                desc.name, self.plugin_op.label, out_name
            );
            delta.ui_hints = UiCommitHints {
                select_horizon_name: Some(out_name.clone()),
                toast_message: Some(delta.provenance_summary.clone()),
                canvas_summary: Some(format!("{} · {out_name}", desc.name)),
                ..Default::default()
            };
            delta.report_json = json!({
                "operator_id": desc.id.as_str(),
                "backend": self.plugin_op.label,
                "horizon_name": out_name,
                "pick_count": pick_count,
                "strides": strides,
                "elapsed_ms": elapsed_ms,
            });
            return Ok(delta);
        }

        let load_scope = ctx.scope(0.0, 0.12, format!("Loading input for {}", desc.name));
        let full = TrcKeyZSampling::full(&ws.survey);
        let in_brick = primary.store.read_brick(full);
        ctx.check_cancelled()?;
        load_scope.finish();

        // Optional 2D horizon barrier grid
        let barrier_grid: Option<Grid2D> = if resolved.get_bool("use_active_horizon_barrier", false)
        {
            resolve_horizon(req, ws)
                .ok()
                .filter(|h| h.n_il == ws.survey.n_il() && h.n_xl == ws.survey.n_xl() && h.pick_count() > 0)
                .map(|h| Grid2D::from_vec(h.n_il, h.n_xl, h.z_grid.to_vec()))
        } else {
            None
        };
        let grid_views: Vec<_> = barrier_grid.iter().map(Grid2D::as_view).collect();

        let solve_ctx = ExecContext::new(
            ctx.cancel.clone(),
            ctx.progress.clone(),
            ctx.storage.clone(),
        );
        let out_bricks = self.plugin_op.execute_global(
            &[&in_brick],
            &grid_views,
            &resolved,
            &ws.survey,
            &solve_ctx,
        )?;
        ctx.check_cancelled()?;

        let out_ports: Vec<_> = desc
            .outputs
            .iter()
            .filter(|p| p.kind == PortKind::Volume3D)
            .collect();
        let pfx = derive_prefix(&primary.meta.name);
        let base_name = req
            .output_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("{pfx}_{}", desc.id.as_str().rsplit('.').next().unwrap_or("Global")));

        let mut delta_vols = Vec::with_capacity(out_bricks.len());
        let mut names = Vec::with_capacity(out_bricks.len());
        for (i, brick) in out_bricks.into_iter().enumerate() {
            let port = out_ports.get(i).copied();
            let port_key = port.map(|p| p.key.clone()).unwrap_or_else(|| format!("out_{i}"));
            let name = if out_ports.len() <= 1 {
                base_name.clone()
            } else {
                format!("{base_name}_{}", port.map(|p| p.label.as_str()).unwrap_or("Out").replace(' ', ""))
            };
            let role = port
                .and_then(|p| p.default_role)
                .unwrap_or(desc.display.role);
            let cmap = port
                .and_then(|p| p.default_colormap)
                .unwrap_or(desc.display.colormap);
            let sym = port.and_then(|p| p.symmetric).unwrap_or(desc.display.symmetric);
            let prov = format!("{} [{}] from {}", desc.name, self.plugin_op.label, primary.meta.name);

            let (store, sbrk_path, storage_label): (Arc<dyn VolumeStore>, Option<std::path::PathBuf>, String) =
                match &ctx.storage {
                    OutputStorage::BrickedDir { dir, brick_dim } => {
                        let safe: String = name
                            .chars()
                            .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
                            .collect();
                        let path = dir.join(format!("{safe}.sbrk"));
                        let mut guard = SbrkOutputGuard::create(&path, ws.survey.clone(), *brick_dim)?;
                        let (bi_n, bx_n, bz_n) = guard.brick_counts();
                        for bi in 0..bi_n {
                            for bx in 0..bx_n {
                                for bz in 0..bz_n {
                                    ctx.check_cancelled()?;
                                    let samp = guard.brick_sampling(bi, bx, bz);
                                    let mut sub = seis_core::VolumeBrick::zeros(samp.n_il(), samp.n_xl(), samp.n_z());
                                    for li in 0..samp.n_il() {
                                        for lx in 0..samp.n_xl() {
                                            let src = brick.trace(samp.il_start + li, samp.xl_start + lx);
                                            sub.trace_mut(li, lx).copy_from_slice(&src[samp.z_start..samp.z_end]);
                                        }
                                    }
                                    guard.write_brick(bi, bx, bz, &sub)?;
                                }
                            }
                        }
                        let lod_scope = ctx.scope(0.85, 1.0, format!("Finalizing {name}"));
                        let bv = guard.finish(&ctx.cancel, &lod_scope)?;
                        (Arc::new(bv), Some(path), format!("MMAP {brick_dim}³ {}", self.plugin_op.backend.label()))
                    }
                    OutputStorage::InMemory => (
                        Arc::new(InMemoryVolume::new(ws.survey.clone(), brick)),
                        None,
                        format!("RAM {}", self.plugin_op.backend.label()),
                    ),
                };
            names.push(name.clone());
            delta_vols.push(DeltaVolumeOutput {
                port_key,
                name,
                role,
                storage_label,
                provenance: prov,
                store,
                sbrk_path,
                default_colormap: cmap,
                symmetric: sym,
            });
        }

        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let mut delta = WorkspaceDelta::empty(desc.id.clone(), &desc.name, desc.safety_tier);
        delta.upsert_volumes = delta_vols;
        delta.elapsed_ms = elapsed_ms;
        delta.provenance_summary = format!("{} [{}] -> {} ({elapsed_ms:.0} ms)", desc.name, self.plugin_op.label, names.join(", "));
        delta.ui_hints = UiCommitHints {
            activate_volume_index: req.activate_output.then_some(0),
            toast_message: Some(format!("{} complete ({elapsed_ms:.0} ms)", desc.name)),
            canvas_summary: Some(format!("{} ({elapsed_ms:.0} ms)", desc.name)),
            ..Default::default()
        };
        delta.report_json = json!({
            "operator_id": desc.id.as_str(),
            "backend": self.plugin_op.label,
            "outputs": names,
            "elapsed_ms": elapsed_ms,
        });
        Ok(delta)
    }
}

/// Unified catalog merging Tier-1 kernels & native plugins ([`OperatorRegistry`]) with
/// Tier-2 workspace domain operators (Horizon Gridding, Tracking, Cutoffs, RGT, Discovery, etc.).
pub struct RuntimeCatalog {
    pub ops: Arc<OperatorRegistry>,
    tier2: RwLock<HashMap<OperatorId, Arc<dyn Operator>>>,
    tier2_aliases: RwLock<HashMap<String, OperatorId>>,
}

impl Default for RuntimeCatalog {
    fn default() -> Self {
        Self::new(Arc::new(OperatorRegistry::new()))
    }
}

impl RuntimeCatalog {
    pub fn new(ops: Arc<OperatorRegistry>) -> Self {
        Self {
            ops,
            tier2: RwLock::new(HashMap::new()),
            tier2_aliases: RwLock::new(HashMap::new()),
        }
    }

    pub fn register_operator(&self, op: Arc<dyn Operator>) {
        let desc = op.descriptor().clone();
        let id = desc.id.clone();
        {
            let mut al = self.tier2_aliases.write().expect("tier2_aliases poisoned");
            al.insert(id.0.to_ascii_lowercase(), id.clone());
            for a in &desc.aliases {
                al.insert(a.to_ascii_lowercase(), id.clone());
            }
        }
        {
            let mut map = self.tier2.write().expect("tier2 poisoned");
            map.insert(id, op);
        }
        self.ops.register_descriptor_only(desc);
    }

    /// Resolve ANY registered Tier-1 or Tier-2 algorithm into a runnable [`Operator`].
    pub fn resolve_operator(
        &self,
        id_or_alias: &str,
        policy: BackendPolicy,
    ) -> Result<Arc<dyn Operator>, OpError> {
        let key = id_or_alias.trim().to_ascii_lowercase();
        // Prefer an explicit Tier-1 native plugin / GPU / Mojo backend if registered (e.g. a Mojo
        // ABI v3 flattener overriding a Rust fallback), unless no Tier-1 backend exists.
        if let Ok(backend) = self.ops.resolve_backend(&key, policy) {
            return match backend {
                BackendImpl::Brick(k) => Ok(Arc::new(RegistryBrickOperator::new(k))),
                BackendImpl::Grid2D(g) => Ok(Arc::new(RegistryGridOperator::new(g))),
                BackendImpl::GlobalPlugin(p) => Ok(Arc::new(RegistryGlobalPluginOperator::new(p))),
            };
        }

        let maybe_id = {
            let al = self.tier2_aliases.read().expect("tier2_aliases poisoned");
            al.get(&key).cloned()
        };
        if let Some(id) = maybe_id {
            let map = self.tier2.read().expect("tier2 poisoned");
            if let Some(op) = map.get(&id) {
                return Ok(Arc::clone(op));
            }
        }

        Err(OpError::NotFound(id_or_alias.to_string()))
    }

    /// Unified catalog across all Tier-1 kernels, native plugins, and Tier-2 workspace operators.
    pub fn catalog(
        &self,
        category: Option<OperatorCategory>,
        backend: Option<BackendKind>,
    ) -> Vec<CatalogEntry> {
        let mut entries = self.ops.catalog(category, None);
        let t2 = self.tier2.read().expect("tier2 poisoned");
        for e in &mut entries {
            if e.available_backends.is_empty() && t2.contains_key(&e.descriptor.id) {
                e.available_backends.push(BackendKind::RustCpu);
                e.backend_labels.push("Rust CPU (Operator)".into());
            }
        }
        if let Some(bk) = backend {
            entries.retain(|e| e.available_backends.contains(&bk));
        }
        entries
    }
}
