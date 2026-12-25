use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use seis_core::{ColormapPreset, SliceAxis, TrcKeyZSampling, VolumeBrick};
use seis_io::{InMemoryVolume, VolumeRole, VolumeStore};
use serde::{Deserialize, Serialize};

use crate::context::{ExecContext, KernelCtx, OutputStorage, ProgressScope};
use crate::error::OpError;
use crate::kernel::{BrickView, BrickViewMut, SbrkOutputGuard, StreamedVolumeOutput};
use crate::registry::{BackendPolicy, OperatorRegistry};
use crate::schema::{OperatorId, ParamMap, PortKind};

/// Single node inside a serializable tile-fused [`OperatorDag`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum OperatorDagNode {
    /// Reference a named input volume supplied to the DAG.
    InputVolume { key: String },
    /// Invoke any registered [`crate::BrickKernel`] (Rust CPU, wgpu GPU, or Mojo ABI v3/v1)
    /// taking the outputs of preceding node indices.
    Invoke {
        operator_id: OperatorId,
        /// Indices of preceding nodes fed into this kernel's ordered input ports.
        inputs: Vec<usize>,
        /// Output port index to expose from this node (default `0`).
        #[serde(default)]
        output_port: usize,
        #[serde(default)]
        params: ParamMap,
    },
}

/// Directed Acyclic Graph of registered [`crate::BrickKernel`]s that executes **tile-fused**:
/// each `(64³)` brick or `(64×64×n_z)` column runs through EVERY node in-RAM before writing the
/// final output directly to `.sbrk` — avoiding full-volume intermediate RAM allocations or temp files!
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OperatorDag {
    pub name: String,
    pub nodes: Vec<OperatorDagNode>,
    pub output_node: usize,
}

struct PreparedDagNode {
    kernel: Arc<dyn crate::kernel::DynBrickKernel>,
    prepared: Box<dyn std::any::Any + Send + Sync>,
    inputs: Vec<usize>,
    output_port: usize,
    out_count: usize,
}

enum CompiledNode {
    Input { key: String },
    Invoke(PreparedDagNode),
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

impl OperatorDag {
    /// Execute this DAG fused tile-by-tile across an entire 3D survey, streaming directly to `.sbrk`
    /// when `ctx.storage` is `OutputStorage::BrickedDir` (or RAM when `InMemory`).
    pub fn execute_fused(
        &self,
        registry: &OperatorRegistry,
        inputs: &HashMap<String, Arc<dyn VolumeStore>>,
        output_name: &str,
        policy: BackendPolicy,
        ctx: &ExecContext,
    ) -> Result<StreamedVolumeOutput, OpError> {
        if self.nodes.is_empty() || self.output_node >= self.nodes.len() {
            return Err(OpError::Validation(
                "OperatorDag has empty nodes or invalid output_node".into(),
            ));
        }

        // Identify primary survey from the first InputVolume node.
        let primary_store = self
            .nodes
            .iter()
            .find_map(|n| match n {
                OperatorDagNode::InputVolume { key } => inputs.get(key),
                _ => None,
            })
            .ok_or_else(|| OpError::MissingInput("DAG input volume".into()))?
            .clone();
        let survey = primary_store.survey().clone();
        let spacing = survey.kernel_spacing();

        // Validate topological order, prepare each kernel once, and sum worst-case spatial halos
        // so tile boundaries remain mathematically exact across chained stencils!
        let mut compiled = Vec::with_capacity(self.nodes.len());
        let mut total_il_pad = 0usize;
        let mut total_xl_pad = 0usize;
        let mut total_z_pad = 0usize;
        let mut needs_full_z = false;
        let mut final_colormap = ColormapPreset::Viridis;
        let mut final_symmetric = false;
        let mut final_role = VolumeRole::Attribute;

        for (idx, node) in self.nodes.iter().enumerate() {
            match node {
                OperatorDagNode::InputVolume { key } => {
                    if !inputs.contains_key(key) {
                        return Err(OpError::MissingInput(format!("DAG input '{key}'")));
                    }
                    compiled.push(CompiledNode::Input { key: key.clone() });
                }
                OperatorDagNode::Invoke {
                    operator_id,
                    inputs: deps,
                    output_port,
                    params,
                } => {
                    if deps.is_empty() {
                        return Err(OpError::Validation(format!(
                            "DAG node {idx} ('{}') has 0 inputs",
                            operator_id
                        )));
                    }
                    for &dep in deps {
                        if dep >= idx {
                            return Err(OpError::Validation(format!(
                                "DAG node {idx} references non-preceding node {dep}"
                            )));
                        }
                    }
                    let kernel = registry.resolve_brick_kernel(operator_id.as_str(), policy)?;
                    let resolved = params.resolve_against(&kernel.descriptor().params)?;
                    kernel.validate_erased(&resolved, &survey)?;
                    let pattern = kernel.tile_pattern_erased(&resolved);
                    let (pi, px, pz) = pattern.pads();
                    total_il_pad = total_il_pad.saturating_add(pi);
                    total_xl_pad = total_xl_pad.saturating_add(px);
                    total_z_pad = total_z_pad.saturating_add(pz);
                    needs_full_z |= pattern.needs_full_z();
                    let out_count = kernel
                        .descriptor()
                        .outputs
                        .iter()
                        .filter(|p| p.kind == PortKind::Volume3D)
                        .count()
                        .max(1);
                    if *output_port >= out_count {
                        return Err(OpError::Validation(format!(
                            "DAG node {idx} output_port {output_port} >= out_count {out_count}"
                        )));
                    }
                    if idx == self.output_node {
                        let out_port_spec = kernel.descriptor().outputs.get(*output_port);
                        final_colormap = out_port_spec
                            .and_then(|ps| ps.default_colormap)
                            .unwrap_or(kernel.descriptor().display.colormap);
                        final_symmetric = out_port_spec
                            .and_then(|ps| ps.symmetric)
                            .unwrap_or(kernel.descriptor().display.symmetric);
                        final_role = out_port_spec
                            .and_then(|ps| ps.default_role)
                            .unwrap_or(kernel.descriptor().display.role);
                    }
                    let prepared = kernel.prepare_erased(&resolved, &survey)?;
                    compiled.push(CompiledNode::Invoke(PreparedDagNode {
                        kernel,
                        prepared,
                        inputs: deps.clone(),
                        output_port: *output_port,
                        out_count,
                    }));
                }
            }
        }

        let eval_tile_dag = |req: TrcKeyZSampling, scope: &ProgressScope| -> Result<VolumeBrick, OpError> {
            let mut node_bricks: Vec<VolumeBrick> = Vec::with_capacity(compiled.len());
            for node in &compiled {
                ctx.check_cancelled()?;
                match node {
                    CompiledNode::Input { key } => {
                        let store = inputs
                            .get(key)
                            .ok_or_else(|| OpError::MissingInput(key.clone()))?;
                        node_bricks.push(store.read_brick(req));
                    }
                    CompiledNode::Invoke(p) => {
                        let in_views: Vec<BrickView<'_>> = p
                            .inputs
                            .iter()
                            .map(|&d| BrickView::from_brick(&node_bricks[d]))
                            .collect();
                        let layout = in_views[0].layout;
                        let mut outs: Vec<VolumeBrick> = (0..p.out_count)
                            .map(|_| VolumeBrick::zeros(layout.n_il, layout.n_xl, layout.n_z))
                            .collect();
                        let mut out_views: Vec<BrickViewMut<'_>> =
                            outs.iter_mut().map(BrickViewMut::from_brick).collect();
                        let kctx = KernelCtx {
                            cancel: &ctx.cancel,
                            progress: scope,
                            spacing,
                        };
                        p.kernel.eval_tile_erased(
                            p.prepared.as_ref(),
                            &in_views,
                            &mut out_views,
                            &kctx,
                        )?;
                        drop(out_views);
                        node_bricks.push(outs.swap_remove(p.output_port));
                    }
                }
            }
            Ok(node_bricks.swap_remove(self.output_node))
        };

        let prov = format!("Fused DAG '{}' ({} nodes)", self.name, self.nodes.len());
        match &ctx.storage {
            OutputStorage::InMemory => {
                let scope = ctx.scope(0.0, 1.0, format!("Running DAG {}", self.name));
                let out_brick = eval_tile_dag(TrcKeyZSampling::full(&survey), &scope)?;
                scope.finish();
                Ok(StreamedVolumeOutput {
                    port_key: "out".into(),
                    name: output_name.to_string(),
                    role: final_role,
                    colormap: final_colormap,
                    symmetric: final_symmetric,
                    storage_label: "RAM DAG".into(),
                    provenance: prov,
                    store: Arc::new(InMemoryVolume::new(survey, out_brick)),
                    sbrk_path: None,
                })
            }
            OutputStorage::BrickedDir { dir, brick_dim } => {
                let safe: String = output_name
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
                let mut guard = SbrkOutputGuard::create(&path, survey.clone(), *brick_dim)?;
                let (bi_n, bx_n, bz_n) = guard.brick_counts();
                let total_bricks = guard.total_bricks().max(1);
                let compute_scope = ctx.scope(0.0, 0.85, format!("Streaming DAG {}", self.name));
                let t0 = Instant::now();
                let mut done_bricks = 0usize;
                let mut done_voxels = 0u64;

                for bi in 0..bi_n {
                    for bx in 0..bx_n {
                        if needs_full_z {
                            let first = guard.brick_sampling(bi, bx, 0);
                            let col_target = TrcKeyZSampling {
                                il_start: first.il_start,
                                il_end: first.il_end,
                                xl_start: first.xl_start,
                                xl_end: first.xl_end,
                                z_start: 0,
                                z_end: survey.n_z(),
                            };
                            let mut req = col_target.expanded(total_il_pad, total_xl_pad, 0, &survey);
                            req.z_start = 0;
                            req.z_end = survey.n_z();
                            let fused_col = eval_tile_dag(req, &compute_scope)?;
                            let il_off = col_target.il_start - req.il_start;
                            let xl_off = col_target.xl_start - req.xl_start;
                            for bz in 0..bz_n {
                                let samp = guard.brick_sampling(bi, bx, bz);
                                let trimmed = trim_sub_brick(
                                    &fused_col,
                                    il_off,
                                    xl_off,
                                    samp.z_start,
                                    samp.n_il(),
                                    samp.n_xl(),
                                    samp.n_z(),
                                );
                                guard.write_brick(bi, bx, bz, &trimmed)?;
                                done_bricks += 1;
                                done_voxels += (samp.n_il() * samp.n_xl() * samp.n_z()) as u64;
                                let mvox = (done_voxels as f32 / 1_000_000.0)
                                    / t0.elapsed().as_secs_f32().max(0.001);
                                compute_scope.set_units_labeled(
                                    done_bricks as u64,
                                    total_bricks as u64,
                                    None,
                                    Some(format!("{mvox:.1} MVox/s")),
                                );
                            }
                        } else {
                            for bz in 0..bz_n {
                                let samp = guard.brick_sampling(bi, bx, bz);
                                let req =
                                    samp.expanded(total_il_pad, total_xl_pad, total_z_pad, &survey);
                                let fused = eval_tile_dag(req, &compute_scope)?;
                                let trimmed = trim_sub_brick(
                                    &fused,
                                    samp.il_start - req.il_start,
                                    samp.xl_start - req.xl_start,
                                    samp.z_start - req.z_start,
                                    samp.n_il(),
                                    samp.n_xl(),
                                    samp.n_z(),
                                );
                                guard.write_brick(bi, bx, bz, &trimmed)?;
                                done_bricks += 1;
                                done_voxels += (samp.n_il() * samp.n_xl() * samp.n_z()) as u64;
                                let mvox = (done_voxels as f32 / 1_000_000.0)
                                    / t0.elapsed().as_secs_f32().max(0.001);
                                compute_scope.set_units_labeled(
                                    done_bricks as u64,
                                    total_bricks as u64,
                                    None,
                                    Some(format!("{mvox:.1} MVox/s")),
                                );
                            }
                        }
                    }
                }
                compute_scope.finish();
                let lod_scope = ctx.scope(0.85, 1.0, format!("Finalizing DAG {output_name}"));
                let bv = guard.finish(&ctx.cancel, &lod_scope)?;
                Ok(StreamedVolumeOutput {
                    port_key: "out".into(),
                    name: output_name.to_string(),
                    role: final_role,
                    colormap: final_colormap,
                    symmetric: final_symmetric,
                    storage_label: format!("MMAP {brick_dim}³ DAG"),
                    provenance: prov,
                    store: Arc::new(bv),
                    sbrk_path: Some(path),
                })
            }
        }
    }

    /// Evaluate this fused DAG on a single 2D slice (`Inline`, `Crossline`, or `ZSlice`) by
    /// streaming only the halo-padded slab around `index` — milliseconds even on multi-GB cubes!
    /// Returns `(out_width, out_height, row_major_f32_values, colormap, symmetric)`.
    pub fn eval_slice_preview(
        &self,
        registry: &OperatorRegistry,
        inputs: &HashMap<String, Arc<dyn VolumeStore>>,
        axis: SliceAxis,
        index: usize,
        policy: BackendPolicy,
        ctx: &ExecContext,
    ) -> Result<(usize, usize, Vec<f32>, ColormapPreset, bool), OpError> {
        if self.nodes.is_empty() || self.output_node >= self.nodes.len() {
            return Err(OpError::Validation(
                "OperatorDag has empty nodes or invalid output_node".into(),
            ));
        }
        let primary_store = self
            .nodes
            .iter()
            .find_map(|n| match n {
                OperatorDagNode::InputVolume { key } => inputs.get(key),
                _ => None,
            })
            .ok_or_else(|| OpError::MissingInput("DAG input volume".into()))?
            .clone();
        let survey = primary_store.survey().clone();
        let spacing = survey.kernel_spacing();

        let mut compiled = Vec::with_capacity(self.nodes.len());
        let mut total_il_pad = 0usize;
        let mut total_xl_pad = 0usize;
        let mut total_z_pad = 0usize;
        let mut needs_full_z = false;
        let mut final_colormap = ColormapPreset::Viridis;
        let mut final_symmetric = false;

        for (idx, node) in self.nodes.iter().enumerate() {
            match node {
                OperatorDagNode::InputVolume { key } => {
                    if !inputs.contains_key(key) {
                        return Err(OpError::MissingInput(format!("DAG input '{key}'")));
                    }
                    compiled.push(CompiledNode::Input { key: key.clone() });
                }
                OperatorDagNode::Invoke {
                    operator_id,
                    inputs: deps,
                    output_port,
                    params,
                } => {
                    if deps.is_empty() {
                        return Err(OpError::Validation(format!(
                            "DAG node {idx} ('{}') has 0 inputs",
                            operator_id
                        )));
                    }
                    for &dep in deps {
                        if dep >= idx {
                            return Err(OpError::Validation(format!(
                                "DAG node {idx} references non-preceding node {dep}"
                            )));
                        }
                    }
                    let kernel = registry.resolve_brick_kernel(operator_id.as_str(), policy)?;
                    let resolved = params.resolve_against(&kernel.descriptor().params)?;
                    kernel.validate_erased(&resolved, &survey)?;
                    let pattern = kernel.tile_pattern_erased(&resolved);
                    let (pi, px, pz) = pattern.pads();
                    total_il_pad = total_il_pad.saturating_add(pi);
                    total_xl_pad = total_xl_pad.saturating_add(px);
                    total_z_pad = total_z_pad.saturating_add(pz);
                    needs_full_z |= pattern.needs_full_z();
                    let out_count = kernel
                        .descriptor()
                        .outputs
                        .iter()
                        .filter(|p| p.kind == PortKind::Volume3D)
                        .count()
                        .max(1);
                    if *output_port >= out_count {
                        return Err(OpError::Validation(format!(
                            "DAG node {idx} output_port {output_port} >= out_count {out_count}"
                        )));
                    }
                    if idx == self.output_node {
                        let out_port_spec = kernel.descriptor().outputs.get(*output_port);
                        final_colormap = out_port_spec
                            .and_then(|ps| ps.default_colormap)
                            .unwrap_or(kernel.descriptor().display.colormap);
                        final_symmetric = out_port_spec
                            .and_then(|ps| ps.symmetric)
                            .unwrap_or(kernel.descriptor().display.symmetric);
                    }
                    let prepared = kernel.prepare_erased(&resolved, &survey)?;
                    compiled.push(CompiledNode::Invoke(PreparedDagNode {
                        kernel,
                        prepared,
                        inputs: deps.clone(),
                        output_port: *output_port,
                        out_count,
                    }));
                }
            }
        }

        let scope = ctx.scope(0.0, 1.0, format!("Previewing DAG {}", self.name));
        let eval_slab = |req: TrcKeyZSampling| -> Result<VolumeBrick, OpError> {
            let mut node_bricks: Vec<VolumeBrick> = Vec::with_capacity(compiled.len());
            for node in &compiled {
                ctx.check_cancelled()?;
                match node {
                    CompiledNode::Input { key } => {
                        let store = inputs
                            .get(key)
                            .ok_or_else(|| OpError::MissingInput(key.clone()))?;
                        node_bricks.push(store.read_brick(req));
                    }
                    CompiledNode::Invoke(p) => {
                        let in_views: Vec<BrickView<'_>> = p
                            .inputs
                            .iter()
                            .map(|&d| BrickView::from_brick(&node_bricks[d]))
                            .collect();
                        let layout = in_views[0].layout;
                        let mut outs: Vec<VolumeBrick> = (0..p.out_count)
                            .map(|_| VolumeBrick::zeros(layout.n_il, layout.n_xl, layout.n_z))
                            .collect();
                        let mut out_views: Vec<BrickViewMut<'_>> =
                            outs.iter_mut().map(BrickViewMut::from_brick).collect();
                        let kctx = KernelCtx {
                            cancel: &ctx.cancel,
                            progress: &scope,
                            spacing,
                        };
                        p.kernel.eval_tile_erased(
                            p.prepared.as_ref(),
                            &in_views,
                            &mut out_views,
                            &kctx,
                        )?;
                        drop(out_views);
                        node_bricks.push(outs.swap_remove(p.output_port));
                    }
                }
            }
            Ok(node_bricks.swap_remove(self.output_node))
        };

        let n_il = survey.n_il();
        let n_xl = survey.n_xl();
        let n_z = survey.n_z();
        match axis {
            SliceAxis::Inline => {
                let il = index.min(n_il.saturating_sub(1));
                let target = TrcKeyZSampling {
                    il_start: il,
                    il_end: (il + 1).min(n_il),
                    xl_start: 0,
                    xl_end: n_xl,
                    z_start: 0,
                    z_end: n_z,
                };
                let mut req = target.expanded(total_il_pad, total_xl_pad, total_z_pad, &survey);
                if needs_full_z {
                    req.z_start = 0;
                    req.z_end = n_z;
                }
                let brick = eval_slab(req)?;
                let il_loc = il - req.il_start;
                let mut data = vec![0.0f32; n_xl * n_z];
                for z in 0..n_z {
                    let z_loc = z - req.z_start;
                    for xl in 0..n_xl {
                        let xl_loc = xl - req.xl_start;
                        data[z * n_xl + xl] = brick.get(il_loc, xl_loc, z_loc);
                    }
                }
                scope.finish();
                Ok((n_xl, n_z, data, final_colormap, final_symmetric))
            }
            SliceAxis::Crossline => {
                let xl = index.min(n_xl.saturating_sub(1));
                let target = TrcKeyZSampling {
                    il_start: 0,
                    il_end: n_il,
                    xl_start: xl,
                    xl_end: (xl + 1).min(n_xl),
                    z_start: 0,
                    z_end: n_z,
                };
                let mut req = target.expanded(total_il_pad, total_xl_pad, total_z_pad, &survey);
                if needs_full_z {
                    req.z_start = 0;
                    req.z_end = n_z;
                }
                let brick = eval_slab(req)?;
                let xl_loc = xl - req.xl_start;
                let mut data = vec![0.0f32; n_il * n_z];
                for z in 0..n_z {
                    let z_loc = z - req.z_start;
                    for il in 0..n_il {
                        let il_loc = il - req.il_start;
                        data[z * n_il + il] = brick.get(il_loc, xl_loc, z_loc);
                    }
                }
                scope.finish();
                Ok((n_il, n_z, data, final_colormap, final_symmetric))
            }
            SliceAxis::ZSlice => {
                let z = index.min(n_z.saturating_sub(1));
                // Bounded-memory Z-slice tile evaluation in 64x64 columns so huge cubes never OOM!
                let mut data = vec![0.0f32; n_il * n_xl];
                let step = 64usize;
                for il0 in (0..n_il).step_by(step) {
                    let il1 = (il0 + step).min(n_il);
                    for xl0 in (0..n_xl).step_by(step) {
                        let xl1 = (xl0 + step).min(n_xl);
                        let target = TrcKeyZSampling {
                            il_start: il0,
                            il_end: il1,
                            xl_start: xl0,
                            xl_end: xl1,
                            z_start: z,
                            z_end: (z + 1).min(n_z),
                        };
                        let mut req =
                            target.expanded(total_il_pad, total_xl_pad, total_z_pad, &survey);
                        if needs_full_z {
                            req.z_start = 0;
                            req.z_end = n_z;
                        }
                        let brick = eval_slab(req)?;
                        let z_loc = z - req.z_start;
                        for il in il0..il1 {
                            let il_loc = il - req.il_start;
                            for xl in xl0..xl1 {
                                let xl_loc = xl - req.xl_start;
                                data[il * n_xl + xl] = brick.get(il_loc, xl_loc, z_loc);
                            }
                        }
                    }
                }
                scope.finish();
                Ok((n_xl, n_il, data, final_colormap, final_symmetric))
            }
        }
    }
}
