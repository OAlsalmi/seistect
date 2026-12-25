//! Geological Scenario Branching ("Git for Subsurface Models"), Project Mojo Kernel Library
//! persistence, and Exportable Deterministic Interpretation Playbooks.
//!
//! Because `WorkspaceSnapshot` uses `CowVec`-backed arrays and `VolumeRegistry` stores immutable
//! `Arc<dyn VolumeStore>` handles, forking, switching, and comparing full-volume geological
//! scenarios is O(1) zero-copy for multi-GB `.sbrk` cubes.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use seis_interp::{
    FaultSurface, Horizon3D, StratigraphicFrameworkOracleReport, WellBore,
    verify_stratigraphic_framework_oracle,
};
use seis_io::VolumeStore;
use serde::{Deserialize, Serialize};

use crate::kernel::ProvenanceEntry;
use crate::undo::WorkspaceSnapshot;

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

// =================================================================================================
// 1. Project Mojo Kernel Library (`.seistect/kernels/manifest.json`)
// =================================================================================================

/// Persistent record of an agent-authored (or user-authored) Pure-Mojo ABI v3 kernel
/// stored inside `<project>/kernels/` or embedded inside an [`InterpretationPlaybook`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedMojoKernel {
    pub operator_id: String,
    pub label: String,
    #[serde(default)]
    pub category: String,
    #[serde(default)]
    pub execution_kind: String,
    /// Complete `.mojo` source (or scaffolded source) so the kernel is reproducible on any machine.
    pub mojo_source: String,
    #[serde(default)]
    pub scaffold: Option<seis_ops::MojoKernelScaffold>,
    #[serde(default)]
    pub source_file: Option<String>,
    #[serde(default)]
    pub so_file: Option<String>,
    #[serde(default)]
    pub verified_mvox_s: Option<f32>,
    #[serde(default)]
    pub created_unix_ms: u64,
}

/// Persist the project Mojo kernel library manifest (plus `.mojo` sources) inside `kernels_dir`.
pub fn save_project_mojo_kernels(
    kernels_dir: &Path,
    kernels: &[SavedMojoKernel],
) -> Result<(), String> {
    if kernels.is_empty() && !kernels_dir.exists() {
        return Ok(());
    }
    fs::create_dir_all(kernels_dir)
        .map_err(|e| format!("Failed creating kernels dir {}: {e}", kernels_dir.display()))?;
    let mut updated = Vec::with_capacity(kernels.len());
    for k in kernels {
        let mut entry = k.clone();
        let slug = k
            .operator_id
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect::<String>();
        let src_name = format!("{slug}.mojo");
        let src_path = kernels_dir.join(&src_name);
        if !entry.mojo_source.trim().is_empty() {
            fs::write(&src_path, &entry.mojo_source)
                .map_err(|e| format!("Failed writing kernel source {}: {e}", src_path.display()))?;
            entry.source_file = Some(src_name);
        }
        updated.push(entry);
    }
    let manifest_path = kernels_dir.join("manifest.json");
    let raw = serde_json::to_string_pretty(&updated)
        .map_err(|e| format!("Serialize kernel manifest failed: {e}"))?;
    fs::write(&manifest_path, raw)
        .map_err(|e| format!("Failed writing {}: {e}", manifest_path.display()))
}

/// Load persisted project Mojo kernels from `<project>/kernels/manifest.json`, verify each
/// compiled `.so` safely in an isolated OS subprocess (recompiling from source if missing),
/// and hot-mount into `catalog.ops` under a named plugin ID without clobbering core Mojo ops.
pub fn load_and_mount_project_mojo_kernels(
    kernels_dir: &Path,
    catalog: &seis_runtime::RuntimeCatalog,
) -> (Vec<SavedMojoKernel>, Vec<String>) {
    let manifest_path = kernels_dir.join("manifest.json");
    let Ok(raw) = fs::read_to_string(&manifest_path) else {
        return (Vec::new(), Vec::new());
    };
    let Ok(mut kernels) = serde_json::from_str::<Vec<SavedMojoKernel>>(&raw) else {
        return (Vec::new(), vec!["Failed to parse kernels/manifest.json".into()]);
    };
    let mut logs = Vec::new();
    for k in &mut kernels {
        // Hydrate source from file if missing inline
        if k.mojo_source.trim().is_empty()
            && let Some(ref sf) = k.source_file
            && let Ok(src) = fs::read_to_string(kernels_dir.join(sf))
        {
            k.mojo_source = src;
        }
        let so_candidate = k
            .so_file
            .as_ref()
            .map(|f| {
                let p = Path::new(f);
                if p.is_absolute() {
                    p.to_path_buf()
                } else {
                    kernels_dir.join(p)
                }
            })
            .filter(|p| p.is_file());

        let so_path = if let Some(existing) = so_candidate {
            existing
        } else if !k.mojo_source.trim().is_empty() {
            let final_source = if seis_ops::is_full_abi_v3_mojo_source(&k.mojo_source) {
                k.mojo_source.clone()
            } else if let Some(ref sc) = k.scaffold {
                match seis_ops::generate_abi_v3_mojo_source(sc, &k.mojo_source) {
                    Ok(s) => s,
                    Err(e) => {
                        logs.push(format!("Skipped project Mojo kernel '{}': {e}", k.operator_id));
                        continue;
                    }
                }
            } else {
                logs.push(format!(
                    "Skipped project Mojo kernel '{}': missing ABI v3 boilerplate or scaffold",
                    k.operator_id
                ));
                continue;
            };
            let slug = k
                .operator_id
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                .collect::<String>();
            let src_path = kernels_dir.join(format!("{slug}.mojo"));
            let out_so = kernels_dir.join(format!("{slug}.so"));
            match seis_ops::compile_mojo_plugin(&final_source, &src_path, &out_so, None) {
                Ok(comp) => {
                    k.so_file = comp
                        .so_path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .map(|s| s.to_string())
                        .or_else(|| Some(comp.so_path.display().to_string()));
                    comp.so_path
                }
                Err(e) => {
                    logs.push(format!("Skipped project Mojo kernel '{}': {e}", k.operator_id));
                    continue;
                }
            }
        } else {
            continue;
        };

        // Crash-safe isolated subprocess verification before dlopen
        let mut sample_brick = seis_core::VolumeBrick::zeros(12, 12, 24);
        for il in 0..12 {
            for xl in 0..12 {
                for z in 0..24 {
                    sample_brick.set(il, xl, z, ((il + xl + z) as f32 * 0.35).sin());
                }
            }
        }
        let spacing = [25.0f32, 25.0, 4.0];
        let rep = if let Some(verifier_exe) = seis_ops::detect_verifier_executable(None) {
            seis_ops::verify_plugin_in_subprocess(&verifier_exe, &so_path, &sample_brick, spacing, 12)
        } else {
            seis_ops::verify_plugin_in_process(&so_path, &sample_brick, spacing)
        };
        if rep.ok {
            if let Some(first) = rep.operators.first() {
                k.verified_mvox_s = Some(first.mvox_per_sec);
            }
            match seis_ops::LoadedPlugin::load(&so_path) {
                Ok(bundle) => {
                    let n_ops = bundle.brick_kernels.len()
                        + bundle.grid_kernels.len()
                        + bundle.global_ops.len();
                    let plugin_id = format!("project_kernel:{}", k.operator_id);
                    let _ = catalog.ops.mount_or_replace_named_plugin(&plugin_id, bundle);
                    logs.push(format!(
                        "Mounted project Mojo kernel '{}' ({n_ops} op(s))",
                        k.operator_id
                    ));
                }
                Err(e) => {
                    logs.push(format!(
                        "Failed loading verified project kernel '{}': {e}",
                        k.operator_id
                    ));
                }
            }
        } else {
            logs.push(format!(
                "Rejected project Mojo kernel '{}' in sandbox verifier: {}",
                k.operator_id,
                rep.error.unwrap_or_else(|| "verification failed".into())
            ));
        }
    }
    (kernels, logs)
}

// =================================================================================================
// 2. Geological Scenario Branching ("Git for Subsurface Models")
// =================================================================================================

/// Single named geological interpretation scenario sharing immutable `.sbrk` volumes in O(1).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScenarioBranch {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub parent: Option<String>,
    #[serde(default)]
    pub created_unix_ms: u64,
    pub snapshot: WorkspaceSnapshot,
}

/// Compact summary of one scenario branch for UI badges & MCP responses.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScenarioBranchSummary {
    pub name: String,
    pub description: String,
    pub parent: Option<String>,
    pub created_unix_ms: u64,
    pub is_active: bool,
    pub horizons: usize,
    pub faults: usize,
    pub geobodies: usize,
    pub polygons: usize,
    pub structures: usize,
    pub hypotheses: usize,
}

/// Per-horizon ΔZ comparison statistics between two geological scenarios.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScenarioHorizonDiff {
    pub horizon_name: String,
    pub overlap_cells: usize,
    pub mean_abs_dz_phys: f32,
    pub rms_dz_phys: f32,
    pub max_abs_dz_phys: f32,
    pub coverage_a_pct: f32,
    pub coverage_b_pct: f32,
}

/// Quantitative comparison between two geological scenarios (`branch_a` vs. `branch_b`),
/// including independent Stratigraphic Framework Oracle verification on each branch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScenarioComparisonReport {
    pub branch_a: String,
    pub branch_b: String,
    pub framework_a: StratigraphicFrameworkOracleReport,
    pub framework_b: StratigraphicFrameworkOracleReport,
    pub horizons_a: usize,
    pub horizons_b: usize,
    pub faults_a: usize,
    pub faults_b: usize,
    pub geobodies_a: usize,
    pub geobodies_b: usize,
    pub geobody_voxels_a: usize,
    pub geobody_voxels_b: usize,
    pub polygons_a: usize,
    pub polygons_b: usize,
    pub structures_a: usize,
    pub structures_b: usize,
    pub hypotheses_a: usize,
    pub hypotheses_b: usize,
    pub matched_horizon_diffs: Vec<ScenarioHorizonDiff>,
    pub unique_horizons_a: Vec<String>,
    pub unique_horizons_b: Vec<String>,
    pub recommended_branch: String,
    pub verdict: String,
}

/// Copy-on-Write branch store holding named alternative geological models.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScenarioStore {
    pub active_branch: String,
    pub branches: Vec<ScenarioBranch>,
}

impl Default for ScenarioStore {
    fn default() -> Self {
        Self::new()
    }
}

impl ScenarioStore {
    pub fn new() -> Self {
        Self {
            active_branch: "main".to_string(),
            branches: Vec::new(),
        }
    }

    pub fn is_default_single_branch(&self) -> bool {
        self.active_branch == "main" && self.branches.len() <= 1
    }

    /// Ensure the active branch slot exists and stays synchronized with `live_snapshot`.
    pub fn sync_active(&mut self, live_snapshot: &WorkspaceSnapshot) {
        if let Some(b) = self
            .branches
            .iter_mut()
            .find(|b| b.name.eq_ignore_ascii_case(&self.active_branch))
        {
            b.snapshot = live_snapshot.clone();
        } else {
            self.branches.push(ScenarioBranch {
                name: self.active_branch.clone(),
                description: if self.active_branch == "main" {
                    "Primary baseline interpretation".to_string()
                } else {
                    String::new()
                },
                parent: None,
                created_unix_ms: now_unix_ms(),
                snapshot: live_snapshot.clone(),
            });
        }
    }

    /// Create a new branch forked from `from_branch` (default: current active branch).
    /// Returns `Some(snapshot)` if `switch == true` and the caller should load the forked state.
    pub fn create_branch(
        &mut self,
        name: &str,
        description: &str,
        from_branch: Option<&str>,
        live_snapshot: &WorkspaceSnapshot,
        switch: bool,
    ) -> Result<Option<WorkspaceSnapshot>, String> {
        let clean = name.trim();
        if clean.is_empty() {
            return Err("Scenario branch name cannot be empty".into());
        }
        self.sync_active(live_snapshot);
        if self
            .branches
            .iter()
            .any(|b| b.name.eq_ignore_ascii_case(clean))
        {
            return Err(format!("Scenario branch '{clean}' already exists"));
        }
        let parent_name = from_branch
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.active_branch)
            .to_string();
        let parent_snap = self
            .branches
            .iter()
            .find(|b| b.name.eq_ignore_ascii_case(&parent_name))
            .map(|b| b.snapshot.clone())
            .ok_or_else(|| format!("Source scenario branch '{parent_name}' not found"))?;

        self.branches.push(ScenarioBranch {
            name: clean.to_string(),
            description: description.trim().to_string(),
            parent: Some(parent_name),
            created_unix_ms: now_unix_ms(),
            snapshot: parent_snap.clone(),
        });
        if switch {
            self.active_branch = clean.to_string();
            Ok(Some(parent_snap))
        } else {
            Ok(None)
        }
    }

    /// Save live state to the active branch and switch to `target`, returning its snapshot.
    pub fn switch_branch(
        &mut self,
        target: &str,
        live_snapshot: &WorkspaceSnapshot,
    ) -> Result<WorkspaceSnapshot, String> {
        let clean = target.trim();
        self.sync_active(live_snapshot);
        let idx = self
            .branches
            .iter()
            .position(|b| b.name.eq_ignore_ascii_case(clean))
            .ok_or_else(|| format!("Scenario branch '{clean}' not found"))?;
        let canonical = self.branches[idx].name.clone();
        self.active_branch = canonical;
        Ok(self.branches[idx].snapshot.clone())
    }

    /// Fetch a branch snapshot without switching (returns `live_snapshot` for the active branch).
    pub fn branch_snapshot(
        &self,
        name: &str,
        live_snapshot: &WorkspaceSnapshot,
    ) -> Result<(String, WorkspaceSnapshot), String> {
        let clean = name.trim();
        if clean.eq_ignore_ascii_case(&self.active_branch) {
            return Ok((self.active_branch.clone(), live_snapshot.clone()));
        }
        self.branches
            .iter()
            .find(|b| b.name.eq_ignore_ascii_case(clean))
            .map(|b| (b.name.clone(), b.snapshot.clone()))
            .ok_or_else(|| format!("Scenario branch '{clean}' not found"))
    }

    /// Delete a non-active, non-`main` scenario branch.
    pub fn delete_branch(&mut self, name: &str) -> Result<(), String> {
        let clean = name.trim();
        if clean.eq_ignore_ascii_case("main") {
            return Err("Cannot delete the primary 'main' scenario branch".into());
        }
        if clean.eq_ignore_ascii_case(&self.active_branch) {
            return Err(format!(
                "Cannot delete active branch '{clean}'; switch to another branch first"
            ));
        }
        let before = self.branches.len();
        self.branches
            .retain(|b| !b.name.eq_ignore_ascii_case(clean));
        if self.branches.len() == before {
            return Err(format!("Scenario branch '{clean}' not found"));
        }
        Ok(())
    }

    /// Summarize all branches, reflecting up-to-date live counts for the active branch.
    pub fn list_summaries(&self, live_snapshot: &WorkspaceSnapshot) -> Vec<ScenarioBranchSummary> {
        let mut out = Vec::with_capacity(self.branches.len().max(1));
        let mut saw_active = false;
        for b in &self.branches {
            let is_active = b.name.eq_ignore_ascii_case(&self.active_branch);
            if is_active {
                saw_active = true;
            }
            let s = if is_active { live_snapshot } else { &b.snapshot };
            out.push(ScenarioBranchSummary {
                name: b.name.clone(),
                description: b.description.clone(),
                parent: b.parent.clone(),
                created_unix_ms: b.created_unix_ms,
                is_active,
                horizons: s.horizons.len(),
                faults: s.faults.len(),
                geobodies: s.geobodies.len(),
                polygons: s.polygons.len(),
                structures: s.structures.len(),
                hypotheses: s.hypotheses.len(),
            });
        }
        if !saw_active {
            out.insert(
                0,
                ScenarioBranchSummary {
                    name: self.active_branch.clone(),
                    description: "Primary baseline interpretation".to_string(),
                    parent: None,
                    created_unix_ms: 0,
                    is_active: true,
                    horizons: live_snapshot.horizons.len(),
                    faults: live_snapshot.faults.len(),
                    geobodies: live_snapshot.geobodies.len(),
                    polygons: live_snapshot.polygons.len(),
                    structures: live_snapshot.structures.len(),
                    hypotheses: live_snapshot.hypotheses.len(),
                },
            );
        }
        out
    }
}

/// Merge selected object categories from `source` branch into `target` snapshot.
/// When `kinds` is empty, adopts the entire `source` snapshot (preserving `prev_z_grid` diffs
/// on matched horizons so ΔZ visual diff overlays work immediately after merge!).
pub fn merge_scenario_snapshots(
    target: &WorkspaceSnapshot,
    source: &WorkspaceSnapshot,
    kinds: &[String],
) -> (WorkspaceSnapshot, Vec<String>) {
    let mut merged = target.clone();
    let adopt_all = kinds.is_empty()
        || kinds
            .iter()
            .any(|k| k.eq_ignore_ascii_case("all") || k == "*");
    let wants = |name: &str| -> bool {
        adopt_all
            || kinds
                .iter()
                .any(|k| k.trim().eq_ignore_ascii_case(name))
    };

    let mut adopted = Vec::new();
    if wants("horizons") {
        let prev_by_name: HashMap<String, &seis_interp::Horizon3D> = target
            .horizons
            .iter()
            .map(|h| (h.name.to_ascii_lowercase(), h))
            .collect();
        let mut next_horizons = source.horizons.clone();
        for h in &mut next_horizons {
            if let Some(old) = prev_by_name.get(&h.name.to_ascii_lowercase())
                && old.n_il == h.n_il
                && old.n_xl == h.n_xl
            {
                h.prev_z_grid = Some(old.z_grid.clone());
            }
        }
        merged.horizons = next_horizons;
        adopted.push("horizons".to_string());
    }
    if wants("faults") {
        merged.faults = source.faults.clone();
        adopted.push("faults".to_string());
    }
    if wants("geobodies") {
        merged.geobodies = source.geobodies.clone();
        adopted.push("geobodies".to_string());
    }
    if wants("polygons") {
        merged.polygons = source.polygons.clone();
        adopted.push("polygons".to_string());
    }
    if wants("point_sets") || wants("points") {
        merged.point_sets = source.point_sets.clone();
        adopted.push("point_sets".to_string());
    }
    if wants("structures") {
        merged.structures = source.structures.clone();
        adopted.push("structures".to_string());
    }
    if wants("hypotheses") {
        merged.hypotheses = source.hypotheses.clone();
        adopted.push("hypotheses".to_string());
    }
    if wants("synthesis") || adopt_all {
        merged.synthesis = source.synthesis.clone();
        adopted.push("synthesis".to_string());
    }
    (merged, adopted)
}

fn eval_framework_bounded(
    store: &dyn VolumeStore,
    horizons: &[Horizon3D],
    faults: &[FaultSurface],
    wells: &[WellBore],
) -> StratigraphicFrameworkOracleReport {
    let survey = store.survey();
    let ctx = seis_ops::ExecContext::default();
    let recon = match seis_runtime::read_recon_volume(store, survey, 3_000_000, &ctx) {
        Ok(r) => r,
        Err(_) => {
            return StratigraphicFrameworkOracleReport {
                fault_reports: Vec::new(),
                horizon_reports: Vec::new(),
                cross_fault_correlations: Vec::new(),
                faults_passed: 0,
                faults_total: faults.len(),
                horizons_passed: 0,
                horizons_total: horizons.len(),
                framework_score: 0.0,
                passed: false,
                contradictions: vec!["Failed streaming recon volume for scenario oracle".into()],
                warnings: Vec::new(),
            };
        }
    };
    let (r_il, r_xl, _) = (
        recon.brick.layout.n_il,
        recon.brick.layout.n_xl,
        recon.brick.layout.n_z,
    );
    let horizons_eval: Vec<Horizon3D> = if recon.strides == [1, 1, 1] {
        horizons.to_vec()
    } else {
        horizons
            .iter()
            .map(|h| {
                let mut dh = Horizon3D::new(h.name.clone(), r_il, r_xl, h.color);
                dh.surface_kind = h.surface_kind;
                dh.age_rank = h.age_rank;
                for ri in 0..r_il {
                    let si = (ri * recon.strides[0]).min(h.n_il.saturating_sub(1));
                    for rx in 0..r_xl {
                        let sx = (rx * recon.strides[1]).min(h.n_xl.saturating_sub(1));
                        if let Some(z) = h.get(si, sx) {
                            dh.set(ri, rx, z / recon.strides[2] as f32);
                        }
                    }
                }
                dh
            })
            .collect()
    };
    let faults_eval: Vec<FaultSurface> = if recon.strides == [1, 1, 1] {
        faults.to_vec()
    } else {
        faults
            .iter()
            .map(|f| {
                let mut df = f.clone();
                for stick in &mut df.sticks {
                    for pt in &mut stick.points {
                        pt[0] /= recon.strides[0] as f32;
                        pt[1] /= recon.strides[1] as f32;
                        pt[2] /= recon.strides[2] as f32;
                    }
                }
                df
            })
            .collect()
    };
    verify_stratigraphic_framework_oracle(
        &faults_eval,
        &horizons_eval,
        &recon.brick,
        None,
        None,
        &recon.survey,
        wells,
    )
}

/// Quantitatively compare two geological scenarios using the Stratigraphic Framework Oracle,
/// matched horizon ΔZ statistics, and subsurface object inventories (strictly bounded-memory).
pub fn compare_scenarios(
    store: &dyn VolumeStore,
    wells: &[WellBore],
    name_a: &str,
    snap_a: &WorkspaceSnapshot,
    name_b: &str,
    snap_b: &WorkspaceSnapshot,
) -> ScenarioComparisonReport {
    let survey = store.survey();
    let fw_a = eval_framework_bounded(store, &snap_a.horizons, &snap_a.faults, wells);
    let fw_b = eval_framework_bounded(store, &snap_b.horizons, &snap_b.faults, wells);

    let b_map: HashMap<String, &seis_interp::Horizon3D> = snap_b
        .horizons
        .iter()
        .map(|h| (h.name.to_ascii_lowercase(), h))
        .collect();
    let a_map: HashMap<String, &seis_interp::Horizon3D> = snap_a
        .horizons
        .iter()
        .map(|h| (h.name.to_ascii_lowercase(), h))
        .collect();

    let dz_step = survey.z.step.abs().max(1e-6);
    let mut matched = Vec::new();
    let mut unique_a = Vec::new();
    for ha in &snap_a.horizons {
        let key = ha.name.to_ascii_lowercase();
        if let Some(hb) = b_map.get(&key) {
            let total = (ha.n_il * ha.n_xl).max(1) as f32;
            let cov_a = (ha.pick_count() as f32 / total) * 100.0;
            let cov_b = (hb.pick_count() as f32 / (hb.n_il * hb.n_xl).max(1) as f32) * 100.0;
            let mut n = 0usize;
            let mut sum_abs = 0.0f64;
            let mut sum_sq = 0.0f64;
            let mut max_abs = 0.0f32;
            if ha.n_il == hb.n_il && ha.n_xl == hb.n_xl {
                for (&za, &zb) in ha.z_grid.iter().zip(hb.z_grid.iter()) {
                    if za.is_finite() && zb.is_finite() {
                        let d = (zb - za).abs() * dz_step;
                        sum_abs += d as f64;
                        sum_sq += (d as f64) * (d as f64);
                        max_abs = max_abs.max(d);
                        n += 1;
                    }
                }
            }
            matched.push(ScenarioHorizonDiff {
                horizon_name: ha.name.clone(),
                overlap_cells: n,
                mean_abs_dz_phys: if n > 0 { (sum_abs / n as f64) as f32 } else { 0.0 },
                rms_dz_phys: if n > 0 { (sum_sq / n as f64).sqrt() as f32 } else { 0.0 },
                max_abs_dz_phys: max_abs,
                coverage_a_pct: cov_a,
                coverage_b_pct: cov_b,
            });
        } else {
            unique_a.push(ha.name.clone());
        }
    }
    let unique_b: Vec<String> = snap_b
        .horizons
        .iter()
        .filter(|h| !a_map.contains_key(&h.name.to_ascii_lowercase()))
        .map(|h| h.name.clone())
        .collect();

    let gb_vox_a: usize = snap_a.geobodies.iter().map(|g| g.voxels.len()).sum();
    let gb_vox_b: usize = snap_b.geobodies.iter().map(|g| g.voxels.len()).sum();

    let (recommended, verdict) = if fw_b.contradictions.len() < fw_a.contradictions.len()
        || (fw_b.contradictions.len() == fw_a.contradictions.len()
            && fw_b.framework_score > fw_a.framework_score + 0.015)
    {
        (
            name_b.to_string(),
            format!(
                "'{name_b}' scores higher on Framework Oracle ({:.1}% vs {:.1}%, contradictions {} vs {})",
                fw_b.framework_score * 100.0,
                fw_a.framework_score * 100.0,
                fw_b.contradictions.len(),
                fw_a.contradictions.len()
            ),
        )
    } else if fw_a.contradictions.len() < fw_b.contradictions.len()
        || fw_a.framework_score > fw_b.framework_score + 0.015
    {
        (
            name_a.to_string(),
            format!(
                "'{name_a}' scores higher on Framework Oracle ({:.1}% vs {:.1}%, contradictions {} vs {})",
                fw_a.framework_score * 100.0,
                fw_b.framework_score * 100.0,
                fw_a.contradictions.len(),
                fw_b.contradictions.len()
            ),
        )
    } else {
        (
            name_a.to_string(),
            format!(
                "Both scenarios are statistically tied on Framework Oracle ({:.1}% vs {:.1}%); inspect 2-Up visual diff to select",
                fw_a.framework_score * 100.0,
                fw_b.framework_score * 100.0
            ),
        )
    };

    ScenarioComparisonReport {
        branch_a: name_a.to_string(),
        branch_b: name_b.to_string(),
        framework_a: fw_a,
        framework_b: fw_b,
        horizons_a: snap_a.horizons.len(),
        horizons_b: snap_b.horizons.len(),
        faults_a: snap_a.faults.len(),
        faults_b: snap_b.faults.len(),
        geobodies_a: snap_a.geobodies.len(),
        geobodies_b: snap_b.geobodies.len(),
        geobody_voxels_a: gb_vox_a,
        geobody_voxels_b: gb_vox_b,
        polygons_a: snap_a.polygons.len(),
        polygons_b: snap_b.polygons.len(),
        structures_a: snap_a.structures.len(),
        structures_b: snap_b.structures.len(),
        hypotheses_a: snap_a.hypotheses.len(),
        hypotheses_b: snap_b.hypotheses.len(),
        matched_horizon_diffs: matched,
        unique_horizons_a: unique_a,
        unique_horizons_b: unique_b,
        recommended_branch: recommended,
        verdict,
    }
}

// =================================================================================================
// 3. Exportable Deterministic Interpretation Playbooks
// =================================================================================================

/// Single deterministic replay step inside an [`InterpretationPlaybook`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlaybookStep {
    pub seq: u64,
    pub command_name: String,
    #[serde(default)]
    pub summary: String,
    pub command: serde_json::Value,
}

/// Frozen, survey-portable geophysical interpretation recipe containing saved Pure-Mojo kernels
/// and replayable agent commands / operator runs / DAGs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InterpretationPlaybook {
    pub schema_version: u32,
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub created_unix_ms: u64,
    #[serde(default)]
    pub source_survey: Option<String>,
    #[serde(default)]
    pub mojo_kernels: Vec<SavedMojoKernel>,
    #[serde(default)]
    pub steps: Vec<PlaybookStep>,
}

/// Commands that are pure inspection/UI navigation and should NOT be baked into a workflow playbook.
pub fn is_playbook_replayable_command(cmd_name: &str) -> bool {
    matches!(
        cmd_name,
        "run_operator"
            | "mojo_compile_and_run"
            | "run_operator_dag"
            | "extract_from_volume"
            | "data_health_scan"
            | "retrack_horizon_roi"
            | "refine_geobody_active_contour"
            | "interpret_full_survey"
            | "extract_faults"
            | "detect_channels"
            | "detect_salt_and_dhi"
            | "find_closures"
            | "grid_horizon"
            | "fault_horizon_cutoffs"
            | "build_horizon_rgt"
            | "transform_rgt_domain"
            | "compute_dip_volumes"
            | "compute_sweetness_dag"
            | "compute_attribute"
            | "extract_geobodies"
            | "seed_and_track_horizon"
            | "well_tie_studio"
            | "compute_avo"
            | "classify_terminations"
    )
}

/// Freeze the session's replayable provenance entries + saved Mojo kernels into an
/// [`InterpretationPlaybook`] ready for JSON export and headless batch replay on new surveys.
pub fn export_playbook_from_provenance(
    name: &str,
    description: &str,
    source_survey: Option<&str>,
    provenance: &[ProvenanceEntry],
    saved_mojo_kernels: &[SavedMojoKernel],
    include_mojo_kernels: bool,
) -> InterpretationPlaybook {
    let mut steps = Vec::new();
    for entry in provenance {
        if !is_playbook_replayable_command(&entry.command_name) {
            continue;
        }
        if let Some(ref cmd_val) = entry.command_json {
            steps.push(PlaybookStep {
                seq: entry.seq,
                command_name: entry.command_name.clone(),
                summary: entry.summary.clone(),
                command: cmd_val.clone(),
            });
        }
    }
    InterpretationPlaybook {
        schema_version: 1,
        name: if name.trim().is_empty() {
            "SeisTect Interpretation Playbook".to_string()
        } else {
            name.trim().to_string()
        },
        description: description.trim().to_string(),
        created_unix_ms: now_unix_ms(),
        source_survey: source_survey.map(|s| s.to_string()),
        mojo_kernels: if include_mojo_kernels {
            saved_mojo_kernels.to_vec()
        } else {
            Vec::new()
        },
        steps,
    }
}

pub fn save_playbook_json(path: &Path, playbook: &InterpretationPlaybook) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed creating playbook directory {}: {e}", parent.display()))?;
    }
    let raw = serde_json::to_string_pretty(playbook)
        .map_err(|e| format!("Failed serializing playbook: {e}"))?;
    fs::write(path, raw).map_err(|e| format!("Failed writing playbook {}: {e}", path.display()))
}

pub fn load_playbook_json(path: &Path) -> Result<InterpretationPlaybook, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("Failed reading playbook {}: {e}", path.display()))?;
    serde_json::from_str(&raw)
        .map_err(|e| format!("Invalid playbook JSON {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use seis_core::{RangeStep, SurvInfo, ZDomain, ZRange};
    use seis_interp::{FaultSurface, GeologicalSynthesis, Horizon3D};

    fn test_survey() -> SurvInfo {
        SurvInfo {
            name: "ScenarioTest".into(),
            inline: RangeStep::new(100, 115, 1),
            crossline: RangeStep::new(200, 215, 1),
            z: ZRange::new(0.0, 4.0, 40),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        }
    }

    fn snap_with_z(z_val: f32, n_faults: usize) -> WorkspaceSnapshot {
        let mut h = Horizon3D::new("Top Reservoir", 16, 16, [1.0, 0.8, 0.2, 1.0]);
        for il in 0..16 {
            for xl in 0..16 {
                h.set(il, xl, z_val);
            }
        }
        let faults = (0..n_faults)
            .map(|i| FaultSurface::new(format!("F{i}"), [0.9, 0.2, 0.5, 1.0]))
            .collect();
        WorkspaceSnapshot {
            horizons: vec![h],
            faults,
            point_sets: Vec::new(),
            polygons: Vec::new(),
            geobodies: Vec::new(),
            hypotheses: Vec::new(),
            structures: Vec::new(),
            synthesis: GeologicalSynthesis::default(),
        }
    }

    #[test]
    fn scenario_branch_switch_compare_and_selective_merge() {
        let survey = test_survey();
        let store = seis_io::InMemoryVolume::new(
            survey.clone(),
            seis_core::VolumeBrick::zeros(16, 16, 40),
        );
        let mut store_sc = ScenarioStore::new();
        let mut live = snap_with_z(15.0, 1);

        let switched = store_sc
            .create_branch("alt_deep", "Deeper pick hypothesis", None, &live, true)
            .expect("create branch");
        assert!(switched.is_some());
        assert_eq!(store_sc.active_branch, "alt_deep");

        // Mutate live state on alt_deep
        live = snap_with_z(18.0, 2);

        // Compare main vs alt_deep
        let (na, sa) = store_sc.branch_snapshot("main", &live).unwrap();
        let (nb, sb) = store_sc.branch_snapshot("alt_deep", &live).unwrap();
        let cmp = compare_scenarios(&store, &[], &na, &sa, &nb, &sb);
        assert_eq!(cmp.matched_horizon_diffs.len(), 1);
        // 3 samples * 4 ms/sample = 12 ms
        assert!((cmp.matched_horizon_diffs[0].mean_abs_dz_phys - 12.0).abs() < 1e-3);
        assert_eq!(cmp.faults_a, 1);
        assert_eq!(cmp.faults_b, 2);

        // Switch back to main -> live restores to z=15, 1 fault
        live = store_sc.switch_branch("main", &live).unwrap();
        assert_eq!(live.faults.len(), 1);
        assert!((live.horizons[0].get(8, 8).unwrap() - 15.0).abs() < 1e-4);

        // Selective merge of ONLY horizons from alt_deep into main preserves 1 fault + records prev_z_grid!
        let (_, alt_snap) = store_sc.branch_snapshot("alt_deep", &live).unwrap();
        let (merged, adopted) = merge_scenario_snapshots(&live, &alt_snap, &["horizons".into()]);
        assert_eq!(adopted, vec!["horizons".to_string()]);
        assert_eq!(merged.faults.len(), 1);
        assert!((merged.horizons[0].get(8, 8).unwrap() - 18.0).abs() < 1e-4);
        assert!(merged.horizons[0].prev_z_grid.is_some());
    }

    #[test]
    fn playbook_export_and_json_roundtrip() {
        let prov = vec![
            ProvenanceEntry {
                seq: 1,
                timestamp_unix_ms: 1000,
                turn_id: None,
                actor: "agent".into(),
                command_name: "list_workspace".into(),
                command_json: Some(serde_json::json!({ "cmd": "list_workspace" })),
                affected_objects: vec![],
                summary: "list".into(),
                elapsed_ms: 1.0,
            },
            ProvenanceEntry {
                seq: 2,
                timestamp_unix_ms: 2000,
                turn_id: None,
                actor: "agent".into(),
                command_name: "data_health_scan".into(),
                command_json: Some(serde_json::json!({ "cmd": "data_health_scan", "auto_condition": true })),
                affected_objects: vec![],
                summary: "Health scan".into(),
                elapsed_ms: 120.0,
            },
        ];
        let pb = export_playbook_from_provenance(
            "Test Playbook",
            "Reproducible workflow",
            Some("F3"),
            &prov,
            &[],
            true,
        );
        assert_eq!(pb.steps.len(), 1, "Read-only list_workspace must be filtered out");
        assert_eq!(pb.steps[0].command_name, "data_health_scan");
        let tmp = std::env::temp_dir().join("seistect_test_playbook.json");
        save_playbook_json(&tmp, &pb).unwrap();
        let loaded = load_playbook_json(&tmp).unwrap();
        assert_eq!(loaded.name, "Test Playbook");
        assert_eq!(loaded.steps.len(), 1);
        let _ = fs::remove_file(tmp);
    }
}
