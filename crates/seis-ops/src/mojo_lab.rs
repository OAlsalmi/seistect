//! Agentic Mojo Kernel Lab — toolchain discovery, ergonomic ABI v3 Mojo 1.1+ scaffold
//! generation, native shared-library compilation, and crash-safe isolated subprocess plugin
//! verification (`--verify-plugin`).
//!
//! Designed so autonomous geoscience agents (or power users) can author arbitrary 3D seismic
//! conditioning/attribute kernels (`pointwise`, `stencil3d`, `trace_column`) or 2D fault-aware
//! horizon kernels (`surface2d`) in Pure Mojo, verify them safely in a separate OS process
//! (preventing SIGSEGV/SIGABRT/hangs from ever taking down the workstation), hot-mount them into
//! [`crate::OperatorRegistry`] without clobbering core plugins, and chain them inside tile-fused
//! [`crate::OperatorDag`]s.

use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use seis_core::{
    FaultMask2DView, Grid2D, Grid2DView, Grid2DViewMut, RangeStep, SurvInfo, VolumeBrick, ZDomain,
    ZRange,
};
use serde::{Deserialize, Serialize};

use crate::abi_v3::LoadedPlugin;
use crate::context::{CancelToken, KernelCtx, ProgressReporter, ProgressScope};
use crate::error::OpError;
use crate::kernel::{BrickView, BrickViewMut};
use crate::schema::ParamMap;

// =================================================================================================
// 1. Mojo Toolchain & SDK Discovery (Shared by Desktop Mojo Studio, Headless CLI & MCP Server)
// =================================================================================================

/// Configure `CONDA_PREFIX` and `MODULAR_HOME` on `cmd` when `mojo_bin` lives inside a
/// Pixi/Conda environment (`<env>/bin/mojo` with `<env>/share/max`). Without `MODULAR_HOME`,
/// Mojo 1.1+ cannot locate `std.mojoc` or CompilerRT when launched outside an activated shell.
pub fn configure_mojo_env(cmd: &mut Command, mojo_bin: &Path) {
    if let Some(bin_dir) = mojo_bin.parent()
        && let Some(env_root) = bin_dir.parent()
    {
        let share_max = env_root.join("share/max");
        if share_max.is_dir() {
            cmd.env("CONDA_PREFIX", env_root);
            cmd.env("MODULAR_HOME", share_max);
        }
    }
}

/// Locate the `mojo` CLI on PATH, via `MOJO_CLI`, or in standard Modular / Pixi / Magic /
/// sibling `../flattener/.pixi/envs/default/bin/mojo` environments.
pub fn detect_mojo_cli() -> Option<PathBuf> {
    if Command::new("mojo")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
    {
        return Some(PathBuf::from("mojo"));
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(env_cli) = std::env::var("MOJO_CLI") {
        candidates.push(PathBuf::from(env_cli));
    }
    if let Ok(cwd) = std::env::current_dir()
        && let Some(parent) = cwd.parent()
    {
        candidates.push(parent.join("flattener/.pixi/envs/default/bin/mojo"));
    }
    if let Ok(home) = std::env::var("HOME") {
        candidates.push(PathBuf::from(format!(
            "{home}/Projects/flattener/.pixi/envs/default/bin/mojo"
        )));
        candidates.push(PathBuf::from(format!("{home}/.pixi/bin/mojo")));
        candidates.push(PathBuf::from(format!("{home}/.modular/bin/mojo")));
        candidates.push(PathBuf::from(format!("{home}/.magic/bin/mojo")));
        candidates.push(PathBuf::from(format!("{home}/.local/bin/mojo")));
    }
    for p in candidates {
        if p.exists() {
            let mut cmd = Command::new(&p);
            configure_mojo_env(&mut cmd, &p);
            if cmd.arg("--version").output().is_ok_and(|o| o.status.success()) {
                return Some(p);
            }
        }
    }
    None
}

/// Locate the directory containing `seistect_sdk.mojo` for `-I <sdk_dir>`.
pub fn resolve_mojo_sdk_dir(workspace_root: Option<&Path>) -> Option<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(root) = workspace_root {
        roots.push(root.to_path_buf());
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd.clone());
        let mut cur = cwd.parent();
        for _ in 0..4 {
            if let Some(d) = cur {
                roots.push(d.to_path_buf());
                cur = d.parent();
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..5 {
            if let Some(d) = cur {
                roots.push(d.to_path_buf());
                cur = d.parent();
            }
        }
    }
    for root in roots {
        let mojo_dir = root.join("mojo");
        if mojo_dir.join("seistect_sdk.mojo").is_file() {
            return Some(mojo_dir);
        }
        if root.join("seistect_sdk.mojo").is_file() {
            return Some(root);
        }
    }
    None
}

/// Locate a `seistect-gpui` binary capable of executing `--verify-plugin` in an isolated child
/// OS process (prefers `current_exe()` when already running inside `seistect-gpui`).
pub fn detect_verifier_executable(workspace_root: Option<&Path>) -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe()
        && let Some(stem) = exe.file_stem().and_then(|s| s.to_str())
        && stem.eq_ignore_ascii_case("seistect-gpui")
    {
        return Some(exe);
    }
    let bin_name = if cfg!(windows) {
        "seistect-gpui.exe"
    } else {
        "seistect-gpui"
    };
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(r) = workspace_root {
        roots.push(r.to_path_buf());
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..4 {
            if let Some(d) = cur {
                if d.join(bin_name).is_file() {
                    return Some(d.join(bin_name));
                }
                roots.push(d.to_path_buf());
                cur = d.parent();
            }
        }
    }
    for root in roots {
        for rel in [
            format!("target/release/{bin_name}"),
            format!("target/debug/{bin_name}"),
        ] {
            let cand = root.join(rel);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

// =================================================================================================
// 2. Ergonomic ABI v3 Mojo 1.1+ Kernel Scaffolding
// =================================================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MojoParamScaffold {
    pub key: String,
    #[serde(default)]
    pub label: String,
    /// `"float"` | `"int"` | `"bool"` (default `"float"`).
    #[serde(default = "default_param_type")]
    pub param_type: String,
    #[serde(default)]
    pub default: f64,
    #[serde(default)]
    pub min: Option<f64>,
    #[serde(default = "default_param_max")]
    pub max: Option<f64>,
}

fn default_param_type() -> String {
    "float".into()
}

fn default_param_max() -> Option<f64> {
    Some(100.0)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MojoKernelScaffold {
    /// Operator ID, e.g. `"mojo.agent.custom_notch"`.
    pub operator_id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub description: String,
    /// `"pointwise"` | `"stencil3d"` | `"trace_column"` | `"surface2d"`.
    #[serde(default = "default_exec_kind")]
    pub execution_kind: String,
    /// Halo padding `[il_pad, xl_pad, z_pad]` for `stencil3d` / `trace_column` / `surface2d`.
    #[serde(default)]
    pub halo: [usize; 3],
    /// Up to 4 typed parameters exposed to UI/MCP and passed as `p0..p3: Float32`.
    #[serde(default)]
    pub params: Vec<MojoParamScaffold>,
    /// Output colormap hint (`"SeismicRwb"`, `"Viridis"`, `"Inferno"`, `"Magma"`, `"Plasma"`, `"Grayscale"`).
    #[serde(default)]
    pub colormap: Option<String>,
    /// Whether output is zero-centered symmetric (e.g., seismic amplitude/difference).
    #[serde(default)]
    pub symmetric: Option<bool>,
    /// Optional extra Mojo imports / helper functions inserted above `compute_brick`/`compute_surface`.
    #[serde(default)]
    pub helper_code: String,
}

fn default_exec_kind() -> String {
    "stencil3d".into()
}

/// Sanitize a string for safe file/operator ID usage.
pub fn sanitize_ident(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' || ch == '.' {
            out.push(ch.to_ascii_lowercase());
        } else if ch.is_whitespace() || ch == '/' {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches(|c| c == '.' || c == '_' || c == '-');
    if trimmed.is_empty() {
        "custom_kernel".into()
    } else {
        trimmed.to_string()
    }
}

/// Returns `true` when `source` already implements the full ABI v3 module contract directly.
pub fn is_full_abi_v3_mojo_source(source: &str) -> bool {
    source.contains("seis_plugin_abi_version")
        && source.contains("seis_plugin_manifest_json")
        && source.contains("seis_op_execute")
}

/// Wrap an ergonomic Mojo kernel body (`compute_brick(...)` or `compute_surface(...)`) into a
/// complete, zero-warning Mojo 1.1+ ABI v3 shared-library module importing `seistect_sdk`.
pub fn generate_abi_v3_mojo_source(
    scaffold: &MojoKernelScaffold,
    body_code: &str,
) -> Result<String, String> {
    let op_id = if scaffold.operator_id.trim().is_empty() {
        "mojo.agent.custom_kernel".to_string()
    } else {
        sanitize_ident(&scaffold.operator_id)
    };
    let display_name = if scaffold.name.trim().is_empty() {
        op_id.clone()
    } else {
        scaffold.name.trim().to_string()
    };
    let description = if scaffold.description.trim().is_empty() {
        format!("Agent-authored Pure-Mojo ABI v3 kernel ({op_id})")
    } else {
        scaffold.description.trim().to_string()
    };

    let kind_lc = scaffold.execution_kind.trim().to_ascii_lowercase();
    let is_surface = matches!(kind_lc.as_str(), "surface2d" | "grid2d" | "horizon2d");
    let execution_json = match kind_lc.as_str() {
        "pointwise" => serde_json::json!({ "kind": "pointwise" }),
        "trace_column" | "tracecolumn" | "column" => serde_json::json!({
            "kind": "trace_column",
            "il_pad": scaffold.halo[0],
            "xl_pad": scaffold.halo[1]
        }),
        "surface2d" | "grid2d" | "horizon2d" => serde_json::json!({ "kind": "surface2d" }),
        _ => serde_json::json!({
            "kind": "stencil3d",
            "il_pad": scaffold.halo[0],
            "xl_pad": scaffold.halo[1],
            "z_pad": scaffold.halo[2]
        }),
    };

    let colormap = match scaffold
        .colormap
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("arstandard" | "ar_standard") => "ArStandard",
        Some("petrelrwb" | "petrel_rwb") => "PetrelRwb",
        Some("seismicrwb" | "seismic_rwb" | "rwb") => "SeismicRwb",
        Some("seismicbwr" | "seismic_bwr" | "bwr") => "SeismicBwr",
        Some("grayscale" | "gray" | "grey") => "Grayscale",
        Some("spectrum") => "Spectrum",
        Some("viridis") => "Viridis",
        Some("turbo" | "inferno" | "magma" | "plasma" | "hot") => "Turbo",
        Some("coherence") => "Coherence",
        Some("terrain") => "Terrain",
        Some("roma") => "Roma",
        Some("petrelstructure" | "petrel_structure") => "PetrelStructure",
        Some("opendtect") => "OpendTect",
        Some("batlow") => "Batlow",
        _ => {
            if is_surface {
                "Viridis"
            } else {
                "SeismicRwb"
            }
        }
    };
    let symmetric = scaffold.symmetric.unwrap_or(!is_surface);

    let mut params_json = Vec::new();
    let mut param_extract_lines = Vec::new();
    for idx in 0..4 {
        if let Some(p) = scaffold.params.get(idx) {
            let ptype = p.param_type.trim().to_ascii_lowercase();
            let label = if p.label.trim().is_empty() {
                p.key.clone()
            } else {
                p.label.clone()
            };
            match ptype.as_str() {
                "int" | "integer" => {
                    let def_i = p.default.round() as i64;
                    let min_i = p.min.unwrap_or(0.0).round() as i64;
                    let max_i = p.max.unwrap_or(256.0).round() as i64;
                    params_json.push(serde_json::json!({
                        "key": p.key,
                        "label": label,
                        "type": "int",
                        "default": def_i,
                        "min": min_i,
                        "max": max_i,
                    }));
                    param_extract_lines.push(format!(
                        "    var p{idx}: Float32 = Float32(param_int(params_addr, n_params, {idx}, {def_i}))"
                    ));
                }
                "bool" | "boolean" => {
                    let def_b = p.default != 0.0;
                    params_json.push(serde_json::json!({
                        "key": p.key,
                        "label": label,
                        "type": "bool",
                        "default": def_b,
                    }));
                    let b_lit = if def_b { "True" } else { "False" };
                    param_extract_lines.push(format!(
                        "    var p{idx}: Float32 = Float32(1.0) if param_bool(params_addr, n_params, {idx}, {b_lit}) else Float32(0.0)"
                    ));
                }
                _ => {
                    let min_f = p.min.unwrap_or(-1e6);
                    let max_f = p.max.unwrap_or(1e6);
                    params_json.push(serde_json::json!({
                        "key": p.key,
                        "label": label,
                        "type": "float",
                        "default": p.default,
                        "min": min_f,
                        "max": max_f,
                    }));
                    param_extract_lines.push(format!(
                        "    var p{idx}: Float32 = param_f32(params_addr, n_params, {idx}, Float32({:.8}))",
                        p.default
                    ));
                }
            }
        } else {
            param_extract_lines.push(format!("    var p{idx}: Float32 = Float32(0.0)"));
        }
    }

    let manifest_val = if is_surface {
        serde_json::json!([{
            "id": op_id,
            "name": display_name,
            "category": "surface",
            "description": description,
            "backend": "mojo_cpu",
            "execution": execution_json,
            "inputs": [
                { "key": "horizon", "label": "Horizon Grid", "kind": "grid2d" },
                { "key": "fault_mask", "label": "Fault Barriers", "kind": "mask2d", "optional": true }
            ],
            "outputs": [
                { "key": "out", "label": display_name, "kind": "grid2d" }
            ],
            "params": params_json,
            "aliases": [op_id]
        }])
    } else {
        serde_json::json!([{
            "id": op_id,
            "name": display_name,
            "category": "custom",
            "description": description,
            "backend": "mojo_cpu",
            "execution": execution_json,
            "inputs": [
                { "key": "seismic", "label": "Seismic", "kind": "volume3d" }
            ],
            "outputs": [
                {
                    "key": "out",
                    "label": display_name,
                    "kind": "volume3d",
                    "default_colormap": colormap,
                    "symmetric": symmetric
                }
            ],
            "params": params_json,
            "aliases": [op_id]
        }])
    };
    let manifest_str = serde_json::to_string_pretty(&manifest_val)
        .map_err(|e| format!("Failed to serialize Mojo manifest JSON: {e}"))?;
    if manifest_str.contains("\"\"\"") {
        return Err("Manifest JSON cannot contain triple quotes".into());
    }

    let helper_section = if scaffold.helper_code.trim().is_empty() {
        String::new()
    } else {
        format!("\n{}\n", scaffold.helper_code.trim())
    };
    let body_trimmed = body_code.trim();
    if is_surface && !body_trimmed.contains("def compute_surface") {
        return Err(
            "Surface2D quick scaffold requires `def compute_surface(grid_in: CTensorView, mask: CTensorView, grid_out: CTensorViewMut, p0: Float32, p1: Float32, p2: Float32, p3: Float32, ctx_addr: Int) -> Int32:`".into(),
        );
    }
    if !is_surface && !body_trimmed.contains("def compute_brick") {
        return Err(
            "3D quick scaffold requires `def compute_brick(inp: CTensorView, out_v: CTensorViewMut, p0: Float32, p1: Float32, p2: Float32, p3: Float32, ctx_addr: Int) -> Int32:` (note: in Mojo 1.1+ `out` is a reserved keyword, so use `out_v`)".into(),
        );
    }

    let exec_dispatch = if is_surface {
        format!(
            r#"    var grid_in = ins[unsafe_offset=0]
    var grid_out = outs[unsafe_offset=0]
    if grid_in.kind != TENSOR_GRID_2D or grid_out.kind != TENSOR_GRID_2D:
        return SEIS_ERR_INVALID
    var mask = CTensorView(TENSOR_MASK_2D_U8, 0, 0, 0, 0, 0, 0, 0, Float32(1.0), Float32(1.0), Float32(1.0))
    if n_in >= 2 and ins[unsafe_offset=1].kind == TENSOR_MASK_2D_U8:
        mask = ins[unsafe_offset=1]
{}
    return compute_surface(grid_in, mask, grid_out, p0, p1, p2, p3, ctx_addr)"#,
            param_extract_lines.join("\n")
        )
    } else {
        format!(
            r#"    var inp = ins[unsafe_offset=0]
    var out_v = outs[unsafe_offset=0]
    if inp.kind != TENSOR_VOLUME_3D or out_v.kind != TENSOR_VOLUME_3D:
        return SEIS_ERR_INVALID
{}
    return compute_brick(inp, out_v, p0, p1, p2, p3, ctx_addr)"#,
            param_extract_lines.join("\n")
        )
    };

    Ok(format!(
        r#"# Auto-generated SeisTect Agent Mojo ABI v3 Plugin ({op_id})
from max.algorithm import parallelize
from std.math import cos, exp, isnan, log, sin, sqrt
from std.memory import Pointer

from seistect_sdk import (
    CExecContext,
    CParamValue,
    CSurveyInfo,
    CTensorView,
    CTensorViewMut,
    F32ConstPtr,
    F32Ptr,
    F64Ptr,
    I32Ptr,
    LOG_INFO,
    LOG_WARN,
    SEIS_ERR_CANCELLED,
    SEIS_ERR_INVALID,
    SEIS_ERR_RUNTIME,
    SEIS_OK,
    SEIS_PLUGIN_ABI_V3,
    TENSOR_GRID_2D,
    TENSOR_MASK_2D_U8,
    TENSOR_VOLUME_3D,
    U8ConstPtr,
    c_alloc_f32,
    c_alloc_f64,
    c_free_addr,
    ensure_mojo_runtime,
    is_cancelled,
    log_message,
    param_bool,
    param_f32,
    param_int,
    report_progress,
)

comptime MANIFEST_JSON: StaticString = """{manifest_str}"""
{helper_section}
{body_trimmed}


@export
def seis_plugin_abi_version() abi("C") -> UInt32:
    return SEIS_PLUGIN_ABI_V3


@export
def seis_plugin_manifest_json(out_len_addr: Int) abi("C") -> Int:
    if out_len_addr != 0:
        Pointer[Int, MutAnyOrigin](unsafe_from_address=out_len_addr)[] = (
            MANIFEST_JSON.byte_length()
        )
    return Int(MANIFEST_JSON.unsafe_ptr())


@export
def seis_op_execute(
    op_idx: Int,
    handle_addr: Int,
    inputs_addr: Int,
    n_in: Int,
    outputs_addr: Int,
    n_out: Int,
    params_addr: Int,
    n_params: Int,
    ctx_addr: Int,
) abi("C") -> Int32:
    ensure_mojo_runtime()
    if op_idx != 0 or inputs_addr == 0 or outputs_addr == 0 or n_in < 1 or n_out < 1:
        return SEIS_ERR_INVALID
    var ins = Pointer[CTensorView, ImmutAnyOrigin](unsafe_from_address=inputs_addr)
    var outs = Pointer[CTensorViewMut, ImmutAnyOrigin](unsafe_from_address=outputs_addr)
{exec_dispatch}
"#
    ))
}

// =================================================================================================
// 3. Compilation
// =================================================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MojoCompileResult {
    pub source_path: PathBuf,
    pub so_path: PathBuf,
    pub compile_ms: f32,
    pub mojo_cli: PathBuf,
    pub warnings: String,
}

/// Write `mojo_source` to `source_path` and compile it via `mojo build --emit shared-lib`
/// into `so_path` with `-I <sdk_dir>`.
pub fn compile_mojo_plugin(
    mojo_source: &str,
    source_path: &Path,
    so_path: &Path,
    workspace_root: Option<&Path>,
) -> Result<MojoCompileResult, String> {
    let mojo_bin = detect_mojo_cli().ok_or_else(|| {
        "Mojo CLI (`mojo`) not found on PATH, MOJO_CLI, or sibling Pixi/Modular environments."
            .to_string()
    })?;
    let sdk_dir = resolve_mojo_sdk_dir(workspace_root).ok_or_else(|| {
        "Could not locate `mojo/seistect_sdk.mojo` include directory.".to_string()
    })?;

    if let Some(parent) = source_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create Mojo source dir {}: {e}", parent.display()))?;
    }
    if let Some(parent) = so_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create Mojo output dir {}: {e}", parent.display()))?;
    }
    fs::write(source_path, mojo_source)
        .map_err(|e| format!("Failed to write {}: {e}", source_path.display()))?;

    let t0 = Instant::now();
    let mut cmd = Command::new(&mojo_bin);
    configure_mojo_env(&mut cmd, &mojo_bin);
    cmd.args(["build", "--emit", "shared-lib"])
        .arg("-I")
        .arg(&sdk_dir);
    if let Some(src_dir) = source_path.parent()
        && src_dir != sdk_dir.as_path()
    {
        cmd.arg("-I").arg(src_dir);
    }
    cmd.arg(source_path).arg("-o").arg(so_path);

    let out = cmd
        .output()
        .map_err(|e| format!("Failed to invoke mojo CLI ({}): {e}", mojo_bin.display()))?;
    let compile_ms = t0.elapsed().as_secs_f32() * 1000.0;
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();

    if !out.status.success() {
        return Err(format!(
            "mojo build failed (exit {:?}, {:.0} ms):\n{}{}",
            out.status.code(),
            compile_ms,
            stderr,
            if stdout.is_empty() {
                String::new()
            } else {
                format!("\n{stdout}")
            }
        ));
    }

    Ok(MojoCompileResult {
        source_path: source_path.to_path_buf(),
        so_path: so_path.to_path_buf(),
        compile_ms,
        mojo_cli: mojo_bin,
        warnings: stderr,
    })
}

// =================================================================================================
// 4. Crash-Safe Isolated Subprocess Plugin Verifier (`--verify-plugin`)
// =================================================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OperatorSmokeResult {
    pub operator_id: String,
    pub kind: String,
    pub n_elements: usize,
    pub non_finite_count: usize,
    pub min: f32,
    pub max: f32,
    pub mean: f32,
    pub std: f32,
    pub nonzero_frac: f32,
    pub mvox_per_sec: f32,
    pub cancel_honored: bool,
    pub passed: bool,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PluginVerifyReport {
    pub ok: bool,
    pub sandbox_mode: String,
    pub abi_version: u32,
    pub plugin_label: String,
    pub elapsed_ms: f32,
    pub crashed_signal: Option<String>,
    pub timed_out: bool,
    pub error: Option<String>,
    pub operators: Vec<OperatorSmokeResult>,
}

/// Write a tiny binary sample brick (`[u32 n_il, u32 n_xl, u32 n_z, f32 d_il, f32 d_xl, f32 dz]`
/// followed by little-endian `f32` samples) for isolated subprocess plugin verification.
pub fn write_sample_brick_file(
    path: &Path,
    brick: &VolumeBrick,
    spacing: [f32; 3],
) -> Result<(), String> {
    let mut f = fs::File::create(path)
        .map_err(|e| format!("Failed to create sample brick {}: {e}", path.display()))?;
    for v in [
        brick.layout.n_il as u32,
        brick.layout.n_xl as u32,
        brick.layout.n_z as u32,
    ] {
        f.write_all(&v.to_le_bytes())
            .map_err(|e| format!("Write header failed: {e}"))?;
    }
    for s in spacing {
        f.write_all(&s.to_le_bytes())
            .map_err(|e| format!("Write spacing failed: {e}"))?;
    }
    let mut bytes = Vec::with_capacity(brick.data.len() * 4);
    for &x in &brick.data {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    f.write_all(&bytes)
        .map_err(|e| format!("Write brick data failed: {e}"))?;
    Ok(())
}

/// Read back a sample brick serialized by [`write_sample_brick_file`].
pub fn read_sample_brick_file(path: &Path) -> Result<(VolumeBrick, [f32; 3]), String> {
    let bytes = fs::read(path)
        .map_err(|e| format!("Failed to read sample brick {}: {e}", path.display()))?;
    if bytes.len() < 24 {
        return Err("Sample brick file truncated (<24 bytes)".into());
    }
    let u32_at = |off: usize| -> u32 {
        u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
    };
    let f32_at = |off: usize| -> f32 {
        f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
    };
    let n_il = u32_at(0) as usize;
    let n_xl = u32_at(4) as usize;
    let n_z = u32_at(8) as usize;
    let spacing = [f32_at(12), f32_at(16), f32_at(20)];
    let expected_count = n_il
        .checked_mul(n_xl)
        .and_then(|v| v.checked_mul(n_z))
        .ok_or_else(|| "Sample brick dimensions overflow".to_string())?;
    let expected_bytes = 24 + expected_count * 4;
    if bytes.len() < expected_bytes {
        return Err(format!(
            "Sample brick truncated: got {} bytes, expected {}",
            bytes.len(),
            expected_bytes
        ));
    }
    let mut brick = VolumeBrick::zeros(n_il, n_xl, n_z);
    for (idx, chunk) in bytes[24..expected_bytes].chunks_exact(4).enumerate() {
        brick.data[idx] = f32::from_le_bytes(chunk.try_into().unwrap());
    }
    Ok((brick, spacing))
}

fn summarize_values(vals: &[f32], allow_nan: bool) -> (usize, f32, f32, f32, f32, f32) {
    let mut non_finite = 0usize;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut sum = 0.0f64;
    let mut sum2 = 0.0f64;
    let mut finite_n = 0usize;
    let mut nonzero = 0usize;
    for &v in vals {
        if v.is_finite() {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
            sum += v as f64;
            sum2 += (v as f64) * (v as f64);
            finite_n += 1;
            if v.abs() > 1e-12 {
                nonzero += 1;
            }
        } else if !(allow_nan && v.is_nan()) {
            non_finite += 1;
        }
    }
    if finite_n == 0 {
        return (non_finite, 0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let mean = (sum / finite_n as f64) as f32;
    let var = ((sum2 / finite_n as f64) - (mean as f64) * (mean as f64)).max(0.0);
    let std = var.sqrt() as f32;
    let nonzero_frac = nonzero as f32 / finite_n as f32;
    (non_finite, min_v, max_v, mean, std, nonzero_frac)
}

/// Load a compiled plugin `.so` inside the *current* process and smoke-test every exported
/// `BrickKernel` and `GridKernel2D` on `sample_brick` (checking finiteness, speed, and
/// pre-cancelled `CancelToken` handling). Prefer [`verify_plugin_in_subprocess`] from the
/// main workstation process so a buggy Mojo pointer can never crash the UI.
pub fn verify_plugin_in_process(
    so_path: &Path,
    sample_brick: &VolumeBrick,
    spacing: [f32; 3],
) -> PluginVerifyReport {
    let t0 = Instant::now();
    let bundle = match LoadedPlugin::load(so_path) {
        Ok(b) => b,
        Err(e) => {
            return PluginVerifyReport {
                ok: false,
                sandbox_mode: "in_process".into(),
                abi_version: 0,
                plugin_label: so_path.display().to_string(),
                elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
                crashed_signal: None,
                timed_out: false,
                error: Some(format!("Plugin load failed: {e}")),
                operators: Vec::new(),
            };
        }
    };

    let abi_version = bundle.plugin.abi_version;
    let plugin_label = bundle.plugin.label.clone();
    let (s_il, s_xl, s_z) = (
        sample_brick.layout.n_il,
        sample_brick.layout.n_xl,
        sample_brick.layout.n_z,
    );
    let survey = SurvInfo {
        name: "MojoVerifySample".into(),
        inline: RangeStep::new(100, 100 + s_il.saturating_sub(1) as i32, 1),
        crossline: RangeStep::new(200, 200 + s_xl.saturating_sub(1) as i32, 1),
        z: ZRange::new(0.0, spacing[2].max(1e-3), s_z),
        z_domain: ZDomain::TimeMs,
        origin_xy: [0.0, 0.0],
        inline_bin_size: spacing[1].max(1e-3),
        crossline_bin_size: spacing[0].max(1e-3),
        azimuth_deg: 0.0,
    };

    let mut operators = Vec::new();
    let mut all_ok = true;

    for bk in &bundle.brick_kernels {
        let desc = bk.descriptor();
        let op_id = desc.id.0.clone();
        let params = match ParamMap::default().resolve_against(&desc.params) {
            Ok(p) => p,
            Err(e) => {
                all_ok = false;
                operators.push(OperatorSmokeResult {
                    operator_id: op_id,
                    kind: "brick3d".into(),
                    n_elements: 0,
                    non_finite_count: 0,
                    min: 0.0,
                    max: 0.0,
                    mean: 0.0,
                    std: 0.0,
                    nonzero_frac: 0.0,
                    mvox_per_sec: 0.0,
                    cancel_honored: false,
                    passed: false,
                    error: Some(format!("Param resolve error: {e}")),
                });
                continue;
            }
        };
        let prepared = match bk.prepare_erased(&params, &survey) {
            Ok(p) => p,
            Err(e) => {
                all_ok = false;
                operators.push(OperatorSmokeResult {
                    operator_id: op_id,
                    kind: "brick3d".into(),
                    n_elements: 0,
                    non_finite_count: 0,
                    min: 0.0,
                    max: 0.0,
                    mean: 0.0,
                    std: 0.0,
                    nonzero_frac: 0.0,
                    mvox_per_sec: 0.0,
                    cancel_honored: false,
                    passed: false,
                    error: Some(format!("prepare() failed: {e}")),
                });
                continue;
            }
        };

        let n_in = desc.inputs.len().max(1);
        let n_out = desc.outputs.len().max(1);
        let in_views: Vec<BrickView<'_>> = (0..n_in)
            .map(|_| BrickView::from_brick(sample_brick))
            .collect();
        let mut out_bricks: Vec<VolumeBrick> = (0..n_out)
            .map(|_| VolumeBrick::zeros(s_il, s_xl, s_z))
            .collect();
        let mut out_views: Vec<BrickViewMut<'_>> =
            out_bricks.iter_mut().map(BrickViewMut::from_brick).collect();

        let cancel = CancelToken::new();
        let scope = ProgressScope::root(ProgressReporter::default(), "verify");
        let kctx = KernelCtx {
            cancel: &cancel,
            progress: &scope,
            spacing,
        };
        let tk = Instant::now();
        let exec_res = bk.eval_tile_erased(prepared.as_ref(), &in_views, &mut out_views, &kctx);
        let dt_s = tk.elapsed().as_secs_f32().max(1e-6);
        drop(out_views);

        // Pre-cancelled smoke check (advisory — we report whether cancel was honored).
        let pre_cancel = CancelToken::new();
        pre_cancel.cancel();
        let mut cancel_outs: Vec<VolumeBrick> = (0..n_out)
            .map(|_| VolumeBrick::zeros(s_il, s_xl, s_z))
            .collect();
        let mut cancel_views: Vec<BrickViewMut<'_>> = cancel_outs
            .iter_mut()
            .map(BrickViewMut::from_brick)
            .collect();
        let kctx_cancel = KernelCtx {
            cancel: &pre_cancel,
            progress: &scope,
            spacing,
        };
        let cancel_honored = matches!(
            bk.eval_tile_erased(prepared.as_ref(), &in_views, &mut cancel_views, &kctx_cancel),
            Err(OpError::Cancelled)
        );
        drop(cancel_views);

        match exec_res {
            Ok(()) => {
                let primary = &out_bricks[0].data;
                let (non_finite, min_v, max_v, mean, std, nonzero_frac) =
                    summarize_values(primary, false);
                let mvox = (primary.len() as f32 / 1_000_000.0) / dt_s;
                let passed = non_finite == 0;
                if !passed {
                    all_ok = false;
                }
                operators.push(OperatorSmokeResult {
                    operator_id: op_id,
                    kind: "brick3d".into(),
                    n_elements: primary.len(),
                    non_finite_count: non_finite,
                    min: min_v,
                    max: max_v,
                    mean,
                    std,
                    nonzero_frac,
                    mvox_per_sec: mvox,
                    cancel_honored,
                    passed,
                    error: if passed {
                        None
                    } else {
                        Some(format!(
                            "Output contained {non_finite} non-finite (NaN/Inf) voxels"
                        ))
                    },
                });
            }
            Err(e) => {
                all_ok = false;
                operators.push(OperatorSmokeResult {
                    operator_id: op_id,
                    kind: "brick3d".into(),
                    n_elements: sample_brick.data.len(),
                    non_finite_count: 0,
                    min: 0.0,
                    max: 0.0,
                    mean: 0.0,
                    std: 0.0,
                    nonzero_frac: 0.0,
                    mvox_per_sec: 0.0,
                    cancel_honored,
                    passed: false,
                    error: Some(format!("eval_tile failed: {e}")),
                });
            }
        }
    }

    for gk in &bundle.grid_kernels {
        let desc = gk.descriptor();
        let op_id = desc.id.0.clone();
        let params = match ParamMap::default().resolve_against(&desc.params) {
            Ok(p) => p,
            Err(e) => {
                all_ok = false;
                operators.push(OperatorSmokeResult {
                    operator_id: op_id,
                    kind: "grid2d".into(),
                    n_elements: 0,
                    non_finite_count: 0,
                    min: 0.0,
                    max: 0.0,
                    mean: 0.0,
                    std: 0.0,
                    nonzero_frac: 0.0,
                    mvox_per_sec: 0.0,
                    cancel_honored: false,
                    passed: false,
                    error: Some(format!("Param resolve error: {e}")),
                });
                continue;
            }
        };
        let n_il = s_il.max(4);
        let n_xl = s_xl.max(4);
        let mut g_in = Grid2D::filled(n_il, n_xl, f32::NAN);
        for i in 0..n_il {
            for x in 0..n_xl {
                let z = (s_z as f32 * 0.5)
                    + (i as f32 * 0.15)
                    + ((x as f32 * 0.25).sin() * 2.0);
                g_in.set(i, x, z);
            }
        }
        let mut g_out = Grid2D::filled(n_il, n_xl, f32::NAN);
        let mask_data = vec![0u8; n_il * n_xl];
        let mask_view = FaultMask2DView::new(n_il, n_xl, &mask_data);
        let in_views = [Grid2DView::new(n_il, n_xl, &g_in.values)];
        let mut out_views = [Grid2DViewMut::new(n_il, n_xl, &mut g_out.values)];
        let cancel = CancelToken::new();
        let scope = ProgressScope::root(ProgressReporter::default(), "verify_grid");
        let kctx = KernelCtx {
            cancel: &cancel,
            progress: &scope,
            spacing,
        };
        let tk = Instant::now();
        let exec_res = gk
            .prepare_erased(&params, &survey)
            .and_then(|prep| {
                gk.eval_grid_erased(
                    prep.as_ref(),
                    &in_views,
                    Some(mask_view),
                    &mut out_views,
                    &kctx,
                )
            });
        let dt_s = tk.elapsed().as_secs_f32().max(1e-6);
        drop(out_views);

        match exec_res {
            Ok(()) => {
                let (non_finite, min_v, max_v, mean, std, nonzero_frac) =
                    summarize_values(&g_out.values, true);
                let finite_count = g_out.values.iter().filter(|v| v.is_finite()).count();
                let passed = non_finite == 0 && finite_count > 0;
                if !passed {
                    all_ok = false;
                }
                operators.push(OperatorSmokeResult {
                    operator_id: op_id,
                    kind: "grid2d".into(),
                    n_elements: g_out.values.len(),
                    non_finite_count: non_finite,
                    min: min_v,
                    max: max_v,
                    mean,
                    std,
                    nonzero_frac,
                    mvox_per_sec: (g_out.values.len() as f32 / 1_000_000.0) / dt_s,
                    cancel_honored: true,
                    passed,
                    error: if passed {
                        None
                    } else {
                        Some("Grid2D output had Inf values or zero finite cells".into())
                    },
                });
            }
            Err(e) => {
                all_ok = false;
                operators.push(OperatorSmokeResult {
                    operator_id: op_id,
                    kind: "grid2d".into(),
                    n_elements: g_out.values.len(),
                    non_finite_count: 0,
                    min: 0.0,
                    max: 0.0,
                    mean: 0.0,
                    std: 0.0,
                    nonzero_frac: 0.0,
                    mvox_per_sec: 0.0,
                    cancel_honored: false,
                    passed: false,
                    error: Some(format!("eval_grid failed: {e}")),
                });
            }
        }
    }

    for gop in &bundle.global_ops {
        operators.push(OperatorSmokeResult {
            operator_id: gop.descriptor.id.0.clone(),
            kind: "global_volume".into(),
            n_elements: 0,
            non_finite_count: 0,
            min: 0.0,
            max: 0.0,
            mean: 0.0,
            std: 0.0,
            nonzero_frac: 0.0,
            mvox_per_sec: 0.0,
            cancel_honored: true,
            passed: true,
            error: None,
        });
    }

    if operators.is_empty() {
        all_ok = false;
    }

    PluginVerifyReport {
        ok: all_ok,
        sandbox_mode: "in_process".into(),
        abi_version,
        plugin_label,
        elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
        crashed_signal: None,
        timed_out: false,
        error: if operators.is_empty() {
            Some("Plugin exported 0 operators".into())
        } else if !all_ok {
            Some("One or more plugin operators failed smoke verification".into())
        } else {
            None
        },
        operators,
    }
}

/// Crash-safe isolated OS subprocess verification of a compiled native plugin `.so`.
///
/// Spawns `<verifier_exe> --verify-plugin <so_path> --sample-brick <tmp>` with a hard timeout
/// so any SIGSEGV, SIGBUS, SIGABRT, or infinite loop in freshly authored Mojo code is caught
/// cleanly without crashing the host workstation or MCP server.
pub fn verify_plugin_in_subprocess(
    verifier_exe: &Path,
    so_path: &Path,
    sample_brick: &VolumeBrick,
    spacing: [f32; 3],
    timeout_secs: u64,
) -> PluginVerifyReport {
    let t0 = Instant::now();
    let sample_path = std::env::temp_dir().join(format!(
        "seistect_verify_sample_{}_{}.bin",
        std::process::id(),
        t0.elapsed().as_nanos()
    ));
    if let Err(e) = write_sample_brick_file(&sample_path, sample_brick, spacing) {
        return PluginVerifyReport {
            ok: false,
            sandbox_mode: "subprocess".into(),
            abi_version: 0,
            plugin_label: so_path.display().to_string(),
            elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
            crashed_signal: None,
            timed_out: false,
            error: Some(e),
            operators: Vec::new(),
        };
    }

    let mut child = match Command::new(verifier_exe)
        .arg("--verify-plugin")
        .arg(so_path)
        .arg("--sample-brick")
        .arg(&sample_path)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            let _ = fs::remove_file(&sample_path);
            return PluginVerifyReport {
                ok: false,
                sandbox_mode: "subprocess".into(),
                abi_version: 0,
                plugin_label: so_path.display().to_string(),
                elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
                crashed_signal: None,
                timed_out: false,
                error: Some(format!(
                    "Failed to spawn verifier subprocess {}: {e}",
                    verifier_exe.display()
                )),
                operators: Vec::new(),
            };
        }
    };

    let deadline = Instant::now() + Duration::from_secs(timeout_secs.max(2));
    let mut timed_out = false;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    let _ = child.kill();
                    break;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(_) => break,
        }
    }

    let output = child.wait_with_output();
    let _ = fs::remove_file(&sample_path);
    let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;

    if timed_out {
        return PluginVerifyReport {
            ok: false,
            sandbox_mode: "subprocess".into(),
            abi_version: 0,
            plugin_label: so_path.display().to_string(),
            elapsed_ms,
            crashed_signal: None,
            timed_out: true,
            error: Some(format!(
                "Plugin verifier timed out after {timeout_secs}s (possible infinite loop in kernel)"
            )),
            operators: Vec::new(),
        };
    }

    let out = match output {
        Ok(o) => o,
        Err(e) => {
            return PluginVerifyReport {
                ok: false,
                sandbox_mode: "subprocess".into(),
                abi_version: 0,
                plugin_label: so_path.display().to_string(),
                elapsed_ms,
                crashed_signal: None,
                timed_out: false,
                error: Some(format!("Failed to collect verifier output: {e}")),
                operators: Vec::new(),
            };
        }
    };

    #[cfg(unix)]
    let crashed_signal = {
        use std::os::unix::process::ExitStatusExt;
        out.status.signal().map(|sig| {
            let name = match sig {
                4 => "SIGILL",
                6 => "SIGABRT",
                7 => "SIGBUS",
                8 => "SIGFPE",
                11 => "SIGSEGV",
                _ => "SIGNAL",
            };
            format!("{name} (signal {sig})")
        })
    };
    #[cfg(not(unix))]
    let crashed_signal: Option<String> = None;

    if let Some(sig) = crashed_signal {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return PluginVerifyReport {
            ok: false,
            sandbox_mode: "subprocess".into(),
            abi_version: 0,
            plugin_label: so_path.display().to_string(),
            elapsed_ms,
            crashed_signal: Some(sig.clone()),
            timed_out: false,
            error: Some(format!(
                "Plugin crashed safely inside isolated verifier subprocess with {sig}. Workstation stayed alive!{}",
                if stderr.is_empty() {
                    String::new()
                } else {
                    format!(" stderr: {stderr}")
                }
            )),
            operators: Vec::new(),
        };
    }

    let stdout_str = String::from_utf8_lossy(&out.stdout);
    // Find JSON object line emitted by `--verify-plugin`.
    if let Ok(mut report) = serde_json::from_str::<PluginVerifyReport>(stdout_str.trim()) {
        report.sandbox_mode = "subprocess".into();
        report.elapsed_ms = elapsed_ms;
        return report;
    }
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
    PluginVerifyReport {
        ok: false,
        sandbox_mode: "subprocess".into(),
        abi_version: 0,
        plugin_label: so_path.display().to_string(),
        elapsed_ms,
        crashed_signal: None,
        timed_out: false,
        error: Some(format!(
            "Verifier subprocess exited ({:?}) without valid JSON report. stdout='{}' stderr='{}'",
            out.status.code(),
            stdout_str.trim(),
            stderr
        )),
        operators: Vec::new(),
    }
}

/// CLI entrypoint invoked by `seistect-gpui --verify-plugin <so_path> [--sample-brick <file>]`
/// BEFORE Wayland/X11/GPU initialization. Prints JSON [`PluginVerifyReport`] to stdout and
/// returns exit code `0` on pass, `1` on failure.
pub fn run_verify_plugin_cli(args: &[String]) -> i32 {
    let mut so_path: Option<PathBuf> = None;
    let mut sample_path: Option<PathBuf> = None;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--verify-plugin" if i + 1 < args.len() => {
                so_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--sample-brick" if i + 1 < args.len() => {
                sample_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            _ => i += 1,
        }
    }

    let Some(so) = so_path else {
        eprintln!("Usage: seistect-gpui --verify-plugin <plugin.so> [--sample-brick <sample.bin>]");
        return 2;
    };

    let (brick, spacing) = if let Some(sp) = sample_path {
        match read_sample_brick_file(&sp) {
            Ok(v) => v,
            Err(e) => {
                let rep = PluginVerifyReport {
                    ok: false,
                    sandbox_mode: "subprocess".into(),
                    abi_version: 0,
                    plugin_label: so.display().to_string(),
                    elapsed_ms: 0.0,
                    crashed_signal: None,
                    timed_out: false,
                    error: Some(e),
                    operators: Vec::new(),
                };
                println!("{}", serde_json::to_string(&rep).unwrap_or_default());
                return 1;
            }
        }
    } else {
        // Default 16×16×32 synthetic wave brick when invoked standalone.
        let mut b = VolumeBrick::zeros(16, 16, 32);
        for il in 0..16 {
            for xl in 0..16 {
                for z in 0..32 {
                    let v = ((z as f32 * 0.45 + il as f32 * 0.1).sin()) * 1.2
                        + ((xl as f32 * 0.25).cos()) * 0.3;
                    b.set(il, xl, z, v);
                }
            }
        }
        (b, [25.0, 25.0, 4.0])
    };

    let report = verify_plugin_in_process(&so, &brick, spacing);
    println!("{}", serde_json::to_string(&report).unwrap_or_default());
    if report.ok { 0 } else { 1 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quick_3d_scaffold_generates_valid_abi_v3_module() {
        let scaffold = MojoKernelScaffold {
            operator_id: "mojo.agent.test_gain".into(),
            name: "Agent Gain".into(),
            description: "Scales amplitude".into(),
            execution_kind: "pointwise".into(),
            halo: [0, 0, 0],
            params: vec![MojoParamScaffold {
                key: "gain".into(),
                label: "Gain".into(),
                param_type: "float".into(),
                default: 1.5,
                min: Some(0.1),
                max: Some(10.0),
            }],
            colormap: Some("SeismicRwb".into()),
            symmetric: Some(true),
            helper_code: String::new(),
        };
        let body = r#"
def compute_brick(
    inp: CTensorView,
    out_v: CTensorViewMut,
    p0: Float32,
    p1: Float32,
    p2: Float32,
    p3: Float32,
    ctx_addr: Int,
) -> Int32:
    return SEIS_OK
"#;
        let src = generate_abi_v3_mojo_source(&scaffold, body).expect("scaffold");
        assert!(is_full_abi_v3_mojo_source(&src));
        assert!(src.contains("mojo.agent.test_gain"));
        assert!(src.contains("param_f32(params_addr, n_params, 0, Float32(1.50000000))"));
        assert!(src.contains("compute_brick(inp, out_v, p0, p1, p2, p3, ctx_addr)"));
    }

    #[test]
    fn sample_brick_binary_roundtrip_is_exact() {
        let mut b = VolumeBrick::zeros(4, 5, 6);
        for (i, v) in b.data.iter_mut().enumerate() {
            *v = (i as f32) * 0.25 - 3.5;
        }
        let path = std::env::temp_dir().join(format!(
            "seistect_sample_roundtrip_{}.bin",
            std::process::id()
        ));
        write_sample_brick_file(&path, &b, [18.75, 12.5, 4.0]).expect("write");
        let (b2, sp2) = read_sample_brick_file(&path).expect("read");
        let _ = fs::remove_file(&path);
        assert_eq!((b2.layout.n_il, b2.layout.n_xl, b2.layout.n_z), (4, 5, 6));
        assert_eq!(sp2, [18.75, 12.5, 4.0]);
        assert_eq!(b2.data, b.data);
    }
}
