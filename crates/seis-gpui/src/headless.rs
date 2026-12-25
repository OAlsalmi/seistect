//! First-class **Headless Application & Verification Engine** (`seistect-gpui --headless ...`).
//!
//! Runs the exact same SeisTect runtime primitives as the desktop workstation — auto-mounted
//! Pure-Mojo ABI v3 plugin (`mojo/libseis_mojo_v3.so`), unified multi-lane [`JobManager`],
//! bounded-memory `.sbrk` [`OutputStorage::BrickedDir`], transactional [`WorkspaceKernel`] +
//! Undo/Redo, quantitative Framework/Horizon/Fault/RGT/Channel Oracles, annotated visual probe
//! PNG rendering, and HTML/Markdown report export — **without** initializing Wayland, X11, or
//! any GPU surface.
//!
//! Use this before shipping any new algorithm, operator, or interpretation feature to verify
//! real-data accuracy, Mojo parity, cancellation safety, visual quality, and ship-gate invariants.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::Instant;

use seis_agent::{
    AgentCommand, WorkspaceKernel, build_operator_request_from_json, catalog_entry_to_json,
    parse_backend_policy,
};
use seis_io::{DEFAULT_BRICK_DIM, VolumeRole};
use seis_ops::{BackendPolicy, CancelToken, ExecContext, OpError, OutputStorage};
use seis_runtime::{JobEvent, JobManager, JobOrigin, WorkspaceDelta};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

#[derive(Debug, Clone)]
struct OpInvocation {
    operator_id: String,
    params: Map<String, Value>,
    output_name: Option<String>,
    activate: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ShipGateAssertions {
    #[serde(default)]
    pub mojo_loaded: bool,
    #[serde(default)]
    pub mojo_used: bool,
    #[serde(default)]
    pub min_volumes: Option<usize>,
    #[serde(default)]
    pub min_faults: Option<usize>,
    #[serde(default)]
    pub min_horizons: Option<usize>,
    #[serde(default)]
    pub zero_crossings: bool,
    #[serde(default)]
    pub min_channels: Option<usize>,
    #[serde(default)]
    pub min_margin_polygons: Option<usize>,
    #[serde(default)]
    pub min_q: Option<f64>,
    #[serde(default)]
    pub min_framework_score: Option<f64>,
    #[serde(default)]
    pub framework_passed: bool,
    #[serde(default)]
    pub no_contradictions: bool,
    #[serde(default)]
    pub probes_nonempty: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ScenarioStep {
    Op {
        operator_id: String,
        #[serde(default)]
        params: Map<String, Value>,
        #[serde(default)]
        output_name: Option<String>,
        #[serde(default)]
        activate: bool,
    },
    Cmd {
        command: Value,
    },
    RenderProbes,
    ExportReport {
        #[serde(default)]
        title: Option<String>,
    },
    VerifyUndo,
    VerifyCancel {
        operator_id: String,
    },
}

#[derive(Debug, Clone, Deserialize)]
struct ScenarioFile {
    #[serde(default)]
    volume: Option<String>,
    #[serde(default)]
    backend: Option<String>,
    #[serde(default)]
    steps: Vec<ScenarioStep>,
    #[serde(default)]
    assertions: Option<ShipGateAssertions>,
}

#[derive(Debug, Clone)]
struct HeadlessConfig {
    volume: String,
    backend: String,
    storage_mode: String,
    out_dir: PathBuf,
    workspace_root: PathBuf,
    save_project_dir: Option<PathBuf>,
    project_name: Option<String>,
    list_ops: bool,
    render_probes: bool,
    render_3d: bool,
    qc_slices: bool,
    export_report: bool,
    report_title: Option<String>,
    verify_undo: bool,
    verify_cancel_ops: Vec<String>,
    ops: Vec<OpInvocation>,
    cmds: Vec<Value>,
    script_path: Option<PathBuf>,
    playbook_paths: Vec<PathBuf>,
    assertions: ShipGateAssertions,
}

impl Default for HeadlessConfig {
    fn default() -> Self {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let default_vol = if cwd.join("data/f3/f3_netherlands_3d.sbrk").is_file() {
            "f3".to_string()
        } else {
            "synthetic".to_string()
        };
        Self {
            volume: default_vol,
            backend: "auto".to_string(),
            storage_mode: "auto".to_string(),
            out_dir: std::env::temp_dir().join("seistect_headless"),
            workspace_root: cwd,
            save_project_dir: None,
            project_name: None,
            list_ops: false,
            render_probes: false,
            render_3d: false,
            qc_slices: false,
            export_report: false,
            report_title: None,
            verify_undo: false,
            verify_cancel_ops: Vec::new(),
            ops: Vec::new(),
            cmds: Vec::new(),
            script_path: None,
            playbook_paths: Vec::new(),
            assertions: ShipGateAssertions::default(),
        }
    }
}

/// Returns `true` if CLI arguments request headless execution or CLI help instead of launching
/// the desktop GPUI window.
pub fn should_run_headless_cli(args: &[String]) -> bool {
    args.iter().skip(1).any(|a| {
        matches!(
            a.as_str(),
            "--headless" | "headless" | "--help" | "-h" | "--list-ops"
        )
    })
}

fn print_usage() {
    eprintln!(
        r#"SeisTect — 3D Seismic Interpretation Workstation & Headless Verification Engine

USAGE:
  seistect-gpui                          Launch the interactive desktop GPUI workstation
  seistect-gpui --headless [OPTIONS]     Run SeisTect headlessly (no GPU / Wayland / X11 required)

HEADLESS INPUT & RUNTIME OPTIONS:
  --volume <SPEC>             Input survey:
                                f3                      Real Netherlands F3 3D (data/f3/f3_netherlands_3d.sbrk)
                                f3:wells                Real F3 3D + 4 LAS wells + starter context
                                f3:wells-clean          Real F3 3D + 4 LAS wells ONLY (zero starter picks)
                                synthetic[:ILxXLxZ]     Combined fault+unconformity+channel+footprint cube
                                <path>.sbrk             Open any bricked SEISBRK2 volume (mmap)
                                <path>.sgy | .segy      Stream-import SEG-Y to bounded .sbrk cache
                                <project_dir>           Open primary .sbrk inside a SeisTect project
  --backend <auto|mojo|rust>  Operator backend policy (default: auto)
  --storage <auto|bricked|memory>
                              Output volume storage (default: auto -> bricked for >10M voxels, memory otherwise)
  --out-dir <DIR>             Output directory for JSON report, probe PNGs, .sbrk cache & HTML report
  --save-project <DIR>        Save complete desktop-openable .seistect project (streams .sbrk directly inside <DIR>/volumes/)
  --project-name <NAME>       Display name inside project.json when using --save-project
  --workspace-root <DIR>      Repository/workspace root for F3 & Mojo plugin discovery

EXECUTION PRIMITIVES (COMPOSABLE):
  --list-ops                  List all registered Rust + Pure-Mojo operators with doc coverage and exit
  --full-survey               Run `seis.detect.full_survey_pipeline` (8-stage self-improving 3-domain recipe)
  --op <OPERATOR_ID>          Run any registered operator via the real JobManager (repeatable)
  --params '<JSON_OBJ>'       JSON parameter map attached to the preceding `--op` / `--full-survey`
  --param key=value           Single typed parameter attached to the preceding `--op` (repeatable)
  --cmd '<AGENT_CMD_JSON>'    Execute any AgentCommand JSON directly (repeatable)
  --script <SCENARIO.JSON>    Run a declarative multi-step verification scenario file
  --playbook <PLAYBOOK.JSON>  Replay a frozen Interpretation Playbook (with bundled Mojo kernels)
  --render-probes             Render 10-panel visual QC contact sheet + 2D horizon map PNGs
  --render-3d                 Render 4-angle hardware-accelerated 3D scene snapshots + 3D contact sheet PNGs
  --qc-slices                 Also render pre-interp raw sections + 25%/75% multi-slice QC + all horizon structure & dip maps
  --export-report             Export full Markdown + self-contained HTML report with embedded probes
  --verify-undo               Verify Undo + Redo roundtrip restores exact workspace object state
  --verify-cancel <OP_ID>     Verify pre-cancelled execution returns OpError::Cancelled with zero partial files

SHIP-GATE ASSERTIONS (exit code 0 iff ALL pass, exit code 1 on any failure):
  --assert-mojo-loaded        Require prebuilt Pure-Mojo ABI v3 plugin mounted cleanly
  --assert-mojo-used          Require >= 1 Pure-Mojo kernel actually accelerated the run
  --assert-min-volumes <N>    Require >= N volumes in workspace after execution
  --assert-min-faults <N>     Require >= N extracted 3D faults
  --assert-min-horizons <N>   Require >= N extracted horizons/unconformities
  --assert-zero-crossings     Require 0 stratigraphic crossings across every horizon pair
  --assert-min-channels <N>   Require >= N detected channel systems
  --assert-min-margin-polygons <N>
                              Require >= N closed bank-to-bank channel margin polygons
  --assert-min-q <SCORE>      Require composite self-improvement score Q >= SCORE (0..100)
  --assert-min-framework-score <SCORE>
                              Require Framework Oracle score >= SCORE (0.0..1.0)
  --assert-framework-passed   Require Framework Oracle passed == true
  --assert-no-contradictions  Require 0 Framework Oracle contradictions
  --assert-probes-nonempty    Require every rendered PNG probe is non-empty and has real visual contrast

EXAMPLES:
  # Verify full 8-stage self-improving recipe on real F3 3D + render 5-panel QC PNGs + ship gates:
  seistect-gpui --headless --volume f3 --full-survey --render-probes --export-report \
    --out-dir /tmp/f3_verify --assert-mojo-loaded --assert-mojo-used \
    --assert-min-faults 4 --assert-min-horizons 5 --assert-zero-crossings \
    --assert-min-channels 1 --assert-min-volumes 10 --assert-no-contradictions --assert-probes-nonempty

  # Verify standalone Multi-Horizon MHE Stack on synthetic cube with Undo & Cancel checks:
  seistect-gpui --headless --volume synthetic --op seis.interp.mhe_horizon_stack --param num_horizons=6 \
    --verify-undo --verify-cancel seis.interp.mhe_horizon_stack --assert-min-horizons 3 --assert-zero-crossings
"#
    );
}

fn parse_scalar_param(raw: &str) -> Value {
    let t = raw.trim();
    if t.eq_ignore_ascii_case("true") {
        return Value::Bool(true);
    }
    if t.eq_ignore_ascii_case("false") {
        return Value::Bool(false);
    }
    if let Ok(i) = t.parse::<i64>() {
        return Value::Number(i.into());
    }
    if let Ok(f) = t.parse::<f64>()
        && let Some(n) = serde_json::Number::from_f64(f)
    {
        return Value::Number(n);
    }
    Value::String(t.to_string())
}

fn parse_args(args: &[String]) -> Result<Option<HeadlessConfig>, String> {
    let mut cfg = HeadlessConfig::default();
    let mut i = 1usize;
    while i < args.len() {
        let a = args[i].as_str();
        let next_val = |idx: &mut usize, flag: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("Missing value for {flag}"))
        };
        match a {
            "--help" | "-h" => {
                print_usage();
                return Ok(None);
            }
            "--headless" | "headless" => {}
            "--volume" => cfg.volume = next_val(&mut i, "--volume")?,
            "--backend" => cfg.backend = next_val(&mut i, "--backend")?,
            "--storage" => cfg.storage_mode = next_val(&mut i, "--storage")?,
            "--out-dir" => cfg.out_dir = PathBuf::from(next_val(&mut i, "--out-dir")?),
            "--save-project" => {
                cfg.save_project_dir = Some(PathBuf::from(next_val(&mut i, "--save-project")?))
            }
            "--project-name" => cfg.project_name = Some(next_val(&mut i, "--project-name")?),
            "--workspace-root" => {
                cfg.workspace_root = PathBuf::from(next_val(&mut i, "--workspace-root")?)
            }
            "--list-ops" => cfg.list_ops = true,
            "--full-survey" => {
                cfg.ops.push(OpInvocation {
                    operator_id: "seis.detect.full_survey_pipeline".to_string(),
                    params: Map::new(),
                    output_name: None,
                    activate: false,
                });
            }
            "--op" => {
                let op_id = next_val(&mut i, "--op")?;
                cfg.ops.push(OpInvocation {
                    operator_id: op_id,
                    params: Map::new(),
                    output_name: None,
                    activate: false,
                });
            }
            "--params" => {
                let raw = next_val(&mut i, "--params")?;
                let parsed: Value = serde_json::from_str(&raw)
                    .map_err(|e| format!("Invalid JSON for --params: {e}"))?;
                let obj = parsed
                    .as_object()
                    .ok_or_else(|| "--params must be a JSON object".to_string())?;
                let target = cfg
                    .ops
                    .last_mut()
                    .ok_or_else(|| "--params must follow --op or --full-survey".to_string())?;
                for (k, v) in obj {
                    target.params.insert(k.clone(), v.clone());
                }
            }
            "--param" => {
                let kv = next_val(&mut i, "--param")?;
                let (k, v) = kv
                    .split_once('=')
                    .ok_or_else(|| format!("--param expects key=value, got '{kv}'"))?;
                let target = cfg
                    .ops
                    .last_mut()
                    .ok_or_else(|| "--param must follow --op or --full-survey".to_string())?;
                target
                    .params
                    .insert(k.trim().to_string(), parse_scalar_param(v));
            }
            "--cmd" => {
                let raw = next_val(&mut i, "--cmd")?;
                let v: Value = serde_json::from_str(&raw)
                    .map_err(|e| format!("Invalid JSON for --cmd: {e}"))?;
                cfg.cmds.push(v);
            }
            "--script" => cfg.script_path = Some(PathBuf::from(next_val(&mut i, "--script")?)),
            "--playbook" => cfg
                .playbook_paths
                .push(PathBuf::from(next_val(&mut i, "--playbook")?)),
            "--render-probes" => cfg.render_probes = true,
            "--render-3d" => cfg.render_3d = true,
            "--qc-slices" => {
                cfg.render_probes = true;
                cfg.qc_slices = true;
            }
            "--export-report" => cfg.export_report = true,
            "--report-title" => cfg.report_title = Some(next_val(&mut i, "--report-title")?),
            "--verify-undo" => cfg.verify_undo = true,
            "--verify-cancel" => cfg.verify_cancel_ops.push(next_val(&mut i, "--verify-cancel")?),
            "--assert-mojo-loaded" => cfg.assertions.mojo_loaded = true,
            "--assert-mojo-used" => cfg.assertions.mojo_used = true,
            "--assert-min-volumes" => {
                let s = next_val(&mut i, "--assert-min-volumes")?;
                cfg.assertions.min_volumes = Some(
                    s.parse::<usize>()
                        .map_err(|e| format!("Invalid --assert-min-volumes '{s}': {e}"))?,
                );
            }
            "--assert-min-faults" => {
                let s = next_val(&mut i, "--assert-min-faults")?;
                cfg.assertions.min_faults = Some(
                    s.parse::<usize>()
                        .map_err(|e| format!("Invalid --assert-min-faults '{s}': {e}"))?,
                );
            }
            "--assert-min-horizons" => {
                let s = next_val(&mut i, "--assert-min-horizons")?;
                cfg.assertions.min_horizons = Some(
                    s.parse::<usize>()
                        .map_err(|e| format!("Invalid --assert-min-horizons '{s}': {e}"))?,
                );
            }
            "--assert-zero-crossings" => cfg.assertions.zero_crossings = true,
            "--assert-min-channels" => {
                let s = next_val(&mut i, "--assert-min-channels")?;
                cfg.assertions.min_channels = Some(
                    s.parse::<usize>()
                        .map_err(|e| format!("Invalid --assert-min-channels '{s}': {e}"))?,
                );
            }
            "--assert-min-margin-polygons" => {
                let s = next_val(&mut i, "--assert-min-margin-polygons")?;
                cfg.assertions.min_margin_polygons = Some(
                    s.parse::<usize>()
                        .map_err(|e| format!("Invalid --assert-min-margin-polygons '{s}': {e}"))?,
                );
            }
            "--assert-min-q" => {
                let s = next_val(&mut i, "--assert-min-q")?;
                cfg.assertions.min_q = Some(
                    s.parse::<f64>()
                        .map_err(|e| format!("Invalid --assert-min-q '{s}': {e}"))?,
                );
            }
            "--assert-min-framework-score" => {
                let s = next_val(&mut i, "--assert-min-framework-score")?;
                cfg.assertions.min_framework_score = Some(
                    s.parse::<f64>()
                        .map_err(|e| format!("Invalid --assert-min-framework-score '{s}': {e}"))?,
                );
            }
            "--assert-framework-passed" => cfg.assertions.framework_passed = true,
            "--assert-no-contradictions" => cfg.assertions.no_contradictions = true,
            "--assert-probes-nonempty" => cfg.assertions.probes_nonempty = true,
            other => return Err(format!("Unknown headless CLI flag: '{other}' (use --help)")),
        }
        i += 1;
    }
    Ok(Some(cfg))
}

fn execute_operator_via_job_manager(
    kernel: &mut WorkspaceKernel,
    job_manager: &JobManager,
    job_rx: &async_channel::Receiver<JobEvent>,
    inv: &OpInvocation,
    policy: BackendPolicy,
) -> Result<Value, String> {
    let params_val = if inv.params.is_empty() {
        None
    } else {
        Some(Value::Object(inv.params.clone()))
    };
    let mut req = build_operator_request_from_json(
        kernel.catalog.as_ref(),
        &inv.operator_id,
        None,
        params_val.as_ref(),
        inv.output_name.clone(),
        inv.activate,
        None,
    )?;
    req.backend_policy = policy;
    let op = kernel
        .catalog
        .resolve_operator(req.operator_id.as_str(), req.backend_policy)
        .map_err(|e| format!("Resolve operator '{}': {e}", inv.operator_id))?;
    req.operator_id = op.descriptor().id.clone();

    let ws = kernel.workspace_read_view();
    op.validate(&req, &ws)
        .map_err(|e| format!("Validate operator '{}': {e}", inv.operator_id))?;

    let storage = kernel.output_storage.clone();
    let label = format!("Headless: {}", op.descriptor().name);
    eprintln!("[headless] Running '{}' ({}) ...", req.operator_id.as_str(), op.descriptor().name);

    let (job_id, _cancel) = job_manager
        .submit_operator(op, req, ws, storage, JobOrigin::UserUi, Some(label))
        .map_err(|e| format!("Submit job '{}': {e}", inv.operator_id))?;

    let mut last_stage = String::new();
    let delta: WorkspaceDelta = loop {
        let ev = job_rx
            .recv_blocking()
            .map_err(|e| format!("JobManager event stream closed: {e}"))?;
        match ev {
            JobEvent::Progress { id, update } if id == job_id => {
                if !update.stage.is_empty() && update.stage != last_stage {
                    last_stage = update.stage.clone();
                    eprintln!("  [job #{}] {}", id.0, last_stage);
                }
            }
            JobEvent::StateChanged { id, status, stage } if id == job_id => {
                if !stage.is_empty() && stage != last_stage {
                    last_stage = stage;
                    eprintln!("  [job #{}] {:?}: {}", id.0, status, last_stage);
                }
            }
            JobEvent::Finished { id, result, .. } if id == job_id => {
                break result.map_err(|e| format!("Operator '{}' failed: {e}", inv.operator_id))?;
            }
            _ => {}
        }
    };

    let summary = delta.provenance_summary.clone();
    let elapsed_ms = delta.elapsed_ms;
    let (_, _, report_json) = kernel.apply_workspace_delta("headless", delta, inv.activate);
    eprintln!(
        "[headless] Finished '{}' in {:.2}s — {}",
        inv.operator_id,
        elapsed_ms / 1000.0,
        summary
    );
    Ok(report_json)
}

fn verify_png_has_visual_content(path: &Path) -> Result<(u32, u32, u64, f32), String> {
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("Probe missing at {}: {e}", path.display()))?;
    let bytes = meta.len();
    if bytes < 1024 {
        return Err(format!("Probe {} is suspiciously tiny ({bytes} bytes)", path.display()));
    }
    let img = image::open(path)
        .map_err(|e| format!("Failed decoding PNG {}: {e}", path.display()))?
        .to_rgb8();
    let (w, h) = img.dimensions();
    if w < 64 || h < 64 {
        return Err(format!("Probe {} too small ({w}x{h})", path.display()));
    }
    // Check luminance std-dev across a subsampled grid so solid blank renders fail!
    let mut sum = 0.0f64;
    let mut sq = 0.0f64;
    let mut cnt = 0usize;
    let sx = (w / 64).max(1);
    let sy = (h / 64).max(1);
    for y in (0..h).step_by(sy as usize) {
        for x in (0..w).step_by(sx as usize) {
            let p = img.get_pixel(x, y);
            let lum = 0.299 * p[0] as f64 + 0.587 * p[1] as f64 + 0.114 * p[2] as f64;
            sum += lum;
            sq += lum * lum;
            cnt += 1;
        }
    }
    let mean = sum / cnt.max(1) as f64;
    let std = (sq / cnt.max(1) as f64 - mean * mean).max(0.0).sqrt() as f32;
    if std < 3.0 {
        return Err(format!(
            "Probe {} appears visually blank/flat (luminance std={std:.2} < 3.0)",
            path.display()
        ));
    }
    Ok((w, h, bytes, std))
}

fn compose_master_contact_sheet(
    panel_paths: &[(&str, PathBuf)],
    out_path: &Path,
) -> Result<(u32, u32, u64), String> {
    use image::{ImageBuffer, Rgb, imageops};
    if panel_paths.is_empty() {
        return Err("No panel PNGs to compose into contact sheet".into());
    }
    let cols = 2u32;
    let rows = (panel_paths.len() as u32).div_ceil(cols);
    let cell_w = 1080u32;
    let cell_h = 660u32;
    let pad = 18u32;
    let total_w = cols * cell_w + (cols + 1) * pad;
    let total_h = rows * cell_h + (rows + 1) * pad;
    let mut canvas: ImageBuffer<Rgb<u8>, Vec<u8>> =
        ImageBuffer::from_pixel(total_w, total_h, Rgb([14, 18, 26]));

    for (idx, (_label, path)) in panel_paths.iter().enumerate() {
        let Ok(dyn_img) = image::open(path) else {
            continue;
        };
        let rgb = dyn_img.to_rgb8();
        let (sw, sh) = rgb.dimensions();
        let scale = (cell_w as f32 / sw.max(1) as f32).min(cell_h as f32 / sh.max(1) as f32);
        let nw = ((sw as f32 * scale).round() as u32).clamp(1, cell_w);
        let nh = ((sh as f32 * scale).round() as u32).clamp(1, cell_h);
        let resized = imageops::resize(&rgb, nw, nh, imageops::FilterType::CatmullRom);
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let ox = pad + col * (cell_w + pad) + (cell_w - nw) / 2;
        let oy = pad + row * (cell_h + pad) + (cell_h - nh) / 2;
        imageops::overlay(&mut canvas, &resized, ox as i64, oy as i64);
    }

    canvas
        .save(out_path)
        .map_err(|e| format!("Failed saving contact sheet {}: {e}", out_path.display()))?;
    let bytes = std::fs::metadata(out_path).map(|m| m.len()).unwrap_or(0);
    Ok((total_w, total_h, bytes))
}

fn render_contact_sheet_probes(
    kernel: &mut WorkspaceKernel,
    probes_dir: &Path,
) -> Result<Vec<Value>, String> {
    std::fs::create_dir_all(probes_dir)
        .map_err(|e| format!("Failed creating {}: {e}", probes_dir.display()))?;
    let survey = kernel.volumes.active_store().survey().clone();
    let mid_il = survey.n_il() / 2;
    let mid_xl = survey.n_xl() / 2;
    let mid_z = survey.n_z() / 2;

    let find_vol = |pred: &dyn Fn(&str, VolumeRole) -> bool| -> Option<usize> {
        kernel
            .volumes
            .entries()
            .iter()
            .rev()
            .find(|e| pred(&e.meta.name, e.meta.role))
            .map(|e| e.meta.id.0)
    };
    let raw_id = find_vol(&|_, r| r == VolumeRole::SeismicRaw).unwrap_or(0);
    let sof_id = find_vol(&|n, _| n.to_ascii_lowercase().contains("sof"));
    let osv_id = find_vol(&|n, r| {
        r == VolumeRole::FaultProbability || n.to_ascii_lowercase().contains("osv")
    });
    let ul_id = find_vol(&|n, _| n.to_ascii_lowercase().contains("unconformity"));
    let chimney_id = find_vol(&|n, _| n.to_ascii_lowercase().contains("chimney"));
    let facies_id = find_vol(&|n, _| n.to_ascii_lowercase().contains("facies"));
    let unfaulted_id = find_vol(&|n, _| n.to_ascii_lowercase().contains("unfaulted"));
    let rgt_id = find_vol(&|_, r| r == VolumeRole::RelativeGeologicTime);
    let flattened_id = find_vol(&|_, r| r == VolumeRole::Flattened)
        .or_else(|| find_vol(&|n, _| n.to_ascii_lowercase().contains("flattened")));
    let sweetness_id = find_vol(&|n, _| n.to_ascii_lowercase().contains("sweetness"));

    // Pick channel centroid Z (mapped to Flattened Z when viewing Flattened volume!)
    // so the stratal slice cuts right through the detected closed channel margin polygon!
    let channel_focus = kernel
        .structures
        .iter()
        .find(|s| s.kind.eq_ignore_ascii_case("Channel"))
        .map(|s| s.focus_grid);
    let channel_z = if let Some([ci, cx, cz]) = channel_focus {
        if flattened_id.is_some()
            && let Some(rgt_entry) = rgt_id.and_then(|id| kernel.volumes.get(seis_io::VolumeId(id)))
        {
            let mut mapper = seis_interp::RgtTransformMapper::new(
                rgt_entry.store.as_ref(),
                None,
                seis_interp::RgtUnitsMode::Auto,
            );
            mapper
                .map_z(
                    ci as f32,
                    cx as f32,
                    cz as f32,
                    seis_interp::TransformDirection::OriginalToFlattened,
                )
                .map(|zf| zf.round().max(0.0) as usize)
                .unwrap_or(cz)
        } else {
            cz
        }
    } else {
        mid_z
    };

    let mut specs: Vec<(&str, &str, String, usize, Option<usize>, Option<String>)> = vec![
        (
            "01_stage0_original_inline.png",
            "Stage 0: Original Inline + Full Framework",
            "inline".into(),
            mid_il,
            Some(raw_id),
            None,
        ),
    ];
    if let Some(sid) = sof_id {
        specs.push((
            "02_stage0_sof_diffused_inline.png",
            "Stage 0: Hale SOF Fault-Preserving Diffusion",
            "inline".into(),
            mid_il,
            Some(sid),
            None,
        ));
    }
    if let Some(oid) = osv_id {
        specs.push((
            "03_stage1_fault_osv_inline.png",
            "Stage 1: 360° Fault Likelihood + OSV",
            "inline".into(),
            mid_il,
            Some(oid),
            None,
        ));
    }
    if let Some(uid) = ul_id {
        specs.push((
            "04_stage1_unconformity_ul_inline.png",
            "Stage 1: Wu & Hale Unconformity Likelihood",
            "inline".into(),
            mid_il,
            Some(uid),
            None,
        ));
    }
    if let Some(ufid) = unfaulted_id {
        specs.push((
            "05_stage2_unfaulted_inline.png",
            "Stage 2: Wu & Hale 3D Unfaulted Seismic",
            "inline".into(),
            mid_il,
            Some(ufid),
            None,
        ));
    }
    specs.push((
        "06_stage3_4_original_crossline.png",
        "Stage 3-4: Original Crossline Framework",
        "crossline".into(),
        mid_xl,
        Some(raw_id),
        None,
    ));
    if let Some(rid) = rgt_id {
        specs.push((
            "07_stage5_rgt_inline.png",
            "Stage 5: Constrained Global RGT Volume",
            "inline".into(),
            mid_il,
            Some(rid),
            None,
        ));
    }
    if let Some(fid) = flattened_id {
        specs.push((
            "08_stage5_flattened_wheeler_inline.png",
            "Stage 5: Flattened Seismic (Wheeler Domain)",
            "inline".into(),
            mid_il,
            Some(fid),
            None,
        ));
    }
    let stratal_vol = flattened_id.or(sweetness_id).unwrap_or(raw_id);
    specs.push((
        "09_stage6_stratal_channels_polygons.png",
        "Stage 6: Flattened Stratal Slice + Closed Channel Polygons",
        "zslice".into(),
        channel_z.min(survey.n_z().saturating_sub(1)),
        Some(stratal_vol),
        None,
    ));
    if let Some(cid) = chimney_id {
        specs.push((
            "09b_stage2_gas_chimney_inline.png",
            "Stage 2: 3D Gas Chimney Likelihood",
            "inline".into(),
            mid_il,
            Some(cid),
            None,
        ));
    }
    if let Some(fac_id) = facies_id {
        specs.push((
            "09c_stage7_seismic_facies_inline.png",
            "Stage 7: Unsupervised 3D Seismic Facies Clusters",
            "inline".into(),
            mid_il,
            Some(fac_id),
            None,
        ));
    }
    if let Some(first_h) = kernel.horizons.first().map(|h| h.name.clone()) {
        specs.push((
            "10_stage7_horizon_structure_map.png",
            "Stage 7: Cartographic Horizon Structure + Closures",
            "horizon_structure".into(),
            0,
            Some(raw_id),
            Some(first_h),
        ));
    }

    let mut rendered = Vec::new();
    let mut sheet_inputs: Vec<(&str, PathBuf)> = Vec::new();
    for (fname, title, kind, index, volume_id, horizon_name) in specs {
        let out_path = probes_dir.join(fname);
        let cmd = AgentCommand::RenderVisualProbe {
            kind: kind.clone(),
            index,
            output_path: out_path.to_string_lossy().to_string(),
            volume_id,
            horizon_name: horizon_name.clone(),
            x_curve: None,
            y_curve: None,
            preset: None,
            view: None,
            yaw_deg: None,
            pitch_deg: None,
            distance: None,
            show_slices: None,
            show_horizon_diff: None,
        };
        let res = kernel.execute("headless", cmd)?;
        let (w, h, bytes, luma_std) = verify_png_has_visual_content(&out_path)?;
        eprintln!(
            "[headless] Probe '{}' rendered ({w}x{h}, {:.1} KB, luma_std={luma_std:.1})",
            out_path.display(),
            bytes as f64 / 1024.0
        );
        sheet_inputs.push((title, out_path.clone()));
        rendered.push(json!({
            "file": fname,
            "title": title,
            "path": out_path.display().to_string(),
            "kind": kind,
            "index": index,
            "volume_id": volume_id,
            "width": w,
            "height": h,
            "bytes": bytes,
            "luma_std": luma_std,
            "valid": true,
            "meta": res,
        }));
    }

    // Compose all panels into one unified master contact sheet PNG for 1-click visual inspection
    let sheet_path = probes_dir.join("00_master_contact_sheet.png");
    if let Ok((sw, sh, sbytes)) = compose_master_contact_sheet(&sheet_inputs, &sheet_path) {
        eprintln!(
            "[headless] Master Contact Sheet '{}' composed ({sw}x{sh}, {:.1} KB)",
            sheet_path.display(),
            sbytes as f64 / 1024.0
        );
        rendered.insert(
            0,
            json!({
                "file": "00_master_contact_sheet.png",
                "title": "Master Per-Algorithm Contact Sheet",
                "path": sheet_path.display().to_string(),
                "kind": "contact_sheet",
                "width": sw,
                "height": sh,
                "bytes": sbytes,
                "valid": true,
            }),
        );
    }
    Ok(rendered)
}

fn render_pre_interp_raw_probes(
    kernel: &mut WorkspaceKernel,
    probes_dir: &Path,
) -> Result<Vec<Value>, String> {
    std::fs::create_dir_all(probes_dir)
        .map_err(|e| format!("Failed creating {}: {e}", probes_dir.display()))?;
    let survey = kernel.volumes.primary_raw().store.survey().clone();
    let raw_id = kernel.volumes.primary_raw().meta.id.0;
    let specs = [
        (
            "00a_preinterp_raw_inline_mid.png",
            "Pre-Interp Raw Inline (50%)",
            "inline",
            survey.n_il() / 2,
        ),
        (
            "00b_preinterp_raw_crossline_mid.png",
            "Pre-Interp Raw Crossline (50%)",
            "crossline",
            survey.n_xl() / 2,
        ),
        (
            "00c_preinterp_raw_zslice_mid.png",
            "Pre-Interp Raw Z-Slice (50%)",
            "zslice",
            survey.n_z() / 2,
        ),
    ];
    let mut rendered = Vec::new();
    for (fname, title, kind, index) in specs {
        let out_path = probes_dir.join(fname);
        let cmd = AgentCommand::RenderVisualProbe {
            kind: kind.into(),
            index,
            output_path: out_path.to_string_lossy().to_string(),
            volume_id: Some(raw_id),
            horizon_name: None,
            x_curve: None,
            y_curve: None,
            preset: None,
            view: None,
            yaw_deg: None,
            pitch_deg: None,
            distance: None,
            show_slices: None,
            show_horizon_diff: None,
        };
        let res = kernel.execute("headless", cmd)?;
        let (w, h, bytes, luma_std) = verify_png_has_visual_content(&out_path)?;
        eprintln!(
            "[headless] Pre-interp probe '{}' rendered ({w}x{h}, {:.1} KB, luma_std={luma_std:.1})",
            out_path.display(),
            bytes as f64 / 1024.0
        );
        rendered.push(json!({
            "file": fname,
            "title": title,
            "path": out_path.display().to_string(),
            "kind": kind,
            "index": index,
            "volume_id": raw_id,
            "width": w,
            "height": h,
            "bytes": bytes,
            "luma_std": luma_std,
            "valid": true,
            "meta": res,
        }));
    }
    Ok(rendered)
}

fn render_extended_qc_probes(
    kernel: &mut WorkspaceKernel,
    probes_dir: &Path,
) -> Result<Vec<Value>, String> {
    std::fs::create_dir_all(probes_dir)
        .map_err(|e| format!("Failed creating {}: {e}", probes_dir.display()))?;
    let survey = kernel.volumes.primary_raw().store.survey().clone();
    let find_vol = |pred: &dyn Fn(&str, VolumeRole) -> bool| -> Option<usize> {
        kernel
            .volumes
            .entries()
            .iter()
            .rev()
            .find(|e| pred(&e.meta.name, e.meta.role))
            .map(|e| e.meta.id.0)
    };
    let raw_id = kernel.volumes.primary_raw().meta.id.0;
    let osv_id = find_vol(&|n, r| {
        r == VolumeRole::FaultProbability || n.to_ascii_lowercase().contains("osv")
    });
    let facies_id = find_vol(&|n, _| n.to_ascii_lowercase().contains("facies"));
    let unfaulted_id = find_vol(&|n, _| n.to_ascii_lowercase().contains("unfaulted"));
    let flattened_id = find_vol(&|_, r| r == VolumeRole::Flattened)
        .or_else(|| find_vol(&|n, _| n.to_ascii_lowercase().contains("flattened")));

    let il25 = survey.n_il() / 4;
    let il75 = (survey.n_il() * 3) / 4;
    let xl25 = survey.n_xl() / 4;
    let xl50 = survey.n_xl() / 2;
    let xl75 = (survey.n_xl() * 3) / 4;
    let z25 = survey.n_z() / 4;
    let z50 = survey.n_z() / 2;
    let z75 = (survey.n_z() * 3) / 4;

    let mut specs: Vec<(String, String, String, usize, Option<usize>, Option<String>)> = vec![
        (
            "11_qc_inline_25pct.png".into(),
            format!("QC Inline 25% (IL {})", survey.inline.value_at(il25)),
            "inline".into(),
            il25,
            Some(raw_id),
            None,
        ),
        (
            "12_qc_inline_75pct.png".into(),
            format!("QC Inline 75% (IL {})", survey.inline.value_at(il75)),
            "inline".into(),
            il75,
            Some(raw_id),
            None,
        ),
        (
            "13_qc_crossline_25pct.png".into(),
            format!("QC Crossline 25% (XL {})", survey.crossline.value_at(xl25)),
            "crossline".into(),
            xl25,
            Some(raw_id),
            None,
        ),
        (
            "14_qc_crossline_75pct.png".into(),
            format!("QC Crossline 75% (XL {})", survey.crossline.value_at(xl75)),
            "crossline".into(),
            xl75,
            Some(raw_id),
            None,
        ),
    ];
    if let Some(ufid) = unfaulted_id {
        specs.push((
            "15_qc_unfaulted_inline_25pct.png".into(),
            format!("QC Unfaulted IL 25% (IL {})", survey.inline.value_at(il25)),
            "inline".into(),
            il25,
            Some(ufid),
            None,
        ));
    }
    if let Some(fid) = flattened_id {
        specs.push((
            "16_qc_flattened_inline_25pct.png".into(),
            format!("QC Flattened IL 25% (IL {})", survey.inline.value_at(il25)),
            "inline".into(),
            il25,
            Some(fid),
            None,
        ));
    }
    specs.push((
        "17_qc_zslice_25pct.png".into(),
        format!("QC Raw Z-Slice 25% ({:.0} {})", survey.z.value_at(z25), survey.z_domain.unit_label()),
        "zslice".into(),
        z25,
        Some(raw_id),
        None,
    ));
    specs.push((
        "18_qc_zslice_50pct.png".into(),
        format!("QC Raw Z-Slice 50% ({:.0} {})", survey.z.value_at(z50), survey.z_domain.unit_label()),
        "zslice".into(),
        z50,
        Some(raw_id),
        None,
    ));
    specs.push((
        "19_qc_zslice_75pct.png".into(),
        format!("QC Raw Z-Slice 75% ({:.0} {})", survey.z.value_at(z75), survey.z_domain.unit_label()),
        "zslice".into(),
        z75,
        Some(raw_id),
        None,
    ));
    if let Some(fac_id) = facies_id {
        specs.push((
            "19b_qc_facies_crossline_mid.png".into(),
            format!("QC Seismic Facies Crossline 50% (XL {})", survey.crossline.value_at(xl50)),
            "crossline".into(),
            xl50,
            Some(fac_id),
            None,
        ));
    }
    if let Some(oid) = osv_id {
        specs.push((
            "19c_qc_osv_zslice_mid.png".into(),
            format!(
                "QC Fault OSV Z-Slice 50% ({:.0} {})",
                survey.z.value_at(z50),
                survey.z_domain.unit_label()
            ),
            "zslice".into(),
            z50,
            Some(oid),
            None,
        ));
    }

    // Horizon Structure + Dip maps across extracted horizons to expose any gridding/upsampling artifacts!
    let hor_names: Vec<String> = kernel.horizons.iter().map(|h| h.name.clone()).collect();
    for (hi, hname) in hor_names.iter().enumerate().take(6) {
        let slug = seis_io::sanitize_slug(hname);
        if hi > 0 {
            specs.push((
                format!("20_{hi:02}_qc_horizon_structure_{slug}.png"),
                format!("QC Horizon Structure: {hname}"),
                "horizon_structure".into(),
                0,
                Some(raw_id),
                Some(hname.clone()),
            ));
        }
        // Dip map on first, middle, and last horizon immediately reveals stride stepping / spikes!
        if hi == 0 || hi == hor_names.len() / 2 || hi + 1 == hor_names.len().min(6) {
            specs.push((
                format!("21_{hi:02}_qc_horizon_dip_{slug}.png"),
                format!("QC Horizon Dip Magnitude: {hname}"),
                "horizon_dip".into(),
                0,
                Some(raw_id),
                Some(hname.clone()),
            ));
        }
    }

    let mut rendered = Vec::new();
    let mut sheet_inputs: Vec<(&str, PathBuf)> = Vec::new();
    let mut titles_owned: Vec<String> = Vec::new();
    let mut paths_owned: Vec<PathBuf> = Vec::new();
    for (fname, title, kind, index, volume_id, horizon_name) in specs {
        let out_path = probes_dir.join(&fname);
        let cmd = AgentCommand::RenderVisualProbe {
            kind: kind.clone(),
            index,
            output_path: out_path.to_string_lossy().to_string(),
            volume_id,
            horizon_name: horizon_name.clone(),
            x_curve: None,
            y_curve: None,
            preset: None,
            view: None,
            yaw_deg: None,
            pitch_deg: None,
            distance: None,
            show_slices: None,
            show_horizon_diff: None,
        };
        let res = kernel.execute("headless", cmd)?;
        let (w, h, bytes, luma_std) = verify_png_has_visual_content(&out_path)?;
        eprintln!(
            "[headless] Extended QC probe '{}' rendered ({w}x{h}, {:.1} KB, luma_std={luma_std:.1})",
            out_path.display(),
            bytes as f64 / 1024.0
        );
        titles_owned.push(title.clone());
        paths_owned.push(out_path.clone());
        rendered.push(json!({
            "file": fname,
            "title": title,
            "path": out_path.display().to_string(),
            "kind": kind,
            "index": index,
            "volume_id": volume_id,
            "width": w,
            "height": h,
            "bytes": bytes,
            "luma_std": luma_std,
            "valid": true,
            "meta": res,
        }));
    }
    for (t, p) in titles_owned.iter().zip(paths_owned.iter()) {
        sheet_inputs.push((t.as_str(), p.clone()));
    }
    let sheet_path = probes_dir.join("00d_qc_multislice_contact_sheet.png");
    if let Ok((sw, sh, sbytes)) = compose_master_contact_sheet(&sheet_inputs, &sheet_path) {
        eprintln!(
            "[headless] Extended QC Contact Sheet '{}' composed ({sw}x{sh}, {:.1} KB)",
            sheet_path.display(),
            sbytes as f64 / 1024.0
        );
        rendered.insert(
            0,
            json!({
                "file": "00d_qc_multislice_contact_sheet.png",
                "title": "Extended Multi-Slice & Horizon Grid QC Contact Sheet",
                "path": sheet_path.display().to_string(),
                "kind": "contact_sheet",
                "width": sw,
                "height": sh,
                "bytes": sbytes,
                "valid": true,
            }),
        );
    }
    Ok(rendered)
}

/// Render 4 hardware-accelerated 3D workstation viewpoints using the exact desktop
/// `HeadlessSeismicRenderer` + `InterpMeshCache` stack:
/// 1. Curated Clean Isometric Overview (Slices + Curated Interps + Fresnel Glass Horizons)
/// 2. Curated Clean Oblique Close-Up
/// 3. Curated Clean Pure 3D Interpretation (No Slices)
/// 4. All-Layers Stress View (ALL horizons, faults, geobodies & polygons simultaneously with crisp 3D rims!)
fn render_3d_scene_probes(
    kernel: &WorkspaceKernel,
    probes_dir: &Path,
) -> Result<Vec<Value>, String> {
    use seis_core::{ColorMapper, ColormapPreset, SliceAxis};
    use seis_interp::{HighlightState, InterpMeshCache, MeshBuildOptions};
    use seis_render::{
        HeadlessSeismicRenderer, LineVertex, MeshVertex, OrbitCamera, RenderFrameParams,
        VolumeRenderParams,
    };

    std::fs::create_dir_all(probes_dir)
        .map_err(|e| format!("Failed creating {}: {e}", probes_dir.display()))?;

    let mut renderer = HeadlessSeismicRenderer::new()?;
    let raw_store = kernel.volumes.primary_raw().store.clone();
    let survey = raw_store.survey().clone();
    let il_idx = survey.n_il() / 2;
    let xl_idx = survey.n_xl() / 2;
    let z_idx = survey.n_z() / 2;
    let z_exag = 1.0f32;

    let il_slice = raw_store.read_slice(SliceAxis::Inline, il_idx);
    let xl_slice = raw_store.read_slice(SliceAxis::Crossline, xl_idx);
    let z_slice = raw_store.read_slice(SliceAxis::ZSlice, z_idx);

    let stats = raw_store.stats();
    let clip = if stats.p98_abs.is_finite() && stats.p98_abs > 1e-6 {
        stats.p98_abs
    } else {
        1.0
    };
    let primary_mapper = ColorMapper {
        preset: ColormapPreset::SeismicRwb,
        clip_min: -clip,
        clip_max: clip,
        symmetric: true,
        reverse: false,
        opacity: 1.0,
        gain_softness: 0.25,
    };
    let overlay_mapper = ColorMapper {
        preset: ColormapPreset::Turbo,
        clip_min: 0.0,
        clip_max: 1.0,
        symmetric: false,
        reverse: false,
        opacity: 0.55,
        gain_softness: 0.0,
    };

    renderer.update_luts(&primary_mapper, &overlay_mapper);
    renderer.upload_slice(SliceAxis::Inline, &il_slice, None);
    renderer.upload_slice(SliceAxis::Crossline, &xl_slice, None);
    renderer.upload_slice(SliceAxis::ZSlice, &z_slice, None);
    renderer.update_geometry(&survey, il_idx, xl_idx, z_idx, z_exag);

    let mut mesh_cache = InterpMeshCache::default();
    let highlight = HighlightState::default();

    let h_ext = survey.scene_half_extents(z_exag);
    let z_span = (survey.z.stop() - survey.z.start).abs().max(1e-3);
    let minor_step = (z_span / 25.0).max(1.0);
    let contour_spacing_world_y = (minor_step / z_span) * (2.0 * h_ext.y);
    let contour_origin_world_y = h_ext.y + (survey.z.start / z_span) * (2.0 * h_ext.y);

    let mut cam_iso = OrbitCamera::default();
    cam_iso.reset_isometric();
    let mut cam_low = OrbitCamera::default();
    cam_low.yaw = 1.15;
    cam_low.pitch = 0.24;
    cam_low.distance = 1.75;
    let mut cam_interps = OrbitCamera::default();
    cam_interps.yaw = 0.62;
    cam_interps.pitch = 0.42;
    cam_interps.distance = 2.10;
    let mut cam_all = OrbitCamera::default();
    cam_all.yaw = 0.68;
    cam_all.pitch = 0.48;
    cam_all.distance = 2.15;

    let views: [(&str, &str, OrbitCamera, bool, bool, bool, crate::viz_tabs::Scene3dPreset); 4] = [
        (
            "3d_01_clean_iso.png",
            "3D Clean Preset — Isometric Overview",
            cam_iso,
            true,
            true,
            false,
            crate::viz_tabs::Scene3dPreset::Clean,
        ),
        (
            "3d_02_clean_oblique.png",
            "3D Clean Preset — Oblique Close-Up",
            cam_low,
            true,
            true,
            false,
            crate::viz_tabs::Scene3dPreset::Clean,
        ),
        (
            "3d_03_clean_interps_only.png",
            "3D Clean Preset — Pure Interpretation (No Slices)",
            cam_interps,
            false,
            false,
            false,
            crate::viz_tabs::Scene3dPreset::Clean,
        ),
        (
            "3d_04_traps_and_polygons.png",
            "3D Traps & Polygons Preset (Closures, Channels, DHIs & Faults)",
            cam_all,
            false,
            false,
            false,
            crate::viz_tabs::Scene3dPreset::Traps,
        ),
    ];

    let mut rendered = Vec::new();
    let mut titles = Vec::new();
    let mut paths = Vec::new();
    for (fname, title, camera, show_il, show_xl, show_z, preset) in views {
        let curated = crate::viz_tabs::compute_curated_3d_visibility(
            &kernel.horizons,
            &kernel.faults,
            &kernel.geobodies,
            &kernel.polygons,
            &kernel.structures,
            preset,
        );
        let mut hors = kernel.horizons.clone();
        for (h, &v) in hors.iter_mut().zip(curated.horizons.iter()) {
            h.visible = v;
        }
        let mut flts = kernel.faults.clone();
        for (f, &v) in flts.iter_mut().zip(curated.faults.iter()) {
            f.visible = v;
        }
        let mut gbs = kernel.geobodies.clone();
        for (g, &v) in gbs.iter_mut().zip(curated.geobodies.iter()) {
            g.visible = v;
        }
        let mut polys = kernel.polygons.clone();
        for (p, &v) in polys.iter_mut().zip(curated.polygons.iter()) {
            p.visible = v;
        }

        let static_geom = mesh_cache.build_studio_geometry(
            &survey,
            z_exag,
            &hors,
            5.0,
            &flts,
            &kernel.wells,
            &kernel.point_sets,
            &gbs,
            &polys,
            None,
            &kernel.structures,
            &highlight,
            MeshBuildOptions {
                active_slices: None,
                show_slice_intersections: false,
                show_well_log_ribbons: true,
                agent_scan_roi: None,
                polygon_style_3d: curated.polygon_style,
                horizon_opacity: curated.horizon_opacity,
                show_roi_brackets: false,
                show_horizon_diff: None,
            },
        );
        let static_mv: Vec<MeshVertex> = static_geom
            .mesh_vertices
            .iter()
            .map(|v| MeshVertex {
                pos: v.pos,
                normal: v.normal,
                color: v.color,
            })
            .collect();
        let static_lv: Vec<LineVertex> = static_geom
            .line_vertices
            .iter()
            .map(|v| LineVertex {
                pos: v.pos,
                color: v.color,
            })
            .collect();
        renderer.upload_interp_geometry(&static_mv, &static_geom.mesh_indices, &static_lv);

        if show_il || show_xl || show_z {
            let slice_geom = mesh_cache.build_slice_intersections(
                &survey,
                z_exag,
                &hors,
                &flts,
                &gbs,
                5.0,
                [il_idx, xl_idx, z_idx],
                [show_il, show_xl, show_z],
            );
            let slice_mv: Vec<MeshVertex> = slice_geom
                .mesh_vertices
                .iter()
                .map(|v| MeshVertex {
                    pos: v.pos,
                    normal: v.normal,
                    color: v.color,
                })
                .collect();
            let slice_lv: Vec<LineVertex> = slice_geom
                .line_vertices
                .iter()
                .map(|v| LineVertex {
                    pos: v.pos,
                    color: v.color,
                })
                .collect();
            renderer.upload_slice_interp_geometry(&slice_mv, &slice_geom.mesh_indices, &slice_lv);
        } else {
            renderer.upload_slice_interp_geometry(&[], &[], &[]);
        }

        let params = RenderFrameParams {
            camera,
            show_inline: show_il,
            show_crossline: show_xl,
            show_zslice: show_z,
            show_bbox: true,
            smooth_interp: true,
            highlighted_slice: None,
            highlighted_extra_slice: None,
            primary_mapper: primary_mapper.clone(),
            overlay_mapper: overlay_mapper.clone(),
            overlay_enabled: false,
            volume: VolumeRenderParams {
                survey_half: h_ext,
                ..Default::default()
            },
            show_horizon_contours: true,
            contour_opacity: 0.50,
            contour_spacing_world_y,
            contour_origin_world_y,
            background: [0.05, 0.06, 0.09],
        };
        let (rw, rh, mut bgra, ms) = renderer.render_bgra(1280, 800, &params);
        for px in bgra.chunks_exact_mut(4) {
            px.swap(0, 2);
        }
        let img = image::RgbaImage::from_raw(rw, rh, bgra)
            .ok_or_else(|| format!("Invalid RGBA buffer size for {fname}"))?;
        let out_path = probes_dir.join(fname);
        img.save(&out_path)
            .map_err(|e| format!("Failed saving {}: {e}", out_path.display()))?;
        let (w, h, bytes, luma_std) = verify_png_has_visual_content(&out_path)?;
        eprintln!(
            "[headless] 3D snapshot '{}' rendered ({w}x{h}, {:.1} KB, {ms:.1} ms, luma_std={luma_std:.1})",
            out_path.display(),
            bytes as f64 / 1024.0
        );
        titles.push(title);
        paths.push(out_path.clone());
        rendered.push(json!({
            "file": fname,
            "title": title,
            "path": out_path.display().to_string(),
            "kind": "scene_3d",
            "width": w,
            "height": h,
            "bytes": bytes,
            "render_ms": ms,
            "luma_std": luma_std,
            "valid": true,
        }));
    }

    let sheet_inputs: Vec<(&str, PathBuf)> = titles.into_iter().zip(paths.into_iter()).collect();
    let sheet_path = probes_dir.join("00_3d_scene_contact_sheet.png");
    let (sw, sh, sbytes) = compose_master_contact_sheet(&sheet_inputs, &sheet_path)?;
    eprintln!(
        "[headless] Composed 3D scene contact sheet '{}' ({sw}x{sh}, {:.1} KB)",
        sheet_path.display(),
        sbytes as f64 / 1024.0
    );
    rendered.push(json!({
        "file": "00_3d_scene_contact_sheet.png",
        "title": "3D Scene Contact Sheet",
        "path": sheet_path.display().to_string(),
        "kind": "contact_sheet_3d",
        "width": sw,
        "height": sh,
        "bytes": sbytes,
        "valid": true,
    }));
    Ok(rendered)
}

fn verify_undo_redo_roundtrip(kernel: &mut WorkspaceKernel) -> Result<Value, String> {
    let counts_before = (
        kernel.horizons.len(),
        kernel.faults.len(),
        kernel.polygons.len(),
        kernel.geobodies.len(),
        kernel.structures.len(),
    );
    let undo_depth = kernel.undo.undo_len();
    if undo_depth == 0 {
        return Ok(json!({
            "checked": false,
            "reason": "No mutating operator ran prior to --verify-undo",
            "passed": true,
        }));
    }
    let undo_res = kernel.execute(
        "headless",
        AgentCommand::UndoTurn {
            action: "undo".into(),
            turn_id: None,
        },
    )?;
    let counts_after_undo = (
        kernel.horizons.len(),
        kernel.faults.len(),
        kernel.polygons.len(),
        kernel.geobodies.len(),
        kernel.structures.len(),
    );
    // Restore via Redo so subsequent probes/reports/assertions see the full interpreted workspace!
    let redo_res = kernel.execute(
        "headless",
        AgentCommand::UndoTurn {
            action: "redo".into(),
            turn_id: None,
        },
    )?;

    let counts_after_redo = (
        kernel.horizons.len(),
        kernel.faults.len(),
        kernel.polygons.len(),
        kernel.geobodies.len(),
        kernel.structures.len(),
    );
    let passed = counts_after_redo == counts_before;
    if !passed {
        return Err(format!(
            "Undo/Redo invariance failed: before={counts_before:?}, after_undo={counts_after_undo:?}, after_redo={counts_after_redo:?}"
        ));
    }
    eprintln!(
        "[headless] Undo/Redo roundtrip PASSED (before={counts_before:?} -> undo={counts_after_undo:?} -> redo={counts_after_redo:?})"
    );
    Ok(json!({
        "checked": true,
        "passed": true,
        "undo_result": undo_res,
        "redo_result": redo_res,
        "counts_before": counts_before,
        "counts_after_undo": counts_after_undo,
        "counts_after_redo": counts_after_redo,
    }))
}

fn verify_operator_cancellation(
    kernel: &WorkspaceKernel,
    operator_id: &str,
    policy: BackendPolicy,
    tmp_dir: &Path,
) -> Result<Value, String> {
    let cancel_dir = tmp_dir.join("cancel_check");
    std::fs::create_dir_all(&cancel_dir)
        .map_err(|e| format!("Failed creating {}: {e}", cancel_dir.display()))?;
    let mut req = build_operator_request_from_json(
        kernel.catalog.as_ref(),
        operator_id,
        None,
        None,
        None,
        false,
        None,
    )?;
    req.backend_policy = policy;
    let op = kernel
        .catalog
        .resolve_operator(req.operator_id.as_str(), req.backend_policy)
        .map_err(|e| format!("Resolve cancel-test operator '{operator_id}': {e}"))?;
    let ws = kernel.workspace_read_view();
    let cancel = CancelToken::new();
    cancel.cancel();
    let ctx = ExecContext {
        cancel,
        storage: OutputStorage::BrickedDir {
            dir: cancel_dir.clone(),
            brick_dim: DEFAULT_BRICK_DIM,
        },
        ..Default::default()
    };
    let res = op.execute(&req, &ws, &ctx);
    let returned_cancelled = matches!(res, Err(OpError::Cancelled));
    let stray_files: Vec<String> = std::fs::read_dir(&cancel_dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .map(|e| e.file_name().to_string_lossy().to_string())
                .collect()
        })
        .unwrap_or_default();
    let _ = std::fs::remove_dir_all(&cancel_dir);
    if !returned_cancelled || !stray_files.is_empty() {
        return Err(format!(
            "Cancel check failed for '{operator_id}': returned_cancelled={returned_cancelled}, stray_files={stray_files:?}"
        ));
    }
    eprintln!("[headless] Cancel safety PASSED for '{operator_id}' (0 stray files)");
    Ok(json!({
        "operator_id": operator_id,
        "returned_cancelled": true,
        "stray_files": 0,
        "passed": true,
    }))
}

/// Entrypoint for `seistect-gpui --headless ...`. Returns process exit code (`0` = PASS, `1` = FAIL).
pub fn run_cli(args: &[String]) -> i32 {
    match run_cli_inner(args) {
        Ok(passed) => {
            if passed {
                0
            } else {
                1
            }
        }
        Err(err) => {
            eprintln!("[headless] ERROR: {err}");
            1
        }
    }
}

fn run_cli_inner(args: &[String]) -> Result<bool, String> {
    let t_start = Instant::now();
    let Some(mut cfg) = parse_args(args)? else {
        return Ok(true);
    };

    // Optional declarative scenario file merges volume/backend/steps/assertions cleanly
    let mut scenario_steps: Vec<ScenarioStep> = Vec::new();
    if let Some(ref sp) = cfg.script_path {
        let raw = std::fs::read_to_string(sp)
            .map_err(|e| format!("Failed reading scenario {}: {e}", sp.display()))?;
        let sc: ScenarioFile = serde_json::from_str(&raw)
            .map_err(|e| format!("Invalid scenario JSON {}: {e}", sp.display()))?;
        if let Some(v) = sc.volume {
            cfg.volume = v;
        }
        if let Some(b) = sc.backend {
            cfg.backend = b;
        }
        scenario_steps = sc.steps;
        if let Some(a) = sc.assertions {
            cfg.assertions.mojo_loaded |= a.mojo_loaded;
            cfg.assertions.mojo_used |= a.mojo_used;
            if a.min_volumes.is_some() {
                cfg.assertions.min_volumes = a.min_volumes;
            }
            if a.min_faults.is_some() {
                cfg.assertions.min_faults = a.min_faults;
            }
            if a.min_horizons.is_some() {
                cfg.assertions.min_horizons = a.min_horizons;
            }
            cfg.assertions.zero_crossings |= a.zero_crossings;
            if a.min_channels.is_some() {
                cfg.assertions.min_channels = a.min_channels;
            }
            if a.min_margin_polygons.is_some() {
                cfg.assertions.min_margin_polygons = a.min_margin_polygons;
            }
            if a.min_q.is_some() {
                cfg.assertions.min_q = a.min_q;
            }
            if a.min_framework_score.is_some() {
                cfg.assertions.min_framework_score = a.min_framework_score;
            }
            cfg.assertions.framework_passed |= a.framework_passed;
            cfg.assertions.no_contradictions |= a.no_contradictions;
            cfg.assertions.probes_nonempty |= a.probes_nonempty;
        }
    }

    // Fast path: `--list-ops` inspects catalog + Pure-Mojo mount + complete AlgorithmDoc audit
    if cfg.list_ops {
        let (catalog, mojo_info, mojo_log) =
            seis_runtime::build_default_catalog_with_mojo(None, Some(&cfg.workspace_root));
        eprintln!("[headless] {mojo_log}");
        let entries = catalog.catalog(None, None);
        let items: Vec<Value> = entries.into_iter().map(catalog_entry_to_json).collect();
        let mojo_ops: Vec<&str> = items
            .iter()
            .filter(|v| {
                v["backends"]
                    .as_array()
                    .is_some_and(|b| b.iter().any(|x| x.as_str() == Some("MojoCpu")))
            })
            .filter_map(|v| v["id"].as_str())
            .collect();
        let out = json!({
            "mode": "list_ops",
            "total_operators": items.len(),
            "mojo_loaded": mojo_info.is_some(),
            "mojo_log": mojo_log,
            "mojo_operator_ids": mojo_ops,
            "operators": items,
        });
        println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
        if cfg.assertions.mojo_loaded && mojo_info.is_none() {
            eprintln!("[headless] ASSERTION FAILED: --assert-mojo-loaded (Mojo plugin not mounted)");
            return Ok(false);
        }
        return Ok(true);
    }

    std::fs::create_dir_all(&cfg.out_dir)
        .map_err(|e| format!("Failed creating --out-dir {}: {e}", cfg.out_dir.display()))?;
    let volumes_dir = if let Some(ref proj_dir) = cfg.save_project_dir {
        let norm_proj = if proj_dir
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("seistect"))
        {
            proj_dir.clone()
        } else {
            let mut os = proj_dir.as_os_str().to_os_string();
            os.push(".seistect");
            PathBuf::from(os)
        };
        let vdir = norm_proj.join("volumes");
        std::fs::create_dir_all(&vdir)
            .map_err(|e| format!("Failed creating {}: {e}", vdir.display()))?;
        vdir
    } else {
        cfg.out_dir.join("volumes")
    };

    let storage_dir_opt = if cfg.save_project_dir.is_some() {
        Some(volumes_dir.as_path())
    } else {
        match cfg.storage_mode.to_ascii_lowercase().as_str() {
            "memory" | "ram" => None,
            "bricked" | "sbrk" => Some(volumes_dir.as_path()),
            _ => Some(volumes_dir.as_path()),
        }
    };

    eprintln!("[headless] Loading volume '{}' ...", cfg.volume);
    let mut kernel =
        WorkspaceKernel::load_from_volume_spec(&cfg.volume, &cfg.workspace_root, storage_dir_opt)?;
    let vol_path = Path::new(&cfg.volume);
    if vol_path.is_dir() && vol_path.join("project.json").is_file() {
        match crate::project_io::load_project_interp_into_kernel(vol_path, &mut kernel) {
            Ok(msg) => eprintln!("[headless] {msg}"),
            Err(e) => eprintln!("[headless] Note: could not load project interp: {e}"),
        }
    }
    let survey = kernel.volumes.active_store().survey().clone();
    // Auto storage mode keeps small/medium cubes (<= 10M voxels) fast in RAM while streaming
    // multi-GB cubes (like Poseidon) to bounded-memory .sbrk bricks!
    if cfg.save_project_dir.is_none()
        && cfg.storage_mode.eq_ignore_ascii_case("auto")
        && survey.total_samples() <= 10_000_000
    {
        kernel.output_storage = OutputStorage::InMemory;
    }

    let policy = parse_backend_policy(Some(&cfg.backend));
    eprintln!(
        "[headless] Survey '{}' ({}x{}x{}, {:?}) | Backend: {:?} | Storage: {:?} | {}",
        survey.name,
        survey.n_il(),
        survey.n_xl(),
        survey.n_z(),
        survey.z_domain,
        policy,
        match &kernel.output_storage {
            OutputStorage::InMemory => "InMemory",
            OutputStorage::BrickedDir { .. } => "BrickedDir (.sbrk)",
        },
        kernel.mojo_mount_log
    );

    let (job_manager, job_rx) = JobManager::new();
    let mut step_results: Vec<Value> = Vec::new();
    let mut used_mojo_stages: HashSet<String> = HashSet::new();
    let mut last_composite_q: Option<f64> = None;
    let mut rendered_probes: Vec<Value> = Vec::new();
    let mut report_export_res: Option<Value> = None;
    let mut saved_project_msg: Option<String> = None;
    let mut undo_check_res: Option<Value> = None;
    let mut cancel_checks: Vec<Value> = Vec::new();

    if cfg.qc_slices {
        let pre = render_pre_interp_raw_probes(&mut kernel, &cfg.out_dir.join("probes"))?;
        rendered_probes.extend(pre);
    }

    let mut collect_op_telemetry = |rpt: &Value| {
        if let Some(q) = rpt["composite_score_q"].as_f64() {
            last_composite_q = Some(q);
        }
        if let Some(arr) = rpt["used_mojo_stages"].as_array() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    used_mojo_stages.insert(s.to_string());
                }
            }
        }
        if rpt["used_mojo_mhe"].as_bool() == Some(true) {
            used_mojo_stages.insert("MHE_Stack".to_string());
        }
        if rpt["backend"].as_str().is_some_and(|b| b.contains("Mojo")) {
            used_mojo_stages.insert(
                rpt["operator_id"]
                    .as_str()
                    .unwrap_or("mojo_op")
                    .to_string(),
            );
        }
    };

    // 1. Execute scenario steps (if --script provided)
    for step in scenario_steps {
        match step {
            ScenarioStep::Op {
                operator_id,
                params,
                output_name,
                activate,
            } => {
                let inv = OpInvocation {
                    operator_id: operator_id.clone(),
                    params,
                    output_name,
                    activate,
                };
                let rpt =
                    execute_operator_via_job_manager(&mut kernel, &job_manager, &job_rx, &inv, policy)?;
                collect_op_telemetry(&rpt);
                step_results.push(json!({ "type": "op", "operator_id": operator_id, "result": rpt }));
            }
            ScenarioStep::Cmd { command } => {
                let cmd: AgentCommand = serde_json::from_value(command.clone())
                    .map_err(|e| format!("Invalid AgentCommand in script: {e}"))?;
                let res = kernel.execute("headless", cmd)?;
                collect_op_telemetry(&res);
                step_results.push(json!({ "type": "cmd", "result": res }));
            }
            ScenarioStep::RenderProbes => {
                let p = render_contact_sheet_probes(&mut kernel, &cfg.out_dir.join("probes"))?;
                rendered_probes.extend(p);
            }
            ScenarioStep::ExportReport { title } => {
                let rep_dir = cfg.out_dir.join("report");
                let res = kernel.execute(
                    "headless",
                    AgentCommand::ExportReport {
                        output_dir: Some(rep_dir.to_string_lossy().to_string()),
                        title: title.or_else(|| Some(format!("Headless Verification — {}", survey.name))),
                    },
                )?;
                report_export_res = Some(res);
            }
            ScenarioStep::VerifyUndo => {
                undo_check_res = Some(verify_undo_redo_roundtrip(&mut kernel)?);
            }
            ScenarioStep::VerifyCancel { operator_id } => {
                cancel_checks.push(verify_operator_cancellation(
                    &kernel,
                    &operator_id,
                    policy,
                    &cfg.out_dir,
                )?);
            }
        }
    }

    // 1b. Execute CLI `--playbook` files (frozen reproducible workflows with bundled Mojo kernels)
    for pb_path in &cfg.playbook_paths {
        let res = kernel.execute(
            "headless",
            AgentCommand::RunPlaybook {
                playbook_path: Some(pb_path.to_string_lossy().to_string()),
                playbook_json: None,
            },
        )?;
        collect_op_telemetry(&res);
        step_results.push(json!({
            "type": "playbook",
            "path": pb_path.to_string_lossy(),
            "result": res,
        }));
    }

    // 2. Execute CLI `--op` / `--full-survey` invocations
    for inv in &cfg.ops {
        let rpt = execute_operator_via_job_manager(&mut kernel, &job_manager, &job_rx, inv, policy)?;
        collect_op_telemetry(&rpt);
        step_results.push(json!({
            "type": "op",
            "operator_id": inv.operator_id,
            "result": rpt,
        }));
    }

    // 3. Execute CLI `--cmd` invocations
    for raw_cmd in &cfg.cmds {
        let cmd: AgentCommand = serde_json::from_value(raw_cmd.clone())
            .map_err(|e| format!("Invalid AgentCommand JSON: {e}"))?;
        let res = kernel.execute("headless", cmd)?;
        collect_op_telemetry(&res);
        step_results.push(json!({ "type": "cmd", "result": res }));
    }

    // 4. Optional Undo/Redo verification
    if cfg.verify_undo {
        undo_check_res = Some(verify_undo_redo_roundtrip(&mut kernel)?);
    }

    // 5. Optional Cancellation verification
    for op_id in &cfg.verify_cancel_ops {
        cancel_checks.push(verify_operator_cancellation(
            &kernel,
            op_id,
            policy,
            &cfg.out_dir,
        )?);
    }

    // 6. Optional 10-Panel Visual Contact Sheet + Extended Multi-Slice QC Probe Rendering
    if cfg.render_probes {
        let probes_dir = cfg.out_dir.join("probes");
        let p = render_contact_sheet_probes(&mut kernel, &probes_dir)?;
        rendered_probes.extend(p);
        if cfg.qc_slices {
            let ext = render_extended_qc_probes(&mut kernel, &probes_dir)?;
            rendered_probes.extend(ext);
        }
    }

    // 6b. Optional hardware-accelerated 3D scene visual inspection snapshots
    if cfg.render_3d {
        let probes_dir = cfg.out_dir.join("probes");
        let p3d = render_3d_scene_probes(&kernel, &probes_dir)?;
        rendered_probes.extend(p3d);
    }

    // 7. Optional full Markdown + HTML report export
    if cfg.export_report {
        let rep_dir = cfg.out_dir.join("report");
        let title = cfg
            .report_title
            .clone()
            .unwrap_or_else(|| format!("Headless Verification — {}", survey.name));
        let res = kernel.execute(
            "headless",
            AgentCommand::ExportReport {
                output_dir: Some(rep_dir.to_string_lossy().to_string()),
                title: Some(title),
            },
        )?;
        eprintln!(
            "[headless] Exported report -> {} ({} images)",
            res["html_path"].as_str().unwrap_or("?"),
            res["image_count"]
        );
        report_export_res = Some(res);
    }

    // 7b. Optional desktop-compatible `.seistect` project save (plus copy QC screenshots into project exports/)
    if let Some(ref proj_dir) = cfg.save_project_dir {
        let msg = crate::project_io::save_headless_kernel_as_project(
            &kernel,
            proj_dir,
            cfg.project_name.as_deref(),
        )?;
        eprintln!("[headless] {msg}");
        saved_project_msg = Some(msg);
        if cfg.render_probes {
            let src_probes = cfg.out_dir.join("probes");
            let dst_probes = proj_dir.join("exports").join("qc_screenshots");
            if src_probes.is_dir() && std::fs::create_dir_all(&dst_probes).is_ok() {
                if let Ok(rd) = std::fs::read_dir(&src_probes) {
                    for ent in rd.filter_map(|e| e.ok()) {
                        let p = ent.path();
                        if p.extension()
                            .and_then(|s| s.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("png"))
                            && let Some(fname) = p.file_name()
                        {
                            let _ = std::fs::copy(&p, dst_probes.join(fname));
                        }
                    }
                }
            }
        }
    }

    // 8. Final Quantitative Framework Oracle Audit across the real workspace state!
    let fw = kernel.execute("headless", AgentCommand::VerifyFramework)?;
    let total_crossings: usize = fw["horizon_reports"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .map(|r| {
                    r["stratigraphic_crossings"]
                        .as_array()
                        .map_or(0, |c| c.len())
                })
                .sum()
        })
        .unwrap_or(0);
    let contradictions_count = fw["contradictions"]
        .as_array()
        .map_or(0, |a| a.len());
    let fw_score = fw["framework_score"].as_f64().unwrap_or(0.0);
    let fw_passed = fw["passed"].as_bool().unwrap_or(false);

    let volumes_count = kernel.volumes.entries().len();
    let faults_count = kernel.faults.len();
    let horizons_count = kernel.horizons.len();
    let unconformities_count = kernel
        .horizons
        .iter()
        .filter(|h| h.surface_kind.is_unconformity())
        .count();
    let channels_count = kernel
        .structures
        .iter()
        .filter(|s| s.kind.eq_ignore_ascii_case("Channel"))
        .count();
    let closed_margin_polygons = kernel
        .polygons
        .iter()
        .filter(|p| p.category.eq_ignore_ascii_case("Channel") && p.closed && p.vertices.len() >= 4)
        .count();

    // 9. Evaluate Ship-Gate Assertions
    let mut failures: Vec<String> = Vec::new();
    let a = &cfg.assertions;
    if a.mojo_loaded && kernel.mojo_mount.is_none() {
        failures.push(format!(
            "mojo_loaded: Pure-Mojo ABI v3 plugin was NOT mounted ({})",
            kernel.mojo_mount_log
        ));
    }
    if a.mojo_used && used_mojo_stages.is_empty() {
        failures.push(
            "mojo_used: 0 Pure-Mojo stages were dispatched during execution".to_string(),
        );
    }
    if let Some(min_v) = a.min_volumes
        && volumes_count < min_v
    {
        failures.push(format!("min_volumes: got {volumes_count} < required {min_v}"));
    }
    if let Some(min_f) = a.min_faults
        && faults_count < min_f
    {
        failures.push(format!("min_faults: got {faults_count} < required {min_f}"));
    }
    if let Some(min_h) = a.min_horizons
        && horizons_count < min_h
    {
        failures.push(format!("min_horizons: got {horizons_count} < required {min_h}"));
    }
    if a.zero_crossings && total_crossings > 0 {
        failures.push(format!(
            "zero_crossings: detected {total_crossings} horizon crossing(s)"
        ));
    }
    if let Some(min_c) = a.min_channels
        && channels_count < min_c
    {
        failures.push(format!("min_channels: got {channels_count} < required {min_c}"));
    }
    if let Some(min_mp) = a.min_margin_polygons
        && closed_margin_polygons < min_mp
    {
        failures.push(format!(
            "min_margin_polygons: got {closed_margin_polygons} < required {min_mp}"
        ));
    }
    if let Some(min_q) = a.min_q {
        let got_q = last_composite_q.unwrap_or(0.0);
        if got_q < min_q {
            failures.push(format!("min_q: got Q={got_q:.1} < required {min_q:.1}"));
        }
    }
    if let Some(min_fs) = a.min_framework_score
        && fw_score < min_fs
    {
        failures.push(format!(
            "min_framework_score: got {fw_score:.2} < required {min_fs:.2}"
        ));
    }
    if a.framework_passed && !fw_passed {
        failures.push(format!(
            "framework_passed: Framework Oracle did not pass (score={fw_score:.2}, contradictions={contradictions_count})"
        ));
    }
    if a.no_contradictions && contradictions_count > 0 {
        failures.push(format!(
            "no_contradictions: {contradictions_count} Framework Oracle contradiction(s): {}",
            fw["contradictions"]
        ));
    }
    if a.probes_nonempty {
        if rendered_probes.is_empty() {
            failures.push("probes_nonempty: 0 probes were rendered (pass --render-probes)".into());
        } else if rendered_probes.iter().any(|p| p["valid"].as_bool() != Some(true)) {
            failures.push("probes_nonempty: one or more rendered PNG probes failed validity".into());
        }
    }

    let all_passed = failures.is_empty();
    let elapsed_s = t_start.elapsed().as_secs_f64();
    let mut sorted_mojo: Vec<String> = used_mojo_stages.into_iter().collect();
    sorted_mojo.sort();

    let structures_summary: Vec<Value> = kernel
        .structures
        .iter()
        .map(|s| {
            json!({
                "id": s.id,
                "name": s.name,
                "kind": s.kind,
                "status": format!("{:?}", s.status),
                "confidence": s.confidence,
                "focus_grid": s.focus_grid,
                "roi_min": s.roi_min,
                "roi_max": s.roi_max,
                "summary": s.summary,
                "conclusion": s.conclusion,
            })
        })
        .collect();

    let horizons_summary: Vec<Value> = kernel
        .horizons
        .iter()
        .map(|h| {
            let mut sum_z = 0.0f64;
            let mut min_z = f32::INFINITY;
            let mut max_z = f32::NEG_INFINITY;
            let mut cnt = 0usize;
            for &zv in h.z_grid.iter() {
                if zv.is_finite() {
                    let zp = survey.z.start + zv * survey.z.step;
                    sum_z += zp as f64;
                    min_z = min_z.min(zp);
                    max_z = max_z.max(zp);
                    cnt += 1;
                }
            }
            let (mean_z_phys, min_z_phys, max_z_phys) = if cnt > 0 {
                (Some((sum_z / cnt as f64) as f32), Some(min_z), Some(max_z))
            } else {
                (None, None, None)
            };
            json!({
                "name": h.name,
                "surface_kind": format!("{:?}", h.surface_kind),
                "pick_count": cnt,
                "mean_z_phys": mean_z_phys,
                "min_z_phys": min_z_phys,
                "max_z_phys": max_z_phys,
            })
        })
        .collect();

    let report = json!({
        "status": if all_passed { "PASS" } else { "FAIL" },
        "elapsed_secs": elapsed_s,
        "volume_spec": cfg.volume,
        "survey": {
            "name": survey.name,
            "dims": [survey.n_il(), survey.n_xl(), survey.n_z()],
            "z_domain": format!("{:?}", survey.z_domain),
            "inline_bin_size": survey.inline_bin_size,
            "crossline_bin_size": survey.crossline_bin_size,
            "origin_xy": survey.origin_xy,
            "azimuth_deg": survey.azimuth_deg,
            "z_start": survey.z.start,
            "z_step": survey.z.step,
        },
        "mojo": {
            "loaded": kernel.mojo_mount.is_some(),
            "log": kernel.mojo_mount_log,
            "total_ops": kernel.mojo_mount.as_ref().map_or(0, |m| m.total_ops),
            "used_stages": sorted_mojo,
        },
        "summary": {
            "volumes": volumes_count,
            "volume_names": kernel.volumes.entries().iter().map(|e| &e.meta.name).collect::<Vec<_>>(),
            "faults": faults_count,
            "horizons": horizons_count,
            "unconformities": unconformities_count,
            "horizon_crossings": total_crossings,
            "channels": channels_count,
            "closed_channel_margin_polygons": closed_margin_polygons,
            "geobodies": kernel.geobodies.len(),
            "polygons_total": kernel.polygons.len(),
            "structures": kernel.structures.len(),
            "composite_score_q": last_composite_q,
            "framework_score": fw_score,
            "framework_passed": fw_passed,
            "contradictions": contradictions_count,
        },
        "structures": structures_summary,
        "horizons": horizons_summary,
        "framework_oracle": fw,
        "undo_check": undo_check_res,
        "cancel_checks": cancel_checks,
        "probes": rendered_probes,
        "report_export": report_export_res,
        "saved_project": saved_project_msg,
        "steps": step_results,
        "assertion_failures": failures,
    });

    let json_path = cfg.out_dir.join("headless_report.json");
    let pretty = serde_json::to_string_pretty(&report).unwrap_or_default();
    let _ = std::fs::write(&json_path, &pretty);

    eprintln!("\n==================== SEISTECT HEADLESS VERIFICATION ====================");
    eprintln!(
        "Status: {} | Elapsed: {:.2}s | Survey: {} ({}x{}x{})",
        if all_passed { "PASS" } else { "FAIL" },
        elapsed_s,
        survey.name,
        survey.n_il(),
        survey.n_xl(),
        survey.n_z()
    );
    eprintln!(
        "Mojo: loaded={} | used_stages={:?}",
        kernel.mojo_mount.is_some(),
        report["mojo"]["used_stages"]
    );
    eprintln!(
        "Workspace: {} vols | {} faults | {} horizons ({} unconf, {} crossings) | {} channels ({} closed polys) | {} structures",
        volumes_count,
        faults_count,
        horizons_count,
        unconformities_count,
        total_crossings,
        channels_count,
        closed_margin_polygons,
        kernel.structures.len()
    );
    eprintln!(
        "Oracles: Q={} | Framework={:.0}% (passed={}, contradictions={}) | Probes={}",
        last_composite_q
            .map(|q| format!("{q:.1}/100"))
            .unwrap_or_else(|| "n/a".into()),
        fw_score * 100.0,
        fw_passed,
        contradictions_count,
        rendered_probes.len()
    );
    eprintln!("Report JSON: {}", json_path.display());
    if !failures.is_empty() {
        eprintln!("SHIP-GATE FAILURES:");
        for f in &failures {
            eprintln!("  - {f}");
        }
    }
    eprintln!("========================================================================\n");

    println!("{pretty}");
    Ok(all_passed)
}
