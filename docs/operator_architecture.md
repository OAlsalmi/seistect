# SeisTect Operator & Compute Primitives Guide

This document is the authoritative developer reference for adding new seismic, structural, surface, or flattening algorithms to SeisTect in **Rust**, **wgpu**, or **Mojo / C (Plugin ABI v3)**.

---

## 1. Architecture Overview

![SeisTect Algorithm Execution Lifecycle](images/algorithm_execution_lifecycle.jpg)

SeisTect separates **algorithm contracts & data-parallel kernels** (`seis-ops`) from **workspace orchestration & scheduling** (`seis-runtime`) so that both the native GPUI desktop workstation (`seistect-gpui`) and autonomous AI/MCP agents (`seistect-mcp`) execute the exact same operators with identical validation, progress reporting, cancellation, Undo safety, and `.sbrk` streaming.

```mermaid
flowchart TD
    CORE["seis-core (VolumeBrick, Grid2D, SurvInfo, ColormapPreset)"]
    IO["seis-io (VolumeStore, BrickedVolume, BrickedVolumeWriter, VolumeRegistry)"]
    OPS["seis-ops (BrickKernel, GridKernel2D, CancelToken, ProgressReporter, OperatorDag, ABI v3, OperatorRegistry)"]

    ATTRIB["seis-attrib (37 Built-in 3D BrickKernels, wgpu Compute, AttributeEngine)"]
    INTERP["seis-interp (3 2D GridKernel2Ds, Gridding, Fault Barriers/Cutoffs, Tracking, RGT, Oracles)"]

    RUNTIME["seis-runtime (28 Tier-2 Operators, WorkspaceReadView, WorkspaceDelta, RuntimeCatalog, JobManager)"]
    AGENT["seis-agent (WorkspaceKernel, Annotated Visual Probes, Evidence Gate, GeologicalStory, MCP Prompts)"]
    GPUI["seis-gpui (commit_workspace_delta, Footer/Jobs Popover, Operator Catalog UI, Interactive Story Tour, LiveBridge)"]
    MOJO["Native Plugins (.so/.dylib/.dll — Mojo CPU/GPU or C/C++ via ABI v3 or v1/v2 Shim)"]

    CORE --> IO
    CORE --> OPS
    IO --> OPS
    OPS --> ATTRIB
    OPS --> INTERP
    MOJO -. "dlopen + C-ABI v3" .-> OPS
    ATTRIB --> RUNTIME
    INTERP --> RUNTIME
    RUNTIME --> AGENT
    RUNTIME --> GPUI
    AGENT --> GPUI
```

### Core Guarantee: Define Once, Run Everywhere
Once an algorithm is registered in `OperatorRegistry` / `RuntimeCatalog` (from Rust or via a dynamically loaded Mojo `.so`), it automatically receives:
- **Validation & clamping** from its typed `ParamSpec` schema (`Float`, `Int`, `Bool`, `Enum`, `String`, `RangeF32`)
- **Dual execution** for `BrickKernel`s: `<16 ms` minimal-halo interactive 2D/3D slicing (`AttributeEngine::get_slice_for_operator`) **and** out-of-core `.sbrk` streaming with 1-tile lookahead prefetch (`TiledBrickExecutor::execute_volume`)
- **Cooperative cancellation** (`CancelToken`, backed by ABI-safe `Arc<AtomicU32>` with ~1 ns check overhead inside Mojo/C loops) + **RAII partial `.sbrk` cleanup** (`SbrkOutputGuard`)
- **Hierarchical staged progress** (`ProgressReporter` / `ProgressScope`, 30 Hz throttled UI updates, throughput `MVox/s`, footer progress bar, and expandable Jobs Popover)
- **Multi-lane scheduling & panic isolation** (`JobManager`: `ComputeHeavy` serialized FIFO, `InteractiveFast` 3-way concurrent, `IoStreaming` serialized, `catch_unwind` isolation)
- **Atomic UI commits** (`commit_workspace_delta`: automatic Undo snapshot, upserts, derived `dirty_*` render flags, provenance log, toast, and MCP reply)
- **Zero-boilerplate discovery**: auto-generated parameter widgets in the **Operator Catalog** panel (accessible from both the **Attributes** and **Mojo Studio** tabs), dynamic `Ctrl+K` Command Palette entries, non-intrusive **`ⓘ Math & Ref`** formulation/citation popovers (`AlgorithmDoc`), tile-fused `OperatorDag` composability, and MCP `seistect_list_operators` / `seistect_run_operator`.

---

## 2. The Three Algorithm Primitives

### 2.1 Tier 1A — `BrickKernel` (3D Volumes & Multi-Output Attributes)

Implement `KernelMeta` + `BrickKernel` (`crates/seis-ops/src/kernel.rs`) for any N-input → M-output 3D volume algorithm:

- **`TilePattern::Pointwise`** — zero halo (`il_pad = xl_pad = z_pad = 0`).
- **`TilePattern::Stencil3D { il_pad, xl_pad, z_pad }`** — `64³` brick streaming with automatic halo padding & output trimming (e.g., RMS, Similarity, Sobel, Bilateral, 5-cube GST Dip, Dip-Steered Median).
- **`TilePattern::TraceColumn { il_pad, xl_pad }`** — `64×64×n_z` vertical column streaming so full-Z FFT/Hilbert/Bandpass/GSD/RAI traces are never split vertically.

```rust
use std::sync::Arc;
use seis_core::{ColormapPreset, SurvInfo};
use seis_io::VolumeRole;
use seis_ops::{
    BrickKernel, BrickView, BrickViewMut, DisplayHints, ExecutionHint, JobClass,
    KernelCtx, KernelMeta, OpError, OperatorCategory, OperatorDescriptor,
    OperatorId, ParamMap, ParamSpec, PortSpec, SafetyTier,
};

pub struct MyGainKernel {
    desc: OperatorDescriptor,
}

impl MyGainKernel {
    pub fn new() -> Self {
        Self {
            desc: OperatorDescriptor {
                id: OperatorId::new("seis.attrib.my_gain"),
                version: 1,
                name: "My Gain".into(),
                category: OperatorCategory::AmplitudeEnergy,
                description: "Multiplies seismic trace amplitude by a constant gain.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Seismic")],
                outputs: vec![PortSpec::volume_styled(
                    "out",
                    "Scaled",
                    VolumeRole::Attribute,
                    ColormapPreset::PetrelRwb,
                    true,
                )],
                params: vec![ParamSpec::float("gain", "Gain", 2.0, 0.1, 10.0)],
                execution: ExecutionHint::Pointwise,
                display: DisplayHints::default(),
                aliases: vec!["my_gain".into()],
                doc: None, // Optional inline AlgorithmDoc; built-ins also resolve via seis_ops::docs
            },
        }
    }
}

impl KernelMeta for MyGainKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.desc
    }
}

impl BrickKernel for MyGainKernel {
    type Prepared = f32;

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let r = params.resolve_against(&self.desc.params)?;
        Ok(r.get_f32("gain", 2.0))
    }

    fn eval_tile(
        &self,
        gain: &Self::Prepared,
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        let src = inputs[0].data;
        let dst = &mut outputs[0].data;
        for i in 0..src.len() {
            if (i & 4095) == 0 {
                ctx.check_cancelled()?;
            }
            dst[i] = src[i] * *gain;
        }
        Ok(())
    }
}
```

Register once in `crates/seis-attrib/src/kernels.rs`:
```rust
registry.register_brick_kernel(Arc::new(MyGainKernel::new()));
```

### 2.2 Tier 1B — `GridKernel2D` (2D Horizons & Surface Filters)

Implement `KernelMeta` + `GridKernel2D` (`crates/seis-ops/src/kernel.rs`) for 2D `[il][xl]` horizon operations (`NaN` = unpicked). The runtime automatically builds and passes an optional continuous `FaultMask2DView<'_>` from all visible 3D `FaultSurface`s, handles Undo checkpointing, and refreshes 2D/3D meshes on commit.

See `HorizonDespikeKernel`, `FaultAwareSurfaceSmoothKernel`, and `HorizonCurvature2DKernel` in `crates/seis-interp/src/kernels.rs`. Read-only diagnostic surface kernels (`SafetyTier::ReadOnly`) compute curvature/morphometric stats without mutating the horizon's elevation grid.

Register once in `crates/seis-interp/src/kernels.rs`:
```rust
registry.register_grid_kernel(Arc::new(MySurfaceKernel::new()));
```

### 2.3 Tier 2 — `Operator` (Global Solvers & Multi-Domain Algorithms)

Implement `Operator` (`crates/seis-runtime/src/operator.rs`) directly when an algorithm spans full volumes, structural graphs, horizons + faults + wells, or custom output combinations:

- `descriptor(&self) -> &OperatorDescriptor`
- `validate(&self, req: &OperatorRequest, ws: &WorkspaceReadView) -> Result<(), OpError>` (fast synchronous preflight before spawning a worker)
- `plan(&self, req: &OperatorRequest, ws: &WorkspaceReadView) -> Result<ExecutionPlan, OpError>` (optional cost/streaming estimator)
- `execute(&self, req: &OperatorRequest, ws: &WorkspaceReadView, ctx: &ExecContext) -> Result<WorkspaceDelta, OpError>`

See `crates/seis-runtime/src/builtin_ops.rs`, `extra_ops.rs`, and `phase3_ops.rs` (including Colored Inversion, Ant Tracking, Smooth DTW Well-Tie, Multi-Attribute PCA, Seismic Facies SOM/K-Means, and Multi-Horizon Global RGT).

Register once in `build_default_catalog` (`crates/seis-runtime/src/builtin_ops.rs`):
```rust
catalog.register_operator(Arc::new(MyDomainOperator::new()));
```

---

## 3. Mojo & Native C/C++ Plugin ABI v3

Plugins written in **Mojo** (CPU SIMD or GPU) or **C/C++** compile to a standard shared library (`.so` / `.dylib` / `.dll`) and mount dynamically into `OperatorRegistry` without recompiling SeisTect. Legacy ABI v1/v2 libraries remain supported via an automatic compatibility shim in `crates/seis-ops/src/abi_v3.rs`.

### 3.1 Required & Optional C-ABI v3 Symbols

| Symbol | Required | Purpose |
| :--- | :--- | :--- |
| `seis_plugin_abi_version() -> u32` | Yes | Returns `3` (`SEIS_PLUGIN_ABI_V3`). |
| `seis_plugin_manifest_json(out_len: *mut usize) -> *const u8` | Yes | Returns static UTF-8 JSON array of operator descriptors (loaded once at mount). |
| `seis_op_prepare(op_idx, params, n_params, survey, ctx, out_handle) -> i32` | Optional | Allocates persistent per-run state (FFT plans, scratch buffers, GPU handles) once across all tiles. |
| `seis_op_execute(op_idx, handle, inputs, n_in, outputs, n_out, params, n_params, ctx) -> i32` | Yes | Executes one tile (`BrickKernel` / `GridKernel2D`) or full global solve (`GlobalVolume`). |
| `seis_op_destroy(op_idx, handle)` | If `prepare` exported | Deterministic teardown called via RAII `MojoPreparedGuard` before library unload. |

### 3.2 Status Codes & Wire Types (`mojo/seistect_sdk.mojo`)

- **Status codes:** `SEIS_OK = 0`, `SEIS_ERR_CANCELLED = 1`, `SEIS_ERR_INVALID = -1`, `SEIS_ERR_RUNTIME = -2`.
- **`CExecContext`:** `{ abi_version, cancel_flag: *const u32, progress_cb, log_cb, user_data }`.
  - Check `is_cancelled(ctx)` inside hot trace/inline loops (~1 ns atomic/volatile load) and return `SEIS_ERR_CANCELLED`.
  - Invoke `progress_cb(user_data, done, total, stage_cstr)` for live progress updates (automatically throttled to ≤30 Hz on the Rust side).
- **`CTensorView` / `CTensorViewMut`:** Zero-copy typed tensors supporting `VolumeBrick3D = 0`, `Grid2D = 1`, `Curve1D = 2`, and `Mask2DU8 = 3` (continuous fault wall mask).
- **`CParamValue`:** Zero-parse typed parameter slot array matching the declaration order of `params` in your manifest (`param_f32`, `param_int`, `param_bool`).

### 3.3 Minimal Mojo ABI v3 Example

Import `mojo/seistect_sdk.mojo` (full multi-operator examples live in `mojo/seis_kernels_v3.mojo` and `mojo/reference_c_v3_plugin.c`):

```mojo
from algorithm import parallelize
from memory import UnsafePointer
from seistect_sdk import (
    CExecContext, CParamValue, CTensorView, CTensorViewMut,
    SEIS_ERR_CANCELLED, SEIS_ERR_INVALID, SEIS_OK, SEIS_PLUGIN_ABI_V3,
    is_cancelled, param_f32,
)

alias MANIFEST_JSON: String = """[
  {
    "id": "mojo.custom.tanh_gain",
    "name": "Mojo Tanh Gain",
    "category": "custom",
    "description": "Soft-clipping seismic gain in Mojo SIMD",
    "backend": "mojo_cpu",
    "execution": { "kind": "pointwise" },
    "inputs":  [{ "key": "seismic", "label": "Seismic", "kind": "volume3d" }],
    "outputs": [{ "key": "out", "label": "Output", "kind": "volume3d", "default_colormap": "PetrelRwb", "symmetric": true }],
    "params":  [{ "key": "drive", "label": "Drive", "type": "float", "default": 2.0, "min": 0.2, "max": 8.0 }]
  }
]"""

@export("seis_plugin_abi_version", ABI="C")
fn seis_plugin_abi_version() -> UInt32:
    return SEIS_PLUGIN_ABI_V3

@export("seis_plugin_manifest_json", ABI="C")
fn seis_plugin_manifest_json(out_len: UnsafePointer[Int]) -> UnsafePointer[UInt8]:
    var bytes = MANIFEST_JSON.as_bytes()
    if out_len:
        out_len[] = len(bytes)
    return bytes.unsafe_ptr()

@export("seis_op_execute", ABI="C")
fn seis_op_execute(
    op_idx: Int,
    handle: UnsafePointer[NoneType],
    inputs: UnsafePointer[CTensorView],
    n_in: Int,
    outputs: UnsafePointer[CTensorViewMut],
    n_out: Int,
    params: UnsafePointer[CParamValue],
    n_params: Int,
    ctx: UnsafePointer[CExecContext],
) -> Int32:
    if op_idx != 0 or n_in < 1 or n_out < 1:
        return SEIS_ERR_INVALID
    if is_cancelled(ctx):
        return SEIS_ERR_CANCELLED
    var drive = param_f32(params, n_params, 0, 2.0)
    var inp = inputs[0]
    var out = outputs[0]
    var n_il = inp.shape0
    var n_xl = inp.shape1
    var n_z = inp.shape2
    var src = inp.as_f32()
    var dst = out.as_f32()

    @parameter
    fn worker(t_idx: Int):
        if is_cancelled(ctx):
            return
        var il = t_idx // n_xl
        var xl = t_idx % n_xl
        var off = inp.offset3d(il, xl, 0)
        var doff = out.offset3d(il, xl, 0)
        for z in range(n_z):
            var v = src[off + z] * drive
            dst[doff + z] = v / (1.0 + abs(v))

    parallelize[worker](n_il * n_xl)
    return SEIS_ERR_CANCELLED if is_cancelled(ctx) else SEIS_OK
```

### 3.4 Compiling & Hot-Reloading Plugins

```bash
# Compile a Mojo ABI v3 plugin
mojo build --emit shared-lib -I mojo mojo/seis_kernels_v3.mojo -o libseis_mojo_v3.so

# Or compile the ABI-identical C reference demo (3D + 2D + Global Flattener)
clang -O3 -march=native -fPIC -shared mojo/reference_c_v3_plugin.c -lm -o libseis_v3_demo.so
```

- **Backend Overrides:** Exporting an existing canonical ID (such as `"seis.attrib.rms_energy"` or `"seis.surface.fault_smooth"`) attaches a `MojoCpu` / `MojoGpu` backend alongside the built-in `RustCpu` backend. `BackendPolicy` (`AutoFastest`, `PreferMojo`, `PreferGpu`, `Force(...)`) selects which implementation runs.
- **Hot-Reload Safety:** Every registered kernel and active `MojoPreparedGuard` holds an `Arc<LoadedPlugin>`. Replacing a plugin swaps registry entries cleanly while any in-flight background job finishes safely against the previous library handle.

---

## 4. Tile-Fused `OperatorDag`

Chained 3D `BrickKernel` pipelines (e.g., `Bandpass -> Envelope -> Custom Gain`, mixing Rust, wgpu, and Mojo backends) can run **tile-fused** via `seis_ops::OperatorDag::execute_fused`:
- Automatically sums cumulative `(il_pad, xl_pad, z_pad)` halos and `needs_full_z` across all nodes.
- Streams one halo-padded brick or vertical column at a time through the entire DAG and writes only the final output straight to `.sbrk` via `SbrkOutputGuard`.

---

## 5. Agent-First Interpretation Suite, Oracles & MCP Discovery

SeisTect ships **68 built-in operators** (37 3D `BrickKernel`s, 3 2D `GridKernel2D`s, and 28 Tier-2 `Operator`s), all carrying non-intrusive `AlgorithmDoc` formulations and citations (`ⓘ Math & Ref`). Autonomous agents automatically discover and invoke every built-in and hot-loaded operator via two core MCP tools (no per-algorithm MCP glue required):

- **`seistect_list_operators`** (`category?`, `backend?`) — returns canonical IDs, descriptions, input/output ports, available backends, JSON parameter schemas, and mathematical documentation (`doc`: `overview`, `formula`, `interpretation_guide`, `references`).
- **`seistect_run_operator`** (`operator_id`, `inputs?`, `params?`, `output_name?`, `activate?`, `backend_policy?`) — validates, dispatches onto the live desktop `JobManager` (with footer progress bar, canvas HUD, and Cancel) or headless `WorkspaceKernel`, commits `WorkspaceDelta` atomically, and returns structured JSON results.

### Oracle-Gated Geophysical Interpretation & `GeologicalStory`
- **Fault vs. Bedding Discrimination (`seis.interp.extract_faults`, `verify_fault_oracle`):** Enforces 3D PCA sheet planarity (`<= 0.40`), minimum dip (`>= 28°`), cross-cutting bedding angle on **both** fault sides, and dip-compensated cross-fault seismic reflector breaks — rejecting dipping reflectors, unconformities, border artifacts, and volumetric salt/noise blobs.
- **Unconformity-First Continuous Horizons (`seis.interp.auto_stratigraphy`):** Tracks angular unconformities first, then enforces dynamic 3D fault barriers (`DynamicFaultBarrier3D`), unconformity bounds, and O(1) geobody occupancy exclusion (`GeobodyOccupancyGrid`). Every unpicked boundary is explicitly classified (`FaultCutoff`, `UnconformityTruncation`, `OnlapDownlap`, `StratigraphicPinchout`, `BodyContact`, `SurveyEdge`, `LowSnrDropout`), and only compact enclosed conformable `LowSnrDropout` holes are healed.
- **Falsification-First Detectors & Framework Oracle (`seis.interp.full_survey`, `seis.qc.framework_oracle`, `seistect_verify_framework`):** Dead-mute exclusion and coherent host-rock halo checks prevent false salt/DHI claims on salt-free or AGC volumes; `verify_stratigraphic_framework_oracle` cross-validates faults, horizons, cutoffs, and cross-fault block waveform correlations. Multi-GB volumes execute via Nyquist-safe balanced out-of-core reconnaissance strides (`read_recon_volume`) and lift geometries cleanly to full survey coordinates.
- **Visual Agent Eyes, Anti-Hallucination Evidence Gate & Story (`seistect_render_visual_probe`, `seistect_manage_story`):** Annotated inline/crossline/Z-slice PNG probes render physical axes, calibrated colorbars, fault intersections, horizon polylines with termination badges, pitch-aware solid geobodies, closures, and wells. Promoting any structure to `Confirmed` requires grounded oracle/probe evidence; `seistect://workspace/story` and MCP workflow prompts (`full_seismic_interpretation`, `qc_and_falsify_interpretation`, `author_geological_story`) expose the structured 5-chapter `GeologicalStory` directly to MCP clients and the interactive GPUI **Geological Story Tour** reader.

---

## 6. Verification Harness

Before committing a new operator:
1. Run `seis_ops::verify_brick_kernel(kernel, reference_opt, ...)` to check for `0 NaN/Inf`, throughput (`MVox/s`), and numerical parity against `RustCpu`.
2. Verify cancellation returns `OpError::Cancelled` and leaves zero temporary `.sbrk` files.
3. Run the full workspace checks:
   ```bash
   cargo test --workspace
   cargo build --release --workspace
   ```
