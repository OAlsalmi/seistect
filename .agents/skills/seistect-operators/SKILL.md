---
name: seistect-operators
description: >-
  Standard guide for adding new seismic, structural, surface, or flattening algorithms
  to SeisTect in either Rust or Mojo. Use whenever adding a new 3D seismic attribute,
  2D horizon/surface filter, global solver, Mojo Plugin ABI v3 kernel, tile-fused DAG,
  or background compute job with progress bar, cancellation, UI commit, and MCP discovery.
---

# Adding Algorithms & Operators to SeisTect

Every new algorithm in SeisTect — whether implemented in **Rust**, **wgpu**, or **Mojo (Plugin ABI v3)** — MUST plug into the unified `seis-ops` / `seis-runtime` operator architecture instead of adding ad-hoc enums, manual `thread::spawn` loops, or copy-pasted UI/MCP boilerplate.

For complete API details, wire structs, and architecture diagrams, see [docs/operator_architecture.md](../../../docs/operator_architecture.md).

## 1. Choose the Right Primitive

| Algorithm Archetype | Rust Trait | Mojo ABI v3 `execution.kind` | Automatic Capabilities |
| :--- | :--- | :--- | :--- |
| **3D Volume / Attribute** (N volumes in → M volumes out) | `KernelMeta` + `BrickKernel` (`crates/seis-ops/src/kernel.rs`) | `"pointwise"`, `"stencil3d"`, `"trace_column"` | `<16 ms` live slice eval, 1-tile prefetch `.sbrk` streaming, RAII abort, DAG tile fusion, auto-UI, MCP |
| **2D Horizon / Surface** (grids + optional fault barrier mask) | `KernelMeta` + `GridKernel2D` (`crates/seis-ops/src/kernel.rs`) | `"surface2d"` | Continuous fault barrier mask injection, Undo checkpoint, 2D/3D mesh refresh, auto-UI, MCP |
| **Global / Multi-Domain Solver** (whole cube, topology, horizons + faults) | `Operator` (`crates/seis-runtime/src/operator.rs`) | `"global_volume"` | Multi-lane `JobManager`, atomic `WorkspaceDelta`, Undo, provenance, live previews, MCP |

## 2. Standard Procedure — Adding a Rust Algorithm

1. **Choose the crate:**
   - 3D volume/attribute `BrickKernel` → `crates/seis-attrib/src/kernels.rs` (or a sibling module).
   - 2D surface `GridKernel2D` → `crates/seis-interp/src/kernels.rs`.
   - Multi-domain Tier-2 `Operator` → `crates/seis-runtime/src/builtin_ops.rs`.
2. **Define a stable namespaced `OperatorId`:**
   - Convention: `seis.<domain>.<name>` (e.g., `seis.attrib.glcm_entropy`, `seis.surface.curvature_2d`, `seis.interp.auto_fault`).
3. **Implement lifecycle methods cleanly:**
   - Declare inputs, outputs, and typed `ParamSpec`s in `OperatorDescriptor`.
   - Perform one-time setup (FFT plans, lookup tables, parsed config) in `prepare()`.
   - Honor cooperative cancellation via `ctx.check_cancelled()?` inside outer loops.
   - Report staged work via `ctx.progress.set_units(done, total)` or `ctx.scope(start, end, "Stage")`.
   - For `.sbrk` outputs inside custom Tier-2 `Operator`s, wrap writers in `SbrkOutputGuard` so cancel/error/panic never leaves partial files.
   - Never mutate `SeisWorkstation` from worker threads; return an immutable `WorkspaceDelta`.
4. **Register once:**
   - Register in `register_builtin_attribute_kernels` (`seis-attrib`), `register_builtin_surface_kernels` (`seis-interp`), or `build_default_catalog` (`seis-runtime/src/builtin_ops.rs`).
   - Do **not** add manual `thread::spawn` or per-operator UI/MCP boilerplate — the Operator Catalog card, `Ctrl+K` Command Palette, `seistect_list_operators`, and `seistect_run_operator` pick it up automatically.

## 3. Standard Procedure — Adding a Mojo Algorithm (Zero Rust Changes)

1. **Import the SDK:** `from seistect_sdk import (...)` (`mojo/seistect_sdk.mojo`). Use `mojo/seis_kernels_v3.mojo` as the reference template (or `mojo/reference_c_v3_plugin.c` for C/C++).
2. **Export the ABI v3 symbols:**
   - `seis_plugin_abi_version() -> UInt32` returning `3`.
   - `seis_plugin_manifest_json(out_len) -> UnsafePointer[UInt8]` returning a static UTF-8 JSON array of `OperatorDescriptor`s.
   - `seis_op_execute(op_idx, handle, inputs, n_in, outputs, n_out, params, n_params, ctx) -> Int32`.
   - Optional `seis_op_prepare` + `seis_op_destroy` for persistent per-run scratch or GPU buffers (guaranteed RAII cleanup via `MojoPreparedGuard`).
3. **Follow ABI v3 safety rules:**
   - Read parameters by manifest slot index via `param_f32` / `param_int` / `param_bool` (zero JSON parsing per tile).
   - Poll `is_cancelled(ctx)` in outer loops and immediately return `SEIS_ERR_CANCELLED` (`1`).
   - Emit finite values only (no `NaN`/`Inf` on 3D volume outputs; `NaN` is reserved for unpicked cells on `Grid2D`).
   - Reuse an existing canonical ID (e.g., `"seis.attrib.rms_energy"`) to provide a faster Mojo backend override, or use `"mojo.<domain>.<name>"` for a new operator.
4. **Build & hot-reload:**
   ```bash
   mojo build --emit shared-lib -I mojo mojo/my_kernel.mojo -o libmy_kernel.so
   ```
   Load or hot-reload in **Mojo Studio** (or mount via `LoadedPlugin::load` + `OperatorRegistry::mount_plugin`).

## 4. Verification Checklist

1. **Unit & parity tests:** For any `BrickKernel`, verify zero NaN/Inf and (when accelerating an existing Rust op) parity via `seis_ops::verify_brick_kernel`.
2. **Cancellation & streaming tests:** Verify pre-cancelled `CancelToken` returns `OpError::Cancelled` and leaves no partial `.sbrk` files.
3. **Full workspace check:**
   ```bash
   cargo test --workspace
   cargo build --release --workspace
   ```
   Confirm 0 compiler warnings and 0 test failures before finishing.
