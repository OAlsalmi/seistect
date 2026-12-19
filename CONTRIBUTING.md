# Contributing to SeisTect

Thank you for your interest in contributing to **SeisTect**! Pull requests, bug reports, geophysical algorithm implementations, Mojo kernels, and UI/UX refinements are all welcome.

## Development Workflow

1. **Fork** the repository on GitHub and clone your fork locally.
2. **Create a feature branch** from `main`:
   ```bash
   git checkout -b feat/your-feature-name
   ```
3. **Make focused, well-tested changes** adhering to the crate boundaries below.
4. **Verify build & tests with zero warnings** before opening a PR:
   ```bash
   cargo test --workspace
   cargo build --release --bin seistect-gpui --bin seistect-mcp
   ```
5. **Open a Pull Request** against `main` with a clear description of the motivation, behavior changes, and screenshots (for UI/rendering changes).

## Workspace Crate Boundaries

Keep geophysical computation decoupled from UI rendering so both `seistect-gpui` and headless `seistect-mcp` agents automatically benefit from new algorithms:

- **`seis-core`** — Survey geometry, coordinate transforms, `VolumeBrick` & `Grid2D` memory layouts, colormaps. No GUI or I/O dependencies.
- **`seis-io`** — Out-of-core streaming SEG-Y / `.sbrk` bricked volume I/O, `VolumeRegistry`, random-line and well-composite slice extractors.
- **`seis-ops`** — Unified operator & kernel primitives: `BrickKernel`, `GridKernel2D`, `CancelToken` (ABI-safe `AtomicU32`), hierarchical `ProgressReporter`, `SbrkOutputGuard`, `TiledBrickExecutor`, tile-fused `OperatorDag`, multi-backend `OperatorRegistry`, and **Native Plugin ABI v3** (+ automatic v1/v2 shim).
- **`seis-attrib`** — Demand-driven attribute engine, 19+ built-in 3D `BrickKernel`s (including 5-cube GST Dip, Dip-Steered Median, `wgpu` Compute GPU accelerators), Spectral RGB, and Mojo plugin host.
- **`seis-interp`** — Horizons, fault-constrained MPE auto-tracking, fault-aware horizon gridding (Tensioned Minimum Curvature, Delaunay TIN, Fault IDW), 3D fault–horizon cutoffs & heave polygons, 2D `GridKernel2D` surface ops, out-of-core Horizon RGT/Wheeler, wells/LAS, oracles, 3D geobodies, and hypothesis staging.
- **`seis-runtime`** — `WorkspaceReadView`, atomic `WorkspaceDelta`, Tier-2 `Operator`, `RuntimeCatalog`, and multi-lane panic-safe `JobManager` (`ComputeHeavy`, `InteractiveFast`, `IoStreaming`).
- **`seis-render`** — Pure `wgpu` rendering pipeline (headless-capable, virtual 3D brick pool, no UI framework dependencies).
- **`seis-agent`** — `WorkspaceKernel`, provenance tracking, visual PNG probes, Unix-socket / HTTP IPC, and `seistect-mcp` (including universal `seistect_list_operators` and `seistect_run_operator`).
- **`seis-gpui`** — Native Zed-GPUI desktop workstation with multi-job footer progress & Jobs Popover, data-driven Operator Catalog UI, and live IPC Agent Bridge.
- **`mojo/`** — Plugin ABI v3 Mojo SDK (`seistect_sdk.mojo`), ABI v3 kernels (`seis_kernels_v3.mojo`), ABI v3 C reference (`reference_c_v3_plugin.c`), and legacy ABI v1/v2 templates.

## Adding New Algorithms (Rust or Mojo)

Before adding a new seismic attribute, surface filter, structural solver, or Mojo kernel, read **[docs/operator_architecture.md](docs/operator_architecture.md)** (and the workspace agent skill [`.agents/skills/seistect-operators/SKILL.md`](.agents/skills/seistect-operators/SKILL.md)). Implement `BrickKernel`, `GridKernel2D`, `Operator`, or export Plugin ABI v3 so your algorithm automatically receives `.sbrk` streaming, cancellation, progress bars, Undo-safe UI commits, and MCP discovery.

## UI Design Principles (`seis-gpui`)

When contributing to the desktop interface, please preserve these core design invariants:

1. **Top Module Ribbon:** Domain modules and workflow actions live in the top ribbon (`ribbon.rs`), not crammed as tabs or tool buttons inside the left Input Tree.
2. **Pure Input Tree & Strict Compatibility:** The left sidebar shows only workspace data objects, and checkboxes strictly respect the active window's `WindowKind ↔ ObjectKind` compatibility matrix.
3. **Explicit Well Log Selection:** The `WellLogs` window remains explicit by default (users choose/pin wells intentionally rather than forcing opaque preset template bars).
4. **Contextual Right Inspector:** Process configuration panels open on demand and stay collapsible to maximize canvas space.

## Great Areas for PRs

- **Geophysics & Attributes:** Curvature (Kmax/Kmin), GLCM texture, AVO / impedance inversion, time-to-depth domain conversion, structural fault-network modeling.
- **Mojo ABI v3 Kernels:** Multi-tensor 3D, 2D surface, or global volume SIMD/GPU kernels in `mojo/` using `mojo/seistect_sdk.mojo` (with ~1 ns cooperative cancellation and live progress callbacks).
- **Data Formats:** SEG-Y Rev 2.1 edge cases, ZGY / OpenVDS / LAS 3.0 readers, GeoTIFF / CPS-3 / ZMap+ surface exporters.
- **Rendering (`seis-render`):** Multi-volume blending shaders, clipped fault-horizon intersections, lighting/SSAO polish, HiDPI/Wayland/macOS testing.
- **Agent & Discovery (`seis-agent`):** New verification oracles, automated stratigraphic interpretation loops, additional deterministic visual probes.

## License

By contributing to SeisTect, you agree that your contributions will be licensed under the **[PolyForm Noncommercial License 1.0.0](LICENSE)** (`PolyForm-Noncommercial-1.0.0`), as specified in `Cargo.toml`.
