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

- **`seis-core`** — Survey geometry, coordinate transforms, `VolumeBrick` memory layout, colormaps. No GUI or I/O dependencies.
- **`seis-io`** — SEG-Y / `.sbrk` bricked volume I/O, `VolumeRegistry`, random-line and well-composite slice extractors.
- **`seis-attrib`** — Demand-driven attribute engine, 3D dip/coherence, `AttributeDag`, Spectral RGB, and Mojo/C ABI v1 & v2 plugin host.
- **`seis-interp`** — Horizons, MPE auto-tracking, RGT/Wheeler/horizon ops, faults, wells/LAS, geoscientific verification oracles, 3D geobodies, and hypothesis staging.
- **`seis-render`** — Pure `wgpu` rendering pipeline (headless-capable, no GPUI or egui dependencies).
- **`seis-agent`** — `WorkspaceKernel`, provenance tracking, visual PNG probes, Unix-socket IPC, and the `seistect-mcp` server.
- **`seis-gpui`** — Flagship Zed-GPUI desktop workstation.
- **`seis-app`** — Alternative `egui` frontend.
- **`mojo/`** — C-ABI headers (`seis_kernels_abi.h`), Mojo SIMD kernels, and reference C implementations.

## UI Design Principles (`seis-gpui`)

When contributing to the desktop interface, please preserve these core design invariants:

1. **Petrel-style Top Module Ribbon:** Domain modules and workflow actions live in the top ribbon (`ribbon.rs`), not crammed as tabs or tool buttons inside the left Input Tree.
2. **Pure Input Tree & Strict Compatibility:** The left sidebar shows only workspace data objects, and checkboxes strictly respect the active window's `WindowKind ↔ ObjectKind` compatibility matrix.
3. **Explicit Well Log Selection:** The `WellLogs` window remains explicit by default (users choose/pin wells intentionally rather than forcing opaque preset template bars).
4. **Contextual Right Inspector:** Process configuration panels open on demand and stay collapsible to maximize canvas space.

## Great Areas for PRs

- **Geophysics & Attributes:** Curvature (Kmax/Kmin), GLCM texture, AVO / impedance inversion, time-to-depth domain conversion, structural fault-network modeling.
- **Mojo ABI v2 Kernels:** Multi-volume SIMD kernels in `mojo/` (e.g., dip-steered fault enhancement, spectral balancing, acoustic impedance estimation).
- **Data Formats:** SEG-Y Rev 2.1 edge cases, ZGY / OpenVDS / LAS 3.0 readers, GeoTIFF / Petrel CPS-3 / ZMap+ surface exporters.
- **Rendering (`seis-render`):** Multi-volume blending shaders, clipped fault-horizon intersections, lighting/SSAO polish, HiDPI/Wayland/macOS testing.
- **Agent & Discovery (`seis-agent`):** New verification oracles, automated stratigraphic interpretation loops, additional deterministic visual probes.

## License

By contributing to SeisTect, you agree that your contributions will be licensed under the **[PolyForm Noncommercial License 1.0.0](LICENSE)** (`PolyForm-Noncommercial-1.0.0`), as specified in `Cargo.toml`.
