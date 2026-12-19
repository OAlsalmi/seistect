# SeisTect

> [!CAUTION]
> # ⚠️ EXPERIMENTAL — EARLY RESEARCH PROTOTYPE
> **SeisTect is heavily experimental software under rapid, active development.**
> - APIs, project schemas, UI modules, Mojo ABI versions, and geophysical algorithms may change or break without notice.
> - Results have **not** been certified for commercial, operational, or drilling decision-making — use for research, experimentation, and learning only.
> - Bug reports, feedback, and pull requests are warmly welcome!

A high-performance, clean-room **Rust + `wgpu` + Zed GPUI** 3D seismic interpretation & **agent-native scientific discovery** workstation — engineered from the ground up for speed, multi-volume composability, live Mojo SIMD plugins, and autonomous AI agent co-presence via MCP.

## Highlights

- **Top Module Ribbon & Clean 3-Zone Workspace**
  - Top Module Ribbon (`Home`, `Seismic Interpretation`, `Attributes`, `Flattening & RGT`, `Wells & Logs`, `Mojo & Kernels`, `Agent & Discovery`) with focused, intentional actions.
  - Pure Left **Input Tree** with strict **Window ↔ Object compatibility** checkboxes (only objects renderable by the active viewport can be toggled; incompatible items are clearly marked).
  - Multi-tab Viewport Canvas with unified **`+ New`** popover supporting 6 specialized window types:
    - **3D Scene** (`Scene3D`) — Depth-tested slices + `R16Float` volume raymarching + lit 3D horizons, faults, wells, point picks, and solid 3D geobody meshes.
    - **2D Section** (`Section2D`) — Inline, Crossline, Depth/Time Slice, Arbitrary Random Line, and **Well-to-Well Composite Traverse** with wiggles and projected overlays.
    - **2D Map** (`Map2D`) — Depth/Time Structure, **Horizon Attribute Extraction**, **Isopach Thickness**, **RGT / Proportional Stratal Slice**, and **Spectral RGB Blending**.
    - **Well Logs** (`WellLogs`) — Explicit multi-well vertical petrophysical display (`GR`, `DT`, `RHOB`, `PHIE`, `AI`, live **Seismic Tie** trace, stratigraphic tops) with opt-in **Pin Well** control and synchronized 3D depth scrubbing.
    - **Wheeler Diagram** (`Wheeler`) — Chronostratigraphic flattened seismic & unconformity hiatus visualization directly from RGT / horizon models.
    - **Crossplot** (`Crossplot`) — Interactive rock-physics & attribute crossplotting (`GR`, `DT`, `RHOB`, `PHIE`, `AI`, Seismic Amplitude) with color-coded third axis and regression overlays.
  - Collapsible **Right Contextual Process Panel** that opens only when a module tool is invoked.
- **Multi-Volume Registry, Structural Dip & Composable Attribute DAG**
  - Manage multiple co-registered 3D cubes simultaneously (Raw Amplitude, Dip-Steered Median, Structural Dip, Azimuth, Similarity/Coherence, Spectral Decomposition bands, RGT/Flattened volumes, Mojo-baked volumes).
  - 3D Gradient Structure Tensor (GST) **Dip/Azimuth/Coherence**, **Dip-Steered Median Filter**, **Dip-Guided 3D MPE Horizon Tracking**, and composable **Attribute DAG** (`AttributeDag`) + **Spectral RGB** blending.
- **Geoscientific Verification Oracles, 3D Geobodies & Hypothesis Staging**
  - Quantitative **Oracles**: Horizon Integrity (spike/tear/loop-skip detection), Quantitative **Well-Tie** (synthetic seismogram correlation & `TimeDepthTable`), and **RGT Monotonicity / Flatness**.
  - 3D Connected-Component **Geobody Extraction** with Gross Rock Volume (GRV), SNR, and exposed-face 3D solid mesh rendering.
  - **Geological Hypothesis Staging** (`Proposed` → `Accepted` / `Rejected`) and autonomous multi-anomaly discovery scanning.
- **Live Agent ↔ GPUI Co-Presence (`seistect-mcp`)**
  - Standalone JSON-RPC 2.0 MCP server exposing **21 geoscientific tools** (inspection, attribute DAGs, MPE tracking, horizon ops, oracles, geobodies, deterministic PNG visual probes, hypothesis proposals, and Mojo kernel verification).
  - **AutoLive IPC** over a per-user Unix domain socket: when `seistect-gpui` is running, MCP tool calls execute directly against the live workstation state with real-time UI updates, provenance logging, and a **Read-Only Lock** toggle for human review — falling back cleanly to headless mode when the GUI is closed.
- **Unified Operator Primitives & Mojo Plugin ABI v3 (`seis-ops` + `seis-runtime`)**
  - Standard extension traits for both **Rust** (`BrickKernel`, `GridKernel2D`, `Operator`) and **Mojo / C Plugin ABI v3** (`mojo/seistect_sdk.mojo` + static JSON manifest + zero-parse `CParamValue` + lock-free cancellation & live progress callbacks) with automatic ABI v1/v2 backwards compatibility.
  - Multi-lane panic-safe **`JobManager`** (`ComputeHeavy`, `InteractiveFast`, `IoStreaming`) with live footer progress bars (`MVox/s`), expandable **Jobs Popover**, RAII `.sbrk` cleanup on cancel, atomic `WorkspaceDelta` Undo commits, tile-fused `OperatorDag`, data-driven Operator Catalog UI, and universal MCP tools (`seistect_list_operators`, `seistect_run_operator`). See **[docs/operator_architecture.md](docs/operator_architecture.md)**.

---

## Architecture

SeisTect is organized into three simple layers so both the desktop workstation and autonomous AI agents run on the exact same geophysical engine:

```mermaid
flowchart TB
    subgraph Top["1. Interfaces (Human + AI Co-Presence)"]
        direction LR
        GPUI["Desktop App — seistect-gpui (Ribbon, Input Tree, 6 Views)"]
        MCP["MCP Agent Server — seistect-mcp (21 Tools)"]
        MCP <-->|"Live Sync (Unix Socket)"| GPUI
    end

    subgraph Mid["2. Shared Core Engine"]
        direction LR
        Interp["Interpretation — seis-interp (Horizons, Wells, RGT, Oracles)"]
        Attrib["Attributes — seis-attrib + mojo/ (Dip, DAG, Mojo SIMD)"]
        Render["3D Renderer — seis-render (wgpu Slices, Meshes, Raymarch)"]
    end

    subgraph Bot["3. Storage & Survey Math"]
        direction LR
        IO["Data I/O — seis-io (SEG-Y, LAS 2.0, .sbrk Bricks)"]
        Core["Core Math — seis-core (Survey Grids, Bricks, Colormaps)"]
    end

    Top --> Mid
    Mid --> Bot
```

> `seis-agent` coordinates commands, provenance, and visual probes between the Interfaces and Core Engine.

### Workspace Crates

| Crate / Dir | Responsibility |
| :--- | :--- |
| [`crates/seis-core`](crates/seis-core) | Survey affine coordinate math (`SurvInfo`, `TrcKeyZSampling`), C-ABI contiguous `VolumeBrick` (`[il][xl][z]`) & 2D `Grid2D` layouts, `SliceData` + histograms, seismic colormaps & transfer functions. |
| [`crates/seis-io`](crates/seis-io) | Out-of-core 2-pass `mmap` streaming SEG-Y reader/writer (auto legacy header detection, IBM/IEEE float32, Int32/Int16), sharded LRU memory-mapped **$64^3$ `BrickedVolume` (`.sbrk`)**, multi-volume `VolumeRegistry`, 2D Random Line & Well-Composite extractors, and Synthetic Basin 3D generator. |
| [`crates/seis-ops`](crates/seis-ops) | Unified algorithm primitives (`BrickKernel`, `GridKernel2D`, `CancelToken`, hierarchical `ProgressReporter`, `SbrkOutputGuard`, `TiledBrickExecutor`, tile-fused `OperatorDag`), multi-backend `OperatorRegistry`, and **Native Plugin ABI v3** (+ automatic ABI v1/v2 shim). |
| [`crates/seis-attrib`](crates/seis-attrib) | Demand-driven `AttributeEngine` with LRU slice cache, 19+ built-in 3D `BrickKernel`s (including 5-cube GST Dip, Dip-Steered Median, `wgpu` GPU Compute shaders), Spectral RGB, and Mojo plugin host. |
| [`crates/seis-interp`](crates/seis-interp) | 3D Horizons with fault-constrained **MPE Auto-Tracker**, OpendTect/Petrel-grade **Fault-Aware Horizon Gridding** (Tensioned Minimum Curvature, Delaunay TIN, Fault IDW), 3D **Fault–Horizon Cutoffs & Heave Polygons**, 2D surface `GridKernel2D` ops, out-of-core Horizon RGT/Wheeler, wells/LAS, Oracles, 3D Geobodies, and Hypothesis Staging. |
| [`crates/seis-runtime`](crates/seis-runtime) | `WorkspaceReadView`, atomic `WorkspaceDelta`, Tier-2 `Operator`, `RuntimeCatalog`, and multi-lane panic-safe `JobManager` unifying UI & agent execution. |
| [`crates/seis-render`](crates/seis-render) | Pure `wgpu` 3D engine: depth-tested slices (`R32Float` bilinear WGSL + live GPU LUT), virtual 3D brick pool raymarching, lit 3D horizon/fault/cutoff/well/geobody meshes, headless `Bgra8Unorm` rendering, and analytic ray-slice picking. |
| [`crates/seis-agent`](crates/seis-agent) | `WorkspaceKernel`, `AgentCommand` + provenance audit log, deterministic PNG visual probes, Unix-socket & loopback HTTP IPC, and standalone **`seistect-mcp`** JSON-RPC 2.0 server (including universal `seistect_list_operators` and `seistect_run_operator`). |
| [`crates/seis-gpui`](crates/seis-gpui) | Flagship native GPU-accelerated Zed-GPUI desktop workstation (`seistect-gpui`): Top Module Ribbon, Pure Input Tree, multi-tab viewports (`Scene3D`, `Section2D`, `Map2D`, `WellLogs`, `Wheeler`, `Crossplot`), multi-job Footer & Jobs Popover, data-driven Operator Catalog UI, Flattener bridge, Export Center, and live IPC Agent Bridge. |
| [`mojo/`](mojo) | Mojo Kernel Studio & **Plugin ABI v3** SDK (`seistect_sdk.mojo`, `seis_kernels_v3.mojo`, `reference_c_v3_plugin.c`) plus legacy ABI v1/v2 templates (`seis_kernels.mojo`, `custom_kernel_template.mojo`). |

---

## Quick Start

### Prerequisites
- **Rust** (Edition 2024; `rustc` / `cargo` 1.85+)
- A Vulkan / Metal / DX12 capable GPU (for `wgpu` + GPUI)
- *Optional*: `clang` / `gcc` or Modular **Mojo** SDK for compiling custom live-reloadable plugins
- *Optional*: Python 3 for external flattening scripts

### Build & Run

```bash
# Run the flagship GPUI workstation (automatically loads the bundled F3 North Sea 3D survey + 4 wells)
cargo run --release --bin seistect-gpui

# Run the MCP server (auto-attaches to a running seistect-gpui session, or runs headless)
cargo run --release --bin seistect-mcp

# Run the full workspace test suite
cargo test --workspace
```

### 3D & 2D Viewport Controls
- **Orbit (3D):** Left-click + drag
- **Pan:** Right-click or Middle-click + drag
- **Zoom / Step:** Mouse wheel (scroll in `Section2D` steps the active Inline / Crossline / Depth Slice)
- **Pick Horizon / Fault / 3D Point:** `Shift + Left-Click` on any visible 3D slice or inside `Section2D` (or select a pick tool from the **Seismic Interpretation** ribbon)
- **Add Windows:** Click **`+ New`** on the viewport tab bar to open any combination of `3D Scene`, `2D Section`, `2D Map`, `Well Logs`, `Wheeler`, or `Crossplot` tabs.

---

## Bundled Open-Source Dataset (Netherlands Offshore F3 Block)

SeisTect ships ready to explore with a real open-source 3D seismic subvolume from the **Netherlands Offshore F3 Block** ([`data/f3/f3_netherlands_3d.sbrk`](data/f3/f3_netherlands_3d.sbrk), memory-mapped $64^3$ bricked cube covering Inlines `100..700`, Crosslines `300..1200`, Depth `1005..1877 m`, CC-BY-SA 3.0 / MIT) alongside **4 real North Sea exploration wells** (`F02-1`, `F06-1`, `F03-4`, `F03-2`) with CWLS LAS 2.0 wireline logs (`GR`, `DT`, `RHOB`, `PHIE`, `AI`) and stratigraphic formation tops.

You can also switch to the procedural **Synthetic Basin 3D** dataset or import your own SEG-Y volumes and LAS 2.0 wells from the **Home** ribbon.

---

## Mojo Custom Kernels & Operator Extensions (Plugin ABI v3)

Open the **Mojo & Kernels** ribbon module to compile, verify, hot-reload, benchmark, and run custom 3D, 2D surface, or global solver plugins — see **[docs/operator_architecture.md](docs/operator_architecture.md)** for the full Rust & Mojo authoring guide:

```bash
# Build the ABI v3 Mojo kernel suite (3D attributes + 2D fault-aware surface smooth):
mojo build --emit shared-lib -I mojo mojo/seis_kernels_v3.mojo -o libseis_mojo_v3.so

# Or build the ABI v3 native C reference demo (3D + 2D + Global 3D Flattener):
clang -O3 -march=native -fPIC -shared mojo/reference_c_v3_plugin.c -lm -o libseis_v3_demo.so

# Legacy ABI v1 builds continue to work automatically via the built-in ABI v1/v2 shim:
./mojo/build.sh --native-c libseis_mojo.so
```

---

## Connecting an AI Agent (`seistect-mcp`)

Configure your MCP client (Claude Desktop, Cursor, Antigravity, etc.) to launch `target/release/seistect-mcp` over stdio:

```json
{
  "mcpServers": {
    "seistect": {
      "command": "/path/to/seistect/target/release/seistect-mcp",
      "args": []
    }
  }
}
```

When `seistect-gpui` is open on the same machine, `seistect-mcp` automatically connects via the live Unix socket bridge so you can watch agent interpretations, horizon picks, attributes, geobodies, and hypotheses appear in real time — and accept or reject them from the **Agent & Discovery** ribbon.

---

## Contributing

Contributions and pull requests are very welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) for development guidelines, architecture conventions, and good areas to contribute.

## License

SeisTect is licensed for **non-commercial use** under the **[PolyForm Noncommercial License 1.0.0](LICENSE)** (`PolyForm-Noncommercial-1.0.0`).

- Permitted: personal use, academic study, research, experimentation, and use by non-commercial / educational / public research organizations.
- Commercial use requires a separate commercial license — please contact the repository owner to request one.

> Required Notice: Copyright 2026 SeisTect Contributors (https://github.com/OAlsalmi/seistect)

The bundled Netherlands Offshore F3 Block seismic & well subset is redistributed under its open-source CC-BY-SA 3.0 / MIT terms (original survey courtesy of dGB Earth Sciences / NLOG).
