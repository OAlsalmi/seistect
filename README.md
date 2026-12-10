# SeisTect

> [!CAUTION]
> # ⚠️ EXPERIMENTAL — EARLY RESEARCH PROTOTYPE
> **SeisTect is heavily experimental software under rapid, active development.**
> - APIs, project schemas, UI modules, Mojo ABI versions, and geophysical algorithms may change or break without notice.
> - Results have **not** been certified for commercial, operational, or drilling decision-making — use for research, experimentation, and learning only.
> - Bug reports, feedback, and pull requests are warmly welcome!

A high-performance, clean-room **Rust + `wgpu` + Zed GPUI** 3D seismic interpretation & **agent-native scientific discovery** workstation — inspired by the geological workflows of **Petrel** and **OpendTect**, engineered from the ground up for speed, multi-volume composability, live Mojo SIMD plugins, and autonomous AI agent co-presence via MCP.

## Highlights

- **Petrel-Style Top Module Ribbon & Clean 3-Zone Workspace**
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
- **Mojo Custom Kernels & Live Hot-Reload (Plugin ABI v1 & v2)**
  - Compile, hot-reload, verify (`verify_kernel_safety` NaN/Inf/bounds harness), benchmark, and bake custom SIMD kernels written in **Mojo** (or ABI-identical native C) into 3D volumes, including **ABI v2 multi-volume** inputs.

---

## Architecture

SeisTect separates **UI & Agent frontends**, **geophysical domain engines**, and **out-of-core storage / native SIMD plugins** into clean workspace crates so both the desktop workstation and autonomous MCP agents run the exact same engine:

```mermaid
flowchart TB
    subgraph Clients["Users & AI Agents"]
        User["Geoscientist (Desktop)"]
        Agent["AI Agent / MCP Client"]
    end

    subgraph Frontends["Frontends & Live Co-Presence"]
        GPUI["seistect-gpui (Zed GPUI Workstation)"]
        MCP["seistect-mcp (JSON-RPC 2.0 MCP Server)"]
        EGUI["seistect (egui Fallback)"]
    end

    subgraph Engine["Core Geophysical & Rendering Engines"]
        AgentCore["seis-agent (Kernel, Provenance, Visual Probes)"]
        Render["seis-render (wgpu 3D Slices, Meshes, Raymarching)"]
        Interp["seis-interp (Horizons, MPE, RGT, Oracles, Geobodies)"]
        Attrib["seis-attrib (Attribute DAG, 3D Dip, Spectral RGB)"]
    end

    subgraph Foundation["Data, Core Math & Native Plugins"]
        IO["seis-io (SEG-Y, .sbrk 64^3 Bricks, VolumeRegistry)"]
        Core["seis-core (Survey Math, VolumeBrick, Colormaps)"]
        Mojo["mojo/ (Hot-Reload SIMD Kernels — ABI v1 & v2)"]
    end

    User --> GPUI
    User -.-> EGUI
    Agent --> MCP
    MCP <-->|"Live Unix Socket IPC (AutoLive)"| GPUI

    GPUI --> Render
    GPUI --> AgentCore
    MCP --> AgentCore
    EGUI --> Render
    EGUI --> Interp

    AgentCore --> Interp
    AgentCore --> Attrib
    AgentCore --> Render
    Render --> IO
    Interp --> Attrib
    Interp --> IO
    Attrib --> IO
    Attrib -->|"C-ABI libloading"| Mojo
    IO --> Core
    Attrib --> Core
    Interp --> Core
    Render --> Core
```

### Workspace Crates

| Crate / Dir | Responsibility |
| :--- | :--- |
| [`crates/seis-core`](crates/seis-core) | Survey affine coordinate math (`SurvInfo`, `TrcKeyZSampling`), C-ABI contiguous `VolumeBrick` layout (`[il][xl][z]`), 2D `SliceData` + histograms, seismic colormaps & transfer functions. |
| [`crates/seis-io`](crates/seis-io) | Pure-Rust SEG-Y Rev 0/1 reader & writer (IBM/IEEE float32, Int32/Int16, EBCDIC/ASCII headers), out-of-core memory-mapped **$64^3$ `BrickedVolume` (`.sbrk`)**, multi-volume `VolumeRegistry`, 2D Random Line & Well-Composite extractors, and Synthetic Basin 3D generator. |
| [`crates/seis-attrib`](crates/seis-attrib) | Demand-driven `AttributeEngine` with LRU slice cache, `RustCpuBackend` (`rayon` + `rustfft`), 3D GST Dip/Azimuth/Coherence & Dip-Steered Median, composable `AttributeDag` + Spectral RGB, and dynamic C-ABI `MojoBackend` (ABI v1 + v2 + safety verifier). |
| [`crates/seis-interp`](crates/seis-interp) | 3D Horizons with Dip-Guided best-first **MPE Auto-Tracker**, Horizon Ops (attribute extraction, isopach, RGT/stratal/Wheeler flattening), Fault Sticks & ribbons, 3D Point Sets, LAS 2.0 well parser, Geoscientific Oracles, 3D Geobodies + exposed-face meshes, and Hypothesis Staging. |
| [`crates/seis-render`](crates/seis-render) | Pure `wgpu` 3D engine: Pass 1 depth-tested slices (`R32Float` manual bilinear WGSL + live GPU LUT & dual-attribute blending) + lit 3D horizon/fault/well/point/geobody meshes; Pass 2 depth-composited 3D `R16Float` volume raymarching; headless `Bgra8Unorm` rendering; analytic ray-slice picking. |
| [`crates/seis-agent`](crates/seis-agent) | `WorkspaceKernel`, `AgentCommand` + provenance audit log, deterministic PNG visual probes, per-user Unix-socket NDJSON IPC bridge, and standalone **`seistect-mcp`** JSON-RPC 2.0 server (21 tools). |
| [`crates/seis-gpui`](crates/seis-gpui) | Flagship native GPU-accelerated Zed-GPUI desktop workstation (`seistect-gpui`): Petrel-style Top Module Ribbon, Pure Input Tree with Window↔Object compatibility, multi-tab viewports (`Scene3D`, `Section2D`, `Map2D`, `WellLogs`, `Wheeler`, `Crossplot`), Contextual Process Panel, Flattener bridge, Export Center, and live IPC Agent Bridge. |
| [`crates/seis-app`](crates/seis-app) | Alternative `eframe` + `egui_dock` + `egui_plot` fallback frontend (`seistect`) sharing the core engine crates. |
| [`mojo/`](mojo) | Mojo Kernel Studio & Plugin ABI v1/v2 (`seis_kernels_abi.h`, `seis_kernels.mojo`, `custom_kernel_template.mojo`, `reference_c_kernels.c`, `build.sh`). |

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

# Run the alternative egui frontend
cargo run --release --bin seistect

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

## Mojo Custom Kernels (ABI v1 & v2)

Open the **Mojo & Kernels** ribbon module to compile, verify, hot-reload, benchmark, and bake custom SIMD seismic kernels live:

```bash
# With Modular Mojo installed:
./mojo/build.sh mojo/seis_kernels.mojo libseis_mojo.so

# Or build the ABI-identical native C reference plugin immediately using clang/gcc:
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
