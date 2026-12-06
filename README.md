# SeisTect

A high-performance, clean-room Rust + `wgpu` 3D seismic interpretation workstation inspired by the core architecture of [OpendTect](https://github.com/OpendTect/OpendTect) — capturing its essential seismic engine without 25 years of legacy C++/Qt/OSG boilerplate.

## Workspace Architecture

| Crate / Dir | OpendTect Equivalent | Responsibility |
| :--- | :--- | :--- |
| `crates/seis-core` | `Basic` (`SurvInfo`, `TrcKeyZSampling`), `ColTab` | Survey affine coordinate math, C-ABI contiguous `VolumeBrick` layout (`[il][xl][z]`), 2D `SliceData` + histograms, seismic colormaps & transfer functions. |
| `crates/seis-io` | `Seis` (`CBVS`, SEG-Y) | Pure-Rust SEG-Y Rev 0/1 reader & writer (IBM float32, IEEE float32, Int32/Int16, EBCDIC/ASCII header decoder), out-of-core memory-mapped **$64^3$ `BrickedVolume` (`.sbrk`)**, **2D Random Line** traverse extractor, and a built-in **Synthetic Basin 3D** generator. |
| `crates/seis-attrib` | `AttributeEngine` + `Attributes` | Demand-driven `AttributeEngine` with stepout halos, LRU slice cache, `RustCpuBackend` (`rayon` + `rustfft`), and dynamic C-ABI `MojoBackend` (`libloading`). Includes Raw Amplitude, Hilbert Envelope, Instantaneous Phase/Frequency, RMS Energy, Bandpass Filter, and Multi-trace Similarity/Coherence. |
| `crates/seis-interp` | `EarthModel` + `MPEEngine` + `Well` | 3D Horizons with best-first priority-queue **MPE seed-based auto-tracker** (Peak/Trough/Zero-Crossing + parabolic sub-sample refinement + cross-correlation fault stop), OpendTect ASCII horizon & point-set export, Fault Sticks & ribbon surfaces, **3D Point Sets & Picks** (`PickPoint3D` / `PointSet3D`), LAS 2.0 well-log parser, and synthetic wells `EXP-1` & `APP-2`. |
| `crates/seis-render` | `visBase` + `visSurvey` | Pure `wgpu` 3D engine: Pass 1 depth-tested slices (portable `R32Float` manual bilinear WGSL, live GPU LUT + dual-attribute blending) + lit 3D horizon/fault/well/point-marker meshes; Pass 2 **depth-composited 3D `R16Float` volume raymarching** with amplitude deadband & sub-volume crop box; zero-copy `Bgra8Unorm` headless rendering; analytic ray-slice picking. |
| `crates/seis-gpui` | Flagship Zed-GPUI Shell | Native GPU-accelerated Zed-style desktop UI (`gpui 0.2.2`) with non-blocking background GPU render worker + 65% interactive scaling / auto-HiDPI refinement, **Hierarchical Object Tree** (Seismic Surveys, Surfaces, Faults, Point Sets, Wells & Logs), **Workspace View Switcher** (`3D Scene`, `3D + 2D`, `2D Section`, `Log View`), interactive **2D Inline/Crossline/Z-Slice Window** (wiggles + projected horizons/faults/wells/points), and vertical **Petrophysical Well Log View** with live **Seismic Tie** track. |
| `crates/seis-app` | Alternative `egui` Shell | `eframe` + `egui_dock` + `egui_plot` fallback frontend sharing all 5 core engine crates. |
| `mojo/` | Mojo Kernel Studio & Plugin ABI v1 | `seis_kernels.mojo` (5 custom SIMD geophysical kernels + 2 accelerated built-ins), `custom_kernel_template.mojo`, `seis_kernels_abi.h`, `reference_c_kernels.c` (ABI-identical native C reference), and `build.sh`. Supports live hot-reload, auto-generated UI parameter sliders, and 3D volume baking. |

## Running

### Flagship GPUI Workstation (Recommended)
```bash
cargo run --release --bin seistect-gpui
```

### Alternative `egui` Frontend
```bash
cargo run --release --bin seistect
```

### 3D & 2D Controls
- **Orbit:** Left-click + drag
- **Pan:** Right-click or Middle-click + drag
- **Zoom:** Mouse wheel (scroll in 2D Window steps the active Inline/Crossline/Z-Slice)
- **Pick Horizon / Fault / 3D Point:** `Shift + Left-Click` on any visible 3D slice or inside the **2D Section Window** (or switch the Mode pill to **Horizon** / **Fault** / **Point**)
- **Workspace Views:** Switch between `3D Scene`, `3D + 2D`, `2D Section`, and `Log View` in the top header, or click `2D` / `Logs` directly on items in the **Object Tree**.

### Quick Tour (Built-in Real Netherlands Offshore F3 Block 3D + 4 Real Wells)
SeisTect automatically boots with the **real open-source Netherlands Offshore F3 Block 3D seismic survey** (`data/f3/f3_netherlands_3d.sbrk`, memory-mapped $64^3$ bricked cube covering Inlines `100..700`, Crosslines `300..1200`, Depth `1005..1877 m`, CC-BY-SA 3.0 / MIT) and **4 real North Sea exploration wells** (`F02-1`, `F06-1`, `F03-4`, `F03-2` with real `GR`, `DT`, `RHOB`, `PHIE`, `AI` wireline LAS 2.0 logs and formation markers). You can also switch back to Synthetic Basin 3D anytime from **Data → Switch to Synthetic Basin 3D**.

1. **Object Tree (Left Sidebar):** Expand **Seismic Surveys**, **Surfaces & Horizons** (`Mid-Miocene Unc. (MMU)` & `Top Chalk / Base Tertiary`), **Faults**, **Point Sets & Picks** (`F02-1 Gas Sand Tie`, `F06-1 Foreset Clinoform`, `F03-4 Mid-Miocene Unc.`, `NE Zechstein Salt Diapir`), and **Wells & Logs** (`F02-1`, `F06-1`, `F03-4`, `F03-2`).
2. **2D Section Window (`3D + 2D` or `2D Section`):** Inspect any real F3 Inline, Crossline, or Depth Slice with optional wiggle traces and projected wells, horizons, faults, and landmarks; click to cross-navigate or `Shift + Click` to pick directly in 2D.
3. **Petrophysical Well Log View (`Log View`):** Compare all 4 real North Sea wells across vertical Depth (m) tracks (`GR`, `DT`, `RHOB`, `PHIE`, `AI`), real stratigraphic tops, and a live **Seismic Tie** trace extracted directly along each 3D wellbore; drag vertically to scrub the synchronized 3D Depth Slice.
4. **MPE Auto-Tracking & Attributes:** `Shift + Click` on any bright F3 reflector to drop another seed and re-track live; enable **Overlay Attribute** → **Similarity / Coherence** to illuminate polygonal faults, clinoform edges, and the NE Zechstein salt diapir.
5. **Exports & Project Save (`Export` / `Save` in Header):** Export 3D/2D/Random PNG figures, Computed Attribute SEG-Y, OpendTect Horizons & Fault Sticks, CWLS LAS 2.0 wells, `.stproj.json` project files, or a one-click Deliverable Bundle.

## Mojo Custom Kernels & Live Hot-Reload (Plugin ABI v1)

Open the **Mojo** tab in SeisTect's left sidebar to compile, hot-reload, tune, benchmark, and bake custom SIMD seismic kernels live into the app:

- **Built-in Mojo Suite (`mojo/seis_kernels.mojo`)**:
  - 5 custom kernels with auto-generated UI sliders: **Mojo AGC Gain**, **Mojo 3D Sobel Fault**, **Mojo Sweetness (DHI)**, **Mojo Bilateral Denoise**, and **Mojo Spectral Sharpen**.
  - 2 accelerated built-in overrides: `seis_mojo_rms_energy` and `seis_mojo_similarity`.
- **Write Your Own Custom Kernel**: Click **`+ New .mojo`** in Mojo Studio (copies `mojo/custom_kernel_template.mojo` → `mojo/my_custom_kernel.mojo`), edit the SIMD math, and enable **`Auto-Watch .mojo on Save`** or click **`Compile & Hot-Reload .mojo`**.
- **Bake into 3D Volume**: Any custom kernel can be baked across the entire 3D seismic cube (with one-click **`Restore Original Survey Volume`**) to transform the 3D volume cloud, 2D sections, well seismic tie, and MPE horizon auto-tracker.

### CLI Build Commands
```bash
# With Modular Mojo installed:
./mojo/build.sh mojo/seis_kernels.mojo libseis_mojo.so

# Or test the exact same C-ABI v1 dynamic plugin pipeline immediately using clang/gcc:
./mojo/build.sh --native-c libseis_mojo.so
```
