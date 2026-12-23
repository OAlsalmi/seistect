# SeisTect State Storage, CoW Undo & Project Save Architecture

![SeisTect State Storage & Project Save Flow](images/state_and_project_save.jpg)

---

## 1. Live State in Memory (RAM)

Active session state lives on the main UI thread inside `SeisWorkstation` (`crates/seis-gpui/src/state.rs`) across four layers:

- **`VolumeRegistry`:** Lightweight memory-mapped (`Mmap`) `.sbrk` handles with a bounded CLOCK brick cache — multi-GB seismic cubes stay on disk rather than in RAM (see [`sbrk_bricked_format.md`](sbrk_bricked_format.md)).
- **Interpretations:** `Horizon3D`, `FaultSurface`, `WellBore`, `PointSet3D`, `Polygon3D`, `Geobody3D`, `GeologicalHypothesis`, `GeologicalStructure`, and `GeologicalSynthesis`.
- **UI & Viewports:** Open 2D/3D tabs, split panes, camera pose, colormaps, display parameters, and the bounded `WorkspaceUndoStack`.
- **AI Agent State:** Chat history, persistent geological memory, and provenance log.

### Live-RAM Bounds: CoW 5-Step Undo, RLE Geobodies & Cold-Paged Horizons
- **Copy-on-Write (CoW) 5-Step Undo:** Heavy arrays (`Horizon3D::z_grid`, `draped_attr`, `confidence_grid`, `provenance_grid`, `termination_grid`, `termination_ref_ids`) are backed by **`CowVec<T>`** (`Arc<Vec<T>>` in `crates/seis-core/src/cow_vec.rs`), and `WorkspaceUndoStack` is capped at **`DEFAULT_MAX_UNDO_STEPS = 5`** (`crates/seis-agent/src/undo.rs`). Checkpoints share all unchanged buffers in **O(1)** with **0 bytes copied**.
- **RLE-Compressed Geobodies (`VoxelRuns`):** `Geobody3D::voxels` stores sorted, merged vertical Z-runs `[il, xl, z_start, z_len]` inside `CowVec<VoxelRun>` (`crates/seis-core/src/voxel_runs.rs`) and persists to compact binary `interp/geobodies/*.rle` (with automatic fallback for legacy JSON), shrinking solid salt/channel geobodies by **10×–60×** in RAM and on disk.
- **Cold-Paged Hidden Horizons & Derived Cache Eviction:** Large hidden horizons (`visible == false` across all tabs, `>= 65,536` cells) stay lazy-loaded on project open and evict their dense `.f32` grids back to `interp/horizons/*.f32` via `sync_horizon_residency()`, reloading on demand in `< 5 ms`. Derived `draped_attr` buffers are automatically dropped whenever a horizon is not in `AmplitudeDraped` shading mode.

---

## 2. Atomic Project Save Flow (`Ctrl+S`)

Every metadata and binary write uses `write_bytes_atomic()` (`crates/seis-io/src/project.rs`): **write `.tmp` → `fsync()` → atomic `rename()`**, so a crash mid-save never corrupts an existing project file.

1. **Flush RAM volumes:** Any newly computed in-memory cubes spill once to immutable `volumes/*.sbrk`.
2. **Save interpretations:** Dense horizon elevation grids write to little-endian binary `interp/horizons/*.f32` alongside `horizons.json`, plus `faults.json`, `pointsets.json`, `polygons.json`, `wells.json`, `geobodies.json`, `hypotheses.json`, `structures.json`, `synthesis.json`, and `story.json`.
3. **Save Agent & UI layout:** Persists `agent/chat_history.json`, `agent/geology_memory.json`, `agent/provenance.jsonl`, and `state/layout.json`.
4. **Write `project.json` LAST:** The schema-v3 master manifest acts as the final atomic commit marker.
5. **Cleanup & recents:** Removes stale `state/autosave.json`, sweeps deferred garbage files, and updates the global `recent_projects.json` list.

*(Periodic crash recovery writes only `state/autosave.json` and never rewrites `.sbrk` volumes. **Save As** copies assets into the new `.seistect` directory and re-opens all `Mmap` handles before releasing the old scratch folder.)*

---

## 3. On-Disk `.seistect` Directory Layout

```text
my_survey.seistect/
├── project.json              # Master manifest (schema v3) & active display settings
├── volumes/
│   └── *.sbrk                # Immutable bricked seismic & attribute cubes (with 3 LODs)
├── interp/
│   ├── horizons.json         # Horizon metadata, seeds & cached pick counts
│   ├── horizons/*.f32        # Binary little-endian elevation grids (lazy-loaded when hidden)
│   ├── geobodies.json        # Geobody metadata (no inline voxels)
│   ├── geobodies/*.rle       # Compact binary SGB1 vertical RLE voxel spans
│   ├── faults.json
│   ├── wells.json
│   ├── polygons.json
│   ├── structures.json
│   ├── hypotheses.json
│   ├── synthesis.json
│   └── story.json
├── agent/
│   ├── chat_history.json
│   ├── geology_memory.json
│   └── provenance.jsonl
└── state/
    ├── layout.json           # Tabs, splits, camera & panel layout
    ├── autosave.json         # Lightweight periodic recovery snapshot
    └── .lock                 # Active session lock
```
