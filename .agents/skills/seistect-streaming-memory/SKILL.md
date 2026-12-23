---
name: seistect-streaming-memory
description: >-
  Bounded-memory .sbrk streaming and UI-thread responsiveness rules for SeisTect.
  Use whenever adding or modifying any volume reader, seismic attribute, spectral/GSD
  probe, horizon/well/polygon extraction, 2D/3D UI view, SEG-Y export, or MCP/agent
  command, or when diagnosing OOM kills (systemd-oomd) or UI freezes on multi-GB
  bricked seismic volumes.
---

# SeisTect Bounded-Memory Streaming & Non-Blocking UI Guide

SeisTect stores multi-GB 3D seismic cubes on disk as `SEISBRK2` `.sbrk` brick files (`BrickedVolume` keeps a bounded CLOCK cache of 256–1024 bricks). Calling `store.read_brick(TrcKeyZSampling::full(&survey))` or `store.read_brick(survey.full_sampling())` defeats brick streaming by decoding the entire cube into a single contiguous `Vec<f32>` in RAM (e.g., 6+ GB per copy on Poseidon), which triggers `systemd-oomd` kills and freezes the GPUI main thread.

## 1. Hard Invariants

1. **Zero unguarded full-cube reads:** Never call `read_brick(TrcKeyZSampling::full(...))` or `read_brick(survey.full_sampling())` unless gated by `survey.total_samples() <= 16_000_000` (or `recon.strides == [1, 1, 1]`).
2. **Never hold multiple temporary cubes simultaneously:** Immediately `drop()` intermediate `VolumeBrick`s once their 2D horizon map, statistics, or output bricks have been extracted.
3. **Never block the GPUI UI thread:** In `crates/seis-gpui/src/agent_bridge.rs`, every compute, detection, QC, probe-rendering, or volume-reading `AgentCommand` MUST run via `self.submit_operator_job(...)` or `self.submit_closure_job(...)` on `JobManager` (`ComputeHeavy` / `InteractiveFast`) — never synchronously on the UI thread via `domain_view_mut().execute(...)`.
4. **Never pin multi-GB cubes in RAM:** Keep large outputs disk-backed in `.sbrk` (`BrickedVolumeWriter` / `OutputStorage::BrickedDir`) and enforce the `<= 1 GiB` cap on manual RAM pinning.

## 2. Choose the Right Streaming Primitive

| Task | Required API / Pattern | Peak RAM | Fidelity |
| :--- | :--- | :--- | :--- |
| **Single trace snap / pick** | `store.read_brick(TrcKeyZSampling { il_start: il, il_end: il + 1, xl_start: xl, xl_end: xl + 1, z_start: 0, z_end: n_z })` | ~4 KB | Bit-exact |
| **Single 2D slice (IL / XL / Z)** | `store.read_slice(SliceAxis::..., idx)` | ~4 MB | Bit-exact |
| **Well tie / frequency sweep** | `seis_runtime::read_well_local_brick(store, &survey, well)` | < 1 MB | Bit-exact |
| **Horizon / stratal attribute or draped amplitude** | `seis_runtime::extract_horizon_attribute_streaming_store(store, &survey, horizon, mode, ctx)` or `64×64` brick columns (`DEFAULT_BRICK_DIM`) | < 16 MB | Bit-exact |
| **Spectral QC / GSD RGB / tuning (needs native Z Hz)** | `seis_runtime::read_recon_volume_full_z(store, &survey, 2_500_000..3_000_000, ctx)` + `seis_attrib::compute_gsd_rgb_fused_bricks(...)` | ~12–48 MB | Native Z Nyquist (`s_z = 1`) |
| **3D detection, structure scan, MPE, ant-tracking, salt/DHI, polygon stats** | `seis_runtime::read_recon_volume(store, &survey, 4_200_000..12_000_000, ctx)` (streams 1 strided inline at a time via `read_slice`) + lift outputs back to full survey | ~19–48 MB | Anti-aliased recon, full-grid coordinates |
| **Full-resolution 3D attribute volume, Mojo bake, SEG-Y attr export, saved GSD cubes** | `seis_attrib::compute_attribute_to_sbrk(...)` or `BrickedVolumeWriter` streaming `64×64×n_z` columns with `compute_gsd_rgb_fused_into(...)` | ~16–64 MB | 100% full-res on disk |

## 3. Coordinate Lifting Checklist (When `recon.strides != [1, 1, 1]`)

Whenever an algorithm runs on `ReconVolume`:
1. Scale input seeds, horizons, faults, polygons, and `InterpGridRegion` down by `recon.strides = [s_il, s_xl, s_z]` before running.
2. Only reuse existing full-res auxiliary cubes (Dip, Coherence) when `recon.strides == [1, 1, 1]` (`reuse_full`).
3. Lift every output back to full survey coordinates clamped to `[n_il - 1, n_xl - 1, n_z - 1]`:
   - Horizons: `lift_horizon_to_full` (or `ri = fi / s_il`, `rx = fx / s_xl`, `z * s_z`)
   - Faults / structures / geobodies: `lift_fault_to_full`, `lift_structure_to_full`, `lift_geobody_to_full` (in `crates/seis-runtime/src/extra_ops.rs`)
   - Hypothesis `focus_grid`: multiply each axis by `strides[k]` and clamp.

## 4. Verification & Audit Checklist

Run these checks after any volume-reading, operator, or UI change:

1. **Audit full-cube reads across the desktop app:**
   ```bash
   rg -n "read_brick.*full" crates/seis-gpui/src/ crates/seis-runtime/src/
   ```
   Confirm every single match is strictly guarded by `reuse_full` (`strides == [1, 1, 1]`), `<= 16_000_000` samples, or `<= 1 GiB` pin cap.
2. **Verify streaming parity regression test & full test suite:**
   ```bash
   cargo test -p seis-runtime bounded_memory_streaming_helpers
   cargo test --workspace --exclude seis-render
   cargo build --release --workspace
   ```
   Confirm **0 compiler warnings** and **0 test failures**.
