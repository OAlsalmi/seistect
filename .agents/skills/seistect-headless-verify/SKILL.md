---
name: seistect-headless-verify
description: >-
  Mandatory pre-ship verification workflow running the real SeisTect application
  in headless mode (`seistect-gpui --headless`) on synthetic and real 3D seismic
  data (F3, Poseidon, or custom .sbrk/.segy). Use before shipping any new seismic
  algorithm, operator, Mojo kernel, detector, oracle, or interpretation feature.
---

# SeisTect Headless Application Verification (Ship-Gate Policy)

Never ship an algorithm, operator, Mojo kernel, or interpretation feature based solely on toy unit tests. Every change MUST be verified end-to-end inside the **real SeisTect binary running in headless mode** (`seistect-gpui --headless`) — which exercises the exact desktop runtime stack (auto-mounted Pure-Mojo ABI v3 plugin, multi-lane `JobManager`, bounded-memory `.sbrk` storage, transactional `WorkspaceDelta` commits, Undo/Redo, quantitative Oracles, and annotated visual probe rendering) without requiring Wayland, X11, or a GPU.

## 1. Quick Commands

Build the release binary first (never set global `LD_LIBRARY_PATH` — `mojo/libseis_mojo_v3.so` has its own scoped `RUNPATH`):

```bash
cargo build --release -p seis-gpui
```

### A. List & Audit All Registered Operators (Rust + Pure-Mojo)
```bash
./target/release/seistect-gpui --headless --list-ops --assert-mojo-loaded
```

### B. Verify Any Single New Operator (Synthetic + Cancel + Undo)
```bash
./target/release/seistect-gpui --headless \
  --volume synthetic \
  --op <operator_id> --param key=val \
  --render-probes \
  --verify-undo \
  --verify-cancel <operator_id> \
  --out-dir /tmp/seistect_verify_op \
  --assert-mojo-loaded --assert-probes-nonempty
```

### C. Verify Full 8-Stage Self-Improving Recipe on Synthetic Combined Survey
```bash
./target/release/seistect-gpui --headless \
  --volume synthetic \
  --full-survey \
  --render-probes \
  --verify-undo \
  --verify-cancel seis.detect.full_survey_pipeline \
  --out-dir /tmp/seistect_verify_synth \
  --assert-mojo-loaded --assert-mojo-used \
  --assert-min-volumes 10 --assert-min-faults 1 --assert-min-horizons 2 \
  --assert-zero-crossings --assert-min-channels 1 --assert-min-margin-polygons 1 \
  --assert-no-contradictions --assert-probes-nonempty
```

### D. Verify Full Recipe on Real Netherlands F3 3D + Visual Probe Inspection
```bash
./target/release/seistect-gpui --headless \
  --volume f3 \
  --full-survey \
  --render-probes --export-report \
  --out-dir /tmp/seistect_verify_f3 \
  --assert-mojo-loaded --assert-mojo-used \
  --assert-min-volumes 10 --assert-min-faults 4 --assert-min-horizons 5 \
  --assert-zero-crossings --assert-min-channels 1 --assert-min-margin-polygons 1 \
  --assert-no-contradictions --assert-probes-nonempty
```

### E. Declarative Multi-Step Verification Scenarios (`--script`)
Pass `--script scenario.json` to chain operators, `AgentCommand`s, probe renders, Undo/Cancel checks, and ship-gate assertions in a reproducible JSON spec:
```json
{
  "volume": "f3",
  "backend": "auto",
  "steps": [
    { "type": "op", "operator_id": "seis.detect.full_survey_pipeline", "params": { "self_improve_passes": 2 } },
    { "type": "verify_undo" },
    { "type": "verify_cancel", "operator_id": "seis.interp.mhe_horizon_stack" },
    { "type": "render_probes" },
    { "type": "export_report", "title": "F3 Pre-Ship Verification" }
  ],
  "assertions": {
    "mojo_loaded": true,
    "mojo_used": true,
    "min_volumes": 10,
    "min_faults": 4,
    "min_horizons": 5,
    "zero_crossings": true,
    "min_channels": 1,
    "min_margin_polygons": 1,
    "no_contradictions": true,
    "probes_nonempty": true
  }
}
```

## 2. Mandatory Pre-Ship Checklist

Before declaring any new algorithm or feature ready to ship:
1. **Exit code `0`** from `seistect-gpui --headless` on both `--volume synthetic` and `--volume f3` (or target real `.sbrk`/`.segy`) with strict `--assert-*` ship gates.
2. **Visual inspection**: open and inspect the rendered PNG contact sheet in `<out-dir>/probes/` (`01_original_inline.png`, `02_original_crossline.png`, `03_unfaulted_inline.png`, `04_stratal_zslice_channels.png`, `05_flattened_wheeler_inline.png`, `06_horizon_structure_map.png`) to confirm geological soundness visually (no crossing horizons, faults cutting reflectors cleanly, healed unfaulted throws, valid closed channel polygons).
3. **Runtime parity**: verify `--assert-mojo-loaded` & `--assert-mojo-used` when Mojo kernels are involved, plus `--verify-undo` and `--verify-cancel` for safety.
4. **Full suite green**: `cargo test --workspace --exclude seis-render` and `cargo build --release --workspace` with **0 compiler warnings**.
