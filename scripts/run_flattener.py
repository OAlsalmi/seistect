#!/usr/bin/env python3
"""
SeisTect <-> Flattener (Hale / Wu 2022 + Mojo) Bridge Script.

Reads a contiguous C-order f32 seismic cube `[n_il, n_xl, n_z]` (vertical Z fastest,
matching flattener's `f[i3, i2, i1]` layout!), runs either:
  - method="hale":   LocalSlopeFinder + Flattener (fast slope-only RGT flattening)
  - method="wu2022": IterativeFlattener (slopes + DTW trace correlations, Wu et al. 2022)
with optional unconformity barrier from an interpreted Horizon3D grid, and writes:
  - flattened.f32 : Flattened Wheeler/stratal 3D seismic cube `[n_il, n_xl, n_z]`
  - rgt.f32       : Relative Geologic Time volume `u1` in grid sample units `[n_il, n_xl, n_z]`
  - x1.f32        : Inverse horizon mapping `x1(u)` in grid sample units `[n_il, n_xl, n_z]`
  - metrics.json  : Timings, backend, CG iterations, stretch & convergence summary
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: run_flattener.py <config.json>", file=sys.stderr)
        return 2

    cfg_path = Path(sys.argv[1])
    cfg = json.loads(cfg_path.read_text())

    # Allow pointing at any local flattener checkout if not already editable-installed
    flattener_src = cfg.get("flattener_src")
    if flattener_src and str(flattener_src) not in sys.path:
        sys.path.insert(0, str(flattener_src))

    backend = cfg.get("backend", "mojo")
    os.environ["FLATTENER_BACKEND"] = backend

    from flattener import _kernels as K
    from flattener.flattener import Flattener, Sampling
    from flattener.slopes import LocalSlopeFinder
    from flattener.wu2022 import IterativeFlattener, mean_stretch

    if backend in ("mojo", "numpy", "gpu"):
        try:
            K.set_backend(backend)
        except Exception as exc:
            print(f"[flattener] backend '{backend}' unavailable ({exc}); falling back to auto", file=sys.stderr)
            K.set_backend("auto")

    n_il = int(cfg["n_il"])
    n_xl = int(cfg["n_xl"])
    n_z = int(cfg["n_z"])
    in_path = Path(cfg["input_f32"])
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    f = np.fromfile(in_path, dtype=np.float32).reshape((n_il, n_xl, n_z))
    f = np.ascontiguousarray(f, dtype=np.float32)

    # Optional unconformity barrier from an active SeisTect Horizon3D grid `[n_il, n_xl]`
    barrier = None
    barrier_path = cfg.get("barrier_horizon_f32")
    if barrier_path and Path(barrier_path).exists():
        hor = np.fromfile(barrier_path, dtype=np.float32).reshape((n_il, n_xl))
        b = np.zeros((n_il, n_xl, n_z), dtype=np.float32)
        valid = np.isfinite(hor)
        zi = np.clip(np.round(np.where(valid, hor, 0.0)).astype(np.int64), 0, n_z - 1)
        ii, xx = np.nonzero(valid)
        b[ii, xx, zi[ii, xx]] = 1.0
        barrier = b

    method = cfg.get("method", "hale")
    sigma1 = float(cfg.get("sigma1", 6.0))
    sigma2 = float(cfg.get("sigma2", 6.0))
    slope_s1 = float(cfg.get("slope_sigma1", 6.0))
    slope_s2 = float(cfg.get("slope_sigma2", 2.0))
    pmax = float(cfg.get("pmax", 5.0))
    ep_power = float(cfg.get("ep_power", 4.0))
    weight1 = float(cfg.get("weight1", 0.01))
    wu_niter = int(cfg.get("niter", 3))
    lam = float(cfg.get("lam", 0.01))
    max_lag = int(cfg.get("max_lag", 10))

    s1 = Sampling(n_z, 1.0, 0.0)
    history = []

    if method == "wu2022":
        fl = Flattener(
            weight1=weight1,
            sigma1=sigma1,
            sigma2=sigma2,
            sigma3=sigma2,
            fix_bottom=barrier is None,
            bottom_weight=0.05 if barrier is not None else 0.0,
        )
        itf = IterativeFlattener(
            niter=max(1, wu_niter),
            slope_sigma1=slope_s1,
            slope_sigma2=slope_s2,
            pmax=pmax,
            ep_power=ep_power,
            lam=lam,
            max_lag=max_lag,
            flattener=fl,
        )
        m = itf.flatten(f, s1=s1, barrier=barrier)
        history = itf.history
        cg_iters = sum(int(h.get("cg_iters", 0)) for h in history)
    else:
        lsf = LocalSlopeFinder(slope_s1, slope_s2, pmax=pmax)
        p2, p3, ep = lsf.find_slopes_3d(f, barrier)
        wp = (ep ** np.float32(ep_power)).astype(np.float32)
        fl = Flattener(
            weight1=weight1,
            sigma1=sigma1,
            sigma2=sigma2,
            sigma3=sigma2,
            fix_bottom=barrier is None,
            bottom_weight=0.05 if barrier is not None else 0.0,
        )
        m = fl.mappings_from_slopes(s1, (p2, p3), wp, barrier=barrier)
        cg_iters = int(getattr(fl.info, "niter", 0))

    g = np.ascontiguousarray(m.flatten(f), dtype=np.float32)
    u1 = np.ascontiguousarray(m.u1, dtype=np.float32)
    x1 = np.ascontiguousarray(m.x1, dtype=np.float32)

    elapsed_s = time.perf_counter() - t_start
    stretch = float(mean_stretch(x1))
    sh = m.shifts_s().reshape(-1, n_z)
    p99_shift = float(np.percentile(np.abs(sh - sh.mean(axis=0)), 99))

    g.tofile(out_dir / "flattened.f32")
    u1.tofile(out_dir / "rgt.f32")
    x1.tofile(out_dir / "x1.f32")

    active_backend = "gpu" if K.use_gpu() else ("mojo" if K.use_mojo() else "numpy")
    metrics = {
        "method": method,
        "backend": active_backend,
        "elapsed_ms": round(elapsed_s * 1000.0, 2),
        "shape": [n_il, n_xl, n_z],
        "voxels": n_il * n_xl * n_z,
        "cg_iters": cg_iters,
        "passes": len(history) if history else 1,
        "mean_stretch": round(stretch, 4),
        "p99_shift_samples": round(p99_shift, 2),
        "used_barrier": barrier is not None,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
