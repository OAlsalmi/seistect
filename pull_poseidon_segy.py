#!/usr/bin/env python3
"""Stream a chunk-aligned 3D subvolume from TGS Poseidon Open Data (MDIO/Zarr on AWS S3)
and write a standard SEG-Y Rev 1 (IEEE float32, big-endian) 3D cube.
"""

import argparse
import struct
import sys
import time
from pathlib import Path

import numpy as np
import s3fs
import zarr

BUCKET_PREFIX = "tgs-opendata-poseidon"
DEFAULT_VOLUME = "full_stack_agc.mdio"
DEFAULT_OUT = "/home/oaa/Projects/project_m/segy_data/poseidon_3d/poseidon_full_stack_agc_1024x1024.segy"

# Chunk-aligned 1024x1024 center subvolume (128-aligned: 8x8 chunks, 100% live traces)
DEFAULT_IL_START = 1152
DEFAULT_IL_END = 2176
DEFAULT_XL_START = 2048
DEFAULT_XL_END = 3072


def build_textual_header(volume: str, il_min: int, il_max: int, xl_min: int, xl_max: int,
                         n_il: int, n_xl: int, ns: int, dt_us: int) -> bytes:
    lines = [
        "C01 CLIENT: OPEN DATA - CONOCOPHILLIPS / GEOSCIENCE AUSTRALIA / TGS",
        f"C02 SURVEY: POSEIDON 3D AUSTRALIA ({volume})",
        "C03 SOURCE: s3://tgs-opendata-poseidon (AWS Open Data Registry, MDIO v1)",
        "C04 FORMAT: SEG-Y REV 1.0, 4-BYTE IEEE FLOATING POINT (BIG-ENDIAN, CODE 5)",
        f"C05 SUBVOLUME: {n_il} INLINES x {n_xl} CROSSLINES ({n_il * n_xl:,} TRACES)",
        f"C06 INLINE RANGE: {il_min} - {il_max} (STEP 1)",
        f"C07 CROSSLINE RANGE: {xl_min} - {xl_max} (STEP 1)",
        f"C08 SAMPLES/TRACE: {ns}  SAMPLE INTERVAL: {dt_us} US ({dt_us // 1000} MS)  0-{(ns - 1) * dt_us // 1000} MS",
        "C09 TRACE HEADER BYTE LOCATIONS (1-BASED, BIG-ENDIAN):",
        "C10   BYTES  71- 72: COORDINATE SCALAR (INT16, -100 => DIVIDE BY 100)",
        "C11   BYTES  73- 76: SOURCE X (SCALED CDP-X, METERS)",
        "C12   BYTES  77- 80: SOURCE Y (SCALED CDP-Y, METERS)",
        "C13   BYTES  89- 90: COORDINATE UNITS (1 = METERS)",
        "C14   BYTES 115-116: SAMPLES IN TRACE (UINT16)",
        "C15   BYTES 117-118: SAMPLE INTERVAL IN US (UINT16)",
        "C16   BYTES 181-184: CDP X (INT32, SCALED BY BYTES 71-72)",
        "C17   BYTES 185-188: CDP Y (INT32, SCALED BY BYTES 71-72)",
        "C18   BYTES 189-192: INLINE 3D (INT32)",
        "C19   BYTES 193-196: CROSSLINE 3D (INT32)",
        "C20 CONVERTED DIRECTLY FROM CLOUD MDIO/ZARR STORE.",
    ]
    while len(lines) < 39:
        lines.append(f"C{len(lines) + 1:02d}")
    lines.append("C40 END TEXTUAL HEADER")
    text = "".join(line[:80].ljust(80) for line in lines[:40])
    ebcdic = text.encode("cp500")
    assert len(ebcdic) == 3200
    return ebcdic


def build_binary_header(ns: int, dt_us: int) -> bytes:
    hdr = bytearray(400)
    struct.pack_into(">iii", hdr, 0, 1, 1, 1)              # job, line, reel
    struct.pack_into(">hh", hdr, 12, 1, 0)                 # data traces/ens, aux traces/ens
    struct.pack_into(">HHHH", hdr, 16, dt_us, dt_us, ns, ns)  # dt, orig dt, ns, orig ns
    struct.pack_into(">hhh", hdr, 24, 5, 1, 4)             # fmt=5 IEEE f32, fold=1, sort=4 stacked
    struct.pack_into(">h", hdr, 54, 1)                     # measurement system: 1 = meters
    struct.pack_into(">HHH", hdr, 300, 0x0100, 1, 0)       # Rev 1.0, fixed length=1, ext hdrs=0
    return bytes(hdr)


def build_trace_record_dtype(ns: int) -> np.dtype:
    # Exact 240-byte SEG-Y Rev 1 trace header + ns big-endian float32 samples
    return np.dtype(
        {
            "names": [
                "tracl", "tracr", "fldr", "tracf",
                "cdp", "cdpt", "trid",
                "scalco", "sx", "sy", "gx", "gy", "counit",
                "delrt", "ns", "dt",
                "cdpx", "cdpy", "iline", "xline",
                "samples",
            ],
            "formats": [
                ">i4", ">i4", ">i4", ">i4",
                ">i4", ">i4", ">i2",
                ">i2", ">i4", ">i4", ">i4", ">i4", ">i2",
                ">i2", ">u2", ">u2",
                ">i4", ">i4", ">i4", ">i4",
                f">({ns},)f4",
            ],
            "offsets": [
                0, 4, 8, 12,
                20, 24, 28,
                70, 72, 76, 80, 84, 88,
                108, 114, 116,
                180, 184, 188, 192,
                240,
            ],
            "itemsize": 240 + ns * 4,
        }
    )


def fetch_with_retry(fn, label: str, attempts: int = 5):
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt == attempts:
                raise
            wait = 2 * attempt
            print(f"  [retry {attempt}/{attempts}] {label} failed ({exc}); sleeping {wait}s...", flush=True)
            time.sleep(wait)


def main():
    parser = argparse.ArgumentParser(description="Pull Poseidon 3D MDIO from AWS S3 and convert to SEG-Y.")
    parser.add_argument("--volume", default=DEFAULT_VOLUME)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--il-start", type=int, default=DEFAULT_IL_START)
    parser.add_argument("--il-end", type=int, default=DEFAULT_IL_END)
    parser.add_argument("--xl-start", type=int, default=DEFAULT_XL_START)
    parser.add_argument("--xl-end", type=int, default=DEFAULT_XL_END)
    args = parser.parse_args()

    out_path = Path(args.out)
    part_path = out_path.with_suffix(out_path.suffix + ".part")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fs = s3fs.S3FileSystem(anon=True, client_kwargs={"region_name": "us-west-2"})
    store = s3fs.S3Map(root=f"{BUCKET_PREFIX}/{args.volume}", s3=fs, check=False)
    root = zarr.open_consolidated(store, mode="r")

    inlines_all = root["inline"][:]
    crosslines_all = root["crossline"][:]
    time_ms = root["time"][:]
    ns = int(len(time_ms))
    dt_us = int(round(float(time_ms[1] - time_ms[0]) * 1000.0))

    il_slice = inlines_all[args.il_start:args.il_end]
    xl_slice = crosslines_all[args.xl_start:args.xl_end]
    n_il = len(il_slice)
    n_xl = len(xl_slice)
    total_traces = n_il * n_xl
    expected_bytes = 3600 + total_traces * (240 + ns * 4)

    print(f"Source: s3://{BUCKET_PREFIX}/{args.volume}", flush=True)
    print(f"Output: {out_path} ({expected_bytes / (1024**3):.2f} GiB)", flush=True)
    print(f"Inlines:    {int(il_slice[0])}..{int(il_slice[-1])} (count={n_il})", flush=True)
    print(f"Crosslines: {int(xl_slice[0])}..{int(xl_slice[-1])} (count={n_xl})", flush=True)
    print(f"Time axis:  {int(time_ms[0])}..{int(time_ms[-1])} ms (ns={ns}, dt={dt_us} us)", flush=True)

    rec_dtype = build_trace_record_dtype(ns)
    chunk_il = int(root["seismic"].chunks[0])  # 128

    t0 = time.time()
    trace_seq = 1
    written_traces = 0

    with open(part_path, "wb") as fout:
        fout.write(
            build_textual_header(
                args.volume,
                int(il_slice[0]), int(il_slice[-1]),
                int(xl_slice[0]), int(xl_slice[-1]),
                n_il, n_xl, ns, dt_us,
            )
        )
        fout.write(build_binary_header(ns, dt_us))

        slab_starts = list(range(args.il_start, args.il_end, chunk_il))
        n_slabs = len(slab_starts)

        for slab_idx, i0 in enumerate(slab_starts, start=1):
            i1 = min(i0 + chunk_il, args.il_end)
            slab_n_il = i1 - i0
            slab_t0 = time.time()
            print(
                f"[Slab {slab_idx}/{n_slabs}] Fetching inlines {int(inlines_all[i0])}..{int(inlines_all[i1 - 1])} "
                f"(idx {i0}:{i1}, xl {args.xl_start}:{args.xl_end})...",
                flush=True,
            )

            hdrs = fetch_with_retry(
                lambda: root["headers"][i0:i1, args.xl_start:args.xl_end],
                f"headers slab {slab_idx}",
            )
            seis = fetch_with_retry(
                lambda: root["seismic"][i0:i1, args.xl_start:args.xl_end, :],
                f"seismic slab {slab_idx}",
            )

            # Write inline-by-inline so output buffer stays tiny (~6.4 MB per inline)
            buf = np.zeros(n_xl, dtype=rec_dtype)
            buf["cdpt"] = 1
            buf["trid"] = 1
            buf["counit"] = 1
            buf["delrt"] = int(time_ms[0])
            buf["ns"] = ns
            buf["dt"] = dt_us

            for local_i in range(slab_n_il):
                h_row = hdrs[local_i]
                seq = np.arange(trace_seq, trace_seq + n_xl, dtype=np.int32)
                trace_seq += n_xl

                il_vals = h_row["inline"]
                xl_vals = h_row["crossline"]
                scalco = h_row["scalar_apply_coords"]
                cdpx = h_row["cdp-x"]
                cdpy = h_row["cdp-y"]

                buf["tracl"] = seq
                buf["tracr"] = seq
                buf["fldr"] = il_vals
                buf["tracf"] = xl_vals
                buf["cdp"] = xl_vals
                buf["scalco"] = scalco
                buf["sx"] = cdpx
                buf["sy"] = cdpy
                buf["gx"] = cdpx
                buf["gy"] = cdpy
                buf["cdpx"] = cdpx
                buf["cdpy"] = cdpy
                buf["iline"] = il_vals
                buf["xline"] = xl_vals

                data_row = seis[local_i]
                if np.isnan(data_row).any():
                    data_row = np.nan_to_num(data_row, nan=0.0)
                buf["samples"] = data_row
                fout.write(buf.tobytes())

            written_traces += slab_n_il * n_xl
            slab_dt = time.time() - slab_t0
            elapsed = time.time() - t0
            pct = 100.0 * written_traces / total_traces
            gb_done = (written_traces * (240 + ns * 4)) / (1024**3)
            eta = (elapsed / slab_idx) * (n_slabs - slab_idx)
            print(
                f"  -> Wrote slab {slab_idx}/{n_slabs} in {slab_dt:.1f}s | "
                f"{pct:.1f}% ({gb_done:.2f} GiB) | elapsed {elapsed/60:.1f}m | ETA {eta/60:.1f}m",
                flush=True,
            )

    actual_bytes = part_path.stat().st_size
    if actual_bytes != expected_bytes:
        print(f"ERROR: Size mismatch: got {actual_bytes}, expected {expected_bytes}", file=sys.stderr)
        sys.exit(1)

    part_path.replace(out_path)
    total_time = time.time() - t0
    print(f"\nDONE! Saved {out_path} ({actual_bytes / (1024**3):.2f} GiB) in {total_time/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
