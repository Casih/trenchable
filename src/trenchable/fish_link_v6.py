#!/usr/bin/env python
"""Stage 4 (v6): link include_fish_linkable trenches to codebook gene IDs.

Differences from scripts/fish_link.py:
  - reads per-trench fish_y/fish_x directly from fish_qc.parquet (already
    computed by stage 1), so no --live-meta-parquet + --registration-json.
  - filters to include_fish_linkable.parquet (538,598 trenches).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

from .fish_extract import list_fish_files, load_fish_frame  # noqa: E402
from .fish_link import (  # noqa: E402
    crop_stat, bits_from_signals, encode_barcode,
)


def extract_signals_v6(fish_dir: str, fov: int, channels: list[str],
                       df: pd.DataFrame, half_y: int, half_x: int,
                       quantile: float = 0.99) -> pd.DataFrame:
    """df must have file_idx, file_trench_idx, fish_y, fish_x."""
    files = list_fish_files(fish_dir, fov)
    rounds = sorted({t for (ch, t) in files if ch in channels})
    out = df[["file_idx", "file_trench_idx", "fish_y", "fish_x"]].copy()
    out["fish_y"] = out["fish_y"].astype(int)
    out["fish_x"] = out["fish_x"].astype(int)
    for ch in channels:
        for t in rounds:
            path = files.get((ch, t))
            if path is None:
                out[f"{ch}_t{t}"] = np.nan
                continue
            frame = load_fish_frame(path)
            vals = np.array([crop_stat(frame, int(yc), int(xc),
                                       half_y, half_x, quantile)
                             for yc, xc in zip(out["fish_y"], out["fish_x"])])
            out[f"{ch}_t{t}"] = vals
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fish-qc-parquet", required=True,
                    help="artifacts/.../kymograph/fish_qc.parquet "
                    "(per-trench fish_y, fish_x already computed)")
    ap.add_argument("--include-parquet", required=True,
                    help="include_fish_linkable.parquet — restricts to "
                    "trenches that passed stage-1 FISH-linkability QC")
    ap.add_argument("--fish-dir", required=True)
    ap.add_argument("--fov", type=int, required=True)
    ap.add_argument("--channels", default="GFP,Cy5,Cy7",
                    help="marlin order: [GFP or RFP], Cy5, Cy7")
    ap.add_argument("--n-rounds", type=int, default=10)
    # WINDOW, changed 2026-10-22 after measuring it. The window now covers the trench's whole
    # length (half_y 95 of a 190 px crop) instead of its central third, because cells are fixed
    # between the movie and the FISH rounds and move along the trench, so a central window misses
    # them; and the statistic is the single brightest pixel (quantile 1.0) because the probe signal
    # is optically ~4 px wide and a fixed percentile over a larger window reaches down into
    # background. Held out on 30 fields per chip, against the old 60 px / 0.99 quantile:
    #   three chips, H1+H2u: 0.537 -> 0.542, 0.479 -> 0.538, 0.556 -> 0.637
    # half_x stays 5: trenches are on a 15 px pitch, and widening to 6/7 raises an OFF trench's
    # maximum with its neighbour's tail (measured at 0.06-0.14 of peak there), which compresses the
    # on/off separation and cost one chip 0.9 points.
    ap.add_argument("--half-y", type=int, default=95)
    ap.add_argument("--half-x", type=int, default=5)
    ap.add_argument("--bit-thresh", type=float, default=1.0)
    ap.add_argument("--quantile", type=float, default=1.0)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    channels = args.channels.split(",")

    t0 = time.time()
    # 1. fish_qc rows for this FOV
    fq = pd.read_parquet(args.fish_qc_parquet)
    fq = fq[fq.fov == args.fov].reset_index(drop=True)
    print(f"[link-v6] fish_qc rows for FOV {args.fov}: {len(fq)}")

    # 2. inner-join to include_fish_linkable
    inc = pd.read_parquet(args.include_parquet)
    before = len(fq)
    fq = fq.merge(inc, on=["file_idx", "file_trench_idx"], how="inner")
    print(f"[link-v6] after include_fish_linkable filter: "
          f"{before} -> {len(fq)} trenches")
    if len(fq) == 0:
        print("[link-v6] no trenches to link; exiting")
        return

    # 3. extract FISH per (channel, round)
    sig = extract_signals_v6(args.fish_dir, args.fov, channels, fq,
                             args.half_y, args.half_x, args.quantile)
    print(f"[link-v6] extracted {len(sig)} trenches x "
          f"{len(channels) * args.n_rounds} measurements  "
          f"elapsed={time.time()-t0:.0f}s")

    # 4. bits (the per-bit threshold is a 2-component mixture fit across the FOV's trenches: it needs at least
    #    two; a FOV with one usable trench contributes nothing and is skipped without a link file, 2026-10-09)
    if len(sig) < 2:
        print(f"[link-v6] only {len(sig)} usable trench in FOV {args.fov}: too few to threshold the bits; skipping")
        return

    # First pass bits from one mixture per bit over the whole field. The raw signals are stored, and
    # rebit_v3.py replaces this call with the flat fielded, block local one.
    sig_bits = sig
    bits, bit_order = bits_from_signals(sig_bits, channels, args.n_rounds,
                                        args.bit_thresh)
    print(f"[link-v6] bit-encoding order ({len(bit_order)} bits): "
          f"{bit_order[:6]}...")
    sig["observed_barcode"] = [encode_barcode(bits[i])
                               for i in range(len(bits))]
    sig["flatfield_tag"] = "none"

    out = os.path.join(args.out_dir, f"linked_fov{args.fov}.parquet")
    sig.to_parquet(out, index=False)
    print(f"[link-v6] wrote {out}  ({len(sig)} trenches)")
    print(f"[link-v6] elapsed total: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
