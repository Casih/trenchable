#!/usr/bin/env python
"""Choose the trenches that go on to segmentation.

A trench is usable when its crop holds one well placed column of cells: occupied (in the best run
of five frames of the first window, at least `min_occupancy` of the crop's length holds cells), one peak
across x, not split between two crops and not drifting sideways. These are the extraction criteria
of fish_pheno_consistency.py. With FISH, a trench must also show at least `min_fish_bits` bits above
background, since a trench with no FISH signal cannot be decoded.

IN : <kymograph>/extraction_qc.parquet (and fish_qc.parquet with --fish)
OUT: <kymograph>/include.parquet (file_idx, file_trench_idx)
"""
from __future__ import annotations

import argparse
import os

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kymograph-dir", required=True)
    ap.add_argument("--fish", action="store_true", help="also require FISH signal (needs fish_qc.parquet)")
    ap.add_argument("--min-occupancy", type=float, default=0.5)
    ap.add_argument("--max-bimodality", type=float, default=0.2)
    ap.add_argument("--max-x-centroid-std", type=float, default=2.0)
    ap.add_argument("--min-fish-bits", type=int, default=10)
    a = ap.parse_args()
    df = pd.read_parquet(os.path.join(a.kymograph_dir, "extraction_qc.parquet"))
    occ = df["pre_maxP"] if "pre_maxP" in df.columns else df["last5_maxP"]
    ok = ((occ >= a.min_occupancy) & (df["bimodality"] < a.max_bimodality) & (df["n_peaks_above_06"] == 1)
          & (df["edge_dominant"] == 0) & (df["x_centroid_std"] < a.max_x_centroid_std))
    print(f"[usable] {len(df):,} trenches extracted, {int(ok.sum()):,} pass the extraction criteria")
    inc = df.loc[ok, ["file_idx", "file_trench_idx"]]
    if a.fish and a.min_fish_bits > 0:
        fq = pd.read_parquet(os.path.join(a.kymograph_dir, "fish_qc.parquet"),
                             columns=["file_idx", "file_trench_idx", "fish_n_bits_above"])
        inc = inc.merge(fq[fq.fish_n_bits_above >= a.min_fish_bits][["file_idx", "file_trench_idx"]],
                        on=["file_idx", "file_trench_idx"], how="inner")
        print(f"[usable] {len(inc):,} of those also show at least {a.min_fish_bits} FISH bits")
    out = os.path.join(a.kymograph_dir, "include.parquet")
    inc.reset_index(drop=True).to_parquet(out, index=False)
    print(f"[usable] wrote {out} ({len(inc):,} trenches)")


if __name__ == "__main__":
    main()
