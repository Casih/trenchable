#!/usr/bin/env python
"""
Joint pheno × FISH consistency analysis.

Merges extraction_qc.parquet (phenotype side) with fish_qc.parquet (FISH
side) on (file_idx, file_trench_idx) and produces:

  1. Joint 2D histogram: last5_maxP (pheno) vs fish_frac_bits_above (FISH).
     Expected: strong positive correlation.
  2. Cross-table: counts of (pheno+/-) × (FISH+/-) using user-chosen
     thresholds.
  3. Per-FOV "registration health" score: fraction of phenotype-empty
     trenches in a FOV that are ALSO FISH-empty. High = registration good.
     Low (<70%) means many empty-in-live trenches show FISH signal at the
     same position → registration error or extra unrelated cells in FISH.
  4. The fish-linkable include set: trenches passing both extraction QC
     and minimum FISH presence (n_bits_above >= some cutoff).

Outputs:
  fish_pheno_consistency.png  (4-panel summary)
  include_fish_linkable.parquet (segmentable set)
"""
from __future__ import annotations

import argparse
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extraction-qc", required=True)
    ap.add_argument("--fish-qc", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pheno-empty-cutoff", type=float, default=0.3,
                    help="last5_maxP < this = phenotype-empty")
    ap.add_argument("--pheno-occupied-cutoff", type=float, default=0.5,
                    help="last5_maxP >= this = phenotype-occupied")
    ap.add_argument("--fish-empty-cutoff", type=int, default=5,
                    help="fish_n_bits_above < this = FISH-empty")
    ap.add_argument("--fish-occupied-cutoff", type=int, default=10,
                    help="fish_n_bits_above >= this = FISH-occupied")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"loading {args.extraction_qc} ...")
    eqc = pd.read_parquet(args.extraction_qc)
    print(f"loading {args.fish_qc} ...")
    fqc = pd.read_parquet(args.fish_qc)
    print(f"  extraction_qc: {len(eqc):,}  fish_qc: {len(fqc):,}")

    df = eqc.merge(fqc, on=["file_idx", "file_trench_idx"], how="inner")
    print(f"  merged: {len(df):,}")

    pheno_empty = df["last5_maxP"] < args.pheno_empty_cutoff
    pheno_occ = df["last5_maxP"] >= args.pheno_occupied_cutoff
    fish_empty = df["fish_n_bits_above"] < args.fish_empty_cutoff
    fish_occ = df["fish_n_bits_above"] >= args.fish_occupied_cutoff

    n = len(df)
    pp = int((pheno_occ & fish_occ).sum())      # good
    pm = int((pheno_occ & fish_empty).sum())     # cell died OR reg error
    mp = int((pheno_empty & fish_occ).sum())     # reg error (CONCERNING)
    mm = int((pheno_empty & fish_empty).sum())   # consistent empty
    middle = n - pp - pm - mp - mm

    print()
    print(f"{'':>20s} {'fish empty':>12s} {'fish mid':>12s} {'fish occ':>12s}")
    print(f"{'pheno empty':>20s} {mm:>12,d} {'':>12s} {mp:>12,d}")
    print(f"{'pheno occ':>20s}   {pm:>12,d} {'':>12s} {pp:>12,d}")
    print(f"{'middle':>20s} {'':>12s} {middle:>12,d}")
    print()
    print(f"Total: {n:,}")
    print(f"  good (pheno+ & FISH+):                {pp:,}  ({100*pp/n:.1f}%)")
    print(f"  cell died (pheno+ & FISH-):           {pm:,}  ({100*pm/n:.1f}%)")
    print(f"  REGISTRATION ERROR (pheno- & FISH+):  {mp:,}  ({100*mp/n:.1f}%)")
    print(f"  consistent empty (pheno- & FISH-):    {mm:,}  ({100*mm/n:.1f}%)")
    print(f"  middle (borderline):                  {middle:,}  ({100*middle/n:.1f}%)")

    # Per-FOV registration health
    reg_health = df.groupby("fov").apply(
        lambda g: ((g["last5_maxP"] < args.pheno_empty_cutoff) &
                   (g["fish_n_bits_above"] < args.fish_empty_cutoff)).sum() /
        max((g["last5_maxP"] < args.pheno_empty_cutoff).sum(), 1)
    ).reset_index(name="empty_consistency")
    fov_bad = reg_health[reg_health["empty_consistency"] < 0.7]
    print(f"\nFOVs with registration-health < 70% (pheno-empty also FISH-empty):"
          f"  {len(fov_bad)}/{len(reg_health)}")
    if len(fov_bad):
        print(fov_bad.sort_values("empty_consistency").head(20).to_string(index=False))

    # Figure
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    ax = axes[0, 0]
    h, xe, ye = np.histogram2d(df["last5_maxP"],
                                df["fish_frac_bits_above"],
                                bins=[40, 40], range=[[0, 1], [0, 1]])
    ax.imshow(np.log1p(h.T), origin="lower", extent=[0, 1, 0, 1],
              aspect="auto", cmap="viridis")
    ax.set_xlabel("last5_maxP (pheno)")
    ax.set_ylabel("fish_frac_bits_above (FISH)")
    ax.set_title(f"joint distribution  (n={n:,})")
    ax.axvline(args.pheno_empty_cutoff, color="red", lw=0.5, ls="--")
    ax.axvline(args.pheno_occupied_cutoff, color="red", lw=0.5, ls="--")

    ax = axes[0, 1]
    ax.hist(df.loc[pheno_occ, "fish_n_bits_above"], bins=30,
            alpha=0.6, label="pheno-occ", color="green")
    ax.hist(df.loc[pheno_empty, "fish_n_bits_above"], bins=30,
            alpha=0.6, label="pheno-empty", color="red")
    ax.set_xlabel("fish_n_bits_above")
    ax.set_ylabel("trenches")
    ax.set_title("FISH bits above background, by pheno occupancy")
    ax.axvline(args.fish_empty_cutoff, color="black", lw=0.5, ls="--")
    ax.axvline(args.fish_occupied_cutoff, color="black", lw=0.5, ls="--")
    ax.legend()

    ax = axes[1, 0]
    ax.hist(reg_health["empty_consistency"], bins=40, color="#3a78b8")
    ax.axvline(0.7, color="red", lw=0.5, ls="--")
    ax.set_xlabel("per-FOV empty consistency  (pheno-empty also FISH-empty)")
    ax.set_ylabel("FOVs")
    ax.set_title("registration health by FOV")

    ax = axes[1, 1]
    cats = ["consistent empty\n(pheno-, FISH-)", "good\n(pheno+, FISH+)",
            "cell died\n(pheno+, FISH-)", "REG ERR\n(pheno-, FISH+)"]
    vals = [mm, pp, pm, mp]
    cs = ["#5da162", "#3a78b8", "#c87a4f", "#c44"]
    ax.bar(cats, vals, color=cs)
    ax.set_ylabel("trenches")
    ax.set_title("cross-table")
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:,}\n({100*v/n:.1f}%)", ha="center", fontsize=9)

    fig.suptitle("pheno × FISH consistency", fontsize=12)
    fig.tight_layout()
    out_png = os.path.join(args.out_dir, "fish_pheno_consistency.png")
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {out_png}")

    # The fish-linkable include set: passes extraction QC + has FISH signal
    # v3 fix, priority 1.1. The occupancy requirement moves from the LAST five frames to the
    # pre induction window. A trench well occupied before induction and successfully genotyped by
    # FISH is now segmented and tracked even if its cells lyse, empty or compact afterwards, which
    # is the whole point of the screen. last5_maxP is retained as a reported column, not a gate.
    _occ = df["pre_maxP"] if "pre_maxP" in df.columns else df["last5_maxP"]
    if "pre_maxP" not in df.columns:
        print("[fish_pheno] WARNING: pre_maxP absent, falling back to the v2 last5_maxP gate; "
              "re-run extraction_qc.py to get the phenotype free gate")
    extraction_pass = (
        (_occ >= 0.5) &
        (df["bimodality"] < 0.2) &
        (df["n_peaks_above_06"] == 1) &
        (df["edge_dominant"] == 0) &
        (df["x_centroid_std"] < 2.0)
    )
    fish_pass = df["fish_n_bits_above"] >= args.fish_occupied_cutoff
    inc = df[extraction_pass & fish_pass][["file_idx", "file_trench_idx"]]
    out_pq = os.path.join(args.out_dir, "include_fish_linkable.parquet")
    inc.to_parquet(out_pq, index=False)
    print(f"wrote {out_pq}  ({len(inc):,} trenches  "
          f"= extraction-QC ∩ FISH-occupied)")


if __name__ == "__main__":
    main()
