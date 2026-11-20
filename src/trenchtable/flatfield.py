#!/usr/bin/env python
"""Optional: fit a per chip illumination gain for the measured channel.

Cell brightness usually runs a smooth dome across the field of view that is optical, not
biological. This fits a quadratic surface in (x, row) to the log of per trench brightness, on bin
medians so a few bright cells cannot steer it, normalised to a geometric mean of 1 over the
trenches. Stage `features` divides it out when `features.pheno-gain` points at the file written
here, so the order is: run once without it, fit, then re-run `features` (with --force) and `tables`.

Fit it on a window in which brightness should not depend on what a trench carries (with a split
frame, the `pre` window). Half the fields are held out and the table printed at the end shows, for
fitted and held out fields, the max/min of the median brightness across 8 position bins before and
after the correction. The held out row is the honest one.

IN : tables/trenches.parquet (needs x_centre_fov and row_yc)   OUT: a .npy of 6 coefficients + centre
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

NBX, NBY, MIN_PER_BIN = 16, 10, 50


def design(x, y):
    return np.column_stack([np.ones_like(x), x, y, x * x, y * y, x * y])


def fit(d, col, min_per_bin=MIN_PER_BIN):
    g = d.assign(xb=pd.cut(d.x_centre_fov, NBX, labels=False), yb=pd.cut(d.row_yc, NBY, labels=False)
                 ).groupby(["xb", "yb"]).agg(x=("x_centre_fov", "median"), y=("row_yc", "median"),
                                             li=(col, lambda v: np.log(np.median(v))), n=(col, "size")).reset_index()
    g = g[g.n >= min_per_bin]
    if len(g) < 12:
        raise SystemExit(f"only {len(g)} of {NBX * NBY} position bins hold {min_per_bin} trenches, too few to fit a "
                         f"surface. Fit on more fields, or lower --min-per-bin for a pilot.")
    w = np.sqrt(g.n.values)
    beta, *_ = np.linalg.lstsq(design(g.x.values, g.y.values) * w[:, None], g.li.values * w, rcond=None)
    return beta


def centre_of(beta, d):
    return float(np.average(design(d.x_centre_fov.values.astype(float), d.row_yc.values.astype(float)) @ beta))


def gain(beta, centre, x, y):
    return np.exp(design(np.asarray(x, float), np.asarray(y, float)) @ beta - centre)


def _spread(v, pos):
    med = pd.Series(v).groupby(pd.qcut(pos, 8, labels=False, duplicates="drop")).median()
    return med.max() / max(med.min(), 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trenches", required=True, help="tables/trenches.parquet from an uncorrected run")
    ap.add_argument("--column", default=None, help="brightness column (default pre_mean_intensity, else all_mean_intensity)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-per-bin", type=int, default=MIN_PER_BIN,
                    help="trenches a position bin needs to count (160 bins; a full chip fills them easily)")
    a = ap.parse_args()
    d = pd.read_parquet(a.trenches)
    col = a.column or ("pre_mean_intensity" if "pre_mean_intensity" in d.columns else "all_mean_intensity")
    if "keep" in d.columns:
        d = d[d.keep]
    d = d[np.isfinite(d[col]) & (d[col] > 0) & d.x_centre_fov.notna() & d.row_yc.notna()].copy()
    fovs = np.sort(d.file_idx.unique())
    held = set(np.random.default_rng(7).choice(fovs, size=max(1, len(fovs) // 2), replace=False).tolist())
    tr, te = d[~d.file_idx.isin(held)], d[d.file_idx.isin(held)]
    beta = fit(tr, col, a.min_per_bin); c = centre_of(beta, d)
    rows = []
    for lab, part in (("fit", tr), ("held out", te)):
        g = gain(beta, c, part.x_centre_fov.values, part.row_yc.values); corr = part[col].values / g
        rows.append(dict(fields=lab, n=len(part),
                         x_before=_spread(part[col].values, part.x_centre_fov.values),
                         x_after=_spread(corr, part.x_centre_fov.values),
                         row_before=_spread(part[col].values, part.row_yc.values),
                         row_after=_spread(corr, part.row_yc.values), gain_min=g.min(), gain_max=g.max()))
    beta_all = fit(d, col, a.min_per_bin)
    np.save(a.out, np.append(beta_all, centre_of(beta_all, d)))
    print(f"[flatfield] fitted on {col}, {len(d):,} trenches, {len(fovs)} fields -> {a.out}")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:8.4f}"))


if __name__ == "__main__":
    main()
