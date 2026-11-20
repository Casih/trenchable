#!/usr/bin/env python
"""Tables: one row per trench, and one row per trench per frame.

Reads the per cell features once and reduces them to the tables most analyses start from.

trenches.parquet, one row per trench that was segmented:
  file_idx, file_trench_idx     the trench's key in every file of the run (field, index in the field)
  fov, row_yc, x_centre_fov ... where the trench sits (from the extraction metadata)
  verdict, focus_score, closed_end, keep
                                mask QC; keep = verdict is not one of the drop verdicts
  T                             frames measured
  <window>_<feature>            the feature pooled over every cell and frame of the window, at the
                                configured percentile (75 by default)
  occ_<window>                  fraction of the window's frames with a cell at the closed end
  ncells_<window>               mean number of cells per frame in the window
  <window>_lin_*, lin_*         growth and division from lineage tracking, when that stage ran
  observed_barcode, hamming, unique, gate, decoded, label, ...
                                the decode, when a codebook was given

Windows are `all` (the whole movie) or, with a split frame, `pre` and `post`.

timeseries/fov_<n>.parquet, one row per trench per frame:
  file_idx, file_trench_idx, frame, n_cells, mother_<feature> for the cell at the closed end, and
  <feature> as the median over the trench's cells in that frame.

Delta between windows is not stored: it is post minus pre, left to the analysis so the choice of
statistic stays open.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import warnings
from multiprocessing import Pool

import h5py
import numpy as np
import pandas as pd

KEYS = ["file_idx", "file_trench_idx"]
MOTHER_SERIES = ("axis_major_length", "area", "mean_intensity")


def feature_names(features_dir):
    files = sorted(glob.glob(os.path.join(features_dir, "features_*.h5")))
    if not files:
        raise FileNotFoundError(f"no features_*.h5 under {features_dir}")
    with h5py.File(files[0], "r") as h:
        names = h["X"].attrs["features"]
    return [n.decode() if isinstance(n, (bytes, bytearray)) else str(n) for n in names]


def _collapse(a, pct, pct_vec):
    """nanpercentile down the pooled cells axis, per feature: one pass at `pct`, then one per
    distinct per feature override."""
    out = np.nanpercentile(a, pct, axis=0)
    for q in sorted(set(pct_vec[pct_vec != pct].tolist())):
        m = pct_vec == q
        out[m] = np.nanpercentile(a[:, m], q, axis=0)
    return out


def _process_fov(task):
    fp, names, windows, pct, pct_vec, ts_dir = task
    fov = int(os.path.basename(fp)[len("features_"):-len(".h5")])
    with h5py.File(fp, "r") as h:
        X = h["X"][:]                                   # (trenches, positions, frames, features)
        ti = h["trench_idx"][:].astype(np.int64)
    n, _, T, nf = X.shape
    if n == 0:
        return []
    i_len = names.index("axis_major_length"); i_area = names.index("area")
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)      # all-NaN slices
        present = np.isfinite(X[:, :, :, i_area]) & (X[:, :, :, i_area] > 0)     # (n, positions, T)
        ncells = present.sum(axis=1).astype(np.float32)                           # (n, T)
        occ = np.isfinite(X[:, 0, :, i_len])                                      # closed end cell present
        for i in range(n):
            rec = {"file_idx": fov, "file_trench_idx": int(ti[i]), "T": int(T)}
            for w, (a, b) in windows.items():
                b = min(b, T)
                rec[f"_{w}"] = _collapse(X[i, :, a:b, :].reshape(-1, nf), pct, pct_vec).astype(np.float32)
                rec[f"occ_{w}"] = float(occ[i, a:b].mean()) if b > a else np.nan
                rec[f"ncells_{w}"] = float(ncells[i, a:b].mean()) if b > a else np.nan
            out.append(rec)
        if ts_dir:
            med = np.nanmedian(X, axis=1)                                         # (n, T, nf)
            ts = {"file_idx": np.full(n * T, fov, np.int32),
                  "file_trench_idx": np.repeat(ti, T).astype(np.int32),
                  "frame": np.tile(np.arange(T, dtype=np.int16), n),
                  "n_cells": ncells.reshape(-1).astype(np.int16)}
            for m in MOTHER_SERIES:
                ts[f"mother_{m}"] = X[:, 0, :, names.index(m)].reshape(-1).astype(np.float32)
            for j, name in enumerate(names):
                ts[name] = med[:, :, j].reshape(-1).astype(np.float32)
            pd.DataFrame(ts).to_parquet(os.path.join(ts_dir, f"fov_{fov}.parquet"), index=False)
    return out


def _read_all(pattern, columns=None):
    fs = sorted(glob.glob(pattern))
    return pd.concat([pd.read_parquet(f, columns=columns) for f in fs], ignore_index=True) if fs else None


def build(features_dir, out_dir, qc_parquet=None, metadata=None, lineage_dir=None, decode_parquet=None,
          split_frame=None, end_frame=None, percentile=75, percentile_by_feature=None,
          drop_verdicts=("drop_outoffocus", "drop_cropped", "drop_unoriented"), timeseries=True, workers=8):
    names = feature_names(features_dir)
    files = sorted(glob.glob(os.path.join(features_dir, "features_*.h5")),
                   key=lambda p: int(os.path.basename(p)[len("features_"):-len(".h5")]))
    with h5py.File(files[0], "r") as h:
        T = h["X"].shape[2]
    end = min(end_frame or T, T)
    windows = {"all": (0, end)} if split_frame is None else {"pre": (0, int(split_frame)), "post": (int(split_frame), end)}
    pct_vec = np.array([(percentile_by_feature or {}).get(n, percentile) for n in names], dtype=float)
    os.makedirs(out_dir, exist_ok=True)
    ts_dir = os.path.join(out_dir, "timeseries") if timeseries else None
    if ts_dir:
        os.makedirs(ts_dir, exist_ok=True)
    tasks = [(f, names, windows, float(percentile), pct_vec, ts_dir) for f in files]
    print(f"[tables] {len(files)} fields, windows {windows}, percentile {percentile}, {workers} workers", flush=True)
    rows = []
    if workers > 1 and len(tasks) > 1:
        with Pool(workers) as pool:
            for r in pool.imap_unordered(_process_fov, tasks, chunksize=2):
                rows.extend(r)
    else:
        for t in tasks:
            rows.extend(_process_fov(t))
    if not rows:
        raise RuntimeError(f"no trenches in {features_dir}")
    df = pd.DataFrame(rows).sort_values(KEYS).reset_index(drop=True)
    blocks = [df[[c for c in df.columns if not c.startswith("_")]]]
    for w in windows:
        mat = np.vstack(df[f"_{w}"].to_numpy())
        blocks.append(pd.DataFrame(mat, columns=[f"{w}_{n}" for n in names], index=df.index))
    df = pd.concat(blocks, axis=1)

    def join(right, what):
        nonlocal df
        right = right.drop(columns=[c for c in right.columns if c in df.columns and c not in KEYS])
        df = df.merge(right, on=KEYS, how="left")
        print(f"[tables] joined {what}: {right.shape[1] - 2} columns", flush=True)

    if metadata and os.path.exists(metadata):
        md = pd.read_parquet(metadata)
        join(md[KEYS + [c for c in ("fov", "row_yc", "grid_idx", "x_centre_fov", "mother_side") if c in md.columns]],
             "trench positions")
    if qc_parquet and os.path.exists(qc_parquet):
        qc = pd.read_parquet(qc_parquet)
        join(qc[KEYS + [c for c in ("verdict", "focus_score", "closed_end", "med_n_cells") if c in qc.columns]], "mask QC")
        df["keep"] = ~df.verdict.isin(list(drop_verdicts)) & df.verdict.notna()
    if lineage_dir:
        L = _read_all(os.path.join(lineage_dir, "trench_*.parquet"))
        if L is not None:
            L = L[KEYS + [c for c in L.columns if c.startswith(("pre_lin_", "post_lin_", "lin_"))]]
            if split_frame is None:
                # one window: the tracker reports the whole movie as its first window and an empty second one
                # and the measures of what happened after the split do not exist
                after = ("lin_slow_run", "lin_stall_run", "lin_mstall_run", "lin_nodiv_run", "lin_filament")
                L = L.drop(columns=[c for c in L.columns if c.startswith("post_lin_") or c in after or
                                    (c.startswith("lin_") and (c.endswith("_post") or "_post_" in c))])
                ren = {}
                for c in L.columns:
                    if c.startswith("pre_lin_"):
                        ren[c] = "all_" + c[4:]
                    elif c.startswith("lin_") and c.endswith("_pre"):
                        ren[c] = c[:-4] + "_all"
                    elif c.startswith("lin_") and "_pre_" in c:
                        ren[c] = c.replace("_pre_", "_all_")
                L = L.rename(columns=ren)
            join(L, "lineage")
    if decode_parquet and os.path.exists(decode_parquet):
        join(pd.read_parquet(decode_parquet), "decode")
        df["decoded"] = df["decoded"].fillna(False).astype(bool)
    out = os.path.join(out_dir, "trenches.parquet")
    df.to_parquet(out, index=False)
    meta = dict(features=names, windows={k: list(v) for k, v in windows.items()}, percentile=percentile,
                percentile_by_feature=percentile_by_feature or {}, drop_verdicts=list(drop_verdicts),
                n_trenches=int(len(df)), n_keep=int(df.keep.sum()) if "keep" in df else None,
                n_decoded=int(df.decoded.sum()) if "decoded" in df else None)
    with open(os.path.join(out_dir, "tables.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"[tables] wrote {out}: {len(df):,} trenches x {df.shape[1]} columns"
          + (f", {meta['n_keep']:,} kept by mask QC" if meta["n_keep"] is not None else "")
          + (f", {meta['n_decoded']:,} decoded" if meta["n_decoded"] is not None else ""), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--qc", default=None)
    ap.add_argument("--metadata", default=None)
    ap.add_argument("--lineage-dir", default=None)
    ap.add_argument("--decode", default=None)
    ap.add_argument("--split-frame", type=int, default=None)
    ap.add_argument("--end-frame", type=int, default=None)
    ap.add_argument("--percentile", type=float, default=75)
    ap.add_argument("--percentile-by-feature", default="{}", help='JSON, e.g. {"convexity": 25}')
    ap.add_argument("--drop-verdicts", default="drop_outoffocus,drop_cropped,drop_unoriented")
    ap.add_argument("--no-timeseries", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    build(a.features_dir, a.out_dir, a.qc, a.metadata, a.lineage_dir, a.decode, a.split_frame, a.end_frame,
          a.percentile, json.loads(a.percentile_by_feature), tuple(v for v in a.drop_verdicts.split(",") if v),
          not a.no_timeseries, a.workers)


if __name__ == "__main__":
    main()
