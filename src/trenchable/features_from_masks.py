#!/usr/bin/env python
"""
Stage 2 of v16 — read per-FOV mask HDF5s, compute 38 features per cell,
assign positions, and write a position-indexed features.h5 (same schema as
the original pipeline.py output, so downstream code is unchanged).

This stage is CPU-bound (skimage.regionprops + centerline + foci) and does
not need a GPU. Request a CPU-heavy SLURM allocation.

Every crop is read with its trench's closed end at low y (common/orientation.py: crops whose
closed end stage 2b found at high y are flipped along y), so a cell's features and its position
are measured the same way in every trench, and position 0 is the cell at the closed end.

Inputs
------
--masks-dir       dir of masks_<fov>.h5 from segment_masks.py
--qc              stage 2b table with closed_end per trench
                  (default <masks-dir>/qc_audit_v3/qc_per_trench_v2.parquet)
--kymograph-dir   matching kymograph dir (need raw intensity for regionprops)
--channel         e.g. mCherry
--out-dir         features output dir
--max-positions   max positions per trench (default 8)
--workers         parallel python workers (default = os.cpu_count())
--fovs            comma separated subset of fields (default: every field with masks)

A field already written by the same code is skipped (restart safe); the output records the code's
fingerprint (sha1 of pipeline.py, this file and common/orientation.py), and a field written by other
code is measured again.

Per-FOV output
--------------
features_<file_idx>.h5  with the same schema as the legacy features.h5 but
                        restricted to one FOV. Merge later if desired.
trenches_<file_idx>.parquet  trench-level metadata for that FOV.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import h5py
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# Reuse the feature extractor + mother-end + position assignment from pipeline.
# pipeline.py imports cellpose lazily so importing it here is cheap.
HERE = os.path.dirname(os.path.abspath(__file__))
from .pipeline import (  # noqa: E402
    FEATURE_NAMES, N_FEATURES,
    extract_cell_features, assign_positions, MIN_AREA,
)
from skimage.measure import regionprops  # noqa: E402
from . import orientation as O  # noqa: E402


def _code() -> str:
    h = hashlib.sha1()
    for f in ("pipeline.py", "features_from_masks.py", "orientation.py"):
        with open(os.path.join(HERE, f), "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:12]


CODE = _code()


EXTRA_STATS = ("mean_intensity", "max_intensity", "std_intensity")   # per cell, per extra channel


def feature_names(extra_channels=()) -> list:
    """The feature axis: the 38 of the measured channel, then three per extra channel."""
    return list(FEATURE_NAMES) + [f"{ch}_{s}" for ch in extra_channels for s in EXTRA_STATS]


def _current(out_h5: str, out_pq: str, names=None) -> bool:
    if not (os.path.exists(out_h5) and os.path.exists(out_pq)):
        return False
    try:
        with h5py.File(out_h5, "r") as fh:
            if names is not None:       # a file written for another set of channels is not current
                have = [n.decode() if isinstance(n, bytes) else str(n) for n in fh["X"].attrs["features"]]
                if have != list(names):
                    return False
            return str(fh.attrs.get("code", "")) == CODE
    except OSError:
        return False



BG_DILATE = 2          # v3: px the masks are grown by before the background is read
SCHEMA_TAG = "v3.2026-11-20.widthprofile+flatfield"   # stamped into every features h5


def load_pheno_gain(path):
    """The per-chip quadratic gain surface for the phenotyping channel, or None.

    Measured, not assumed. Across the field the median pre-induction cell brightness runs a smooth
    dome with max/min of 1.28 to 1.37 in x and 1.10 to 1.25 in row, with NO odd/even row
    alternation (1.014), and quantile ratios across position bins move together far more than a
    pedestal of that size permits, so the structure is a GAIN and is removed by division. Fitted per
    chip on the PRE-induction window only, which is peptide independent by construction since
    induction is at frame 24, so the fit cannot absorb a phenotype. Validated on held-out fields:
    the x dome falls to 1.015 to 1.043 and the row profile to 1.011 to 1.030.

    Returned as (beta, centre); the gain of a trench at (x, row) is exp(design . beta - centre), and
    the corrected image is the background-subtracted image divided by it."""
    if not path or not os.path.exists(path):
        return None
    b = np.load(path)
    return b[:6], float(b[6])


def pheno_gain_at(ff, x, y):
    if ff is None or not np.isfinite(x) or not np.isfinite(y):
        return 1.0
    beta, centre = ff
    d = np.array([1.0, x, y, x * x, y * y, x * y], dtype=float)
    g = float(np.exp(d @ beta - centre))
    return g if np.isfinite(g) and g > 0 else 1.0


def _subtract_local_background(intensity: np.ndarray, labelled: np.ndarray) -> np.ndarray:
    """Per frame background, the median of the pixels outside the dilated cell masks.

    Dilated so the halo around a bright cell is not counted as background, which would subtract
    part of the signal. Returns the frame unchanged when too little background remains to estimate
    one, which is the honest outcome for a trench packed with cells, rather than subtracting a
    number taken from a handful of pixels."""
    from scipy import ndimage as _ndi
    fg = labelled > 0
    if BG_DILATE > 0:
        fg = _ndi.binary_dilation(fg, iterations=BG_DILATE)
    bg = ~fg
    if bg.sum() < 50:
        return intensity
    b = float(np.median(intensity[bg]))
    if not np.isfinite(b):
        return intensity
    return np.clip(intensity.astype(np.float32) - b, 0, None)


def frame_features(labelled: np.ndarray, intensity: np.ndarray,
                   max_positions: int, gain: float = 1.0, extra=None) -> tuple[np.ndarray, int]:
    """One frame, closed end at low y: (max_positions, n features) float32 with the cells ranked from
    the closed end (NaN in empty positions), and the number of cells. `extra` is {channel: image} of
    further channels, measured inside the same masks."""
    extra = extra or {}
    names = feature_names(extra)
    out = np.full((max_positions, len(names)), np.nan, dtype=np.float32)
    if labelled.max() == 0:
        return out, 0
    # v3 fix, priority 2.4. Reporter features were measured on raw camera counts with no background
    # subtraction, so a field's illumination gradient entered every intensity feature directly and
    # dominated pre_mean_intensity, moving it 1.41 to 1.64 sd across brightness octiles against
    # under 0.061 sd for every biological axis of the library. The background is estimated PER
    # FRAME, from the pixels outside the dilated cell masks, and subtracted before regionprops,
    # which removes the part of the gradient that is common to the frame while leaving real
    # reporter differences between cells intact. Per frame rather than per movie because the
    # gradient drifts; the cost is that one frame's estimate carries that frame's noise, which is
    # small against a background taken over thousands of pixels.
    intensity = _subtract_local_background(intensity, labelled)
    # v3, 2026-11-20. The FLAT FIELD, applied after the pedestal and before any measurement. The
    # camera reads offset + gain(x, y) * signal, so the order is fixed: subtract the local
    # background first, then divide by the gain. Doing it here rather than on a derived table means
    # every downstream consumer inherits it, and the per cell values are corrected rather than only
    # their trench level collapse.
    if gain != 1.0 and np.isfinite(gain) and gain > 0:
        intensity = intensity.astype(np.float32) / gain
    # Extra channels get the same background subtraction. The gain map is fitted for the measured
    # channel only, so it is not applied to them.
    extra_bg = {ch: _subtract_local_background(img, labelled).astype(np.float32) for ch, img in extra.items()}
    cells = []
    for r in regionprops(labelled.astype(np.int32),
                         intensity_image=intensity.astype(np.float32)):
        if r.area < MIN_AREA:
            continue
        c = extract_cell_features(r)
        for ch, img in extra_bg.items():        # read in the same loop, so the values stay with the cell
            v = img[r.slice][r.image]
            c[f"{ch}_mean_intensity"] = float(v.mean())
            c[f"{ch}_max_intensity"] = float(v.max())
            c[f"{ch}_std_intensity"] = float(v.std())
        cells.append(c)
    slots = assign_positions(cells, "low", max_positions)
    for p, c in enumerate(slots):
        if c is None:
            continue
        for fi, fname in enumerate(names):
            out[p, fi] = c[fname]
    return out, len(cells)


def features_from_trench(traj: np.ndarray, masks: np.ndarray,
                         closed_end: str, max_positions: int,
                         gain: float = 1.0, extra=None) -> tuple[np.ndarray, dict]:
    """traj (T, H, W) uint16 + masks (T, H, W) uint16 as stored, and the trench's closed end ->
       X (max_positions, T, N_FEATURES) float32, quality dict. An undecided closed end ('')
       gives an all-NaN X."""
    T = traj.shape[0]
    extra = extra or {}
    X = np.full((max_positions, T, len(feature_names(extra))), np.nan, dtype=np.float32)
    n_cells = np.zeros(T, dtype=np.int32)
    if closed_end in ("low", "high"):
        traj = O.closed_low(traj, closed_end)
        masks = O.closed_low(masks, closed_end)
        extra = {ch: O.closed_low(a, closed_end) for ch, a in extra.items()}
        for t in range(T):
            X[:, t], n_cells[t] = frame_features(masks[t], traj[t], max_positions, gain,
                                                 {ch: a[t] for ch, a in extra.items()})
    occupancy = 1.0 - np.isnan(X[:, :, 0]).sum(axis=1) / T
    quality = dict(
        closed_end=closed_end,
        pheno_gain=float(gain),
        median_n_cells=float(np.median(n_cells)),
        max_n_cells=int(n_cells.max()) if T else 0,
        frames_with_cells=int((n_cells > 0).sum()),
        position_occupancy=occupancy,
    )
    return X, quality


def process_fov(payload):
    cfg = payload["cfg"]
    file_idx = payload["file_idx"]
    masks_path = payload["masks_path"]
    kymo_path = payload["kymo_path"]
    out_dir = cfg["out_dir"]
    channel = cfg["channel"]
    max_positions = cfg["max_positions"]

    # v3: the per trench gain. `pos` maps file_trench_idx -> (x_centre_fov, row_yc) for this field,
    # built once in main from the kymograph directory's own metadata.parquet, so a trench with no
    # recorded position is left at gain 1.0 rather than guessed at.
    ff = payload.get("ff")
    pos = payload.get("pos") or {}

    out_h5 = os.path.join(out_dir, f"features_{file_idx}.h5")
    out_pq = os.path.join(out_dir, f"trenches_{file_idx}.parquet")
    extra_channels = list(cfg.get("extra_channels") or [])
    names = feature_names(extra_channels)
    if not cfg["force"] and _current(out_h5, out_pq, names):
        return dict(file_idx=file_idx, status="skipped_exists",
                    out_h5=out_h5, n_trenches=None)

    t0 = time.time()
    with h5py.File(masks_path, "r") as mh:
        Tn = int(mh.attrs["T"])
        trench_indices = mh["trench_idx"][:].astype(np.int64)
        flips = mh["flip"][:].astype(bool)
        ends = [payload["closed"].get(int(t), "") for t in trench_indices]
        # don't load all masks at once — stream per trench
        with h5py.File(kymo_path, "r") as kh:
            dset = kh[channel]
            missing = [ch for ch in extra_channels if ch not in kh]
            if missing:
                raise KeyError(f"{kymo_path} has no crops of {missing}; run extract again with these extra channels")
            n = len(trench_indices)
            X_all = np.full((n, max_positions, Tn, len(names)),
                            np.nan, dtype=np.float32)
            qs = []
            for i, (fti, flip, me) in enumerate(
                    zip(trench_indices, flips, ends)):
                traj = dset[int(fti), :Tn].astype(np.uint16)
                if flip:
                    traj = traj[:, ::-1, ::-1].copy()
                masks = mh["masks"][i]
                ext = {}
                for ch in extra_channels:
                    a = kh[ch][int(fti), :Tn].astype(np.uint16)
                    ext[ch] = a[:, ::-1, ::-1].copy() if flip else a
                px, py = pos.get(int(fti), (np.nan, np.nan))
                g = pheno_gain_at(ff, px, py)
                X, q = features_from_trench(traj, masks, me, max_positions, g, ext)
                X_all[i] = X
                qs.append(q)

    pq = pd.DataFrame({
        "file_idx": np.full(n, file_idx, dtype=np.int64),
        "file_trench_idx": trench_indices,
        "flip": flips,
        "closed_end": [q["closed_end"] for q in qs],
        "pheno_gain": [q["pheno_gain"] for q in qs],
        "median_n_cells": [q["median_n_cells"] for q in qs],
        "frames_with_cells": [q["frames_with_cells"] for q in qs],
    })
    pq.to_parquet(out_pq + ".tmp", index=False)
    os.replace(out_pq + ".tmp", out_pq)

    tmp_h5 = out_h5 + ".tmp"          # written last: its code attribute marks the field done
    with h5py.File(tmp_h5, "w") as fh:
        fh.attrs["code"] = CODE
        fh.attrs["file_idx"] = file_idx
        fh.attrs["channel"] = channel
        # v3: so a consumer can tell which generation produced a file, and a mixed directory from a
        # half finished array is detectable rather than silently averaged over.
        fh.attrs["schema_tag"] = SCHEMA_TAG
        fh.attrs["pheno_flatfield"] = cfg.get("pheno_gain_path") or "none"
        ds = fh.create_dataset("X", data=X_all,
                               compression="gzip", compression_opts=4)
        ds.attrs["features"] = np.array(names, dtype=f"S{max(32, max(map(len, names)))}")
        fh.attrs["extra_channels"] = ",".join(extra_channels)
        ds.attrs["dims"] = "(n_trenches, max_positions, T, n_features)"
        fh.create_dataset("trench_idx", data=trench_indices)
        fh.create_dataset("flip", data=flips)
        fh.create_dataset(
            "closed_end",
            data=np.array([q["closed_end"] for q in qs], dtype="S6"))
        fh.create_dataset(
            "median_n_cells",
            data=np.array([q["median_n_cells"] for q in qs], dtype=np.float32))
        fh.create_dataset(
            "position_occupancy",
            data=np.array([q["position_occupancy"] for q in qs],
                          dtype=np.float32))
    os.replace(tmp_h5, out_h5)

    return dict(file_idx=file_idx, status="ok", out_h5=out_h5,
                n_trenches=n, elapsed=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks-dir", required=True)
    ap.add_argument("--kymograph-dir", required=True)
    ap.add_argument("--channel", default="mCherry")
    ap.add_argument("--extra-channels", default="",
                    help="comma separated further channels in the kymograph files, measured inside the same masks")
    ap.add_argument("--pheno-gain", default=None, dest="pheno_gain",
                    help="v3: .npy of the per-chip phenotyping flat field (6 coefficients + the "
                         "centring constant). Omitted means no correction, and the h5 records "
                         "which was done.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-positions", type=int, default=8)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--fovs", default="", help="comma separated subset of fields")
    ap.add_argument("--qc", default=None,
                    help="stage 2b table with closed_end (default <masks-dir>/qc_audit_v3/qc_per_trench_v2.parquet)")
    args = ap.parse_args()
    qc = args.qc or os.path.join(args.masks_dir, "qc_audit_v3", "qc_per_trench_v2.parquet")
    closed = {}
    for (f, t), e in O.closed_end_of(qc).items():
        closed.setdefault(f, {})[t] = e

    # v3: the flat field and the trench positions it is evaluated at. Positions come from the
    # kymograph directory's own metadata.parquet, so they always belong to the same extraction the
    # crops do. A run WITHOUT --pheno-gain is still valid and is recorded as such in the h5.
    ff = load_pheno_gain(args.pheno_gain)
    pos_by_fov = {}
    if ff is not None:
        mpq = os.path.join(args.kymograph_dir, "metadata.parquet")
        if not os.path.exists(mpq):
            raise SystemExit(f"[feat] --pheno-gain given but {mpq} is absent, so no trench has a "
                             f"position to evaluate the field at; refusing to run uncorrected")
        md = pd.read_parquet(mpq, columns=["file_idx", "file_trench_idx",
                                           "x_centre_fov", "row_yc"])
        for fi, grp in md.groupby("file_idx"):
            pos_by_fov[int(fi)] = {int(a): (float(b), float(c)) for a, b, c in
                                   zip(grp.file_trench_idx, grp.x_centre_fov, grp.row_yc)}
        print(f"[feat] phenotyping flat field from {args.pheno_gain}: "
              f"positions for {len(pos_by_fov):,} fields", flush=True)
    else:
        print("[feat] NO phenotyping flat field (--pheno-gain not given)", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    masks_files = sorted(glob.glob(os.path.join(args.masks_dir, "masks_*.h5")))
    print(f"[feat] {len(masks_files):,} masks files in {args.masks_dir}",
          flush=True)

    payloads = []
    for mp in masks_files:
        base = os.path.basename(mp)[len("masks_"):-len(".h5")]
        if not base.isdigit():
            continue
        file_idx = int(base)
        kp = os.path.join(args.kymograph_dir, f"kymograph_{file_idx}.hdf5")
        if not os.path.exists(kp):
            print(f"[feat] missing kymograph for fov {file_idx}: {kp}",
                  flush=True)
            continue
        payloads.append(dict(
            cfg=dict(out_dir=args.out_dir, channel=args.channel,
                     extra_channels=[c for c in args.extra_channels.split(",") if c],
                     max_positions=args.max_positions, force=args.force,
                     pheno_gain_path=args.pheno_gain),
            file_idx=file_idx, masks_path=mp, kymo_path=kp,
            closed=closed.get(file_idx, {}),
            ff=ff, pos=pos_by_fov.get(file_idx, {}),
        ))

    if args.fovs:
        keep = {int(x) for x in args.fovs.split(",")}
        payloads = [p for p in payloads if p["file_idx"] in keep]
    if args.n_shards > 1:
        payloads = [p for i, p in enumerate(payloads)
                    if i % args.n_shards == args.shard]
        print(f"[feat] shard {args.shard+1}/{args.n_shards}: "
              f"{len(payloads):,} FOVs", flush=True)

    print(f"[feat] processing {len(payloads):,} FOVs with "
          f"{args.workers} workers", flush=True)
    t0 = time.time(); done = 0; total_trenches = 0
    if args.workers == 1:
        for p in payloads:
            r = process_fov(p)
            done += 1
            if r["n_trenches"]:
                total_trenches += r["n_trenches"]
            print(f"[feat] {done:,}/{len(payloads):,} FOVs "
                  f"fov={r['file_idx']} status={r['status']} "
                  f"elapsed={time.time()-t0:.0f}s "
                  f"trenches_done={total_trenches:,}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(process_fov, p): p for p in payloads}
            for fut in as_completed(futs):
                try:
                    r = fut.result()
                except Exception as exc:
                    print(f"[feat] FOV failed: {type(exc).__name__}: {exc}",
                          flush=True)
                    import traceback; traceback.print_exc()
                    continue
                done += 1
                if r["n_trenches"]:
                    total_trenches += r["n_trenches"]
                print(f"[feat] {done:,}/{len(payloads):,} FOVs "
                      f"fov={r['file_idx']} status={r['status']} "
                      f"elapsed={time.time()-t0:.0f}s "
                      f"trenches_done={total_trenches:,}", flush=True)

    print(f"\n[feat] DONE. {done:,}/{len(payloads):,} FOVs  "
          f"{total_trenches:,} trenches  "
          f"elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
