#!/usr/bin/env python
"""
Stage 2a: Cellpose segmentation of every usable trench crop, one masks_<file_idx>.h5 per field of view.

Each frame of a crop (mCherry, all frames) is scaled to its own 1st to 99th percentile range and clipped
to [0, 1] (_normalize), then segmented by Cellpose 3.1 (model bact_fluor_cp3, one channel) with

  diameter 24 px           the network sees each frame enlarged 30/24 = 1.25 times, bringing our cells
                           closer to the cell size the model was trained at (30 px)
  flow_threshold 0         Cellpose's flow quality check is off: on these crops it removed real cells
  cellprob_threshold 0, min_size 15 px, max_size_fraction 0.4   (Cellpose's defaults)

The settings were chosen on 200 random usable trenches from five chips (15,038 frames), counting per frame
the cells with no label (a run of at least 6 bright rows of the crop's long axis that no mask covers):
0.47 per frame with Cellpose's defaults (diameter 0, flow_threshold 0.4), 0.007 with these.

Engines. 'batched' (default) computes model.eval for many frames of a field at once (cellpose_batched.py:
the same steps as model.eval on one image, done on the stack; checked frame by frame against model.eval).
'eval' calls model.eval on each trench's frames, as Cellpose itself does.

Inputs
------
--kymograph-dir   /path/to/kymograph (containing kymograph_*.hdf5)
--channel         e.g. mCherry
--out-dir         output dir for per-FOV mask HDF5s
--include-parquet optional parquet (file_idx, file_trench_idx) restricting work
--clip-frames     truncate to T frames (default = use all)
--cellpose-model  default bact_fluor_cp3
--cellpose-diam   default 24
--flow-threshold  default 0 (the flow quality check off)
--cellprob-threshold, --min-size   defaults 0 and 15 (Cellpose's)
--engine          batched (default) or eval
--chunk-frames    frames per batched call (engine batched, default 8192)
--batch-frames    frames per model.eval call (engine eval, default 32)
--workers         parallel python workers per GPU (default 1)
--shard / --n-shards   shard FOVs across GPUs (FOV-level, not trench-level —
                       keeps the model warm and the file handle hot)

Per-FOV output
--------------
masks_<file_idx>.h5  with:
  /masks         (n_trenches, T, H, W) uint16   labels per cell, gzip
  /trench_idx    (n_trenches,)         int64    file_trench_idx values
  /mother_end    (n_trenches,)         S6       'low' or 'high' (dimmer end; stage 2b decides the closed
                                                end per lane, see common/orientation.py)
  /flip          (n_trenches,)         bool     passthrough (always False
                                                from the new extractor)
  attrs:         file_idx, channel, T, cellpose_model, cellpose_diam, cellpose_flow_threshold,
                 cellpose_cellprob_threshold, cellpose_min_size, cellpose_version, engine
"""
from __future__ import annotations

import argparse
import glob
import importlib.metadata
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import h5py
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


_CP_MODEL = None
def _get_model(model_type: str):
    global _CP_MODEL
    if _CP_MODEL is None:
        from cellpose import models, core
        use_gpu = core.use_gpu()
        _CP_MODEL = models.CellposeModel(gpu=use_gpu, model_type=model_type)
        print(f"[seg] cellpose {model_type} on {'GPU' if use_gpu else 'CPU'}",
              flush=True)
    return _CP_MODEL


def detect_mother_end_from_traj(traj: np.ndarray, end_window: int = 15,
                                bg_quantile: float = 0.2,
                                bright_mult: float = 1.5) -> str:
    """Intensity-based mother-end detection — copied from pipeline.py to avoid
    a cross-script import that drags in cellpose at import time."""
    bg = float(np.quantile(traj, bg_quantile))
    thr = max(bg * bright_mult, bg + 5.0)
    persistence = (traj.max(axis=2) > thr).mean(axis=0)
    low_p = float(persistence[:end_window].mean())
    high_p = float(persistence[-end_window:].mean())
    return "high" if low_p > high_p else "low"


def _normalize(frame: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(frame, [1, 99])
    return np.clip((frame.astype(np.float32) - lo) / (hi - lo + 1e-6), 0, 1)


def _normalize_stack(frames: np.ndarray) -> np.ndarray:
    """_normalize applied to each frame of a stack (n, H, W): the same numbers, in one call."""
    lo, hi = np.percentile(frames.reshape(len(frames), -1), [1, 99], axis=1)[:, :, None, None]
    return np.clip((frames.astype(np.float32) - lo) / (hi - lo + 1e-6), 0, 1)


def _cp_kwargs(cfg) -> dict:
    return dict(diameter=cfg["cellpose_diam"], flow_threshold=cfg["flow_threshold"],
                cellprob_threshold=cfg["cellprob_threshold"], min_size=cfg["min_size"])


def segment_trench(traj: np.ndarray, model, cfg) -> np.ndarray:
    """Engine 'eval'. traj: (T, H, W) uint16 → (T, H, W) uint16 labels."""
    T, H, W = traj.shape
    out = np.zeros((T, H, W), dtype=np.uint16)
    for s in range(0, T, cfg["batch_frames"]):
        e = min(T, s + cfg["batch_frames"])
        norm = [_normalize(traj[t]) for t in range(s, e)]
        masks, *_ = model.eval(norm, channels=[0, 0], **_cp_kwargs(cfg))
        for k, m in enumerate(masks):
            out[s + k] = m.astype(np.uint16)
    return out


def segment_frames(frames: np.ndarray, model, cfg) -> np.ndarray:
    """Engine 'batched'. frames: (N, H, W) uint16, any trenches → (N, H, W) uint16 labels."""
    from . import cellpose_batched as CB
    out = np.zeros(frames.shape, dtype=np.uint16)
    for s in range(0, len(frames), cfg["chunk_frames"]):
        e = min(len(frames), s + cfg["chunk_frames"])
        out[s:e] = CB.segment(model, _normalize_stack(frames[s:e]), **_cp_kwargs(cfg))
    return out


def process_fov(payload):
    """Process one FOV: returns dict with file_idx and counts. Writes one
    masks_<fov>.h5 file under out_dir."""
    cfg = payload["cfg"]
    file_path = payload["file_path"]
    file_idx = payload["file_idx"]
    trench_indices = payload["trench_indices"]
    flips = payload["flips"]
    out_dir = cfg["out_dir"]
    T = cfg["T"]
    channel = cfg["channel"]
    model_type = cfg["cellpose_model"]
    diam = cfg["cellpose_diam"]

    out_path = os.path.join(out_dir, f"masks_{file_idx}.h5")
    if os.path.exists(out_path) and not cfg["force"]:
        return dict(file_idx=file_idx, n_trenches=len(trench_indices),
                    status="skipped_exists", out_path=out_path)

    model = _get_model(model_type)
    t0 = time.time()
    n = len(trench_indices)
    with h5py.File(file_path, "r") as h:
        dset = h[channel]
        n_t, T_full, H, W = dset.shape
        Tn = min(T, T_full)
        raw = np.empty((n, Tn, H, W), dtype=np.uint16)
        for i, fti in enumerate(trench_indices):
            traj = dset[int(fti), :Tn].astype(np.uint16)
            raw[i] = traj[:, ::-1, ::-1] if flips[i] else traj
    mother_ends = np.array([detect_mother_end_from_traj(r).encode("ascii") for r in raw], dtype="S6")
    if cfg["engine"] == "batched":
        masks_arr = segment_frames(raw.reshape(n * Tn, H, W), model, cfg).reshape(n, Tn, H, W)
    else:
        masks_arr = np.zeros((n, Tn, H, W), dtype=np.uint16)
        log_every = max(50, n // 20)
        for i in range(n):
            masks_arr[i] = segment_trench(raw[i], model, cfg)
            if (i + 1) % log_every == 0 or (i + 1) == n:
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed if elapsed > 0 else 0
                print(f"[seg]   fov={file_idx}  trench {i+1}/{n}  "
                      f"elapsed={elapsed:.0f}s  rate={rate:.2f} trenches/s",
                      flush=True)

    tmp_path = out_path + ".tmp"
    with h5py.File(tmp_path, "w") as fh:
        fh.attrs["file_idx"] = file_idx
        fh.attrs["channel"] = channel
        fh.attrs["T"] = Tn
        fh.attrs["cellpose_model"] = model_type
        fh.attrs["cellpose_diam"] = diam
        fh.attrs["cellpose_flow_threshold"] = cfg["flow_threshold"]
        fh.attrs["cellpose_cellprob_threshold"] = cfg["cellprob_threshold"]
        fh.attrs["cellpose_min_size"] = cfg["min_size"]
        fh.attrs["cellpose_version"] = cfg["cellpose_version"]
        fh.attrs["engine"] = cfg["engine"]
        fh.create_dataset("masks", data=masks_arr,
                          compression="gzip", compression_opts=4,
                          chunks=(1, Tn, H, W))
        fh.create_dataset("trench_idx",
                          data=np.asarray(trench_indices, dtype=np.int64))
        fh.create_dataset("mother_end", data=mother_ends)
        fh.create_dataset("flip", data=np.asarray(flips, dtype=bool))
    os.replace(tmp_path, out_path)
    return dict(file_idx=file_idx, n_trenches=len(trench_indices),
                status="ok", out_path=out_path,
                elapsed=time.time() - t0)


def list_files_and_trenches(kymograph_dir: str, channel: str) -> pd.DataFrame:
    rows = []
    for p in sorted(glob.glob(os.path.join(kymograph_dir, "kymograph_*.hdf5"))):
        base = os.path.basename(p)[len("kymograph_"):-len(".hdf5")]
        if not base.isdigit():
            continue
        file_idx = int(base)
        with h5py.File(p, "r") as h:
            if channel not in h:
                continue
            n_t = h[channel].shape[0]
        for fti in range(n_t):
            rows.append((file_idx, fti, p))
    return pd.DataFrame(rows, columns=["file_idx", "file_trench_idx", "path"])


def auto_T(kymograph_dir: str, channel: str) -> int:
    fs = sorted(glob.glob(os.path.join(kymograph_dir, "kymograph_*.hdf5")))
    with h5py.File(fs[0], "r") as h:
        return int(h[channel].shape[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kymograph-dir", required=True)
    ap.add_argument("--channel", default="mCherry")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--include-parquet", default=None)
    ap.add_argument("--flip-parquet", default=None)
    ap.add_argument("--clip-frames", type=int, default=None)
    ap.add_argument("--cellpose-model", default="bact_fluor_cp3")
    ap.add_argument("--cellpose-diam", type=float, default=24.0)
    ap.add_argument("--flow-threshold", type=float, default=0.0,
                    help="Cellpose's flow quality check; 0 turns it off")
    ap.add_argument("--cellprob-threshold", type=float, default=0.0)
    ap.add_argument("--min-size", type=int, default=15)
    ap.add_argument("--engine", choices=["batched", "eval"], default="batched")
    ap.add_argument("--chunk-frames", type=int, default=8192)
    ap.add_argument("--batch-frames", type=int, default=32)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--force", action="store_true",
                    help="overwrite existing masks_<fov>.h5 files")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cp_version = importlib.metadata.version("cellpose")
    print(f"[seg] kymograph_dir={args.kymograph_dir}  channel={args.channel}",
          flush=True)
    print(f"[seg] out={args.out_dir}  model={args.cellpose_model} (cellpose {cp_version})  "
          f"diam={args.cellpose_diam}  flow_threshold={args.flow_threshold}  "
          f"cellprob_threshold={args.cellprob_threshold}  min_size={args.min_size}  engine={args.engine}  "
          f"{'chunk_frames=' + str(args.chunk_frames) if args.engine == 'batched' else 'batch_frames=' + str(args.batch_frames)}",
          flush=True)

    Tdet = auto_T(args.kymograph_dir, args.channel)
    Tn = args.clip_frames or Tdet
    print(f"[seg] detected T={Tdet}, using T={Tn}", flush=True)

    df = list_files_and_trenches(args.kymograph_dir, args.channel)
    print(f"[seg] {len(df):,} trenches across "
          f"{df['file_idx'].nunique():,} FOVs", flush=True)

    if args.include_parquet:
        keep = pd.read_parquet(args.include_parquet)[
            ["file_idx", "file_trench_idx"]]
        before = len(df)
        df = df.merge(keep, on=["file_idx", "file_trench_idx"], how="inner")
        print(f"[seg] include-parquet: {before:,} -> {len(df):,}", flush=True)

    if args.flip_parquet:
        flip_df = pd.read_parquet(args.flip_parquet)
        df = df.merge(flip_df, on=["file_idx", "file_trench_idx"], how="left")
        df["flip"] = df["flip"].fillna(False).astype(bool)
    else:
        df["flip"] = False

    # FOV-level sharding: every Nth FOV per shard. Keeps the cellpose model
    # warm within a worker (one file = many trenches segmented in sequence).
    fov_list = sorted(df["file_idx"].unique())
    if args.n_shards > 1:
        fov_list = [f for i, f in enumerate(fov_list)
                    if i % args.n_shards == args.shard]
        df = df[df["file_idx"].isin(fov_list)].reset_index(drop=True)
        print(f"[seg] shard {args.shard+1}/{args.n_shards}: "
              f"{len(fov_list):,} FOVs, {len(df):,} trenches", flush=True)

    cfg = dict(out_dir=args.out_dir, T=Tn, channel=args.channel,
               cellpose_model=args.cellpose_model,
               cellpose_diam=args.cellpose_diam,
               flow_threshold=args.flow_threshold,
               cellprob_threshold=args.cellprob_threshold,
               min_size=args.min_size, cellpose_version=cp_version,
               engine=args.engine, chunk_frames=args.chunk_frames,
               batch_frames=args.batch_frames, force=args.force)

    payloads = []
    for file_idx, grp in df.groupby("file_idx"):
        payloads.append(dict(
            cfg=cfg,
            file_idx=int(file_idx),
            file_path=grp["path"].iloc[0],
            trench_indices=grp["file_trench_idx"].astype(int).tolist(),
            flips=grp["flip"].astype(bool).tolist(),
        ))
    print(f"[seg] {len(payloads):,} FOV payloads, "
          f"workers={args.workers}", flush=True)

    t0 = time.time(); done = 0; n_trenches_done = 0
    if args.workers == 1:
        for p in payloads:
            r = process_fov(p)
            done += 1
            n_trenches_done += r["n_trenches"]
            elapsed = time.time() - t0
            rate = n_trenches_done / max(elapsed, 1.0)
            print(f"[seg] {done:,}/{len(payloads):,} FOVs  "
                  f"fov={r['file_idx']}  {r['n_trenches']:,} trenches  "
                  f"status={r['status']}  "
                  f"elapsed={elapsed:.0f}s  rate={rate:.2f} trenches/s",
                  flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(process_fov, p): p for p in payloads}
            for fut in as_completed(futs):
                try:
                    r = fut.result()
                except Exception as exc:
                    print(f"[seg] FOV failed: {type(exc).__name__}: {exc}",
                          flush=True)
                    import traceback; traceback.print_exc()
                    continue
                done += 1
                n_trenches_done += r["n_trenches"]
                elapsed = time.time() - t0
                rate = n_trenches_done / max(elapsed, 1.0)
                print(f"[seg] {done:,}/{len(payloads):,} FOVs  "
                      f"fov={r['file_idx']}  {r['n_trenches']:,} trenches  "
                      f"status={r['status']}  "
                      f"elapsed={elapsed:.0f}s  rate={rate:.2f} trenches/s",
                      flush=True)

    print(f"\n[seg] DONE. {done:,}/{len(payloads):,} FOVs  "
          f"{n_trenches_done:,} trenches segmented  "
          f"elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
