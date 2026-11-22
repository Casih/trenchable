#!/usr/bin/env python
"""Stage 4a, v3: re-call the FISH bits with the flat field and a reference local to a quarter frame.

Why this exists. v2 fitted one two-component mixture per (channel, round) across every trench of a
whole field of view. The comparison across trenches is right, because the measurement is the
brightest pixel in the trench, so the question is "is there a spot here"; every per-trench rule
tried scored worse. What was wrong is how far the comparison reached: illumination is not uniform
across a frame, so one threshold per frame averages over trenches that are not comparable.

Measured on 8 fields of one chip, 11,668 trenches, scored by the fraction of called barcodes within
hamming 1 of a real codeword against a chance rate of 0.35%:

    raw, whole field        (v2, 2026-10)   46.12%
    flat field, whole field (the frozen run) 47.34%
    flat field + 2x2 blocks (this)           51.33%

No FISH frame is re-read: stage 4a stored every per-trench signal, and those signals are identical
between the 2026-10 and ff_lineage runs, so the bit call replays from them. The v2 call is kept
beside the new one as observed_barcode_v2.
"""
from __future__ import annotations
import argparse, glob, json, os, sys, time
import numpy as np, pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
from .fish_link import bits_from_signals, encode_barcode  # noqa: E402

CHANNELS = ("GFP", "Cy5", "Cy7")
FRAME_H, FRAME_W = 2304.0, 4096.0
MIN_PER_FF_BLOCK = 30


def bitcols(d, channels, n_rounds):
    return [f"{c}_t{t}" for c in channels for t in range(1, n_rounds + 1)]


def block_id(fy, fx, grid):
    i = np.clip((np.asarray(fy, float) / FRAME_H * grid).astype(int), 0, grid - 1)
    j = np.clip((np.asarray(fx, float) / FRAME_W * grid).astype(int), 0, grid - 1)
    return i * grid + j


def estimate_flatfield(files, cols, grid):
    """Per (bit, block) illumination factor, pooled over every field of the chip.

    The factor is the block's median over the chip-wide median, so dividing by it removes the tilt
    and leaves the overall scale alone. Same definition as stage4_decode/flatfield.py estimate()."""
    frames = [pd.read_parquet(p, columns=cols + ["fish_y", "fish_x"]) for p in files]
    d = pd.concat(frames, ignore_index=True)
    b = block_id(d.fish_y.values, d.fish_x.values, grid)
    out = {}
    for col in cols:
        v = d[col].to_numpy(float)
        tot = np.nanmedian(v)
        g = np.ones(grid * grid)
        for k in range(grid * grid):
            s = b == k
            if s.sum() >= MIN_PER_FF_BLOCK:
                m = np.nanmedian(v[s])
                if np.isfinite(m) and m > 0 and tot > 0:
                    g[k] = float(m / tot)
        out[col] = g.tolist()
    return dict(grid=grid, n_trenches=int(len(d)), n_fov=int(d.shape[0] and len(files)),
                factors=out)


def apply_flatfield(d, ff, cols):
    out = d.copy()
    b = block_id(out.fish_y.values, out.fish_x.values, ff["grid"])
    for col in cols:
        f = np.asarray(ff["factors"][col], float)[b]
        out[col] = out[col].to_numpy(float) / np.where(f > 0, f, 1.0)
    return out


def main():
    global CHANNELS, FRAME_H, FRAME_W
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-linked", required=True, help="source <chip>_linked directory (read only)")
    ap.add_argument("--out-linked", required=True, help="destination <chip>_linked directory")
    ap.add_argument("--n-rounds", type=int, default=10)
    ap.add_argument("--ff-grid", type=int, default=3, help="flat field block grid; 0 disables it")
    ap.add_argument("--ff-min-per-block", type=int, default=2000,
                    help="skip the flat field when the run holds fewer trenches than this per block")
    ap.add_argument("--block-grid", type=int, default=2, help="bit-calling reference block grid")
    ap.add_argument("--min-per-block", type=int, default=120)
    ap.add_argument("--limit-fov", type=int, default=None, help="for a smoke test")
    ap.add_argument("--channels", default="GFP,Cy5,Cy7", help="FISH channels, in codebook order")
    ap.add_argument("--frame-h", type=float, default=2304.0, help="camera frame height in pixels")
    ap.add_argument("--frame-w", type=float, default=4096.0, help="camera frame width in pixels")
    args = ap.parse_args()
    CHANNELS = tuple(args.channels.split(",")); FRAME_H = args.frame_h; FRAME_W = args.frame_w

    files = sorted(glob.glob(f"{args.in_linked}/linked_fov*.parquet"),
                   key=lambda p: int(p.split("linked_fov")[1].split(".")[0]))
    if args.limit_fov:
        files = files[:args.limit_fov]
    if not files:
        sys.exit(f"no linked_fov*.parquet under {args.in_linked}")
    os.makedirs(args.out_linked, exist_ok=True)
    cols = bitcols(None, CHANNELS, args.n_rounds)
    print(f"[rebit-v3] {len(files)} fields  ff_grid={args.ff_grid}  block_grid={args.block_grid}",
          flush=True)

    t0 = time.time()
    n_all = sum(pq.ParquetFile(p).metadata.num_rows for p in files)
    if args.ff_grid > 0 and n_all < args.ff_min_per_block * args.ff_grid ** 2:
        # a block median over few trenches follows which barcodes happen to sit there, not the
        # illumination, and dividing by it costs decoded trenches
        print(f"[rebit-v3] flat field skipped: {n_all:,} trenches is fewer than "
              f"{args.ff_min_per_block:,} per block on a {args.ff_grid}x{args.ff_grid} grid", flush=True)
        args.ff_grid = 0
        stale = f"{args.out_linked}/flatfield_v3.json"
        if os.path.exists(stale):
            os.remove(stale)
    if args.ff_grid > 0:
        ff = estimate_flatfield(files, cols, args.ff_grid)
        with open(f"{args.out_linked}/flatfield_v3.json", "w") as fh:
            json.dump(ff, fh, indent=1)
        print(f"[rebit-v3] flat field on {ff['n_trenches']:,} trenches, "
              f"{args.ff_grid}x{args.ff_grid} blocks, {time.time()-t0:.0f}s", flush=True)
    else:
        ff = None

    tot = chg = 0
    for n, p in enumerate(files, 1):
        d = pd.read_parquet(p)
        if len(d) < 2:
            continue
        src = apply_flatfield(d, ff, cols) if ff is not None else d
        bits, _ = bits_from_signals(src, list(CHANNELS), args.n_rounds,
                                    block_grid=args.block_grid,
                                    min_per_block=args.min_per_block,
                                    frame_h=FRAME_H, frame_w=FRAME_W)
        new = [encode_barcode(r) for r in bits]
        old = d["observed_barcode"].astype(str).tolist()
        chg += int(sum(a != b for a, b in zip(old, new))); tot += len(d)
        d["observed_barcode_whole_field"] = old
        d["observed_barcode"] = new
        d["flatfield_tag"] = f"v3_grid{args.ff_grid}" if ff is not None else "none"
        d["bitcall_block_grid"] = args.block_grid
        d.to_parquet(f"{args.out_linked}/{os.path.basename(p)}", index=False)
        if n % 50 == 0 or n == len(files):
            print(f"[rebit-v3]   {n}/{len(files)} fields  {tot:,} trenches  "
                  f"{100*chg/max(tot,1):.1f}% barcodes changed  {time.time()-t0:.0f}s", flush=True)
    print(f"[rebit-v3] done: {chg:,}/{tot:,} barcodes changed "
          f"({100*chg/max(tot,1):.1f}%)  {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
