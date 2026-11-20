#!/usr/bin/env python
"""Stage 3b: lineage tracking and growth for every segmented trench (the method is in lineage.py).

Each trench whose closed end stage 2b decided is read with the closed end at low y, its cells tracked from
frame to frame, and its growth summarised. Length is the cell's extent along the trench (rows spanned) plus
the chip's boundary offset (delta, or delta_mother for the cell at the closed end); on vehicle trenches it
is half as noisy from frame to frame as the length implied by the mask's area and width (0.039 vs 0.081 in
log length), so it is the measure used.

Two modes:
  --calibrate  tracks a sample of kept trenches (rule B verdict not a drop) with delta 0 and the default
               (wide) priors and writes <out-dir>/calibration.json: the two boundary offsets
               (lineage.calibrate_delta), the centre and spread of the sister length ratio at the
               mother's divisions (the tracker's division prior, lineage.calibrate_sisters) and the
               spread of a pair's log growth factor around its neighbours' (the growth prior,
               lineage.calibrate_growth), from frame pairs before induction (healthy growth on every
               chip, whatever the induction level).
  (default)    tracks every trench with that calibration and writes, per field of view (a field already written
               by the same code with the same calibration is skipped; both record the code's fingerprint):
                 lineage_<fov>.h5      per trench series: frames (mother_present, mother_L, mother_V,
                                       n_cells) and frame pairs (mother_lam, mother_lamv, mother_div,
                                       bio_lam, bio_lamv, other_lam, n_lost, n_appear, n_merge, g, cost)
                 trench_<fov>.parquet  per trench summaries (lineage.summarize), the orientation check, the
                                       tracker's error rates, the share of frame pairs whose moves the
                                       growth prior changed, and the projection gauge (lineage.gauge)

    python lineage_from_masks.py --masks-dir M --kymograph-dir K --out-dir O [--qc Q] [--calibrate]
        [--shard i --n-shards k] [--workers w] [--fovs a,b,c]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import h5py
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
from . import lineage as LN  # noqa: E402
from . import orientation as O  # noqa: E402

# Window boundaries. Set by main() from --split-frame / --end-frame before any worker starts
# (workers are forked, so they inherit them). pre = frames [0, INDUCTION_FRAME),
# post = frames [INDUCTION_FRAME, POST_END). With no split frame the whole movie is "pre".
INDUCTION_FRAME = None
POST_END = None


def _movie_frames(masks_dir):
    fs = sorted(glob.glob(os.path.join(masks_dir, "masks_*.h5")))
    if not fs:
        raise SystemExit(f"no masks_*.h5 in {masks_dir}")
    with h5py.File(fs[0], "r") as h:
        return int(h.attrs["T"])
CAL_FIELDS, CAL_TRENCHES = 40, 40
SERIES_T = ["mother_present", "mother_L", "mother_V", "n_cells"]
SERIES_P = ["mother_lam", "mother_lamv", "mother_div", "bio_lam", "bio_lamv", "other_lam",
            "n_lost", "n_appear", "n_merge"]


def _code():
    """Fingerprint of the tracker's source (lineage.py, this file, common/orientation.py). Calibrations and
    field outputs record it, and anything made by other code is recomputed, never reused."""
    h = hashlib.sha1()
    for f in ("lineage.py", "lineage_from_masks.py", "orientation.py"):
        with open(os.path.join(HERE, f), "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:12]


CODE = _code()


def params_of(cal):
    """The tracker's cost model for a chip, from its calibration.json."""
    return LN.Params(sR=cal["sister_sd"], mu0=cal["sister_mu_mother"], sG=cal["g_sd"])


def track_one(lab, delta, params=None, delta_mother=None):
    """cells, tracking, series and geometry of one label movie (closed end at low y). The cell at the
    closed end (first cell, within WALL_TOL of the wall) takes delta_mother, every other cell delta."""
    c = LN.cells(lab)
    ext, _ = LN.lengths(c)
    geo = LN.geometry(c)
    off = np.full(ext.shape, float(delta))
    if delta_mother is not None and np.isfinite(geo["wall"]):
        at_wall = (c["n"] > 0) & (c["y0"][:, 0] - geo["wall"] <= LN.WALL_TOL)
        off[at_wall, 0] = float(delta_mother)
    L = np.maximum(ext + off, 1.0)            # a one row fragment would otherwise reach zero length
    V = LN.volume(L, c["width"])
    if not np.isfinite(geo["wall"]):
        return c, L, None, None, geo
    tr = LN.track(c, L, geo, params)
    s = LN.series(c, L, V, geo, tr)
    return c, L, tr, s, geo


def _current(out_h5, p):
    """An existing field output counts as done only if this code tracked it with this calibration."""
    try:
        with h5py.File(out_h5, "r") as fh:
            a = fh.attrs
            return (str(a.get("code", "")) == CODE
                    and float(a.get("delta", np.nan)) == p["delta"]
                    and float(a.get("delta_mother", np.nan)) == p["delta_mother"]
                    and float(a.get("sister_sd", np.nan)) == float(p["params"].v[3])
                    and float(a.get("sister_mu_mother", np.nan)) == float(p["params"].v[9])
                    and float(a.get("g_sd", np.nan)) == float(p["params"].v[10]))
    except OSError:
        return False


def field(p):
    f = p["file_idx"]
    out_h5 = os.path.join(p["out_dir"], f"lineage_{f}.h5")
    out_pq = os.path.join(p["out_dir"], f"trench_{f}.parquet")
    if os.path.exists(out_h5) and os.path.exists(out_pq) and not p["force"] and _current(out_h5, p):
        return dict(file_idx=f, status="skipped_exists")
    t0 = time.time()
    rows = []
    with h5py.File(p["masks_path"], "r") as mh, h5py.File(p["kymo_path"], "r") as kh:
        ti = mh["trench_idx"][:].astype(np.int64)
        T = int(mh.attrs["T"])
        n = len(ti)
        dset = kh[p["channel"]]
        A = {k: np.full((n, T), np.nan, np.float32) for k in SERIES_T}
        B = {k: np.full((n, T - 1), np.nan, np.float32) for k in SERIES_P + ["g", "cost"]}
        for i, t in enumerate(ti):
            ce = p["closed"].get(int(t), "")
            rec = dict(file_idx=f, file_trench_idx=int(t), closed_end=ce)
            if ce not in ("low", "high"):
                rec["lin_status"] = "undecided"; rows.append(rec); continue
            lab = O.closed_low(mh["masks"][i], ce)
            c, L, tr, s, geo = track_one(lab, p["delta"], p["params"], p["delta_mother"])
            rec.update(lin_orient_ok=geo["orient_ok"], lin_stab_low=geo["stab_low"], lin_stab_high=geo["stab_high"],
                       lin_wall=geo["wall"], lin_exit=geo["exit"])
            if s is None:
                rec["lin_status"] = "too_few_frames"; rows.append(rec); continue
            rec["lin_status"] = "ok"
            rec.update(LN.summarize(s, INDUCTION_FRAME, POST_END))
            rec.update(lin_cost_med=float(np.nanmedian(tr["cost"])) if np.isfinite(tr["cost"]).any() else np.nan,
                       lin_cost_p90=float(np.nanpercentile(tr["cost"], 90)) if np.isfinite(tr["cost"]).any() else np.nan,
                       lin_lost_rate=float(np.nanmean(s["n_lost"])) if np.isfinite(s["n_lost"]).any() else np.nan,
                       lin_appear_rate=float(np.nanmean(s["n_appear"])) if np.isfinite(s["n_appear"]).any() else np.nan,
                       lin_merge_rate=float(np.nanmean(s["n_merge"])) if np.isfinite(s["n_merge"]).any() else np.nan,
                       lin_prior_changed=float(np.mean(tr["changed"][np.isfinite(tr["g"])])) if np.isfinite(tr["g"]).any() else np.nan,
                       lin_ncells_med=float(np.median(s["n_cells"])))
            rec.update(LN.gauge(O.closed_low(dset[int(t), :T], ce), c))
            for k in SERIES_T:
                A[k][i] = s[k]
            for k in SERIES_P:
                B[k][i] = s[k]
            B["g"][i] = tr["g"]; B["cost"][i] = tr["cost"]
            rows.append(rec)
    tmp = out_h5 + ".tmp"
    with h5py.File(tmp, "w") as fh:
        fh.attrs.update(dict(code=CODE, file_idx=f, T=T, delta=p["delta"], delta_mother=p["delta_mother"], sister_sd=float(p["params"].v[3]),
                             sister_mu_mother=float(p["params"].v[9]), g_sd=float(p["params"].v[10]),
                             prior_half=LN.PRIOR_HALF, measure="extent", frame_min=LN.FRAME_MIN,
                             induction_frame=INDUCTION_FRAME, post_end=POST_END))
        fh.create_dataset("trench_idx", data=ti)
        fh.create_dataset("closed_end", data=np.array([p["closed"].get(int(t), "") for t in ti], dtype="S6"))
        for k, v in {**A, **B}.items():
            fh.create_dataset(k, data=v, compression="gzip", compression_opts=4)
    os.replace(tmp, out_h5)
    pd.DataFrame(rows).to_parquet(out_pq + ".tmp", index=False)
    os.replace(out_pq + ".tmp", out_pq)
    return dict(file_idx=f, status="ok", n=n, elapsed=time.time() - t0)


def calibrate(args, closed, fovs):
    """Sample kept trenches across the chip, track with delta 0, write calibration.json."""
    qc = pd.read_parquet(args.qc, columns=["file_idx", "file_trench_idx", "verdict"])
    kept = set(map(tuple, qc[~qc.verdict.str.startswith("drop_")][["file_idx", "file_trench_idx"]].values.tolist()))
    rng = np.random.default_rng(0)
    rows = []; gres = []; nt = 0
    for f in sorted(rng.choice(fovs, min(CAL_FIELDS, len(fovs)), replace=False)):
        with h5py.File(os.path.join(args.masks_dir, f"masks_{f}.h5"), "r") as mh:
            ti = mh["trench_idx"][:]
            ok = [i for i, t in enumerate(ti) if (int(f), int(t)) in kept and closed.get(int(f), {}).get(int(t), "") in ("low", "high")]
            for i in sorted(rng.choice(ok, min(CAL_TRENCHES, len(ok)), replace=False)) if ok else []:
                ce = closed[int(f)][int(ti[i])]
                c, L, tr, s, geo = track_one(O.closed_low(mh["masks"][i], ce), 0.0)
                if tr is None:
                    continue
                rows += LN.division_steps(c, L, geo, tr, INDUCTION_FRAME - 1)
                gres += LN.growth_steps(tr, INDUCTION_FRAME - 1)
                nt += 1
    res = LN.calibrate_delta(rows)
    res.update(LN.calibrate_sisters(rows, res["delta"], res["delta_mother"]))
    res.update(LN.calibrate_growth(gres))
    res.update(code=CODE, measure="extent", trenches=nt, fields=min(CAL_FIELDS, len(fovs)), frame_pairs="before induction")
    with open(os.path.join(args.out_dir, "calibration.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"[lineage] calibration: {res}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks-dir", required=True)
    ap.add_argument("--kymograph-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--qc", default=None)
    ap.add_argument("--channel", default="mCherry")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--fovs", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--split-frame", type=int, default=None,
                    help="first frame of the second window (for example the frame a treatment starts); "
                         "summaries are written for frames before it (pre_*) and from it on (post_*). "
                         "Default: the whole movie is one window, written as pre_*")
    ap.add_argument("--end-frame", type=int, default=None, help="end of the second window (default: last frame)")
    ap.add_argument("--frame-min", type=float, default=LN.FRAME_MIN, help="minutes between frames")
    args = ap.parse_args()
    global INDUCTION_FRAME, POST_END
    _T = _movie_frames(args.masks_dir)
    POST_END = min(args.end_frame or _T, _T)
    INDUCTION_FRAME = POST_END if args.split_frame is None else int(args.split_frame)
    LN.FRAME_MIN = float(args.frame_min)
    args.qc = args.qc or os.path.join(args.masks_dir, "qc_audit_v3", "qc_per_trench_v2.parquet")
    os.makedirs(args.out_dir, exist_ok=True)
    closed = {}
    for (f, t), e in O.closed_end_of(args.qc).items():
        closed.setdefault(f, {})[t] = e
    fovs = sorted(int(os.path.basename(m)[len("masks_"):-len(".h5")])
                  for m in glob.glob(os.path.join(args.masks_dir, "masks_*.h5")))
    if args.fovs:
        keep = {int(x) for x in args.fovs.split(",")}
        fovs = [f for f in fovs if f in keep]
    if args.calibrate:
        calibrate(args, closed, fovs)
        return
    cal = os.path.join(args.out_dir, "calibration.json")
    if not os.path.exists(cal):
        raise SystemExit(f"no {cal}: run with --calibrate first")
    calib = json.load(open(cal))
    delta = float(calib["delta"])
    if calib.get("code") != CODE:
        raise SystemExit(f"{cal} was made by other tracker code ({calib.get('code')}, this is {CODE}): "
                         f"run with --calibrate again")
    params = params_of(calib)
    fovs = [f for i, f in enumerate(fovs) if i % args.n_shards == args.shard]
    pay = [dict(file_idx=f, out_dir=args.out_dir, channel=args.channel, force=args.force, delta=delta,
                delta_mother=float(calib["delta_mother"]), params=params,
                masks_path=os.path.join(args.masks_dir, f"masks_{f}.h5"),
                kymo_path=os.path.join(args.kymograph_dir, f"kymograph_{f}.hdf5"),
                closed=closed.get(f, {})) for f in fovs]
    print(f"[lineage] shard {args.shard + 1}/{args.n_shards}: {len(pay)} fields, delta {delta:+.2f} px "
          f"(closed end {calib['delta_mother']:+.2f}), sister prior "
          f"{calib['sister_mu_mother']:+.3f} (closed end) / 0 sd {calib['sister_sd']:.3f}, growth prior sd "
          f"{calib['g_sd']:.3f}, {args.workers} workers", flush=True)
    t0 = time.time(); failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(field, q): q["file_idx"] for q in pay}
        for j, fut in enumerate(as_completed(futs), 1):
            try:
                r = fut.result()
            except Exception as exc:
                failed += 1
                print(f"[lineage] fov {futs[fut]} FAILED: {type(exc).__name__}: {exc}", flush=True)
                continue
            if j % 10 == 0 or j == len(pay):
                print(f"[lineage] {j}/{len(pay)} fields, last fov {r['file_idx']} {r['status']} "
                      f"elapsed={time.time() - t0:.0f}s", flush=True)
    print(f"[lineage] done, failed {failed}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
