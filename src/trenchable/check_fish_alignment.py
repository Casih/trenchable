#!/usr/bin/env python
"""Stage 1e: movie-to-FISH alignment check (and correction), between stage 1c and stage 1d (2026-10-06).

Stage 1d reads each trench's FISH signal at its crop window moved by the field of view's movie-to-FISH shift.
This step re-decides that shift for every FOV, compares it with the shift on record, and writes
<kymograph dir>/fish_alignment.parquet: one row per FOV with the shift on record, the proposed shift, how it was
decided, and whether it differs by more than TOL px. With --apply it also writes the proposed shifts into
metadata.parquet, the lane records (modification times preserved, so review and approval stay valid) and the
kymograph attributes, and marks the check as applied.

How the shift is decided (extract_kymographs_v2.fish_shift / fish_dx_from_fluor):
  * usable FISH brightfield (rep1): measured by phase correlation with the movie; kept unless implausible (> 40 px);
  * blank FISH brightfield (rep2, rep3: camera noise only):
      x measured from the FISH fluorescence within +-7 px, used only if the match clearly beats "no shift" (else 0);
      y from where the FISH cells end at the rows' closed ends (lane_geometry.fish_dy_from_closed_ends), one
      estimate per FOV, smoothed along FOV number over the trusted ones (lane_geometry.smooth_dy), and used only
      where the smoothed value exceeds Y_TOL (else 0). Added 2026-10-07 after one chip showed a y drift of +12 to
      +35 px across the FISH acquisition; the other chips read within +-3 px of aligned.
  Every FOV with a FISH image also gets the closed-end estimate in dy_edge / edge_score as a cross-check.

    python check_fish_alignment.py --kymo-dir <artifacts>/<exp>/kymograph --fish-dir <raw>/FISH [--apply] [--workers N]
"""
import os, sys, glob, json, argparse
from multiprocessing import Pool
import numpy as np, pandas as pd, h5py
from . import extract_kymographs_v2 as X
from . import lane_geometry as G

TOL = 2.0   # px: differences below this are within the precision of the x estimate
Y_TOL = 5.0  # px: smoothed closed-end dy at or below this is read as aligned (aligned chips read within +-3 px)


def decide(args):
    kd, fd, p = args
    rec = json.load(open(p)); fov = rec["fov"]; lanes = f"{kd}/lanes"
    cur = (rec.get("live_to_fish_dy"), rec.get("live_to_fish_dx"))
    bf = X.load_fish_bf(fd, fov, cycle=1)
    rng = None if bf is None else float(np.percentile(bf[::4, ::4], 99) - np.percentile(bf[::4, ::4], 1))
    fp = f"{lanes}/fish_preview_fov{fov}.npz"
    fish = np.load(fp)["fish_max_2x"] if os.path.exists(fp) else (G.fish_preview(fd, fov) if bf is not None else None)
    if fish is not None and not os.path.exists(fp): np.savez_compressed(fp, fish_max_2x=fish)
    mothers = [(l["mother_y"], l.get("mother_side")) for l in rec.get("lanes", []) if l.get("mother_y") is not None]
    edge = G.fish_dy_from_closed_ends(fish, mothers, rec.get("x_first"), rec.get("x_last")) if fish is not None \
        else (np.nan, np.nan, np.nan)
    if bf is None:
        dy, dx, how = 0.0, 0.0, "no_brightfield:assumed_0"
    elif rng >= X.BF_MIN_RANGE:
        ok = cur[0] is not None and np.isfinite(cur[0]) and max(abs(cur[0]), abs(cur[1])) <= X.MAX_FISH_SHIFT
        dy, dx, how = (float(cur[0]), float(cur[1]), "brightfield:measured") if ok else (0.0, 0.0, "brightfield:not_measured_or_implausible_assumed_0")
    else:
        lp = f"{lanes}/preview_fov{fov}.npz"
        if fish is None or not os.path.exists(lp):
            dy, dx, how = 0.0, 0.0, "blank_brightfield:no_fluorescence_assumed_0"
        else:
            dx, h = X.fish_dx_from_fluor(np.load(lp)["max_projection_2x"], fish, rec.get("x_first"), rec.get("x_last"))
            dy, how = 0.0, f"blank_brightfield:{h}"
    # no shift on record (FOVs where nothing was cropped, or registration failed): stage 1d uses 0 then
    cdy = cur[0] if cur[0] is not None and np.isfinite(cur[0]) else 0.0
    cdx = cur[1] if cur[1] is not None and np.isfinite(cur[1]) else 0.0
    return dict(fov=fov, brightfield_range=rng, dy_on_record=cdy, dx_on_record=cdx, dy=dy, dx=dx, how=how,
                dy_edge=edge[0], edge_retraction=edge[1], edge_score=edge[2])


def set_y(d):
    """Blank-brightfield FOVs: dy from the smoothed closed-end estimates (see the module docstring)."""
    blank = d.how.str.startswith("blank_brightfield")
    d["dy_edge_smoothed"] = G.smooth_dy(d.fov.values, d.dy_edge.values, d.edge_score.values)
    use = blank & d.dy_edge_smoothed.notna() & (d.dy_edge_smoothed.abs() > Y_TOL)
    d.loc[use, "dy"] = d.loc[use, "dy_edge_smoothed"].round(1)
    d.loc[use, "how"] = d.loc[use, "how"] + d.loc[use, "dy_edge_smoothed"].map(lambda v: f",y_from_closed_ends({v:+.1f})")
    d.loc[blank & ~use, "how"] = d.loc[blank & ~use, "how"] + ",y_aligned_by_closed_ends"
    d["needs_correction"] = ~(((d.dy - d.dy_on_record).abs() <= TOL) & ((d.dx - d.dx_on_record).abs() <= TOL))
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kymo-dir", required=True); ap.add_argument("--fish-dir", required=True)
    ap.add_argument("--apply", action="store_true"); ap.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    a = ap.parse_args()
    recs = sorted(glob.glob(f"{a.kymo_dir}/lanes/lanes_fov*.json"), key=lambda s: int(s.split("fov")[-1][:-5]))
    with Pool(a.workers) as pool:
        d = pd.DataFrame(pool.map(decide, [(a.kymo_dir, a.fish_dir, p) for p in recs])).sort_values("fov")
    d = set_y(d.reset_index(drop=True))
    d["applied"] = False
    if a.apply:
        new = {r.fov: (r.dy, r.dx, r.how) for r in d.itertuples()}
        for p in recs:
            rec = json.load(open(p)); f = rec["fov"]; st = os.stat(p)
            rec.update(live_to_fish_dy=new[f][0], live_to_fish_dx=new[f][1], fish_reg=new[f][2])
            tmp = p + ".tmp"; json.dump(rec, open(tmp, "w"), indent=1); os.replace(tmp, p); os.utime(p, (st.st_atime, st.st_mtime))
            kp = f"{a.kymo_dir}/kymograph_{f}.hdf5"
            if d.loc[d.fov == f, "needs_correction"].item() and os.path.exists(kp):
                with h5py.File(kp, "r+") as h: h.attrs["live_to_fish_dy"] = new[f][0]; h.attrs["live_to_fish_dx"] = new[f][1]
        mp = f"{a.kymo_dir}/metadata.parquet"
        if os.path.exists(mp):
            m = pd.read_parquet(mp)
            m["live_to_fish_dy"] = m.file_idx.map({f: v[0] for f, v in new.items()}).fillna(m.live_to_fish_dy)
            m["live_to_fish_dx"] = m.file_idx.map({f: v[1] for f, v in new.items()}).fillna(m.live_to_fish_dx)
            m.to_parquet(mp, index=False)
        d["dy_on_record"], d["dx_on_record"], d["needs_correction"], d["applied"] = d.dy, d.dx, False, True
    d.to_parquet(f"{a.kymo_dir}/fish_alignment.parquet", index=False)
    print(f"{a.kymo_dir}: {len(d)} FOVs | {d.how.str.split('(').str[0].value_counts().to_dict()} | "
          f"needing correction: {int(d.needs_correction.sum())}{' (applied)' if a.apply else ''}")
