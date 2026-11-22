"""Review of the trench rows ("lanes") between `extract` and `qc`.

extract_kymographs_v2.py writes, for every FOV, <kymograph dir>/lanes/lanes_fov<N>.json (every lane's
chosen crop window, the candidate placements it considered with their scores, rows gated out or
dropped as dim) and preview_fov<N>.npz (the registered max projection, 2x max-pooled). This module
reads them, flags lanes that look wrong, draws them, records your corrections, and records approval.
`key` is the name of a run opened with trenchable.nb.Run.

    L.summary(key)                         flag counts, and the FOVs to look at (worst first)
    L.next_fov(key)                        the worst flagged FOV not reviewed yet
    L.spot_check(key)                      a few UNflagged FOVs to look at too (the flags can miss things)
    L.show(key, fov)                       the FOV with every lane window (colour = flag) and its y profile
    L.show_lane(key, fov, yc)              one lane up close, with the alternative placements
    L.set_threshold(key, rel=0.15, pct=97, placement="anchor")  lane settings for the experiment (rel = fraction of
                                           each FOV's y-profile range; or a fixed level: set_threshold(key, 1350))
    L.bands(key, fov)                      the lanes the threshold finds, and the window each would get
    L.use_bands(key, fov)                  replace the FOV's lanes by the threshold lanes (shift= nudges one)
    L.use_bands_all(key)                   ... for every FOV (or only=[...]); then the recut re-extracts them
    L.browse(key)                          step through every FOV: lanes, detected rows, per-FOV sliders, OK / save
    L.sheet(key, page=0)                   contact sheet of 24 FOVs per page (no widgets)
    L.agreement(key, fov)                  do the threshold lanes agree with the rows the detector found?
    L.tune(key, fov)                       sliders for the threshold and each lane's offset (needs ipywidgets)
    L.suggest(key, fov, yc)                where that lane's closed (mother) end actually is, from the image
    L.set_lane(key, fov, yc, "anchor")     fix a lane ("anchor" | "centred" | "low"/"high" with mother_y | "drop")
    L.add_lane(key, fov, yc)               add a lane extraction missed
    L.mark_reviewed(key, fov)              record that you looked at it (with or without a fix)
    L.overrides(key)                       all corrections so far
    L.approve(key)                         record that the lanes are final

Chip geometry (seen in the previews): rows come in back-to-back pairs; the closed (mother) ends of the two
rows face each other across a dark wall, and the open mouths face outward onto the feeding channels, where
escaping cells spill out. So the reliable reference for a lane is the edge of its trench band that faces
its paired row (cells cannot spill across the wall), not the band's centre and not the pair midpoint.

Placements: "anchor" = one-sided window starting 10 px behind that closed-end edge and running 180 px toward
the mouth (see suggest); "centred" = symmetric window centred on the row centre (or on mother_y if given);
"low" / "high" = one-sided window starting 10 px behind the mother end at mother_y and extending
180 px toward higher / lower y.
"""
import os, json, glob, datetime
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from . import lane_geometry as G
from . import runs as _runs_registry

TLEN, BMARG = 180, 10
FLAG_COLORS = {"ok": "#43a047", "uncovered_band": "#000000", "duplicate_window": "#ff1744", "two_bands": "#d81b60", "midpoint_centred": "#8e24aa", "cuts_closed_end": "#6d4c41", "off_frame": "#e53935",
               "overlap": "#fb8c00", "override": "#1e88e5"}
FLAG_TEXT = {
    "two_bands": "the window holds two bright bands with a dark gap: likely two half-trenches (straddle)",
    "midpoint_centred": "symmetric window centred on the midpoint between paired rows",
    "off_frame": "the window runs off the image, so some trenches were not cropped",
    "overlap": "the window overlaps another lane's window by more than 40 px (paired rows normally overlap by ~25 px)",
    "cuts_closed_end": "the window misses the lane's closed end found in the image (the mother cell would be cut)",
    "duplicate_window": "two windows overlap by more than 100 px: the same trenches are cropped twice",
    "uncovered_band": "the FOV has a bright band (above the threshold) that no window covers: those trenches are not cropped",
}
SEVERITY = {"uncovered_band": 4, "duplicate_window": 4, "two_bands": 3, "midpoint_centred": 3, "cuts_closed_end": 3,
            "off_frame": 2, "overlap": 2}
# margin_vs_alt (not a flag): (score of the chosen window - best score of a DIFFERENT window) / chosen score.
# Negative = an alternative scored higher but the extractor preferred a centred window (by design it does
# so when a one-sided window wins by < 80); useful to look at, too common to flag.


# ---------------------------------------------------------------- files
def lanes_dir(key):
    return f"{_runs_registry.cfg(key).kymograph_dir}/lanes"


def _ovfile(key): return f"{lanes_dir(key)}/overrides.json"
def _revfile(key): return f"{lanes_dir(key)}/reviewed.json"
def _apfile(key): return f"{lanes_dir(key)}/approved.json"
def _load(p, default): return json.load(open(p)) if os.path.exists(p) else default


def _save(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"; json.dump(obj, open(tmp, "w"), indent=1); os.replace(tmp, p)


def fovs(key):
    """The fields that have a row record, in order."""
    return sorted(int(p.split("fov")[-1][:-5]) for p in glob.glob(f"{lanes_dir(key)}/lanes_fov*.json"))


def record(key, fov):
    p = f"{lanes_dir(key)}/lanes_fov{fov}.json"
    if not os.path.exists(p): raise FileNotFoundError(f"no lane record for {key} FOV {fov} (extract has not run for it)")
    return json.load(open(p))


def preview(key, fov):
    p = f"{lanes_dir(key)}/preview_fov{fov}.npz"
    return np.load(p)["max_projection_2x"] if os.path.exists(p) else None


# ---------------------------------------------------------------- threshold lanes
DEFAULTS = dict(threshold=None,     # a fixed y-profile level above which a lane's trenches are, or None = relative:
                rel=G.REL_DEFAULT,  # this fraction of each FOV's own profile range (lane_geometry.relative_threshold)
                pct=97.0,           # percentile across the trench grid used for the profile (97-99 finds sparse lanes)
                placement="anchor")  # "anchor" on the band's closed end, or "centred" on the band (see bands)
MIN_BAND = 30                       # px: shorter bright runs are noise, not lanes


def fish_preview(key, fov):
    """Max over every fluorescent FISH image of the FOV (each / its median), 2x pooled: where the barcode spots
    are. Written by extract; for records made before that, computed from the raw FISH images (~6 s) and cached."""
    p = f"{lanes_dir(key)}/fish_preview_fov{fov}.npz"
    if os.path.exists(p): return np.load(p)["fish_max_2x"].astype(np.float32)
    fd = _runs_registry.cfg(key).get("fish_dir")
    if not fd or not os.path.isdir(fd): return None
    fp = G.fish_preview(fd, fov)
    if fp is not None: np.savez_compressed(p, fish_max_2x=fp)
    return None if fp is None else fp.astype(np.float32)


def dropped(key, fov):
    """Row centres (y) dismissed for this FOV."""
    rows = _load(_ovfile(key), {}).get(str(fov), {}).get("rows", {})
    return sorted(int(y) for y, o in rows.items() if o.get("placement") == "drop")


def _mark_dropped(key, fov, d):
    dr = dropped(key, fov)
    d["row_y"] = (d.centre + d["shift"]).astype(int) if len(d) else []
    d["dropped"] = [any(abs(int(y) - x) <= 15 for x in dr) for y in d["row_y"]] if len(d) else []
    return d


def drop_rows(key, fov, rows):
    """Dismiss one or a few rows of a FOV: `rows` = row numbers as shown in browse / sheet / show (0 = top).
    Their trenches are not cropped (full extraction, or the recut for FOVs already extracted)."""
    fs, _ = fov_settings(key, fov)
    d = bands(key, fov, fs["threshold"], None, fs["pct"], fs["placement"])
    ov = _load(_ovfile(key), {}); e = ov.setdefault(str(fov), {}).setdefault("rows", {})
    for i in ([rows] if isinstance(rows, int) else rows):
        if not 0 <= i < len(d): raise IndexError(f"FOV {fov} has rows 0..{len(d) - 1}")
        e[str(int(d.centre[i] + d["shift"][i]))] = {"placement": "drop"}
    _save(_ovfile(key), ov); mark_reviewed(key, fov, note=f"dropped rows {rows}")
    return dropped(key, fov)


def restore_rows(key, fov, rows=None):
    """Undo drop_rows (all dropped rows of the FOV, or the given row numbers)."""
    ov = _load(_ovfile(key), {}); e = ov.get(str(fov), {}).get("rows", {})
    if rows is None:
        for y in [y for y, o in e.items() if o.get("placement") == "drop"]: e.pop(y)
    else:
        fs, _ = fov_settings(key, fov)
        d = bands(key, fov, fs["threshold"], None, fs["pct"], fs["placement"])
        for i in ([rows] if isinstance(rows, int) else rows):
            y = int(d.centre[i] + d["shift"][i])
            for k in [k for k in e if abs(int(k) - y) <= 15]: e.pop(k)
    _save(_ovfile(key), ov)
    return dropped(key, fov)


def _setfile(key): return f"{lanes_dir(key)}/settings.json"


def settings(key):
    """This experiment's lane settings (threshold, pct, placement), with defaults filled in."""
    return {**DEFAULTS, **_load(_setfile(key), {})}


def rule(s):
    """How the threshold is set, in words: a fixed level, or a fraction of each FOV's range."""
    return f"fixed {float(s['threshold']):g}" if s.get("threshold") is not None \
        else f"{100 * float(s.get('rel', G.REL_DEFAULT)):.0f}% of the FOV's range"


def resolve_threshold(key, fov, s=None):
    """The y-profile level in force for one FOV: the settings' fixed threshold, or (threshold None) the
    relative one computed from that FOV's own profile."""
    s = s or settings(key)
    if s.get("threshold") is not None: return float(s["threshold"])
    _, prof = profile(key, fov, s["pct"])
    return G.relative_threshold(prof, float(s.get("rel", G.REL_DEFAULT)))


def threshold(key):
    s = settings(key)
    if s["threshold"] is None: raise ValueError(f"{key} uses a relative threshold ({rule(s)}): per FOV, see fov_settings")
    return float(s["threshold"])


def use_defaults(key):
    """Accept the default lane settings (relative threshold, p97, anchor) for the full extraction."""
    _save(_setfile(key), dict(DEFAULTS)); return settings(key)


def set_threshold(key, value=None, pct=None, placement=None, rel=None):
    """Store this experiment's lane settings: value = a fixed y-profile level, or rel = a fraction of each
    FOV's own profile range (the default, 0.15; chips differ 2x in brightness, a fixed level does not carry
    over), pct (percentile across the trench grid; 90 gives tight bands, 97-99 also finds sparsely filled
    lanes but widens bands into the mouth-side spill), placement ('anchor' on the closed end, or 'centred')."""
    s = _load(_setfile(key), {})
    if value is not None: s["threshold"] = float(value)
    if rel is not None: s["rel"] = float(rel); s["threshold"] = None
    if pct is not None: s["pct"] = float(pct)
    if placement is not None:
        if placement not in ("centred", "anchor"): raise ValueError(placement)
        s["placement"] = placement
    _save(_setfile(key), s); return settings(key)


_PROF = {}


def profile(key, fov, pct=None):
    """(y in full-resolution pixels, brightness percentile across the trench grid) from the preview.
    Cached in memory per (FOV, percentile, preview file time): the review tables call this many times."""
    pct = settings(key)["pct"] if pct is None else pct
    pp = f"{lanes_dir(key)}/preview_fov{fov}.npz"
    k = (key, int(fov), float(pct), os.path.getmtime(pp) if os.path.exists(pp) else None)
    if k not in _PROF:
        rec, prev = record(key, fov), preview(key, fov)
        if prev is None: raise FileNotFoundError(f"no preview for {key} FOV {fov}")
        _PROF[k] = G.profile(prev, rec.get("x_first"), rec.get("x_last"), pct)
    return _PROF[k]


_runs = None  # (moved to lane_geometry.runs)


def bands(key, fov, thr=None, shift=None, pct=None, placement=None):
    """Lanes found by thresholding the y profile and the 190 px window each gets (lane_geometry.lanes:
    the same code the extractor's threshold lane mode runs). placement 'centred' = on the band centre;
    'anchor' = from the closed end facing the paired lane. shift = {lane index: px}."""
    s = settings(key)
    thr = resolve_threshold(key, fov, {**s, "pct": s["pct"] if pct is None else pct}) if thr is None else float(thr)
    placement = s["placement"] if placement is None else placement
    y, prof = profile(key, fov, pct)
    return G.lanes(y, prof, thr, placement, shift, H=record(key, fov).get("H", 2304))


def fov_settings(key, fov):
    """The lane settings in force for one FOV: its own (saved with use_bands / the browser) or the experiment's."""
    o = _load(_ovfile(key), {}).get(str(fov), {})
    s = {**settings(key), **(o.get("settings") or {})}
    s["rule"] = rule(s); s["threshold"] = resolve_threshold(key, fov, s)       # always a number for this FOV
    return s, bool(o.get("replace"))


def agreement(key, fov, thr=None, pct=None, placement=None):
    """Do the threshold lanes agree with the rows the row detector found? Each lane window should contain
    a detected row centre and each detected row centre should fall in a lane window. Rows gated out as dim
    count too (they are real rows). Disagreement is where the threshold may need adjusting for this FOV."""
    rec = record(key, fov)
    fs, _ = fov_settings(key, fov)
    d = bands(key, fov, fs["threshold"] if thr is None else thr, None, fs["pct"] if pct is None else pct,
              fs["placement"] if placement is None else placement)
    d = _mark_dropped(key, fov, d)
    gone = d.loc[d.dropped.astype(bool)]; d = d.loc[~d.dropped.astype(bool)]           # dismissed rows: neither needed nor counted
    gate = (rec.get("params") or {}).get("min_row_amplitude", 1500)
    faint = {g["yc"] for g in rec.get("rows_gated_out") or [] if g["amplitude"] < 0.5 * gate}   # noise, not rows
    rows = sorted(set(rec.get("rows_detected") or [ln["yc"] for ln in rec.get("lanes") or []]) - faint)
    rows = [y for y in rows if not any(r.window_y0 <= y < r.window_y1 for _, r in gone.iterrows())]
    inside = lambda y: [i for i, r in d.iterrows() if r.window_y0 <= y < r.window_y1]
    lanes_wo = [i for i, r in d.iterrows() if not any(r.window_y0 <= y < r.window_y1 for y in rows)]
    rows_wo = [y for y in rows if not inside(y)]
    shared = [i for i, r in d.iterrows() if sum(r.window_y0 <= y < r.window_y1 for y in rows) > 1]
    return dict(n_lanes=len(d), n_rows=len(rows), lanes_without_row=lanes_wo, rows_without_lane=rows_wo,
                lanes_with_2_rows=shared, agree=not (lanes_wo or rows_wo or shared))


def check_settings(key, thr=None, pct=None, placement=None, fovs=None):
    """Before the full extraction: what the lane settings give on every FOV with a lane record (the pilot).
    One row per FOV: lanes found, bands longer than the window, windows off the image. Prints the usual
    lane count and the FOVs that differ (look at those with show / tune)."""
    rows = []
    for p in sorted(glob.glob(f"{lanes_dir(key)}/lanes_fov*.json"), key=lambda s: int(s.split("fov")[-1][:-5])):
        f = int(p.split("fov")[-1][:-5])
        if fovs is not None and f not in fovs: continue
        try:
            fs, own = fov_settings(key, f)
            th, pc, pl = (thr if thr is not None else fs["threshold"]), (pct if pct is not None else fs["pct"]), \
                         (placement if placement is not None else fs["placement"])
            d = _mark_dropped(key, f, bands(key, f, th, None, pc, pl))
            ndrop = int(d.dropped.sum()); d = d.loc[~d.dropped.astype(bool)]
            ag = agreement(key, f, th, pc, pl)
            # a band longer than the window only matters for a centred window (it then clips one end); an
            # anchored window keeps the closed end and trims the mouth-side spill, which is what makes bands long
            rows.append(dict(fov=f, lanes=len(d), long=int((d.long & (d.placement == "centred")).sum()), off_frame=int(d.off_frame.sum()),
                             shortest=int(d.length.min()) if len(d) else None, longest=int(d.length.max()) if len(d) else None,
                             rows_detected=ag["n_rows"], agree_with_rows=ag["agree"], own_settings=own, threshold=th,
                             dropped=ndrop))
        except FileNotFoundError as e:
            rows.append(dict(fov=f, lanes=None, note=str(e)))
    t = pd.DataFrame(rows).set_index("fov")
    if len(t) and t.lanes.notna().any():
        mode = int(t.lanes.mode().iloc[0]); s = settings(key)
        odd = t[(t.lanes != mode) | (t.long > 0) | (t.off_frame > 0) | ~t.agree_with_rows.fillna(True).astype(bool)]
        print(f"{key}: settings threshold {(f'fixed {thr:g}' if thr is not None else rule(s))}, p{pct or s['pct']:g}, {placement or s['placement']} -> "
              f"usual {mode} lanes; FOVs to look at: {odd.index.tolist() or 'none'}")
    return t


def use_bands(key, fov, thr=None, shift=None, pct=None, placement=None):
    """Replace this FOV's lanes by the threshold lanes (the recut re-extracts it). shift = {lane index: px}."""
    d = bands(key, fov, thr, shift, pct, placement)
    if d.empty: raise RuntimeError(f"no band above the threshold in FOV {fov}; lower it or drop the FOV's lanes")
    ov = _load(_ovfile(key), {})
    keep = {k: v for k, v in ov.get(str(fov), {}).get("rows", {}).items() if v.get("placement") == "drop"}
    ov[str(fov)] = {"rows": keep, "replace": [{"yc": int(r.centre + r["shift"]), "placement": r.placement, "mother_y": int(r.mother_y)}
                                for _, r in d.iterrows()],
                    "settings": {**settings(key), **{k: v for k, v in dict(threshold=thr, pct=pct, placement=placement).items() if v is not None}}}
    _save(_ovfile(key), ov); mark_reviewed(key, fov, note=f"threshold lanes ({len(d)})")
    return d


def use_bands_all(key, thr=None, only=None, pct=None, placement=None):
    """use_bands for every FOV with a lane record (or the FOVs in `only`). Reports FOVs whose lane count
    differs from the usual one: look at those before the recut."""
    fovs = only or sorted(int(p.split("fov")[-1][:-5]) for p in glob.glob(f"{lanes_dir(key)}/lanes_fov*.json"))
    n = {}
    for f in fovs:
        try: n[f] = len(use_bands(key, f, thr, None, pct, placement))
        except Exception as e: n[f] = f"skipped: {e}"
    s = pd.Series(n, name="lanes")
    counts = s[s.apply(lambda v: isinstance(v, int))]
    if len(counts):
        mode = counts.mode().iloc[0]
        print(f"threshold lanes written for {len(counts)} FOVs; usual count {mode}; "
              f"different: {sorted(counts[counts != mode].index.tolist())}; skipped: {sorted(s[~s.index.isin(counts.index)].index.tolist())}")
    return s


# ---------------------------------------------------------------- flags
def _two_bands(prof):
    """Bright runs in a lane's y profile (2x preview coordinates). True if two runs of >= 6 px
    are separated by a dark run of >= 8 px (about 16 px at full resolution)."""
    if prof is None or len(prof) < 20 or not np.isfinite(prof).all(): return False
    bg, top = np.percentile(prof, 10), np.percentile(prof, 95)
    if top - bg <= 0: return False
    on = prof > bg + 0.4 * (top - bg)
    runs, start = [], None
    for i, v in enumerate(np.r_[on, False]):
        if v and start is None: start = i
        if not v and start is not None: runs.append((start, i)); start = None
    runs = [r for r in runs if r[1] - r[0] >= 6]
    return any(b[0] - a[1] >= 8 for a, b in zip(runs, runs[1:]))


def _lane_profile(prev, rec, ln):
    """90th percentile across the trench grid's x span, per y, inside the lane window (2x coords)."""
    if prev is None or rec.get("x_first") is None: return None
    y0, y1 = [max(0, v // 2) for v in ln["window"]]
    x0, x1 = rec["x_first"] // 2, rec["x_last"] // 2 + 1
    band = prev[y0:min(y1, prev.shape[0]), x0:x1].astype(np.float32)
    return np.percentile(band, 90, axis=1) if band.size else None


def table(key, with_profiles=True):
    """One row per lane of every FOV with a lane record, plus its flags."""
    rows = []
    ov = _load(_ovfile(key), {})
    for p in sorted(glob.glob(f"{lanes_dir(key)}/lanes_fov*.json"), key=lambda s: int(s.split("fov")[-1][:-5])):
        rec = json.load(open(p)); fov = rec["fov"]
        prev = preview(key, fov) if with_profiles else None
        lanes = rec.get("lanes") or []
        base = dict(fov=fov, fov_status=rec.get("status"), n_lanes=len(lanes), n_grid=rec.get("n_grid"),
                    n_validated=rec.get("n_validated"), rows_gated_out=len(rec.get("rows_gated_out") or []),
                    rows_dropped_dim=len(rec.get("rows_dropped_dim") or []), drift_max_px=rec.get("drift_max_px"),
                    overridden=str(fov) in ov)
        if not lanes:
            rows.append(dict(base, yc=None)); continue
        wins = [ln["window"] for ln in lanes]
        if with_profiles and prev is not None:
            try:
                fs, _ = fov_settings(key, fov)
                bd = bands(key, fov, fs["threshold"], None, fs["pct"], fs["placement"])
                base["disagree"] = not agreement(key, fov)["agree"]
                cov = lambda a, b: max([min(b, w[1]) - max(a, w[0]) for w in wins] + [0]) / max(b - a, 1)
                base["uncovered_bands"] = int(sum(cov(r.band_y0, r.band_y1) < 0.8 for _, r in bd.iterrows()))
                base["n_bands"] = len(bd)
            except Exception:
                pass
        for i, ln in enumerate(lanes):
            cands = sorted(ln.get("candidates") or [], key=lambda c: -c["score"])
            chosen = tuple(ln["window"])
            other = [c for c in cands if tuple(_window(c)) != chosen]
            sc = ln.get("p90_score")
            margin = (sc - other[0]["score"]) / max(sc, 1) if sc is not None and other else np.nan
            ov_lap = max([min(ln["window"][1], w[1]) - max(ln["window"][0], w[0]) for j, w in enumerate(wins) if j != i] or [0])
            part = ln.get("pair_partner_yc", -1)
            cut = False
            if with_profiles and part >= 0 and prev is not None:
                s = _suggest_from(rec, prev, ln, ln["yc"])
                if s and s["partner"] >= 0:
                    cut = (ln["window"][0] > s["mother_y"] - 5) if s["placement"] == "low" else (ln["window"][1] < s["mother_y"] + 5)
            dup = max([min(ln["window"][1], w[1]) - max(ln["window"][0], w[0]) for j, w in enumerate(wins) if j != i] or [0]) > 100
            f = dict(
                duplicate_window=bool(dup), uncovered_band=bool(base.get("uncovered_bands", 0) > 0),
                midpoint_centred=(ln["mother_side"] == "" and part >= 0 and ln["mother_y"] == (ln["yc"] + part) // 2
                                  and ln["mother_y"] != ln["yc"]),
                off_frame=bool(ln.get("off_frame")) or (ln.get("n_cropped") is not None and rec.get("n_validated")
                                                         and ln["n_cropped"] < rec["n_validated"] - 2),
                overlap=ov_lap > 40, cuts_closed_end=bool(cut),
                two_bands=_two_bands(_lane_profile(prev, rec, ln)) if with_profiles else False)
            rows.append(dict(base, yc=ln["yc"], placement=_placement(ln), source=ln["source"], mother_y=ln["mother_y"],
                             window_y0=ln["window"][0], window_y1=ln["window"][1], n_cropped=ln.get("n_cropped"),
                             score=ln.get("p90_score"), margin_vs_alt=round(margin, 3) if np.isfinite(margin) else None,
                             overlap_px=ov_lap, **f))
    d = pd.DataFrame(rows)
    if d.empty: return d
    fl = [k for k in SEVERITY if k in d]
    d["flags"] = d[fl].fillna(False).apply(lambda r: ",".join(k for k in fl if r[k]), axis=1)
    d["severity"] = d[fl].fillna(False).astype(int).mul(pd.Series(SEVERITY)[fl]).sum(axis=1)
    return d


def _window(c):
    side = c.get("side")
    if side == "low": return [c["mother_y"] - BMARG, c["mother_y"] + TLEN]
    if side == "high": return [c["mother_y"] - TLEN, c["mother_y"] + BMARG]
    h = (TLEN + BMARG) // 2; return [c["mother_y"] - h, c["mother_y"] - h + TLEN + BMARG]


def _placement(ln):
    return {"": "centred", "low": "low", "high": "high"}.get(ln["mother_side"], ln["mother_side"])


def fov_table(key, lanes=None):
    """One row per FOV: lane count, flags, review state, worst first."""
    d = table(key) if lanes is None else lanes
    if d.empty:
        return pd.DataFrame(columns=["n_lanes", "status", "rows_gated_out", "rows_dropped_dim", "severity", "overridden",
                                     "flags", "lane_count_unusual", "fov_issue", "reviewed"])
    mode_n = int(d.groupby("fov").n_lanes.first().mode().iloc[0])
    rev = _load(_revfile(key), {})
    g = d.groupby("fov").agg(n_lanes=("n_lanes", "first"), status=("fov_status", "first"),
                             rows_gated_out=("rows_gated_out", "first"), rows_dropped_dim=("rows_dropped_dim", "first"),
                             severity=("severity", "sum"), overridden=("overridden", "first"),
                             flags=("flags", lambda s: ";".join(sorted({x for v in s for x in v.split(",") if x}))))
    g["disagree"] = d.groupby("fov").disagree.first().fillna(False).astype(bool) if "disagree" in d else False
    g["lane_count_unusual"] = g.n_lanes != mode_n
    g["fov_issue"] = ~g.status.isin(["ok", "detected"]) | g.lane_count_unusual | (g.rows_dropped_dim > 0)
    g["severity"] = g.severity + 2 * g.fov_issue.astype(int) + 4 * g.disagree.astype(int)
    g["reviewed"] = [str(f) in rev for f in g.index]
    return g.sort_values(["reviewed", "severity"], ascending=[True, False])


def summary(key):
    """Flag counts across the experiment, and the FOVs still to review (worst first)."""
    d = table(key)
    if d.empty:
        print(f"{key}: no lane records yet (run extract, or its pilot)"); return None
    ft = fov_table(key, d)
    n_fov = d.fov.nunique(); lanes = d[d.yc.notna()]
    counts = {k: int(lanes[k].sum()) for k in SEVERITY}
    print(f"{key}: {n_fov} FOVs with lane records, {len(lanes)} lanes; lanes per FOV: "
          f"{d.groupby('fov').n_lanes.first().value_counts().sort_index().to_dict()}")
    for k, v in counts.items(): print(f"  {k:17s} {v:5d} lanes   ({FLAG_TEXT[k]})")
    print(f"  FOVs whose lanes disagree with the detected rows: {int(ft.disagree.sum())}  (browse(key) -> 'next disagreeing')")
    print(f"  FOVs with an issue (status, unusual lane count, rows dropped as dim): {int(ft.fov_issue.sum())}")
    todo = ft[(ft.severity > 0) & ~ft.reviewed]
    print(f"  to review: {len(todo)} FOVs | reviewed: {int(ft.reviewed.sum())} | with overrides: {int(ft.overridden.sum())}")
    return todo


def spot_check(key, n=5, seed=0):
    """A random sample of FOVs with NO flag, to look at by eye: the flags only catch failures they were
    designed for, so a few unflagged FOVs per experiment should be checked too."""
    ft = fov_table(key)
    ok = ft[ft.severity == 0]
    return sorted(ok.sample(min(n, len(ok)), random_state=seed).index.astype(int).tolist()) if len(ok) else []


def next_fov(key):
    """The worst flagged FOV not reviewed yet (None when the queue is empty)."""
    ft = fov_table(key)
    if ft.empty: return None
    todo = ft[(ft.severity > 0) & ~ft.reviewed]
    return int(todo.index[0]) if len(todo) else None


# ---------------------------------------------------------------- pictures
def show(key, fov, thr=None, shift=None, figsize=(17, 8)):
    """The FOV's preview with every lane window, coloured by its worst flag; dotted: rows detected but
    gated out (dim); dashed at right: alternative placements of flagged lanes. Right panel: the y profile,
    the threshold (dashed line), the threshold lanes (grey) and the window each would get (white dash-dot);
    thr / shift preview other settings without saving anything."""
    rec = record(key, fov); prev = preview(key, fov)
    d = table(key); d = d[(d.fov == fov) & d.yc.notna()]
    fig, (ax, axp) = plt.subplots(1, 2, figsize=figsize, gridspec_kw=dict(width_ratios=[5, 1]), sharey=True)
    if prev is not None:
        ax.imshow(prev, cmap="gray", vmin=np.percentile(prev, 1), vmax=np.percentile(prev, 99.7), aspect="auto",
                  extent=(0, prev.shape[1] * 2, prev.shape[0] * 2, 0))
        yy, pp = profile(key, fov); axp.plot(pp, yy, "k-", lw=.8)
    x0, x1 = rec.get("x_first") or 0, rec.get("x_last") or rec.get("W", 4096)
    for _, r in d.iterrows():
        worst = max([k for k in SEVERITY if r[k]] or ["ok"], key=lambda k: SEVERITY.get(k, 0))
        col = FLAG_COLORS["override"] if str(r.source).startswith("override") else FLAG_COLORS[worst]
        ax.add_patch(mpatches.Rectangle((x0 - 8, r.window_y0), x1 - x0 + 16, r.window_y1 - r.window_y0, fill=False, ec=col, lw=2))
        axp.axhspan(r.window_y0, r.window_y1, color=col, alpha=.15)
        ax.text(x0 - 15, (r.window_y0 + r.window_y1) / 2, f"row {int(r.yc)}\n{r.placement}\n{r['flags'] or 'ok'}",
                ha="right", va="center", fontsize=7, color=col)
        if r["flags"]:
            ln = next(l for l in rec["lanes"] if l["yc"] == r.yc)
            for c in ln.get("candidates") or []:
                w = _window(c)
                if w != [int(r.window_y0), int(r.window_y1)]:
                    ax.add_patch(mpatches.Rectangle((x1 + 20, w[0]), 60, w[1] - w[0], fill=False, ec=col, ls="--", lw=1))
    try:
        bd = bands(key, fov, thr, shift); th = fov_settings(key, fov)[0]["threshold"] if thr is None else thr
        st = settings(key)
        axp.axvline(th, color="k", ls="--", lw=1); axp.text(th, 0, f" threshold {th:g} (p{st['pct']:g}, {st['placement']})", fontsize=7, va="top")
        for i, r in bd.iterrows():
            axp.axhspan(r.band_y0, r.band_y1, xmin=0, xmax=.12, color="0.4")
            for a in (ax, axp):
                a.add_patch(mpatches.Rectangle((a.get_xlim()[0] if a is axp else x0 - 30, r.window_y0),
                                               (a.get_xlim()[1] - a.get_xlim()[0]) if a is axp else x1 - x0 + 60,
                                               r.window_y1 - r.window_y0, fill=False, ec="w" if a is ax else "k", ls="-.", lw=1))
            axp.text(axp.get_xlim()[1], (r.window_y0 + r.window_y1) / 2, f" {i}", fontsize=8, va="center")
    except Exception as e:
        bd = None; print("no threshold lanes:", e)
    for g in rec.get("rows_gated_out") or []:
        ax.axhline(g["yc"], color="w", ls=":", lw=1); ax.text(x1 + 90, g["yc"], f"gated out ({g['amplitude']})", color="w", fontsize=7)
    for g in rec.get("rows_dropped_dim") or []:
        ax.axhline(g["yc"], color="#ff8a80", ls=":", lw=1); ax.text(x1 + 90, g["yc"], "dropped: dim", color="#ff8a80", fontsize=7)
    ax.set_xlim(-200, rec.get("W", 4096) + 400)
    ax.set_title(f"{key} FOV {fov}: {len(d)} lanes, status {rec.get('status')}  (dashed at right: alternative placements of flagged lanes)", fontsize=10)
    axp.set_title(f"y profile (p{settings(key)['pct']:g} across the trench grid)", fontsize=9)
    ax.legend(handles=[mpatches.Patch(color=c, label=k) for k, c in FLAG_COLORS.items()], fontsize=7, loc="lower right", ncol=4)
    plt.tight_layout(); plt.show()
    if rec.get("override_log"): print("overrides applied in this record:", rec["override_log"])
    if bd is not None:
        print(f"threshold lanes (white dash-dot; index at right of the profile): {len(bd)}  -> LN.use_bands(key, fov) to use them")
    return d[["yc", "placement", "source", "window_y0", "window_y1", "n_cropped", "score", "margin_vs_alt", "overlap_px", "flags"]]


def show_lane(key, fov, yc, x_span=500):
    """One lane up close (a 500 px wide piece of the FOV), the chosen window (solid) and every
    alternative placement the extractor scored (dashed, with its score)."""
    rec = record(key, fov); prev = preview(key, fov)
    ln = min(rec["lanes"], key=lambda l: abs(l["yc"] - yc))
    xc = ((rec.get("x_first") or 0) + (rec.get("x_last") or 4096)) // 2
    y0, y1 = ln["window"][0] - 150, ln["window"][1] + 150
    fig, ax = plt.subplots(figsize=(12, 6))
    if prev is not None:
        ax.imshow(prev, cmap="gray", vmin=np.percentile(prev, 1), vmax=np.percentile(prev, 99.7),
                  extent=(0, prev.shape[1] * 2, prev.shape[0] * 2, 0), interpolation="nearest")
    ax.add_patch(mpatches.Rectangle((xc - x_span / 2, ln["window"][0]), x_span, ln["window"][1] - ln["window"][0],
                                    fill=False, ec="lime", lw=2.5, label=f"chosen: {_placement(ln)} ({ln['source']})"))
    for i, c in enumerate(sorted(ln.get("candidates") or [], key=lambda c: -c["score"])):
        w = _window(c)
        ax.add_patch(mpatches.Rectangle((xc - x_span / 2 + 8 * (i + 1), w[0]), x_span - 16 * (i + 1), w[1] - w[0], fill=False,
                                        ec=plt.cm.tab10(i), ls="--", lw=1.2, label=f"{c['name']}: score {c['score']}"))
    s = suggest(key, fov, ln["yc"])
    if s:
        ax.add_patch(mpatches.Rectangle((xc - x_span / 2 - 6, s["window"][0]), x_span + 12, 190, fill=False, ec="w", lw=1.5,
                                        ls="-.", label=f"'anchor' suggestion: {s['placement']} at {s['mother_y']} (band {s['band'][0]}-{s['band'][1]})"))
    ax.axhline(ln["yc"], color="c", lw=.8, ls=":"); ax.text(xc + x_span / 2, ln["yc"], " row centre", color="c", fontsize=8)
    if ln.get("pair_partner_yc", -1) >= 0:
        ax.axhline(ln["pair_partner_yc"], color="y", lw=.8, ls=":"); ax.text(xc + x_span / 2, ln["pair_partner_yc"], " paired row", color="y", fontsize=8)
    ax.set_xlim(xc - x_span / 2 - 20, xc + x_span / 2 + 120); ax.set_ylim(y1, y0)
    ax.legend(fontsize=8, loc="upper right"); ax.set_title(f"{key} FOV {fov} row {ln['yc']}", fontsize=10)
    plt.tight_layout(); plt.show()
    return pd.DataFrame(ln.get("candidates") or [])


def _draw_fov(ax, axp, key, fov, thr, pct, placement, compact=False, axf=None):
    """Preview + crop windows of the threshold rows (blue; red if they disagree with the detected rows; grey
    dashed if dismissed), row numbers at left, detected row centres (cyan ticks; red = no crop window);
    profile panel with the threshold. axf: the FISH image with the same crop windows (blue) and the box the
    barcode decoder reads in each trench (yellow). Returns (rows, agreement)."""
    rec, prev = record(key, fov), preview(key, fov)
    d = _mark_dropped(key, fov, bands(key, fov, thr, None, pct, placement)); ag = agreement(key, fov, thr, pct, placement)
    bad = set(ag["lanes_without_row"] + ag["lanes_with_2_rows"])      # row numbers (same index as d)
    if prev is not None:
        ax.imshow(prev, cmap="gray", vmin=np.percentile(prev, 1), vmax=np.percentile(prev, 99.7), aspect="auto",
                  extent=(0, prev.shape[1] * 2, prev.shape[0] * 2, 0))
    W, H = rec.get("W", 4096), rec.get("H", 2304)
    for i, r in d.iterrows():
        col = "0.6" if r.dropped else ("r" if i in bad else "#40c4ff")
        ax.add_patch(mpatches.Rectangle((0, r.window_y0), W, TLEN + BMARG, fill=False, ec=col, lw=1 if compact else 1.6,
                                        ls="--" if r.dropped else "-"))
        if not compact:
            ax.text(-20, (r.window_y0 + r.window_y1) / 2, f"row {i}" + (" dismissed" if r.dropped else ""),
                    ha="right", va="center", fontsize=8, color=col if col != "#40c4ff" else "k")
    for yc in rec.get("rows_detected") or []:
        ax.plot([-60, 0], [yc, yc], color="r" if yc in ag["rows_without_lane"] else "c", lw=2)
    ax.set_xlim(-260 if not compact else -80, W); ax.set_ylim(H, 0)
    if axp is not None:
        y, prof = profile(key, fov, pct)
        axp.plot(prof, y, "k-", lw=.8); axp.axvline(thr, color="r", ls="--", lw=1)
        for _, r in d.iterrows(): axp.axhspan(r.window_y0, r.window_y1, color="0.7" if r.dropped else "#40c4ff", alpha=.2)
        axp.set_ylim(H, 0); axp.set_yticks([])
    if axf is not None:
        fp = fish_preview(key, fov)
        dy = rec.get("live_to_fish_dy"); dy = 0.0 if dy is None or not np.isfinite(dy) else dy
        if fp is None:
            axf.text(.5, .5, "no FISH images for this FOV", ha="center", transform=axf.transAxes)
        else:
            axf.imshow(fp, cmap="gray", vmin=np.percentile(fp, 50), vmax=np.percentile(fp, 99.8), aspect="auto",
                       extent=(0, fp.shape[1] * 2, fp.shape[0] * 2, 0))
            for i, r in d.iterrows():
                if r.dropped: continue
                c = (r.window_y0 + r.window_y1) / 2 + dy
                axf.add_patch(mpatches.Rectangle((0, r.window_y0 + dy), W, TLEN + BMARG, fill=False, ec="#40c4ff", lw=1.2))
                axf.add_patch(mpatches.Rectangle((0, c - 30), W, 60, fill=False, ec="y", lw=1, ls="--"))
        axf.set_xlim(-260, W); axf.set_ylim(H, 0)
        axf.set_title(f"FISH (max over all barcode images; live-to-FISH shift {dy:+.1f} px): blue = crop window, "
                      f"yellow = the box read for the barcode", fontsize=9)
    return d, ag


def sheet(key, page=0, per_page=24, fovs=None, cols=6, only_disagree=False):
    """Contact sheet: many FOVs per figure, each with its threshold-lane windows (blue; red = disagrees with
    the detected rows, cyan/red ticks at left = detected rows). Title: FOV, lanes / rows, own settings (*).
    Page through with page=. No widgets needed."""
    all_f = fovs or sorted(int(p.split("fov")[-1][:-5]) for p in glob.glob(f"{lanes_dir(key)}/lanes_fov*.json"))
    if only_disagree:
        all_f = [f for f in all_f if not agreement(key, f)["agree"]]
    sel = all_f[page * per_page:(page + 1) * per_page]
    if not sel: print(f"no FOVs on page {page} ({len(all_f)} FOVs, {per_page} per page)"); return
    rows = int(np.ceil(len(sel) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.1 * rows), squeeze=False)
    for ax, f in zip(axes.flat, sel):
        fs, own = fov_settings(key, f)
        d, ag = _draw_fov(ax, None, key, f, fs["threshold"], fs["pct"], fs["placement"], compact=True)
        ax.set_title(f"FOV {f}: {ag['n_lanes']} crop rows / {ag['n_rows']} detected{' *' if own else ''}"
                     + (f" ({int(d.dropped.sum())} dismissed)" if d.dropped.any() else ""), fontsize=8,
                     color="k" if ag["agree"] else "r")
        ax.set_xticks([]); ax.set_yticks([])
    for ax in list(axes.flat)[len(sel):]: ax.axis("off")
    fig.suptitle(f"{key}: page {page + 1} of {int(np.ceil(len(all_f) / per_page))}  (red = threshold rows and detected rows disagree; "
                 f"* = own settings; grey dashed = dismissed)", fontsize=10)
    plt.tight_layout(); plt.show()


def browse(key, fovs=None, start=None):
    """Step through FOVs one at a time: the FOV with its threshold-lane windows and detected rows, its y
    profile, and this FOV's settings on sliders (start: the experiment's, or the FOV's own if saved).
      'OK'                 marks the FOV reviewed as it is
      'save for this FOV'  stores lanes with these settings for this FOV only (used by the full extraction and the recut)
      'reset'              removes this FOV's own lanes (back to the experiment's settings)
      'set for experiment' stores these settings as the experiment's
    'next disagreeing' jumps to the next FOV whose lanes and detected rows disagree."""
    import ipywidgets as W
    from IPython.display import display, clear_output
    fl = fovs or sorted(int(p.split("fov")[-1][:-5]) for p in glob.glob(f"{lanes_dir(key)}/lanes_fov*.json"))
    if not fl: print(f"{key}: no lane records yet"); return
    idx = W.Dropdown(options=fl, value=start if start in fl else fl[0], description="FOV", layout=W.Layout(width="160px"))
    thr = W.FloatSlider(description="threshold", min=300, max=5000, step=10, continuous_update=False, layout=W.Layout(width="45%"))
    pct = W.Dropdown(options=sorted({90, 95, 97, 99, *(int(fov_settings(key, f)[0]["pct"]) for f in fl)}), description="percentile", layout=W.Layout(width="170px"))
    pl = W.ToggleButtons(options=["centred", "anchor"], description="placement")
    b_prev, b_next, b_dis = W.Button(description="◀ previous"), W.Button(description="next ▶"), W.Button(description="next disagreeing ▶▶")
    b_ok, b_save = W.Button(description="OK", button_style="success"), W.Button(description="save for this FOV", button_style="primary")
    b_reset, b_exp = W.Button(description="reset"), W.Button(description="set for experiment")
    fish_w = W.Checkbox(value=False, description="show FISH image")
    drop_w = W.Text(placeholder="e.g. 2 or 2,5", description="rows", layout=W.Layout(width="220px"))
    b_drop, b_restore = W.Button(description="dismiss rows", button_style="warning"), W.Button(description="restore all rows")
    info, out = W.HTML(), W.Output()
    busy = {"on": False}

    def load(*_):
        busy["on"] = True
        fs, _ = fov_settings(key, idx.value)
        thr.value, pct.value, pl.value = float(fs["threshold"]), int(fs["pct"]), fs["placement"]
        busy["on"] = False; draw()

    def draw(*_):
        if busy["on"]: return
        f = idx.value
        with out:
            clear_output(wait=True)
            if fish_w.value:
                fig = plt.figure(figsize=(15, 12)); gs = fig.add_gridspec(2, 2, width_ratios=[5, 1.2])
                ax, axp, axf = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0])
            else:
                fig, (ax, axp) = plt.subplots(1, 2, figsize=(15, 6.5), gridspec_kw=dict(width_ratios=[5, 1.2])); axf = None
            d, ag = _draw_fov(ax, axp, key, f, thr.value, pct.value, pl.value, axf=axf)
            ax.set_title(f"{key} FOV {f}", fontsize=10); plt.tight_layout(); plt.show()
        fs, own = fov_settings(key, f); rev = str(f) in _load(_revfile(key), {})
        msg = (f"<b>{ag['n_lanes']} crop rows / {ag['n_rows']} detected rows</b> &nbsp; "
               + ("<span style='color:green'>agree</span>" if ag["agree"] else
                  f"<span style='color:red'>disagree: lanes without a row {ag['lanes_without_row']}, rows without a lane "
                  f"{ag['rows_without_lane']}, lanes with 2 rows {ag['lanes_with_2_rows']}</span>")
               + f" &nbsp;|&nbsp; {'own settings' if own else 'experiment settings'} &nbsp;|&nbsp; {'reviewed' if rev else 'not reviewed'}"
               + (f" &nbsp;|&nbsp; dismissed rows: {int(d.dropped.sum())}" if d.dropped.any() else "")
               + (f" &nbsp;|&nbsp; {int(d.long.sum())} band(s) longer than the window" if (d.long & (d.placement == 'centred')).any() else ""))
        info.value = msg

    def step(k):
        i = fl.index(idx.value) + k
        if 0 <= i < len(fl): idx.value = fl[i]

    def next_dis(_):
        for f in fl[fl.index(idx.value) + 1:]:
            if not agreement(key, f)["agree"]: idx.value = f; return
        info.value = "no disagreeing FOV after this one"

    b_prev.on_click(lambda _: step(-1)); b_next.on_click(lambda _: step(1)); b_dis.on_click(next_dis)
    b_ok.on_click(lambda _: (mark_reviewed(key, idx.value, note="ok in browser"), draw()))
    b_save.on_click(lambda _: (use_bands(key, idx.value, thr.value, None, pct.value, pl.value), draw()))
    b_reset.on_click(lambda _: (_reset_rows(key, idx.value), load()))

    def do_drop(_):
        try:
            drop_rows(key, idx.value, [int(x) for x in drop_w.value.replace(" ", "").split(",") if x != ""])
            drop_w.value = ""; draw()
        except Exception as e:
            info.value = f"<span style='color:red'>{e}</span>"
    b_drop.on_click(do_drop)
    b_restore.on_click(lambda _: (restore_rows(key, idx.value), draw()))
    fish_w.observe(draw, names="value")
    b_exp.on_click(lambda _: (set_threshold(key, thr.value, pct.value, pl.value), draw()))
    idx.observe(load, names="value")
    for w in (thr, pct, pl): w.observe(draw, names="value")
    display(W.VBox([W.HBox([b_prev, idx, b_next, b_dis, fish_w]), W.HBox([pct, pl]), thr,
                    W.HBox([b_ok, b_save, b_reset, b_exp]), W.HBox([drop_w, b_drop, b_restore]), info, out]))
    load()


def tune(key, fov):
    """Sliders for the threshold, the profile percentile, the placement and an offset for each lane; the y
    profile with the windows is redrawn as you move them. 'save for this FOV' writes the lanes (use_bands);
    'save settings for the experiment' stores threshold / percentile / placement for use_bands_all.
    Needs working ipywidgets; without them, call show / bands / use_bands with thr=, pct=, placement=, shift=."""
    import ipywidgets as W
    from IPython.display import display, clear_output
    s0, _ = fov_settings(key, fov)
    y, prof = profile(key, fov, 99)
    thr_w = W.FloatSlider(value=s0["threshold"], min=float(np.percentile(prof, 1)), max=float(np.percentile(prof, 99.5)), step=10,
                          description="threshold", continuous_update=False, layout=W.Layout(width="60%"))
    pct_w = W.Dropdown(options=sorted({90, 95, 97, 99, int(s0["pct"])}), value=int(s0["pct"]), description="percentile")
    pl_w = W.ToggleButtons(options=["centred", "anchor"], value=s0["placement"], description="placement")
    box, out, msg = W.VBox(), W.Output(), W.Label()
    sliders = []

    def current(): return bands(key, fov, thr_w.value, {i: s.value for i, s in enumerate(sliders)}, pct_w.value, pl_w.value)

    def draw(*_):
        d = current(); yy, pp = profile(key, fov, pct_w.value)
        with out:
            clear_output(wait=True)
            fig, ax = plt.subplots(figsize=(5, 9))
            ax.plot(pp, yy, "k-", lw=.8); ax.axvline(thr_w.value, color="r", ls="--", lw=1)
            for i, r in d.iterrows():
                ax.axhspan(r.band_y0, r.band_y1, xmax=.1, color="0.4")
                ax.add_patch(mpatches.Rectangle((ax.get_xlim()[0], r.window_y0), ax.get_xlim()[1] - ax.get_xlim()[0], TLEN + BMARG,
                                                fill=False, ec="r" if r.long or r.off_frame else "b", lw=1.2))
                ax.text(ax.get_xlim()[1], (r.window_y0 + r.window_y1) / 2, f" {i} {r.placement}", va="center", fontsize=8)
            ax.set_ylim(yy.max(), 0); ax.set_title(f"{key} FOV {fov}: {len(d)} lanes", fontsize=9); plt.show()

    def rebuild(*_):
        d = bands(key, fov, thr_w.value, None, pct_w.value, pl_w.value)
        sliders.clear()
        for i, r in d.iterrows():
            s = W.IntSlider(value=0, min=-95, max=95, description=f"lane {i} ({r.centre})", continuous_update=False,
                            style={"description_width": "120px"}, layout=W.Layout(width="60%"))
            s.observe(draw, names="value"); sliders.append(s)
        box.children = sliders; draw()

    def save(_):
        d = use_bands(key, fov, thr_w.value, {i: s.value for i, s in enumerate(sliders)}, pct_w.value, pl_w.value)
        msg.value = f"saved {len(d)} lanes for FOV {fov} (the recut will re-extract it)"

    def save_settings(_):
        set_threshold(key, thr_w.value, pct_w.value, pl_w.value)
        msg.value = f"stored for {key}: threshold {thr_w.value:g}, p{pct_w.value}, {pl_w.value}"

    for w in (thr_w, pct_w, pl_w): w.observe(rebuild, names="value")
    b1, b2 = W.Button(description="save for this FOV", button_style="primary"), W.Button(description="save settings for the experiment")
    b1.on_click(save); b2.on_click(save_settings)
    display(W.VBox([W.HBox([pct_w, pl_w]), thr_w, box, W.HBox([b1, b2]), msg, out])); rebuild()


# ---------------------------------------------------------------- corrections, review, approval
def suggest(key, fov, yc, search=150):
    """Where a lane's closed (mother) end is, from the image: the bright trench band of the lane's y profile
    (p90 across the trench grid, from the preview) containing or nearest the row centre, and its edge on the
    side of the paired row. Returns the 'anchor' placement (side + mother_y) and its window. Lanes without
    a paired row fall back to a window centred on the band (check those by eye: spill-out at the mouth
    shifts a band centre)."""
    rec, prev = record(key, fov), preview(key, fov)
    if prev is None: raise FileNotFoundError("no preview for this FOV")
    ln = min(rec.get("lanes") or [dict(yc=yc, pair_partner_yc=-1)], key=lambda l: abs(l["yc"] - yc))
    return _suggest_from(rec, prev, ln, yc, search)


def _suggest_from(rec, prev, ln, yc, search=150):
    partner = ln.get("pair_partner_yc", -1) if abs(ln["yc"] - yc) <= 15 else -1
    lo, hi = max(0, (yc - search) // 2), min(prev.shape[0], (yc + search) // 2)
    x0, x1 = (rec.get("x_first") or 0) // 2, (rec.get("x_last") or rec.get("W", 4096)) // 2 + 1
    prof = np.percentile(prev[lo:hi, x0:x1].astype(np.float32), 90, axis=1)
    bg, top = np.percentile(prof, 10), np.percentile(prof, 95)
    on = prof > bg + 0.4 * (top - bg)
    runs, start = [], None
    for i, v in enumerate(np.r_[on, False]):
        if v and start is None: start = i
        if not v and start is not None: runs.append((start, i)); start = None
    runs = [r for r in runs if r[1] - r[0] >= 6]
    if not runs: return None
    c = yc // 2 - lo
    run = min(runs, key=lambda r: 0 if r[0] <= c < r[1] else min(abs(c - r[0]), abs(c - r[1] + 1)))
    a, b = 2 * (lo + run[0]), 2 * (lo + run[1])
    if partner >= 0:
        side = "low" if partner < yc else "high"          # mother end faces the paired row
        mother_y = a if side == "low" else b
        win = [mother_y - BMARG, mother_y + TLEN] if side == "low" else [mother_y - TLEN, mother_y + BMARG]
        return dict(yc=int(yc), band=[int(a), int(b)], partner=int(partner), placement=side, mother_y=int(mother_y),
                    window=[int(win[0]), int(win[1])], note="")
    centre = (a + b) // 2; h = (TLEN + BMARG) // 2
    return dict(yc=int(yc), band=[int(a), int(b)], partner=-1, placement="centred", mother_y=int(centre),
                window=[int(centre - h), int(centre - h + TLEN + BMARG)],
                note="no paired row: centred on the bright band (spill-out at the mouth can shift it; check by eye)")


def set_lane(key, fov, yc, placement, mother_y=None):
    """Override one lane: 'anchor' (one-sided window from the closed end found in the image, see suggest),
    'centred' (window centred on the row, or on mother_y if given), 'low' / 'high' (needs mother_y = y of
    the mother end), or 'drop'."""
    if placement == "anchor":
        s = suggest(key, fov, yc)
        if s is None: raise RuntimeError(f"no bright band found near row {yc}; set it by hand")
        placement, mother_y = s["placement"], s["mother_y"]
    if placement not in ("centred", "low", "high", "drop"): raise ValueError(placement)
    if placement in ("low", "high") and mother_y is None: raise ValueError(f"placement {placement} needs mother_y")
    ov = _load(_ovfile(key), {}); e = ov.setdefault(str(fov), {}).setdefault("rows", {})
    e[str(int(yc))] = {"placement": placement, **({"mother_y": int(mother_y)} if mother_y is not None else {})}
    _save(_ovfile(key), ov); mark_reviewed(key, fov, note=f"override row {yc}: {placement}")
    return e


def drop_lane(key, fov, yc): return set_lane(key, fov, yc, "drop")


def add_lane(key, fov, yc, placement="centred", mother_y=None):
    """Add a lane that extraction missed (yc = the row's centre in full-resolution FOV pixels)."""
    ov = _load(_ovfile(key), {}); a = ov.setdefault(str(fov), {}).setdefault("add", [])
    a.append({"yc": int(yc), "placement": placement, **({"mother_y": int(mother_y)} if mother_y is not None else {})})
    _save(_ovfile(key), ov); mark_reviewed(key, fov, note=f"added row {yc}: {placement}")
    return a


def bulk_set(key, flag, placement="anchor"):
    """Set every lane carrying `flag` (e.g. 'two_bands') to `placement` ('anchor' re-anchors each window on
    its own closed end). Look at a few with show_lane / suggest first, and at the FOVs afterwards (the recut
    re-extracts them and their records are flagged again). Returns the lanes changed."""
    d = table(key); hit = d[d.yc.notna() & d[flag].fillna(False)]
    for _, r in hit.iterrows(): set_lane(key, int(r.fov), int(r.yc), placement)
    return hit[["fov", "yc", "placement", "flags"]]


def _reset_rows(key, fov):
    """Back to the experiment's settings for this FOV (dismissed rows stay dismissed)."""
    ov = _load(_ovfile(key), {}); e = ov.get(str(fov), {})
    keep = {k: v for k, v in e.get("rows", {}).items() if v.get("placement") == "drop"}
    if keep: ov[str(fov)] = {"rows": keep}
    else: ov.pop(str(fov), None)
    _save(_ovfile(key), ov)


def clear_override(key, fov, yc=None):
    ov = _load(_ovfile(key), {})
    if yc is None: ov.pop(str(fov), None)
    else: ov.get(str(fov), {}).get("rows", {}).pop(str(int(yc)), None)
    _save(_ovfile(key), ov)


def overrides(key):
    """All corrections, and whether the latest lane record of that FOV already includes them."""
    ov = _load(_ovfile(key), {}); rows = []
    for fov, e in ov.items():
        applied = _applied(key, int(fov))
        for yc, o in (e.get("rows") or {}).items(): rows.append(dict(fov=int(fov), yc=int(yc), action="set", **o, applied=applied))
        for a in e.get("add") or []: rows.append(dict(fov=int(fov), action="add", **a, applied=applied))
        for a in e.get("replace") or []: rows.append(dict(fov=int(fov), action="replace", **a, applied=applied))
    return pd.DataFrame(rows)


def _applied(key, fov):
    p = f"{lanes_dir(key)}/lanes_fov{fov}.json"
    return os.path.exists(p) and os.path.exists(_ovfile(key)) and os.path.getmtime(p) > os.path.getmtime(_ovfile(key)) \
        and bool(json.load(open(p)).get("override_log"))


def pending_fovs(key):
    """FOVs whose corrections are not yet in their lane record (the recut re-extracts exactly these)."""
    return sorted(int(f) for f in _load(_ovfile(key), {}) if not _applied(key, int(f)))


def mark_reviewed(key, fov, note=""):
    rev = _load(_revfile(key), {}); rev[str(fov)] = dict(time=f"{datetime.datetime.now():%Y-%m-%d %H:%M}", note=note)
    _save(_revfile(key), rev)


def approve(key, note=""):
    """Lanes are final: every flagged FOV reviewed and every correction applied. Recorded in lanes/approved.json."""
    if pending_fovs(key):
        raise RuntimeError(f"corrections not applied yet for FOVs {pending_fovs(key)}: run the recut first (Run.recut)")
    ft = fov_table(key)
    todo = ft[(ft.severity > 0) & ~ft.reviewed]
    if len(todo):
        raise RuntimeError(f"{len(todo)} flagged FOVs not reviewed yet (e.g. {list(todo.index[:10])}); "
                           f"look at them with show() and mark_reviewed(), or fix them")
    rec = dict(time=f"{datetime.datetime.now():%Y-%m-%d %H:%M}", note=note, n_fov=int(len(ft)),
               n_overridden=int(ft.overridden.sum()), n_reviewed=int(ft.reviewed.sum()))
    _save(_apfile(key), rec)
    return rec


def approval(key):
    """The approval record if it is still valid (no lane record or correction newer than it), else None."""
    if not os.path.exists(_apfile(key)): return None
    t = os.path.getmtime(_apfile(key))
    newer = [p for p in glob.glob(f"{lanes_dir(key)}/lanes_fov*.json") + [_ovfile(key)] if os.path.exists(p) and os.path.getmtime(p) > t]
    return None if newer else json.load(open(_apfile(key)))
