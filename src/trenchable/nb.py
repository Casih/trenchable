"""The notebook layer: run the stages from a notebook and look at what each one produced.

    from trenchable import nb
    RUN = nb.Run("config.yaml")        # opens a run; RUN.key is the name every view takes
    RUN.status()
    RUN.io("extract")                  # what the stage reads and writes, and whether it is there
    print(RUN.command("extract"))      # the command, to paste into a terminal
    RUN.run("extract")                 # or run it from the cell

Every view reads what is on disk. The backbone is the fate table (`fates`): one row per extracted
trench with how far it got through the pipeline and why it stopped. Views that draw one trench take
(key, fov, trench); wrap them in `view(...)` to get one line instead of a traceback when the stage
that feeds them has not run yet.

Sections below: the run, the fate table, then one block of views per stage (extract and qc, FISH
alignment, mask QC, features, lineage, decode, tables).
"""
from __future__ import annotations

import datetime
import functools
import glob
import json
import os
import subprocess
import sys

import h5py
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib.colors import ListedColormap

from . import cli as CLI
from . import config as CFG
from . import runs

KEYS = ["file_idx", "file_trench_idx"]


# ============================================================================ the run
def _io_spec(c):
    ky = c.kymograph_dir
    spec = {
        "extract": [("in", "movie", c["movie"]), ("in", "FISH images (optional)", c.get("fish_dir")),
                    ("out", "row records", f"{ky}/lanes/lanes_fov*.json"), ("out", "row previews", f"{ky}/lanes/preview_fov*.npz"),
                    ("out", "crops", f"{ky}/kymograph_*.hdf5"), ("out", "trench table", f"{ky}/metadata.parquet")],
        "align": [("in", "row records", f"{ky}/lanes/lanes_fov*.json"), ("in", "FISH images", c.get("fish_dir")),
                  ("out", "alignment per field", f"{ky}/fish_alignment.parquet")],
        "qc": [("in", "crops", f"{ky}/kymograph_*.hdf5"), ("in", "trench table", f"{ky}/metadata.parquet"),
               ("out", "crop scores", f"{ky}/extraction_qc.parquet"), ("out", "score distributions", f"{ky}/extraction_qc_distributions.png"),
               ("out", "FISH signal per trench (FISH only)", f"{ky}/fish_qc.parquet"),
               ("out", "usable trenches", f"{ky}/include.parquet")],
        "segment": [("in", "usable trenches", f"{ky}/include.parquet"), ("in", "crops", f"{ky}/kymograph_*.hdf5"),
                    ("out", "masks", f"{c.masks_dir}/masks_*.h5")],
        "mask_qc": [("in", "masks", f"{c.masks_dir}/masks_*.h5"), ("out", "verdict per trench", c.qc_parquet),
                    ("out", "scorecard", f"{c.qc_dir}/scorecard_v2.png"), ("out", "galleries", f"{c.qc_dir}/flagged/*.png")],
        "features": [("in", "masks", f"{c.masks_dir}/masks_*.h5"), ("in", "verdict per trench", c.qc_parquet),
                     ("out", "features", f"{c.features_dir}/features_*.h5")],
        "lineage_calibrate": [("in", "masks", f"{c.masks_dir}/masks_*.h5"), ("in", "verdict per trench", c.qc_parquet),
                              ("out", "calibration", f"{c.lineage_dir}/calibration.json")],
        "lineage": [("in", "calibration", f"{c.lineage_dir}/calibration.json"), ("in", "masks", f"{c.masks_dir}/masks_*.h5"),
                    ("out", "per trench growth", f"{c.lineage_dir}/trench_*.parquet"),
                    ("out", "per frame tracking", f"{c.lineage_dir}/lineage_*.h5")],
        "fish_signals": [("in", "usable trenches", f"{ky}/include.parquet"), ("in", "FISH images", c.get("fish_dir")),
                         ("out", "signals", f"{c.signals_dir}/linked_fov*.parquet")],
        "fish_bits": [("in", "signals", f"{c.signals_dir}/linked_fov*.parquet"),
                      ("out", "called bits", f"{c.bits_dir}/linked_fov*.parquet")],
        "decode": [("in", "called bits", f"{c.bits_dir}/linked_fov*.parquet"), ("in", "codebook", c["codebook"].get("path")),
                   ("out", "decode", c.decode_parquet)],
        "tables": [("in", "features", f"{c.features_dir}/features_*.h5"), ("in", "verdict per trench", c.qc_parquet),
                   ("in", "per trench growth (optional)", f"{c.lineage_dir}/trench_*.parquet"),
                   ("in", "decode (optional)", c.decode_parquet),
                   ("out", "per trench table", f"{c.tables_dir}/trenches.parquet"),
                   ("out", "per frame tables", f"{c.tables_dir}/timeseries/fov_*.parquet")],
    }
    return spec


class Run:
    """One run of the pipeline: a config file and its output folder."""

    def __init__(self, config, name=None):
        self.config = os.path.abspath(config)
        self.cfg = CFG.load(self.config)
        self.key = runs.register(name or os.path.basename(os.path.normpath(self.cfg.out)), self.cfg)
        from . import lanes as LN
        e = self.cfg["extract"]
        LN.DEFAULTS.update(threshold=e.get("lane-threshold"), rel=float(e.get("lane-rel", 0.15)),
                           pct=float(e.get("lane-pct", 97)), placement=e.get("lane-placement", "anchor"))

    def __repr__(self):
        return f"Run({self.key!r}: {self.cfg.out})"

    # ---- what is there
    def status(self):
        """Every stage: whether it applies to this config, and what is on disk."""
        r = CLI.Runner(self.cfg, dry=True, quiet=True)
        rows = []
        for s in CLI.STAGES:
            outs = [(lab, p) for kind, lab, p in _io_spec(self.cfg)[s] if kind == "out"]
            n = [len(glob.glob(p)) for _, p in outs if p]
            rows.append(dict(stage=s, does=CLI.ABOUT[s], applies="yes" if r.applies(s) else "no (not configured)",
                             outputs=", ".join(f"{lab}: {k}" for (lab, _), k in zip(outs, n))))
        return pd.DataFrame(rows).set_index("stage")

    def io(self, stage):
        """What a stage reads and writes: present or not, how many files, when last changed."""
        rows = []
        for kind, lab, p in _io_spec(self.cfg)[stage]:
            if not p:
                rows.append(dict(kind=kind, what=lab, path="(not set in the config)", files=0, changed="")); continue
            fs = glob.glob(p)
            t = max((os.path.getmtime(f) for f in fs), default=None)
            rows.append(dict(kind=kind, what=lab, path=os.path.relpath(p, self.cfg.out) if p.startswith(self.cfg.out) else p,
                             files=len(fs), changed=f"{datetime.datetime.fromtimestamp(t):%Y-%m-%d %H:%M}" if t else "missing"))
        return pd.DataFrame(rows).set_index(["kind", "what"])

    # ---- commands
    def _flags(self, fovs=None, pilot=False, force=False, workers=None, shard=None, n_shards=None):
        f = []
        if fovs is not None:
            f += ["--fovs", ",".join(map(str, fovs)) if isinstance(fovs, (list, tuple)) else str(fovs)]
        if pilot: f += ["--pilot"]
        if force: f += ["--force"]
        if workers: f += ["--workers", str(workers)]
        if n_shards: f += ["--shard", str(shard or 0), "--n-shards", str(n_shards)]
        return f

    def command(self, stage, show_scripts=True, **opts):
        """The terminal command for a stage, and under it the script commands it runs."""
        line = " ".join(["trenchable", "run", self.config, "--only", stage] + self._flags(**opts))
        if not show_scripts:
            return line
        r = CLI.Runner(self.cfg, dry=True, quiet=True, force=opts.get("force", False), fovs=self._flags(fovs=opts.get("fovs"))[1:2][0] if opts.get("fovs") is not None else None,
                       pilot=opts.get("pilot", False), shard=opts.get("shard"), n_shards=opts.get("n_shards"))
        if not r.applies(stage):
            return f"# {stage} does not apply to this config (no fish_dir or no codebook)"
        try:
            getattr(r, stage)()
            under = "\n".join("#   " + c for c in r.commands)
        except Exception as e:                                   # a stage that lists its inputs to build its commands
            under = f"#   (the script commands can be shown once the stage's inputs exist: {type(e).__name__}: {e})"
        return f"{line}\n# which runs:\n{under}"

    def run(self, stage, wait=True, **opts):
        """Run a stage from the notebook. wait=True streams its output into the cell; wait=False
        starts it in the background, writes logs/<stage>.log and returns (see `log`)."""
        cmd = [sys.executable, "-u", "-m", "trenchable.cli", "run", self.config, "--only", stage] + self._flags(**opts)
        os.makedirs(self.cfg.logs_dir, exist_ok=True)
        logp = os.path.join(self.cfg.logs_dir, f"{stage}.log")
        if not wait:
            p = subprocess.Popen(cmd, stdout=open(logp, "w"), stderr=subprocess.STDOUT, start_new_session=True)
            print(f"started {stage} in the background (pid {p.pid}); follow it with RUN.log({stage!r})")
            return p
        with open(logp, "w") as lf, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as p:
            for line in p.stdout:
                print(line, end=""); lf.write(line)
        if p.returncode:
            raise RuntimeError(f"{stage} failed (exit {p.returncode}); the output above is also in {logp}")
        fates.cache_clear()

    def log(self, stage, n=15):
        """The last lines of a stage's log."""
        p = os.path.join(self.cfg.logs_dir, f"{stage}.log")
        if not os.path.exists(p):
            print(f"no log yet for {stage} ({p})"); return
        print("".join(open(p).readlines()[-n:]), end="")

    def recut(self, wait=True):
        """Extract again only the fields whose rows were corrected in the review."""
        from . import lanes as LN
        pend = LN.pending_fovs(self.key)
        if not pend:
            print("no field has a correction waiting"); return
        return self.run("extract", wait=wait, fovs=pend, force=True)


# ============================================================================ shared helpers
def _c(key): return runs.cfg(key)
def kdir(key): return _c(key).kymograph_dir
def _nrows(p): return pq.ParquetFile(p).metadata.num_rows if os.path.exists(p) else np.nan
def _split(key): return _c(key)["timing"]["split_frame"]
def _frame_min(key): return float(_c(key)["timing"]["frame_interval_min"])


def geometry(key):
    """Crop length, back margin and width (px) from the config, and the camera frame from a row record."""
    e = _c(key)["extract"]
    H, W = int(_c(key)["fish"]["frame_height"]), int(_c(key)["fish"]["frame_width"])
    recs = glob.glob(f"{kdir(key)}/lanes/lanes_fov*.json")
    if recs:
        r = json.load(open(recs[0])); H, W = int(r.get("H", H)), int(r.get("W", W))
    return dict(TLEN=int(e["trench-len-y"]), BMARG=int(e["back-margin"]), TWID=int(e["trench-width-x"]), H=H, W=W)


def include_rules(key):
    """The criteria of the `qc` stage as (column, fails when, threshold, in words), from the config."""
    u = _c(key)["usable"]
    rules = [("pre_maxP", "<", u["min_occupancy"], "trench not filled with cells in the first window"),
             ("bimodality", ">=", u["max_bimodality"], "two bright columns across the width"),
             ("n_peaks_above_06", "!=", 1, "not exactly one bright column"),
             ("edge_dominant", "!=", 0, "signal hugs the crop edge"),
             ("x_centroid_std", ">=", u["max_x_centroid_std"], "cells wander across the width")]
    if _c(key).has_fish and u["min_fish_bits"] > 0:
        rules.append(("fish_n_bits_above", "<", u["min_fish_bits"], "too little FISH signal to decode"))
    return rules


def md(text):
    from IPython.display import Markdown, display
    display(Markdown(text))


def show(key, paths, width=950):
    """Display PNGs inline; say which are missing instead of failing."""
    from IPython.display import Image, Markdown, display
    out = _c(key).out
    for p in ([paths] if isinstance(paths, str) else paths):
        if os.path.exists(p):
            display(Markdown(f"`{os.path.relpath(p, out)}`")); display(Image(p, width=width))
        else:
            display(Markdown(f"*not there yet:* `{os.path.relpath(p, out)}`"))


def check(v, op, thr):
    if pd.isna(v): return "missing"
    ok = {"<": not v < thr, ">=": not v >= thr, "!=": not v != thr}[op]
    return "pass" if ok else "FAIL"


def frames(T, n=12):
    return np.unique(np.linspace(0, T - 1, n).astype(int))


def _opt(path, cols):
    """A stage output if it exists (with the columns it has), else an empty frame."""
    if not os.path.exists(path):
        return pd.DataFrame(columns=cols)
    have = set(pq.read_schema(path).names)
    return pd.read_parquet(path, columns=[c for c in cols if c in have])


# ============================================================================ the fate table
FATE_COLORS = {
    "1 not usable": "#9e9e9e", "2 no masks": "#bdbdbd", "2 out of focus": "#e57373", "2 cropped": "#ba68c8",
    "2 unoriented": "#8d6e63", "4 not decoded": "#ffb74d", "4 tied": "#ffd54f", "4 two bits off": "#26c6da",
    "5 no features": "#a1887f", "kept": "#43a047", "kept, decoded": "#43a047",
}
FATE_ORDER = list(FATE_COLORS)
CROP_CLASS_TEXT = {
    "centred_on_trench": "symmetric window centred on the trench's own row",
    "mother_anchored": "one sided window anchored at the closed end",
    "straddles_pair": "symmetric window centred on the wall between two rows (contains half of each)",
    "other": "other placement",
}


def _stamp(key):
    c = _c(key); ky = c.kymograph_dir
    ps = [f"{ky}/metadata.parquet", f"{ky}/extraction_qc.parquet", f"{ky}/fish_qc.parquet", c.include_parquet,
          c.qc_parquet, c.decode_parquet, f"{c.tables_dir}/trenches.parquet"]
    return tuple(os.path.getmtime(p) if os.path.exists(p) else 0 for p in ps)


def fates(key, refresh=False):
    """One row per extracted trench with how far it got and why it stopped: where it sits (row, x,
    crop window), the `qc` scores and `stage1_fail`, the mask QC scores and verdict, the decode,
    and `fate`. Rebuilt when a stage output changes."""
    if refresh: _fates.cache_clear()
    return _fates(key, _stamp(key))


@functools.lru_cache(maxsize=8)
def _fates(key, stamp):
    c = _c(key); ky = c.kymograph_dir; g = geometry(key)
    if not os.path.exists(f"{ky}/metadata.parquet"):
        raise FileNotFoundError(f"{key}: extract has not run yet ({ky}/metadata.parquet)")
    d = pd.read_parquet(f"{ky}/metadata.parquet", columns=KEYS + ["row_yc", "x_centre_fov", "mother_y_in_fov", "mother_side",
                                                                 "mother_source", "pair_partner_yc"])
    d["mother_side"] = d.mother_side.fillna("")
    mid = (d.row_yc + d.pair_partner_yc) // 2
    straddle = (d.mother_side == "") & (d.pair_partner_yc >= 0) & (d.mother_y_in_fov == mid) & (d.mother_y_in_fov != d.row_yc)
    d["crop_class"] = np.select([straddle, (d.mother_side == "") & (d.mother_y_in_fov == d.row_yc),
                                 d.mother_side.isin(["high", "low"])],
                                ["straddles_pair", "centred_on_trench", "mother_anchored"], "other")
    d["crop_y0"] = np.select([d.mother_side == "low", d.mother_side == "high"],
                             [d.mother_y_in_fov - g["BMARG"], d.mother_y_in_fov - g["TLEN"]],
                             d.mother_y_in_fov - (g["TLEN"] + g["BMARG"]) // 2)
    rules = include_rules(key)
    eq = _opt(f"{ky}/extraction_qc.parquet", KEYS + [r[0] for r in rules if r[0] != "fish_n_bits_above"])
    fq = _opt(f"{ky}/fish_qc.parquet", KEYS + ["fish_n_bits_above"])
    d = d.merge(eq, how="left", on=KEYS).merge(fq, how="left", on=KEYS)
    fail = pd.Series("", index=d.index)
    for col, op, thr, words in rules:
        v = d[col] if col in d else pd.Series(np.nan, index=d.index)
        bad = {"<": v < thr, ">=": v >= thr, "!=": v != thr}[op] | v.isna()
        fail = fail + np.where(bad, words + "; ", "")
    d["stage1_fail"] = fail.str.rstrip("; ")
    inc = _opt(c.include_parquet, KEYS); inc["usable"] = True
    d = d.merge(inc, how="left", on=KEYS); d["usable"] = d.usable.astype("boolean").fillna(False).astype(bool)
    qc = _opt(c.qc_parquet, KEYS + ["verdict", "focus_score", "frac_open_end_touched", "frac_edge_touched", "med_n_cells", "closed_end"])
    d = d.merge(qc, how="left", on=KEYS)
    for col in ("verdict", "focus_score", "frac_open_end_touched", "frac_edge_touched", "med_n_cells", "closed_end"):
        if col not in d: d[col] = np.nan
    has_dec = os.path.exists(c.decode_parquet)
    if has_dec:
        rd = pd.read_parquet(c.decode_parquet, columns=KEYS + ["observed_barcode", "hamming", "unique", "gate", "decoded", "label"])
        d = d.merge(rd, how="left", on=KEYS)
    else:
        for col in ("observed_barcode", "hamming", "unique", "gate", "decoded", "label"): d[col] = np.nan
    tp = f"{c.tables_dir}/trenches.parquet"
    if os.path.exists(tp):
        t = pd.read_parquet(tp, columns=KEYS); t["in_table"] = True
        d = d.merge(t, how="left", on=KEYS)
    else:
        d["in_table"] = np.nan
    d["in_table"] = d.in_table.astype("boolean").fillna(False).astype(bool)
    seg = d.verdict.notna()
    drop = d.verdict.isin(list(c["tables"]["drop_verdicts"]))
    conds = [~d.usable, ~seg, d.verdict == "drop_outoffocus", d.verdict == "drop_cropped", d.verdict == "drop_unoriented", drop]
    names = ["1 not usable", "2 no masks", "2 out of focus", "2 cropped", "2 unoriented", "2 dropped"]
    if has_dec:
        dec = d.decoded.astype("boolean").fillna(False).astype(bool)
        conds += [dec, d.gate == "H1_tied", d.gate == "H2u", ~dec]
        names += ["kept, decoded", "4 tied", "4 two bits off", "4 not decoded"]
    else:
        conds += [seg]; names += ["kept"]
    d["fate"] = np.select(conds, names, "other")
    return d


fates.cache_clear = _fates.cache_clear


def row(key, fov, ti):
    """The fate table row of one trench."""
    d = fates(key); r = d[(d.file_idx == fov) & (d.file_trench_idx == ti)]
    if r.empty: raise KeyError(f"{key}: field {fov} trench {ti} is not in the trench table")
    return r.iloc[0]


def resolve(key, fov=None, ti=None):
    """(fov, trench) to look at: as given, or the first kept trench (else any) of that field, or of the run."""
    if fov is not None and ti is not None: return int(fov), int(ti)
    d = fates(key)
    if fov is not None: d = d[d.file_idx == fov]
    k = d[d.fate.str.startswith("kept")]
    if not len(k) and not len(d): raise KeyError(f"{key}: no trench in field {fov}")
    r = (k if len(k) else d).iloc[0]
    return int(r.file_idx), int(r.file_trench_idx)


def view(fn, key, fov=None, ti=None, *args, trench=True, **kw):
    """Run a view, or say in one line that its inputs do not exist yet. trench=True: (fov, ti) are
    resolved first (None picks a kept trench). Only missing inputs are caught; other errors show."""
    try:
        if trench:
            fov, ti = resolve(key, fov, ti); return fn(key, fov, ti, *args, **kw)
        if fov is None and ti is None: return fn(key, *args, **kw)
        return fn(key, fov, *args, **kw) if ti is None else fn(key, fov, ti, *args, **kw)
    except FileNotFoundError as e:
        print(f"not available yet ({fn.__name__}): {e}")


def pick(key, fate=None, crop_class=None, fov=None, n=5, seed=0):
    """Sample trenches to look at. fate: part of a fate label ('focus', 'cropped', 'tied', 'kept', 'not usable')."""
    d = fates(key)
    if fate: d = d[d.fate.str.contains(fate)]
    if crop_class: d = d[d.crop_class == crop_class]
    if fov is not None: d = d[d.file_idx == fov]
    d = d.sample(min(n, len(d)), random_state=seed) if len(d) else d
    return d[["file_idx", "file_trench_idx", "row_yc", "crop_class", "fate", "stage1_fail", "verdict", "gate", "label"]]


def funnel(key):
    """Trenches remaining after each stage (plot and table)."""
    d = fates(key); c = _c(key)
    seg = d.verdict.notna(); kept = seg & ~d.verdict.isin(list(c["tables"]["drop_verdicts"]))
    steps = [("extracted", len(d)), ("usable (qc)", int(d.usable.sum())), ("segmented", int(seg.sum())),
             ("kept by mask QC", int(kept.sum()))]
    if os.path.exists(c.decode_parquet):
        dec = d.decoded.astype("boolean").fillna(False).astype(bool)
        steps += [("kept and decoded", int((kept & dec).sum()))]
    steps += [("rows in the per trench table", int(d.in_table.sum()))]
    t = pd.DataFrame(steps, columns=["step", "trenches"]).set_index("step")
    t["of extracted"] = (t.trenches / max(len(d), 1)).round(3)
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(t) + 1.2)); y = np.arange(len(t))[::-1]
    ax.barh(y, t.trenches, color="#43a047")
    for yi, v in zip(y, t.trenches): ax.text(v, yi, f" {v:,}", va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels(t.index, fontsize=9); ax.set_xlabel("trenches")
    ax.set_title(f"{key}: how many trenches remain after each stage (the table keeps every segmented trench, with `keep` and `decoded` flags)", fontsize=9)
    fig.tight_layout(); plt.show()
    return t


def loss_reasons(key):
    """Why trenches were lost. The `qc` criteria overlap, so they are counted separately."""
    d = fates(key); nl = d[~d.usable]
    s1 = {words: int(nl.stage1_fail.str.contains(words, regex=False).sum()) for _, _, _, words in include_rules(key)}
    return {"not usable, by criterion (criteria overlap)": pd.Series(s1, name="trenches").sort_values(ascending=False),
            "all fates": d.fate.value_counts().rename("trenches"),
            "fate by crop placement": pd.crosstab(d.crop_class, d.fate)}


# ============================================================================ extract and qc
def stage1_table(key):
    """Trenches cropped, passing the crop criteria, and carried forward."""
    d = fates(key)
    r = {"fields of view": d.file_idx.nunique(), "trenches extracted": len(d)}
    crop_rules = [x for x in include_rules(key) if x[0] != "fish_n_bits_above"]
    if "pre_maxP" in d and d.pre_maxP.notna().any():
        ok = np.ones(len(d), bool)
        for col, op, thr, _ in crop_rules:
            ok &= ~({"<": d[col] < thr, ">=": d[col] >= thr, "!=": d[col] != thr}[op] | d[col].isna()).values
        r["pass the crop criteria"] = int(ok.sum())
    r["usable (go on to segmentation)"] = int(d.usable.sum())
    r["usable fraction"] = round(float(d.usable.mean()), 3)
    return pd.Series(r, name=key).to_frame()


def criteria_table(key):
    """The `qc` criteria and how many trenches each one fails."""
    d = fates(key); rows = []
    for col, op, thr, words in include_rules(key):
        v = d[col] if col in d else pd.Series(np.nan, index=d.index)
        bad = {"<": v < thr, ">=": v >= thr, "!=": v != thr}[op] | v.isna()
        rows.append(dict(criterion=words, metric=col, **{"fails when": f"{op} {thr}"}, trenches_failing=int(bad.sum()),
                         fraction=round(float(bad.mean()), 3)))
    return pd.DataFrame(rows).set_index("criterion")


def stage1_images(key):
    """The pictures the `qc` stage wrote."""
    ky = kdir(key)
    show(key, [f"{ky}/extraction_qc_distributions.png"] + ([f"{ky}/fish_pheno_consistency.png"] if _c(key).has_fish else []))


def fov_rows(key, fov):
    """Per row of trenches in one field: placement of its crops and what happened to them."""
    d = fates(key); d = d[d.file_idx == fov]
    t = pd.crosstab([d.row_yc, d.mother_side.replace("", "symmetric"), d.crop_class], d.fate)
    return t.reindex(columns=[c for c in FATE_ORDER if c in t.columns]).fillna(0).astype(int)


def fov_map(key, fov, highlight=None, ax=None):
    """Every extracted trench of one field drawn at its crop window, coloured by fate."""
    d = fates(key); d = d[d.file_idx == fov]; g = geometry(key)
    if d.empty: raise FileNotFoundError(f"field {fov} has no extracted trench")
    own = ax is None
    if own: fig, ax = plt.subplots(figsize=(16, 9))
    for fate, q in d.groupby("fate"):
        for x, y0 in zip(q.x_centre_fov.values, q.crop_y0.values):
            ax.add_patch(mpatches.Rectangle((x - g["TWID"] / 2, y0), g["TWID"], g["TLEN"] + g["BMARG"], color=FATE_COLORS.get(fate, "k"), lw=0))
    for (yc, cls), q in d.groupby(["row_yc", "crop_class"]):
        ax.text(-30, q.crop_y0.median() + (g["TLEN"] + g["BMARG"]) / 2, f"row {yc}\n{cls}", ha="right", va="center", fontsize=6,
                color="#6a1b9a" if cls == "straddles_pair" else "k")
    if highlight is not None:
        r = row(key, fov, highlight)
        ax.add_patch(mpatches.Rectangle((r.x_centre_fov - 20, r.crop_y0 - 10), 40, g["TLEN"] + g["BMARG"] + 20, fill=False, ec="red", lw=2))
    ax.set_xlim(-400, g["W"]); ax.set_ylim(g["H"], 0); ax.set_aspect("equal")
    ax.set_xlabel("x in camera frame (px)"); ax.set_ylabel("y (px)")
    counts = d.fate.value_counts()
    ax.legend(handles=[mpatches.Patch(color=FATE_COLORS.get(f, "k"), label=f"{f} ({counts[f]})") for f in sorted(counts.index)],
              fontsize=7, loc="upper right", ncol=3)
    ax.set_title(f"{key}  field {fov}: {len(d)} extracted trenches, coloured by how far each got")
    if own: plt.show()


def _crop_to_fov(crop, side):
    return crop[::-1] if side == "high" else crop      # stored crops are flipped closed end at top when side == 'high'


def _default_frame(key, T):
    s = _split(key)
    return int(min(T - 1, (s + 20) if s is not None else T // 2))


def fov_mosaic(key, fov, frame=None, row_yc=None, x_range=None, outline=True, ax=None, figsize=(16, 9)):
    """The camera frame rebuilt from the stored crops: every crop pasted back at its position for one
    movie frame, outlined in its fate colour. Overlapping crops and crops that straddle two trenches
    become visible. Zoom with row_yc= or x_range=."""
    d = fates(key); d = d[d.file_idx == fov].set_index("file_trench_idx"); g = geometry(key)
    p = f"{kdir(key)}/kymograph_{fov}.hdf5"
    if not os.path.exists(p): raise FileNotFoundError(f"no crops for field {fov} ({p})")
    canvas = np.zeros((g["H"], g["W"]), np.float32)
    with h5py.File(p, "r") as h:
        ds = h[_c(key)["channel"]]
        frame = _default_frame(key, ds.shape[1]) if frame is None else frame
        stack = ds[:, frame]
    for ti, r in d.iterrows():
        if ti >= len(stack): continue
        y0, x0 = int(r.crop_y0), int(r.x_centre_fov) - g["TWID"] // 2
        c = _crop_to_fov(stack[ti].astype(np.float32), r.mother_side)
        ys, xs = slice(max(y0, 0), min(y0 + c.shape[0], g["H"])), slice(max(x0, 0), min(x0 + g["TWID"], g["W"]))
        sub = c[ys.start - y0: ys.stop - y0, xs.start - x0: xs.stop - x0]
        canvas[ys, xs] = np.maximum(canvas[ys, xs], sub)
    own = ax is None
    if own: fig, ax = plt.subplots(figsize=(16, 5) if row_yc is not None else figsize)
    vmax = np.percentile(canvas[canvas > 0], 99.5) if (canvas > 0).any() else 1
    ax.imshow(canvas, cmap="gray", vmin=0, vmax=vmax, interpolation="nearest",
              aspect="auto" if row_yc is not None and x_range is None else "equal")
    if outline:
        for ti, r in d.iterrows():
            ax.add_patch(mpatches.Rectangle((r.x_centre_fov - g["TWID"] / 2, r.crop_y0), g["TWID"], g["TLEN"] + g["BMARG"], fill=False,
                                            ec=FATE_COLORS.get(r.fate, "w"), lw=0.6))
    if row_yc is not None:
        rr = d[d.row_yc == row_yc]; ax.set_ylim(rr.crop_y0.max() + 230, rr.crop_y0.min() - 40)
    if x_range is not None: ax.set_xlim(*x_range)
    ax.set_title(f"{key}  field {fov}  frame {frame}: camera frame rebuilt from the stored crops (outline = fate colour)")
    if own: plt.show()


def kymo(key, fov, ti):
    """One trench's stored crop movie, (T, length, width)."""
    with h5py.File(f"{kdir(key)}/kymograph_{fov}.hdf5", "r") as h:
        return h[_c(key)["channel"]][int(ti)].astype(np.float32)


def _split_line(ax, key, y=5, label=True):
    s = _split(key)
    if s is not None:
        ax.axvline(s - 0.5, color="c", ls="--", lw=1)
        if label: ax.text(s, y, " split", color="c", fontsize=8, va="top")


def stage1_trench(key, fov, ti):
    """Where the crop sits in the camera frame, what it contains over time, and its `qc` scores
    against their thresholds."""
    r = row(key, fov, ti); K = kymo(key, fov, ti); g = geometry(key)
    md(f"**{key} · field {fov} · trench {ti}**: fate **{r.fate}**  \n"
       f"Crop placement: *{CROP_CLASS_TEXT[r.crop_class]}* (`{r.mother_source}`); row y = {r.row_yc}, "
       f"window y = {int(r.crop_y0)} to {int(r.crop_y0) + g['TLEN'] + g['BMARG']}, x = {r.x_centre_fov}.")
    rows = [(w, col, f"{op} {thr}", r.get(col, np.nan), check(r.get(col, np.nan), op, thr)) for col, op, thr, w in include_rules(key)]
    from IPython.display import display
    display(pd.DataFrame(rows, columns=["criterion (fails if ...)", "metric", "fails when", "value", "result"]).set_index("criterion (fails if ...)"))
    fig = plt.figure(figsize=(17, 5.2)); gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1.6, 2.2])
    ax0 = fig.add_subplot(gs[0])
    fov_mosaic(key, fov, ax=ax0, outline=True)
    ax0.set_xlim(r.x_centre_fov - 120, r.x_centre_fov + 120); ax0.set_ylim(r.crop_y0 + 330, r.crop_y0 - 140)
    ax0.add_patch(mpatches.Rectangle((r.x_centre_fov - g["TWID"] / 2 - 2, r.crop_y0 - 2), g["TWID"] + 4, g["TLEN"] + g["BMARG"] + 4, fill=False, ec="red", lw=2))
    ax0.set_title("in the camera frame (red = this crop)", fontsize=9)
    ax1 = fig.add_subplot(gs[1])
    ax1.imshow(K.max(axis=2).T, aspect="auto", cmap="magma", interpolation="nearest")
    _split_line(ax1, key)
    ax1.set_xlabel(f"frame ({_frame_min(key):g} min each)"); ax1.set_ylabel("position along crop (px; top = closed end if anchored)")
    ax1.set_title("kymograph: brightest pixel across the width, every frame", fontsize=9)
    ax2 = fig.add_subplot(gs[2]); fr = frames(K.shape[0], 14); w = K.shape[2]
    ax2.imshow(np.hstack([np.pad(K[t], ((0, 0), (1, 1))) for t in fr]), cmap="gray", aspect="auto", interpolation="nearest")
    ax2.set_xticks([(w + 2) * i + w / 2 for i in range(len(fr))]); ax2.set_xticklabels(fr, fontsize=7)
    ax2.set_xlabel("frame"); ax2.set_yticks([]); ax2.set_title("the crop itself at selected frames", fontsize=9)
    fig.tight_layout(); plt.show()


# ---------------------------------------------------------------- FISH windows and alignment
def _centres(m, half):
    s = m.mother_side.fillna("")
    return np.where(s == "low", m.mother_y_in_fov + half, np.where(s == "high", m.mother_y_in_fov - half, m.mother_y_in_fov))


def fish_windows_check(key):
    """Every trench's FISH position (fish_qc.parquet) against its crop window (metadata.parquet):
    the FISH y should be the window centre plus the field's movie to FISH shift."""
    ky = kdir(key); g = geometry(key)
    if not os.path.exists(f"{ky}/fish_qc.parquet"): raise FileNotFoundError("fish_qc.parquet (written by qc, with FISH)")
    m = pd.read_parquet(f"{ky}/metadata.parquet")
    fq = pd.read_parquet(f"{ky}/fish_qc.parquet", columns=KEYS + ["fish_y", "fish_x"])
    x = m.merge(fq, on=KEYS)
    half = (g["TLEN"] - g["BMARG"]) / 2
    dy = np.abs(x.fish_y - (_centres(x, half) + x.live_to_fish_dy.fillna(0)))
    dx = np.abs(x.fish_x - (x.x_centre_fov + x.live_to_fish_dx.fillna(0)))
    shift = x.groupby("file_idx")[["live_to_fish_dy", "live_to_fish_dx"]].first()
    return pd.Series({"trenches": len(x), "max |FISH y - window centre| (px)": round(float(dy.max()), 2),
                      "max |FISH x - trench x| (px)": round(float(dx.max()), 2),
                      "fields with a movie to FISH shift > 2 px": int((shift.abs().max(axis=1) > 2).sum()),
                      "fields where the shift could not be measured": int(shift.isna().any(axis=1).sum())}).to_frame(key)


def fish_alignment(key):
    """Verdict of the `align` stage, and the fields whose shift on record differs from the check."""
    p = f"{kdir(key)}/fish_alignment.parquet"
    if not os.path.exists(p): raise FileNotFoundError("align has not run yet (fish_alignment.parquet)")
    d = pd.read_parquet(p)
    how = d.how.str.replace(r"\(.*", "", regex=True).value_counts()
    print(f"{key}: {len(d)} fields | how the shift was decided: " + ", ".join(f"{k} {v}" for k, v in how.items()))
    print(f"   shift used: dy {d.dy.min():+.1f} to {d.dy.max():+.1f} px, dx {d.dx.min():+.1f} to {d.dx.max():+.1f} px")
    n = int(d.needs_correction.sum())
    if n == 0:
        print("   OK: every field's shift on record agrees with the check (within 2 px)"
              + (" (corrections applied)" if d.applied.any() else ""))
        return None
    print(f"   {n} fields have a shift on record that differs by more than 2 px. Look at a few with nb.fish_overlay and at "
          f"the trend with nb.fish_alignment_plot. With `align: {{apply: true}}` in the config (the default) run align again to apply.")
    return d[d.needs_correction][["fov", "dy_on_record", "dx_on_record", "dy", "dx", "how"]].set_index("fov")


def fish_alignment_plot(key):
    """The shifts against field number (fields are imaged in order, so a stage drift shows as a trend).
    Top: dy. Dots = the closed end estimate of each field (filled = trusted); line = smoothed; red = the
    dy the check proposes (0 where the smoothed value is within the green band, or where the
    brightfield measured it). Bottom: dx proposed."""
    from . import lane_geometry as G
    p = f"{kdir(key)}/fish_alignment.parquet"
    if not os.path.exists(p): raise FileNotFoundError("align has not run yet (fish_alignment.parquet)")
    d = pd.read_parquet(p).sort_values("fov")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
    if "dy_edge" in d:
        ok = d.edge_score >= G.EDGE_DY_MIN_SCORE
        a1.scatter(d.fov[~ok], d.dy_edge[~ok], s=6, facecolors="none", edgecolors="0.6", label="closed end estimate (not trusted)")
        a1.scatter(d.fov[ok], d.dy_edge[ok], s=6, color="0.3", label="closed end estimate (trusted)")
        if "dy_edge_smoothed" in d: a1.plot(d.fov, d.dy_edge_smoothed, color="C0", label="smoothed")
    a1.plot(d.fov, d.dy, color="r", lw=1.5, label="dy proposed"); a1.axhspan(-5, 5, color="g", alpha=.08)
    a1.set_ylabel("dy (px)"); a1.legend(fontsize=8, ncol=4); a1.set_title(f"{key}: movie to FISH shift by field (green band = read as aligned)")
    a2.plot(d.fov, d.dx, ".", ms=3, color="r"); a2.set_ylabel("dx (px)"); a2.set_xlabel("field of view")
    plt.tight_layout(); plt.show()


def fish_overlay(key, fov, size=300):
    """Zoom on the middle of a field: the movie (magenta) and the FISH spots (green), drawn with the
    shift on record and with the shift the check proposes. When aligned, FISH spots sit inside the
    trenches (white). Dotted lines are the movie's closed ends; the zoom is centred on a wall between
    two rows."""
    from . import lanes as LN
    rec = LN.record(key, fov); live = LN.preview(key, fov); fl = LN.fish_preview(key, fov)
    if live is None: raise FileNotFoundError(f"no preview for field {fov}")
    if fl is None: raise FileNotFoundError(f"no FISH preview for field {fov}")
    live = live.astype(np.float32)
    p = f"{kdir(key)}/fish_alignment.parquet"
    al = pd.read_parquet(p).set_index("fov") if os.path.exists(p) else None
    al = al.loc[fov] if al is not None and fov in al.index else None
    shifts = [("on record", rec.get("live_to_fish_dy") or 0.0, rec.get("live_to_fish_dx") or 0.0)]
    if al is not None: shifts.append((f"proposed ({al.how})", al.dy, al.dx))
    def n(a): lo, hi = np.percentile(a, [5, 99.5]); return np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)
    from scipy.ndimage import shift as nd_shift
    m = sorted((l["mother_y"], l.get("mother_side")) for l in rec.get("lanes", []) if l.get("mother_y") is not None)
    walls = [(a[0] + b[0]) // 2 for a, b in zip(m, m[1:]) if a[1] == "high" and b[1] == "low"]
    yc = (walls[len(walls) // 2] if walls else live.shape[0]) // 2
    xc = ((rec.get("x_first") or 0) + (rec.get("x_last") or 2 * live.shape[1])) // 4
    sl = (slice(max(yc - 110, 0), yc + 110), slice(max(xc - size // 4, 0), xc + size // 4))
    fig, axes = plt.subplots(1, len(shifts), figsize=(6 * len(shifts), 8), squeeze=False)
    for ax, (lab, dy, dx) in zip(axes[0], shifts):
        fs = nd_shift(fl, (-dy / 2, -dx / 2), order=1)           # bring FISH onto movie coordinates (previews are 2x)
        ax.imshow(np.dstack([n(live[sl]), n(fs[sl]), n(live[sl])]), interpolation="nearest")
        for y, side in m:
            if sl[0].start <= y // 2 < sl[0].stop: ax.axhline(y // 2 - sl[0].start, color="w", lw=.6, ls=":")
        lab = lab if len(lab) < 60 else lab[:lab.find("(") + 1] + "...)"
        ax.set_title(f"{key} field {fov}: shift {lab}\ndy {dy:+.1f}, dx {dx:+.1f} px (magenta movie, green FISH, "
                     f"dotted = closed ends)", fontsize=9); ax.axis("off")
    plt.tight_layout(); plt.show()


# ============================================================================ mask QC
def _focus_cutoff(key): return float(_c(key)["mask_qc"]["focus-cutoff"])
CROP_CUTOFF = 0.5        # qc_masks_audit_v2.assign_verdict: cells at either end of the crop in at least this share of frames


def maskqc_table(key):
    """The mix of mask QC verdicts. Verdicts in `tables.drop_verdicts` set `keep` to false."""
    p = _c(key).qc_parquet
    if not os.path.exists(p): raise FileNotFoundError("mask_qc has not run yet")
    v = pd.read_parquet(p, columns=["verdict"]).verdict
    t = pd.DataFrame({"trenches": v.value_counts(), "fraction": v.value_counts(normalize=True).round(3)})
    drop = list(_c(key)["tables"]["drop_verdicts"])
    t["kept"] = ~t.index.isin(drop)
    print(f"{key}: {len(v):,} segmented trenches, {int((~v.isin(drop)).sum()):,} kept ({(~v.isin(drop)).mean():.1%})")
    return t


def focus_hist(key):
    p = _c(key).qc_parquet
    if not os.path.exists(p): raise FileNotFoundError("mask_qc has not run yet")
    fs = pd.read_parquet(p, columns=["focus_score"]).focus_score.dropna(); cut = _focus_cutoff(key)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.hist(fs.clip(upper=fs.quantile(0.995)), bins=150, histtype="step", density=True, color="k")
    ax.axvline(cut, color="r", ls="--", lw=1); ax.text(cut, ax.get_ylim()[1] * .9, f" drop below {cut:g}", fontsize=8, color="r")
    ax.set_xlabel("focus_score (brightness normalised)"); ax.set_ylabel("density")
    ax.set_title(f"{key}: focus score per trench; {float((fs < cut).mean()):.1%} fall left of the line and are dropped")
    plt.show()


def focus_by_fov(key):
    """Share of each field's trenches dropped as out of focus: focus is lost a field at a time."""
    p = _c(key).qc_parquet
    if not os.path.exists(p): raise FileNotFoundError("mask_qc has not run yet")
    d = pd.read_parquet(p, columns=["file_idx", "verdict"])
    t = d.groupby("file_idx").verdict.agg(trenches="size", out_of_focus=lambda v: float((v == "drop_outoffocus").mean())).round(3)
    fig, ax = plt.subplots(figsize=(12, 3)); ax.bar(t.index.astype(str) if len(t) <= 40 else t.index, t.out_of_focus, color="#e57373")
    ax.set_xlabel("field of view"); ax.set_ylabel("fraction out of focus"); ax.set_ylim(0, 1)
    ax.set_title(f"{key}: fraction of segmented trenches dropped as out of focus, per field"); plt.show()
    return t


def maskqc_images(key, flagged=("out_of_focus_borderline", "out_of_focus_worst", "cropped_trench_worst",
                                "mother_edge_worst", "cell_count_dip_worst")):
    """The scorecard and the galleries of flagged trenches that mask_qc wrote."""
    q = _c(key).qc_dir
    show(key, [f"{q}/scorecard_v2.png"] + [f"{q}/flagged/{n}.png" for n in flagged])


def masks(key, fov, ti):
    """One trench's Cellpose label movie, or None."""
    p = f"{_c(key).masks_dir}/masks_{fov}.h5"
    if not os.path.exists(p): return None
    with h5py.File(p, "r") as h:
        idx = np.flatnonzero(h["trench_idx"][:] == ti)
        return h["masks"][int(idx[0])] if len(idx) else None


def stage2_trench(key, fov, ti, n_frames=12):
    """Cellpose masks on the crop, cells per frame, and the mask QC scores against their thresholds."""
    r = row(key, fov, ti); cut = _focus_cutoff(key)
    if not r.usable:
        md(f"Not segmented: the trench stopped at `qc` ({r.stage1_fail or 'not in the usable list'})."); return
    M = masks(key, fov, ti)
    if M is None:
        md("Usable, but its field has no mask file yet (segment has not covered it)."); return
    K = kymo(key, fov, ti)[: M.shape[0]]
    md(f"Verdict **{r.verdict}**. A trench is dropped if its focus score is below {cut:g} (too blurred to segment) or if "
       f"cells reach either end of the crop in at least {CROP_CUTOFF:.0%} of frames (the trench is not wholly inside its window). "
       f"`flag_*` verdicts are recorded and kept. Closed end of the crop: **{r.closed_end}**.")
    from IPython.display import display
    if pd.notna(r.focus_score):
        display(pd.DataFrame({"value": [r.focus_score, r.frac_edge_touched, r.med_n_cells],
                              "drop if": [f"< {cut:g}", f">= {CROP_CUTOFF}", "(info)"],
                              "result": [("FAIL" if r.focus_score < cut else "pass"),
                                         ("FAIL" if r.frac_edge_touched >= CROP_CUTOFF else "pass"), ""]},
                             index=["focus score", "fraction of frames with cells at an end of the crop", "median cells per frame"]))
    fr = frames(M.shape[0], n_frames); w = K.shape[2]
    fig, axes = plt.subplots(1, 2, figsize=(17, 4.6), gridspec_kw=dict(width_ratios=[3, 1.3]))
    rng = np.random.default_rng(0); cmap = ListedColormap(np.vstack([[0, 0, 0, 0], np.c_[rng.uniform(.3, 1, (512, 3)), np.ones(512)]]))
    img = np.hstack([np.pad(K[t], ((0, 0), (1, 1))) for t in fr]); lab = np.hstack([np.pad(M[t], ((0, 0), (1, 1))) for t in fr])
    axes[0].imshow(img, cmap="gray", aspect="auto", interpolation="nearest")
    axes[0].imshow(np.where(lab > 0, lab % 511 + 1, 0), cmap=cmap, alpha=0.45, aspect="auto", interpolation="nearest")
    axes[0].set_xticks([(w + 2) * i + w / 2 for i in range(len(fr))]); axes[0].set_xticklabels(fr, fontsize=7)
    axes[0].set_yticks([]); axes[0].set_title("Cellpose masks (colours) over the crop", fontsize=9)
    ncell = np.array([len(np.unique(M[t])) - 1 for t in range(M.shape[0])])
    axes[1].plot(ncell, "k.-", ms=3); _split_line(axes[1], key, label=False)
    axes[1].set_xlabel("frame"); axes[1].set_ylabel("cells segmented"); axes[1].set_title("cells per frame", fontsize=9)
    fig.tight_layout(); plt.show()


# ============================================================================ features
def _feature_names(h):
    return [n.decode() if isinstance(n, bytes) else str(n) for n in h["X"].attrs["features"]]


def features_check(key):
    """Number of feature files, the tensor shape, the feature names, and whether the illumination
    correction was applied."""
    fs = sorted(glob.glob(f"{_c(key).features_dir}/features_*.h5"))
    if not fs: raise FileNotFoundError("features has not run yet")
    n = 0
    for p in fs:
        with h5py.File(p, "r") as h: n += h["X"].shape[0]
    with h5py.File(fs[0], "r") as h:
        shape = h["X"].shape; names = _feature_names(h); ff = h.attrs.get("pheno_flatfield", "none")
    print(f"{key}: {len(fs)} feature files, {n:,} trenches; X in {os.path.basename(fs[0])} is {shape} = "
          f"(trench, position from the closed end, frame, feature); illumination correction: {ff}")
    return pd.Series(names, name="feature").rename_axis("index in X").to_frame()


def features(key, fov, ti):
    """One trench's feature tensor (position, frame, feature) and the feature names, or (None, None)."""
    p = f"{_c(key).features_dir}/features_{fov}.h5"
    if not os.path.exists(p): return None, None
    with h5py.File(p, "r") as h:
        idx = np.flatnonzero(h["trench_idx"][:] == ti)
        return (h["X"][int(idx[0])], _feature_names(h)) if len(idx) else (None, None)


def _windows(key, T):
    s = _split(key); e = min(_c(key)["timing"]["end_frame"] or T, T)
    return {"all": (0, e)} if s is None else {"pre": (0, int(s)), "post": (int(s), e)}


def stage3_trench(key, fov, ti, feats=("axis_major_length", "mean_intensity", "width_mean")):
    """Per cell feature traces by position (position 0 = the cell at the closed end), with the value
    the per trench table keeps for each window drawn as a black bar."""
    X, names = features(key, fov, ti)
    if X is None:
        md("No features for this trench (it was not segmented, or its field has no feature file yet)."); return
    T = X.shape[1]; win = _windows(key, T); shade = ["0.9", "#e0f7fa"]
    tp = f"{_c(key).tables_dir}/trenches.parquet"; srow = None
    if os.path.exists(tp):
        s = pd.read_parquet(tp, filters=[("file_idx", "==", fov), ("file_trench_idx", "==", ti)])
        srow = s.iloc[0] if len(s) else None
    feats = [f for f in feats if f in names]
    fig, axes = plt.subplots(1, len(feats) + 1, figsize=(4.4 * (len(feats) + 1), 3.4))
    for ax, fn in zip(axes, feats):
        j = names.index(fn)
        for p in range(min(4, X.shape[0])): ax.plot(X[p, :, j], ".-", ms=2, lw=.8, label=f"position {p}")
        for (w, (a, b)), col in zip(win.items(), shade):
            ax.axvspan(a, b, color=col)
            if srow is not None and f"{w}_{fn}" in srow: ax.hlines(srow[f"{w}_{fn}"], a, b, color="k", lw=2)
        ax.set_title(fn, fontsize=9); ax.set_xlabel("frame")
    axes[0].legend(fontsize=7)
    area = X[:, :, names.index("area")]
    axes[-1].plot((np.isfinite(area) & (area > 0)).sum(0), "k.-", ms=3)
    for (w, (a, b)), col in zip(win.items(), shade): axes[-1].axvspan(a, b, color=col)
    axes[-1].set_title("occupied positions", fontsize=9); axes[-1].set_xlabel("frame")
    fig.suptitle("shading = the window(s) " + " and ".join(win) + "; black bars = the value in the per trench table", fontsize=9)
    fig.tight_layout(); plt.show()


# ============================================================================ lineage
QC_RATES = ["lin_cost_p90", "lin_lost_rate", "lin_appear_rate", "lin_merge_rate"]
QC_COLS = QC_RATES + ["lin_gauge_one"]


def lineage_trenches(key):
    """Every trench the tracker wrote a row for, with its mask QC verdict and `kept`."""
    fs = sorted(glob.glob(f"{_c(key).lineage_dir}/trench_*.parquet"))
    if not fs: raise FileNotFoundError("lineage has not run yet")
    T = pd.concat([pd.read_parquet(p) for p in fs], ignore_index=True)
    q = pd.read_parquet(_c(key).qc_parquet, columns=KEYS + ["verdict"])
    T = T.merge(q, on=KEYS, how="left")
    T["kept"] = ~T.verdict.isin(list(_c(key)["tables"]["drop_verdicts"]))
    return T


def lineage_table(key):
    """The trenches the tracker returned a result for, the `lin_status` mix, how often the closed end
    mask_qc decided is also the steadier end here (`lin_orient_ok`), and the frame pairs each kept
    trench contributes per window (a frame pair is two consecutive frames in which the cell at the
    closed end was measured)."""
    T = lineage_trenches(key); K = T[T.kept]; split = _split(key)
    cols = ["lin_npairs_pre"] + (["lin_npairs_post"] if split is not None else [])
    r = dict(trenches=len(T), kept_by_mask_qc=len(K), **{f"status_{s}": int(n) for s, n in T.lin_status.value_counts().items()},
             orient_ok=round(float(T.lin_orient_ok.mean()), 4), **{f"{c}_median": float(K[c].median()) for c in cols})
    fig, axes = plt.subplots(1, len(cols), figsize=(6 * len(cols), 3.4), squeeze=False)
    for ax, col in zip(axes[0], cols):
        ax.hist(K[col], bins=np.arange(-0.5, K[col].max() + 1.5), histtype="step", color="k")
        lab = "the whole movie" if split is None else ("before the split frame" if col.endswith("pre") else "from the split frame on")
        ax.set_xlabel(f"frame pairs with a measurement of the cell at the closed end, {lab}"); ax.set_ylabel("trenches")
    fig.suptitle(f"{key}: frame pairs the tracker measured per trench, over the trenches mask QC keeps", fontsize=10)
    fig.tight_layout(); plt.show()
    return pd.Series(r, name=key).to_frame()


def tracker_quality(key):
    """Distribution of the five tracking quality measures over the kept, tracked trenches, with the
    99th percentile of each drawn as a line. These measures move with the phenotype (a filamenting or
    lysing trench is harder to track), so they are recorded for the analysis to use, not applied as a filter."""
    T = lineage_trenches(key); E = T[T.kept & T.lin_status.eq("ok")]
    fig, axes = plt.subplots(1, len(QC_COLS), figsize=(3.8 * len(QC_COLS), 3.3)); rows = {}
    for ax, c in zip(axes, QC_COLS):
        v = E[c].dropna()
        if not len(v): ax.set_title(f"{c}\n(no values)", fontsize=9); continue
        ax.hist(v.clip(upper=v.quantile(0.999)), bins=120, histtype="step", density=True, color="k")
        rows[c] = dict(median=float(v.median()), p99=float(v.quantile(0.99)), missing=float(E[c].isna().mean()))
        if c in QC_RATES:
            ax.axvline(rows[c]["p99"], color="r", ls="--", lw=1); ax.set_title(f"{c}\n99th percentile {rows[c]['p99']:.3g}", fontsize=9)
        else:
            ax.set_title(f"{c}\nfraction of cell frames with exactly one peak", fontsize=9)
        ax.set_xlabel("per trench value")
    axes[0].set_ylabel("density of trenches")
    fig.suptitle(f"{key}: tracking quality per trench ({len(E):,} kept and tracked)", fontsize=10); fig.tight_layout(); plt.show()
    return pd.DataFrame(rows).T.round(4)


def growth_summary(key):
    """Growth of the kept, tracked trenches: the cell at the closed end and the whole trench (per hour),
    with the doubling times they correspond to. In rich medium at 37 C wild type doubles in 20 to 30 min."""
    T = lineage_trenches(key); E = T[T.kept & T.lin_status.eq("ok")]
    cols = [c for c in ("pre_lin_mlam", "pre_lin_blam", "post_lin_mlam", "post_lin_blam") if c in E and E[c].notna().any()]
    name = {"mlam": "cell at the closed end", "blam": "whole trench"}
    win = (lambda c: "whole movie") if _split(key) is None else (lambda c: "before the split" if c.startswith("pre") else "after the split")
    fig, ax = plt.subplots(figsize=(9, 3.4)); rows = {}
    for c in cols:
        v = E[c].dropna(); lab = f"{name[c.split('_')[-1]]}, {win(c)}"
        ax.hist(v.clip(v.quantile(.001), v.quantile(.999)), bins=120, histtype="step", density=True, label=lab)
        rows[lab] = dict(column=c, median_per_hour=float(v.median()), doubling_min=float(60 * np.log(2) / v.median()) if v.median() > 0 else np.nan,
                         trenches=len(v))
    ax.set_xlabel("growth rate (per hour)"); ax.set_ylabel("density of trenches"); ax.legend(fontsize=8)
    ax.set_title(f"{key}: growth rate per trench from tracking"); plt.show()
    return pd.DataFrame(rows).T


def stage3b_trench(key, fov, ti, width=1500):
    """One trench tracked again with the run's calibration and drawn: the raw crops with the closed end
    at the top, the tracked cells with a fork at each division and the tracking errors marked, the
    length of the cell at the closed end with its divisions, the growth rates, and every tracked cell's
    own rate."""
    from . import tracking_panel as TP
    p = f"{_c(key).lineage_dir}/trench_{fov}.parquet"
    if not os.path.exists(p): raise FileNotFoundError(f"lineage has not run on field {fov}")
    d = pd.read_parquet(p); d = d[d.file_trench_idx == ti]
    if d.empty:
        md("This trench has no tracking row: its field was tracked, this trench was not segmented."); return
    r = d.iloc[0]
    if r.lin_status != "ok":
        md(f"The tracker returned `{r.lin_status}` for this trench (closed end `{r.closed_end or 'undecided'}`), so there is nothing to draw."); return
    lab = row(key, fov, ti).label
    import tempfile
    from IPython.display import Image, display
    with tempfile.TemporaryDirectory() as tmp:
        name = TP.figure(_c(key), key, r, "" if pd.isna(lab) else str(lab), tmp)
        display(Image(filename=f"{tmp}/{name}", width=width))


# ============================================================================ decode
def _decode(key):
    p = _c(key).decode_parquet
    if not os.path.exists(p): raise FileNotFoundError("decode has not run (no codebook configured, or the stage is still to run)")
    return pd.read_parquet(p)


GATES = ["H0", "H1", "H1_tied", "H2u", "none"]
GATE_TEXT = {"H0": "exact match", "H1": "one bit off, one candidate label", "H1_tied": "one bit off, several candidate labels",
             "H2u": "two bits off, one candidate label", "none": "no codeword within two bits (or two bits off and tied)"}


def decode_table(key):
    """How the called barcodes matched the codebook: trenches per gate, and which gates are accepted."""
    d = _decode(key); n = len(d)
    t = pd.DataFrame({"trenches": d.gate.value_counts().reindex(GATES).fillna(0).astype(int)})
    t["fraction"] = (t.trenches / n).round(4); t["means"] = [GATE_TEXT[g] for g in t.index]
    t["accepted"] = [bool(d.decoded[d.gate == g].any()) for g in t.index]
    print(f"{key}: {n:,} trenches with a called barcode, {int(d.decoded.sum()):,} decoded ({d.decoded.mean():.1%}), "
          f"{d.label[d.decoded].nunique():,} distinct labels")
    return t


def hamming_plot(key):
    d = _decode(key); v = d.gate.value_counts(normalize=True).reindex(GATES).fillna(0)
    acc = [bool(d.decoded[d.gate == g].any()) for g in GATES]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.bar(range(len(GATES)), v.values, color=["#43a047" if a else "#bdbdbd" for a in acc])
    for i, x in enumerate(v.values): ax.text(i, x, f"{x:.1%}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(GATES))); ax.set_xticklabels(GATES); ax.set_ylabel("fraction of trenches with a called barcode")
    ax.set_title(f"{key}: distance from the called barcode to the nearest codeword (green = accepted as decoded)")
    plt.show()


def bit_balance(key):
    """Fraction of trenches in which each bit was called on, per channel and round, beside the fraction
    of codewords that have it on. A bit called on far more or less often than the codebook has it is a
    round or channel that imaged badly."""
    from . import decode as D
    c = _c(key); f = c["fish"]; ch, R = list(f["channels"]), int(f["n_rounds"])
    fs = sorted(glob.glob(f"{c.bits_dir}/linked_fov*.parquet"))
    if not fs: raise FileNotFoundError("fish_bits has not run yet")
    ob = pd.concat([pd.read_parquet(p, columns=["observed_barcode"]) for p in fs]).observed_barcode.astype(str)
    obs = np.array([[int(b) for b in s] for s in ob]).mean(0).reshape(len(ch), R)
    fig, ax = plt.subplots(figsize=(10, 3.2))
    for i, name in enumerate(ch): ax.plot(range(1, R + 1), obs[i], "o-", label=f"{name} called")
    if c.has_codebook:
        order = D.resolve_order(c["codebook"]["bit_order"], len(ch), R)
        cb, _ = D.load_codebook(c["codebook"]["path"], c["codebook"]["barcode_column"], c["codebook"]["label_column"], [], order)
        exp = np.array([[int(b) for b in s] for s in cb[c["codebook"]["barcode_column"]]])[:, order].mean(0).reshape(len(ch), R)
        for i, name in enumerate(ch): ax.plot(range(1, R + 1), exp[i], "--", color=f"C{i}", alpha=.6, label=f"{name} in the codebook")
    ax.set_xlabel("FISH round"); ax.set_ylabel("fraction of trenches with the bit on"); ax.set_ylim(0, 1); ax.legend(fontsize=7, ncol=2)
    ax.set_title(f"{key}: how often each bit is called on ({len(ob):,} trenches)"); plt.show()
    return pd.DataFrame(obs, index=ch, columns=range(1, R + 1)).round(3)


@functools.lru_cache(maxsize=2)
def _codebook(path, bcol, lcol, order):
    from . import decode as D
    cb, exact = D.load_codebook(path, bcol, lcol, [], np.array(order))
    return cb, exact


def neighbours(key, observed):
    """Every codeword within two bits of a called barcode: (distance, packed codeword, codebook row)."""
    import itertools
    from . import decode as D
    c = _c(key); f = c["fish"]; n = len(f["channels"]) * int(f["n_rounds"])
    order = D.resolve_order(c["codebook"]["bit_order"], len(f["channels"]), int(f["n_rounds"]))
    cb, exact = _codebook(c["codebook"]["path"], c["codebook"]["barcode_column"], c["codebook"]["label_column"], tuple(order.tolist()))
    v = int(D.pack([observed], n)[0]); out = []
    if v in exact: out.append((0, v, exact[v]))
    one = [1 << b for b in range(n)]
    out += [(1, v ^ b, exact[v ^ b]) for b in one if (v ^ b) in exact]
    out += [(2, v ^ a ^ b, exact[v ^ a ^ b]) for a, b in itertools.combinations(one, 2) if (v ^ a ^ b) in exact]
    return v, out, cb


def stage4_trench(key, fov, ti):
    """The FISH signals of one trench, the bits called from them, and the codewords they match."""
    c = _c(key); f = c["fish"]; chans, R = list(f["channels"]), int(f["n_rounds"]); n = len(chans) * R
    p = f"{c.bits_dir}/linked_fov{fov}.parquet"
    if not os.path.exists(p): raise FileNotFoundError(f"fish_bits has not run on field {fov}")
    L = pd.read_parquet(p); x = L[L.file_trench_idx == ti]
    if x.empty:
        md(f"No FISH signals for this trench (it stopped at `qc`: {row(key, fov, ti).stage1_fail or 'not usable'})."); return
    x = x.iloc[0]; r = row(key, fov, ti)
    cols = [f"{ch}_t{t}" for ch in chans for t in range(1, R + 1)]
    norm = np.array([x[col] / (L[col].median() + 0.1) for col in cols]).reshape(len(chans), R)
    obs = np.array([int(b) for b in x.observed_barcode]).reshape(len(chans), R)
    hits, cb, v = [], None, None
    if c.has_codebook:
        v, hits, cb = neighbours(key, x.observed_barcode)
        lab = cb[c["codebook"]["label_column"]].to_numpy()
        dmin = min((h[0] for h in hits), default=None); near = [h for h in hits if h[0] == dmin]
        md(f"Called barcode `{x.observed_barcode}` (in imaging order: {', '.join(chans)}, rounds 1 to {R})  \n"
           f"Nearest codeword at distance **{dmin if dmin is not None else 'more than 2'}**; {len(near)} codeword(s) at that "
           f"distance naming {len({lab[h[2]] for h in near})} label(s) → gate **{r.gate if pd.notna(r.gate) else 'none'}**, "
           f"decoded **{bool(r.decoded) if pd.notna(r.decoded) else False}**, label `{r.label}`")
    else:
        md(f"Called barcode `{x.observed_barcode}` (no codebook configured, so nothing to match it to)")
    fig, axes = plt.subplots(1, 2, figsize=(16, 3.4), gridspec_kw=dict(width_ratios=[1.2, 2]))
    im = axes[0].imshow(norm, cmap="viridis", aspect="auto")
    for i in range(len(chans)):
        for j in range(R): axes[0].text(j, i, obs[i, j], ha="center", va="center", color="w" if obs[i, j] == 0 else "k", fontsize=10, weight="bold")
    axes[0].set_yticks(range(len(chans))); axes[0].set_yticklabels(chans); axes[0].set_xticks(range(R)); axes[0].set_xticklabels(range(1, R + 1))
    axes[0].set_xlabel("FISH round"); axes[0].set_title("signal / field median per bit (number = called bit)", fontsize=9)
    plt.colorbar(im, ax=axes[0], fraction=.04)
    if hits:
        bits = lambda q: np.array([(q >> i) & 1 for i in range(n)], dtype=int)
        rows = [("called", bits(v))] + [(f"d={h[0]} {str(lab[h[2]])[:18]}", bits(h[1])) for h in sorted(hits)[:8]]
        M = np.array([b for _, b in rows]); diff = (M != M[0]).astype(int); diff[0] = 0
        axes[1].imshow(M + 2 * diff, cmap=ListedColormap(["#eeeeee", "#424242", "#ef9a9a", "#e53935"]), vmin=0, vmax=3, aspect="auto")
        axes[1].set_yticks(range(len(rows))); axes[1].set_yticklabels([nm for nm, _ in rows], fontsize=8)
        axes[1].set_xticks([R * i + (R - 1) / 2 for i in range(len(chans))]); axes[1].set_xticklabels(chans)
        [axes[1].axvline(R * i - .5, color="w", lw=2) for i in range(1, len(chans))]
        axes[1].set_title("called bits against every codeword within two bits (red = differing bit)", fontsize=9)
    else:
        axes[1].axis("off"); axes[1].text(.5, .5, "no codeword within two bits" if c.has_codebook else "no codebook", ha="center", va="center")
    fig.tight_layout(); plt.show()


# ============================================================================ tables
def _trenches(key, columns=None):
    p = f"{_c(key).tables_dir}/trenches.parquet"
    if not os.path.exists(p): raise FileNotFoundError("tables has not run yet")
    return pd.read_parquet(p, columns=columns)


def tables_summary(key):
    """What is in tables/trenches.parquet: rows, flags, and the columns by group."""
    t = _trenches(key); win = [w for w in ("all", "pre", "post") if f"occ_{w}" in t]
    groups = {"keys and position": [c for c in t if c in KEYS + ["fov", "row_yc", "grid_idx", "x_centre_fov", "mother_side", "T"]],
              "mask QC": [c for c in t if c in ("verdict", "focus_score", "closed_end", "med_n_cells", "keep")],
              "features per window": [c for c in t if any(c.startswith(f"{w}_") for w in win) and "_lin_" not in c],
              "occupancy and cell count": [c for c in t if c.startswith(("occ_", "ncells_"))],
              "tracking": [c for c in t if "lin_" in c],
              "decode": [c for c in t if c in ("observed_barcode", "hamming", "unique", "near_other_label", "gate", "decoded", "label", "codebook_barcode")]}
    known = {c for v in groups.values() for c in v}
    groups["carried from the codebook"] = [c for c in t if c not in known]
    print(f"{key}: {len(t):,} trenches x {t.shape[1]} columns; windows: {', '.join(win)}; kept by mask QC: {int(t.keep.sum()):,}"
          + (f"; decoded: {int(t.decoded.sum()):,}; kept and decoded: {int((t.keep & t.decoded).sum()):,}" if "decoded" in t else ""))
    return pd.DataFrame({"columns": {k: len(v) for k, v in groups.items()},
                         "examples": {k: ", ".join(v[:6]) + (" ..." if len(v) > 6 else "") for k, v in groups.items()}})


def coverage_plot(key):
    """Kept, decoded trenches per label: how many replicate trenches each label has."""
    t = _trenches(key, None)
    if "decoded" not in t: raise FileNotFoundError("the tables carry no decode (no codebook configured)")
    cnt = t[t.keep & t.decoded].label.value_counts()
    fig, ax = plt.subplots(figsize=(8, 3.4)); top = int(max(10, cnt.quantile(.99))) if len(cnt) else 10
    ax.hist(cnt.clip(upper=top), bins=np.arange(0.5, top + 1.5), color="#43a047")
    ax.set_xlabel(f"kept, decoded trenches per label (clipped at {top})"); ax.set_ylabel("labels")
    ax.set_title(f"{key}: {len(cnt):,} labels, median {int(cnt.median()) if len(cnt) else 0} trenches each"); plt.show()
    return cnt.describe().round(1).to_frame("trenches per label")


def feature_distributions(key, feats=("axis_major_length", "width_mean", "mean_intensity", "area")):
    """Distribution over kept trenches of a few features of the per trench table, per window."""
    t = _trenches(key); t = t[t.keep]; win = [w for w in ("all", "pre", "post") if f"occ_{w}" in t]
    feats = [f for f in feats if f"{win[0]}_{f}" in t]
    fig, axes = plt.subplots(1, len(feats), figsize=(4.2 * len(feats), 3.2), squeeze=False)
    for ax, f in zip(axes[0], feats):
        for w in win:
            v = t[f"{w}_{f}"].dropna()
            if len(v): ax.hist(v.clip(v.quantile(.002), v.quantile(.998)), bins=100, histtype="step", density=True, label=w)
        ax.set_title(f, fontsize=9); ax.set_xlabel("value in the per trench table")
    axes[0][0].legend(fontsize=8); axes[0][0].set_ylabel("density of kept trenches")
    fig.suptitle(f"{key}: per trench values over {len(t):,} kept trenches", fontsize=10); fig.tight_layout(); plt.show()


def stage5_trench(key, fov, ti, feature="mean_intensity"):
    """This trench's row in the per trench table, and where its value of one feature falls among the
    kept trenches (and among the trenches sharing its label, when decoded)."""
    t = _trenches(key); me = t[(t.file_idx == fov) & (t.file_trench_idx == ti)]
    if me.empty:
        md(f"Not in the per trench table (fate: {row(key, fov, ti).fate})."); return
    me = me.iloc[0]; win = [w for w in ("all", "pre", "post") if f"{w}_{feature}" in t]
    K = t[t.keep]
    same = K[K.label == me.label] if "label" in t and pd.notna(me.get("label")) and bool(me.get("decoded", False)) else None
    md(f"keep **{bool(me.keep)}** (verdict `{me.verdict}`)" + (f", decoded **{bool(me.decoded)}**, label `{me.label}`, "
       f"{0 if same is None else len(same)} kept trenches share it" if "decoded" in t else ""))
    fig, axes = plt.subplots(1, len(win), figsize=(5 * len(win), 3.2), squeeze=False)
    for ax, w in zip(axes[0], win):
        col = f"{w}_{feature}"; v = K[col].dropna()
        ax.hist(v.clip(v.quantile(.002), v.quantile(.998)), bins=100, color="0.8", label="all kept trenches")
        if same is not None and len(same): [ax.axvline(x, color="#43a047", lw=1, alpha=.7) for x in same[col].dropna()]
        if pd.notna(me[col]): ax.axvline(me[col], color="red", lw=2, label="this trench")
        ax.set_xlabel(col); ax.legend(fontsize=7)
    fig.suptitle("grey = all kept trenches; green = trenches with the same label; red = this trench", fontsize=9)
    fig.tight_layout(); plt.show()
    return me.dropna().to_frame("value").head(40)
