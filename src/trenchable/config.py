"""Run configuration: one YAML file per experiment.

Only `movie` and `output_dir` are required. Everything else has the default below, which is the
setting the pipeline was developed with (13 px wide trenches on a 15 px pitch, 10 min frames,
Cellpose 3.1 bact_fluor_cp3, three colour ten round FISH). A stage section (`extract`, `segment`,
`mask_qc`, `features`) is passed to that stage's script as command line options, so any option the
script accepts can be set there: `python -m trenchable.<script> --help` lists them.
"""
from __future__ import annotations

import copy
import os

import yaml

DEFAULTS = {
    "movie": None,                      # .nd2 time lapse
    "fish_dir": None,                   # folder of fov=<n>_config=<channel>_t=<round>.hdf5; omit to skip decoding
    "output_dir": None,
    "channel": "mCherry",               # channel that is segmented and measured
    "extra_channels": [],               # further movie channels, measured inside the same masks
    "fovs": "all",                      # all | first:N | 0,1,2
    "workers": None,                    # default: CPUs available to the process
    "timing": {
        "frame_interval_min": 10.0,
        "split_frame": None,            # first frame of a second window (e.g. when a treatment starts)
        "end_frame": None,              # end of the last window (default: last frame)
    },
    "extract": {
        "trench-len-y": 180, "back-margin": 10, "trench-width-x": 13, "chip-period": 15,
        "pair-max-spacing": 250, "min-row-amplitude": 1500,
        "lane-mode": "threshold", "lane-rel": 0.15, "lane-pct": 97, "lane-placement": "anchor",
    },
    "align": {"apply": True},           # movie to FISH registration check (only with fish_dir)
    "usable": {                         # which trenches go on to segmentation
        "min_occupancy": 0.5, "max_bimodality": 0.2, "max_x_centroid_std": 2.0,
        "min_fish_bits": 10,            # with FISH: bits above background needed (0 disables)
    },
    "segment": {
        "cellpose-model": "bact_fluor_cp3", "cellpose-diam": 24, "flow-threshold": 0,
        "cellprob-threshold": 0, "min-size": 15, "engine": "batched", "chunk-frames": 8192, "workers": 2,
    },
    "mask_qc": {"focus-cutoff": 0.0644},
    "features": {"max-positions": 8, "pheno-gain": None},
    "lineage": {"enabled": True},
    "fish": {
        "channels": ["GFP", "Cy5", "Cy7"], "n_rounds": 10,
        "half_y": 95, "half_x": 5, "quantile": 1.0,
        "frame_height": 2304, "frame_width": 4096,
        "flatfield_grid": 3,            # blocks per side of the FISH illumination correction; 0 disables
        "flatfield_min_per_block": 2000,  # fewer trenches per block than this: no flat field (small runs)
        "block_grid": 2,                # blocks per side for the bit calling reference population
        "min_per_block": 120,
    },
    "codebook": {
        "path": None,                   # tab or comma separated table; omit to stop after bit calling
        "barcode_column": "barcode",    # string of 0 and 1
        "label_column": None,           # what a barcode identifies (variant, strain, gene ...)
        "keep_columns": [],             # further codebook columns to carry into the tables
        "bit_order": "marlin",          # marlin | imaging | explicit list (see decode.py)
    },
    "decode": {"max_hamming": 1, "allow_unique_hamming2": False},
    "tables": {
        "percentile": 75, "percentile_by_feature": {"convexity": 25},
        "drop_verdicts": ["drop_outoffocus", "drop_cropped", "drop_unoriented"],
        "timeseries": True,
    },
}


def _merge(base, over, where=""):
    for k, v in (over or {}).items():
        if k not in base:
            raise KeyError(f"unknown configuration key {where}{k!r}")
        if isinstance(base[k], dict) and k not in ("percentile_by_feature",) and where == "":
            if not isinstance(v, dict):
                raise TypeError(f"{k!r} must be a mapping")
            if k in ("extract", "segment", "mask_qc", "features"):
                base[k].update(v)                     # pass through sections accept any script option
            else:
                _merge(base[k], v, f"{k}.")
        else:
            base[k] = v
    return base


class Config(dict):
    """The merged settings, plus the folder layout under output_dir."""

    @property
    def out(self): return self["output_dir"]
    @property
    def kymograph_dir(self): return os.path.join(self.out, "kymograph")
    @property
    def masks_dir(self): return os.path.join(self.out, "masks")
    @property
    def qc_dir(self): return os.path.join(self.masks_dir, "qc_audit_v3")
    @property
    def qc_parquet(self): return os.path.join(self.qc_dir, "qc_per_trench_v2.parquet")
    @property
    def features_dir(self): return os.path.join(self.out, "features")
    @property
    def lineage_dir(self): return os.path.join(self.out, "lineage")
    @property
    def signals_dir(self): return os.path.join(self.out, "fish_signals")
    @property
    def bits_dir(self): return os.path.join(self.out, "fish_bits")
    @property
    def decode_parquet(self): return os.path.join(self.out, "decode", "decode.parquet")
    @property
    def tables_dir(self): return os.path.join(self.out, "tables")
    @property
    def logs_dir(self): return os.path.join(self.out, "logs")
    @property
    def include_parquet(self):
        return os.path.join(self.kymograph_dir, "include.parquet")
    @property
    def has_fish(self): return bool(self.get("fish_dir"))
    @property
    def has_codebook(self): return self.has_fish and bool(self["codebook"].get("path"))

    def n_workers(self):
        return int(self["workers"] or max(1, len(os.sched_getaffinity(0))))


def load(path: str) -> Config:
    with open(path) as fh:
        user = yaml.safe_load(fh) or {}
    cfg = Config(_merge(copy.deepcopy(DEFAULTS), user))
    for k in ("movie", "output_dir"):
        if not cfg.get(k):
            raise ValueError(f"{path}: `{k}` is required")
    base = os.path.dirname(os.path.abspath(path))
    for k in ("movie", "fish_dir", "output_dir"):
        if cfg.get(k):
            cfg[k] = os.path.normpath(os.path.join(base, os.path.expanduser(cfg[k])))
    for sec, k in (("codebook", "path"), ("features", "pheno-gain")):
        if cfg[sec].get(k):
            cfg[sec][k] = os.path.normpath(os.path.join(base, os.path.expanduser(cfg[sec][k])))
    if cfg.has_codebook and not cfg["codebook"].get("label_column"):
        raise ValueError(f"{path}: codebook.label_column is required when codebook.path is set")
    return cfg
