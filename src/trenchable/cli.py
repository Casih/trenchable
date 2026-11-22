"""Command line: `trenchable run config.yaml`, `trenchable status config.yaml`.

Every stage is one of the package's scripts run as a subprocess with explicit paths, so a stage can
also be run by hand (the command is printed before it starts, and `--dry-run` only prints). Stages
skip work that is already on disk, so a stopped run resumes where it left off.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from . import config as CFG

STAGES = ["extract", "align", "qc", "segment", "mask_qc", "features", "lineage_calibrate", "lineage",
          "fish_signals", "fish_bits", "decode", "tables"]
ABOUT = {
    "extract": "cut every trench out of every field of view",
    "align": "check and correct the movie to FISH registration (FISH only)",
    "qc": "per trench extraction QC and the list of usable trenches",
    "segment": "Cellpose masks (GPU)",
    "mask_qc": "mask QC and trench orientation",
    "features": "38 features per cell per frame",
    "lineage_calibrate": "fit the tracker's priors on this chip",
    "lineage": "track cells; growth and division per trench",
    "fish_signals": "per trench signal in every FISH image (FISH only)",
    "fish_bits": "call the barcode bits (FISH only)",
    "decode": "match barcodes to the codebook (codebook only)",
    "tables": "per trench and per frame tables",
}
THREADS = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "NUMBA_NUM_THREADS": "1", "MPLBACKEND": "Agg"}


def _opts(section: dict) -> list[str]:
    """A pass through section as command line options: true -> flag, null/false -> omitted."""
    out = []
    for k, v in section.items():
        if v is None or v is False:
            continue
        out += [f"--{k}"] if v is True else [f"--{k}", str(v)]
    return out


def _mod(name, *args):
    return [sys.executable, "-u", "-m", f"trenchable.{name}", *map(str, args)]


class Runner:
    def __init__(self, cfg, dry=False, force=False, shard=None, n_shards=None, fovs=None, pilot=False, quiet=False):
        self.c, self.dry, self.force, self.pilot = cfg, dry, force, pilot
        self.quiet, self.commands = quiet, []
        self.shard, self.n_shards = shard, n_shards
        self.fovs = fovs or cfg["fovs"]
        self.w = cfg.n_workers()

    # ---------------------------------------------------------------- plumbing
    def sh(self, cmd, threads=THREADS):
        cmd = [str(x) for x in cmd]
        self.commands.append(" ".join(shlex.quote(x) for x in cmd))
        if not self.quiet:
            print("  $ " + self.commands[-1], flush=True)
        if self.dry:
            return
        subprocess.run(cmd, check=True, env={**os.environ, **threads})

    def _shard(self):
        return ["--shard", self.shard, "--n-shards", self.n_shards] if self.n_shards else []

    def _frames(self):
        import h5py
        fs = sorted(glob.glob(os.path.join(self.c.kymograph_dir, "kymograph_*.hdf5")))
        with h5py.File(fs[0], "r") as h:
            return int(h[self.c["channel"]].shape[1])

    def applies(self, stage):
        c = self.c
        if stage in ("align", "fish_signals", "fish_bits"):
            return c.has_fish
        if stage == "decode":
            return c.has_codebook
        if stage in ("lineage", "lineage_calibrate"):
            return bool(c["lineage"]["enabled"])
        return True

    def up_to_date(self, stage):
        """For the stages that write one result for the whole run: true when that result exists and
        is newer than everything the stage reads. The per field stages (extract, segment, features,
        lineage, fish_signals) skip finished fields themselves. A changed setting is not detected:
        use --force after editing the config."""
        c, ky = self.c, self.c.kymograph_dir
        spec = {
            "align": ([f"{ky}/fish_alignment.parquet"], [f"{ky}/lanes/lanes_fov*.json"]),
            "qc": ([c.include_parquet, f"{ky}/extraction_qc.parquet"], [f"{ky}/kymograph_*.hdf5", f"{ky}/fish_alignment.parquet"]),
            "mask_qc": ([c.qc_parquet], [f"{c.masks_dir}/masks_*.h5"]),
            "lineage_calibrate": ([f"{c.lineage_dir}/calibration.json"], [c.qc_parquet]),
            "fish_bits": ([f"{c.bits_dir}/linked_fov*.parquet"], [f"{c.signals_dir}/linked_fov*.parquet"]),
            "decode": ([c.decode_parquet], [f"{c.bits_dir}/linked_fov*.parquet", str(c["codebook"].get("path"))]),
            "tables": ([f"{c.tables_dir}/trenches.parquet"],
                       [f"{c.features_dir}/features_*.h5", c.qc_parquet, f"{c.lineage_dir}/trench_*.parquet", c.decode_parquet]),
        }
        if self.force or self.n_shards or stage not in spec:
            return False
        outs, ins = ([f for pat in pats for f in glob.glob(pat)] for pats in spec[stage])
        if not outs or any(not glob.glob(pat) for pat in spec[stage][0]):
            return False
        if stage == "fish_bits" and len(outs) != len(ins):
            return False
        return min(map(os.path.getmtime, outs)) >= max(map(os.path.getmtime, ins), default=0)

    # ------------------------------------------------------------------ stages
    def lane_options(self):
        """The `extract` options, with the row settings saved from the review (lanes/settings.json)
        taking the place of the config's, so what was checked on the pilot is what gets cut."""
        o = dict(self.c["extract"])
        p = os.path.join(self.c.kymograph_dir, "lanes", "settings.json")
        if os.path.exists(p):
            s = json.load(open(p))
            if s.get("threshold") is not None:
                o["lane-threshold"] = s["threshold"]
            elif "rel" in s:
                o["lane-rel"] = s["rel"]
                o.pop("lane-threshold", None)
            for k in ("pct", "placement"):
                if k in s:
                    o[f"lane-{k}"] = s[k]
        return o

    def _fields_todo(self):
        """The fields `fovs` names, less those already done (crops, or for a pilot the row record)."""
        from . import movie
        f = str(self.fovs)
        if self.force or not os.path.exists(str(self.c["movie"])):
            return f
        n = movie.info(self.c["movie"])["n_fov"]
        want = list(range(n)) if f == "all" else list(range(min(int(f.split(":")[1]), n))) if f.startswith("first:") \
            else [int(x) for x in f.split(",")]
        done = (lambda v: os.path.exists(os.path.join(self.c.kymograph_dir, "lanes", f"lanes_fov{v}.json"))) if self.pilot \
            else self._cropped
        todo = [v for v in want if not done(v)]
        if len(todo) < len(want) and not self.quiet:
            print(f"  {len(want) - len(todo)} of {len(want)} fields are already done (--force to do them again)", flush=True)
        return ",".join(map(str, todo))

    def _cropped(self, fov):
        """True when the field's crops exist and hold every configured channel."""
        p = os.path.join(self.c.kymograph_dir, f"kymograph_{fov}.hdf5")
        if not os.path.exists(p):
            return False
        if not self.extra:
            return True
        import h5py
        try:
            with h5py.File(p, "r") as h:
                return all(ch in h for ch in self.extra)
        except OSError:
            return False

    @property
    def extra(self):
        e = self.c["extra_channels"] or []
        return [e] if isinstance(e, str) else list(e)

    def check_channels(self):
        """Fail early on a channel the movie does not have."""
        from . import movie
        c = self.c
        if self.c["channel"] in self.extra or len(set(self.extra)) != len(self.extra):
            raise SystemExit(f"extra_channels {self.extra} must not repeat a channel or name the measured one ({c['channel']})")
        if os.path.exists(str(c["movie"])):
            have = movie.info(c["movie"])["channels"]
            missing = [ch for ch in [c["channel"], *self.extra] if ch not in have]
            if missing:
                raise SystemExit(f"the movie has channels {have}; not found: {missing}")

    def extract(self):
        c = self.c
        self.check_channels()
        fovs = self._fields_todo()
        if not fovs:
            return
        cmd = _mod("extract_kymographs_v2", "--nd2", c["movie"], "--out-dir", c.kymograph_dir,
                   "--seg-channel", c["channel"], "--fovs", fovs, "--workers", self.w, *_opts(self.lane_options()))
        if self.extra and not self.pilot:
            cmd += ["--extra-channels", ",".join(self.extra)]
        if c.has_fish:
            cmd += ["--fish-dir", c["fish_dir"]]
        ov = os.path.join(c.kymograph_dir, "lanes", "overrides.json")
        if self.pilot:
            cmd += ["--detect-only"]            # row records and previews only, nothing cropped
        elif os.path.exists(ov):
            cmd += ["--lanes-override", ov]     # per field corrections saved in the review
        self.sh(cmd)

    def align(self):
        c = self.c
        self.sh(_mod("check_fish_alignment", "--kymo-dir", c.kymograph_dir, "--fish-dir", c["fish_dir"],
                     "--workers", self.w, *(["--apply"] if c["align"]["apply"] else [])))

    def qc(self):
        c, ky = self.c, self.c.kymograph_dir
        split = c["timing"]["split_frame"]
        self.sh(_mod("extraction_qc", "--kymograph-dir", ky, "--out-dir", ky, "--channel", c["channel"],
                     "--workers", self.w, "--induction-frame", split if split is not None else 10 ** 6))
        u = c["usable"]
        cmd = _mod("usable", "--kymograph-dir", ky, "--min-occupancy", u["min_occupancy"],
                   "--max-bimodality", u["max_bimodality"], "--max-x-centroid-std", u["max_x_centroid_std"])
        if c.has_fish:
            self.sh(_mod("fish_qc", "--metadata", f"{ky}/metadata.parquet", "--fish-dir", c["fish_dir"],
                         "--out", f"{ky}/fish_qc.parquet", "--workers", self.w, "--fovs", "all"))
            self.sh(_mod("fish_pheno_consistency", "--extraction-qc", f"{ky}/extraction_qc.parquet",
                         "--fish-qc", f"{ky}/fish_qc.parquet", "--out-dir", ky))
            cmd += ["--fish", "--min-fish-bits", u["min_fish_bits"]]
        self.sh(cmd)

    def segment(self):
        c = self.c
        seg = dict(c["segment"])
        self.sh(_mod("segment_masks", "--kymograph-dir", c.kymograph_dir, "--channel", c["channel"],
                     "--out-dir", c.masks_dir, "--include-parquet", c.include_parquet, *_opts(seg),
                     *self._shard(), *(["--force"] if self.force else [])),
                threads={**THREADS, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"})

    def mask_qc(self):
        c = self.c
        self.sh(_mod("qc_masks_audit_v2", "--masks-dir", c.masks_dir, "--kymograph-dir", c.kymograph_dir,
                     "--channel", c["channel"], "--out-dir", c.qc_dir, "--workers", self.w, *_opts(c["mask_qc"])))

    def features(self):
        c = self.c
        self.sh(_mod("features_from_masks", "--kymograph-dir", c.kymograph_dir, "--masks-dir", c.masks_dir,
                     "--channel", c["channel"], "--out-dir", c.features_dir, "--workers", self.w,
                     *(["--extra-channels", ",".join(self.extra)] if self.extra else []),
                     *_opts(c["features"]), *self._shard(), *(["--force"] if self.force else [])))

    def _lineage(self, *extra):
        c, t = self.c, self.c["timing"]
        cmd = _mod("lineage_from_masks", "--masks-dir", c.masks_dir, "--kymograph-dir", c.kymograph_dir,
                   "--out-dir", c.lineage_dir, "--channel", c["channel"], "--frame-min", t["frame_interval_min"])
        for k, flag in (("split_frame", "--split-frame"), ("end_frame", "--end-frame")):
            if t[k] is not None:
                cmd += [flag, t[k]]
        self.sh(cmd + list(map(str, extra)))

    def lineage_calibrate(self):
        if os.path.exists(os.path.join(self.c.lineage_dir, "calibration.json")) and not self.force:
            print("  calibration.json exists; skipping (use --force to refit)")
            return
        self._lineage("--calibrate", "--workers", self.w)

    def lineage(self):
        self._lineage("--workers", self.w, *self._shard(), *(["--force"] if self.force else []))

    def fish_signals(self):
        c, ky, f = self.c, self.c.kymograph_dir, self.c["fish"]
        os.makedirs(c.signals_dir, exist_ok=True)
        if self.dry:
            fovs = ["<fov>"]
        else:
            import pandas as pd
            fq = pd.read_parquet(f"{ky}/fish_qc.parquet", columns=["file_idx", "file_trench_idx", "fov"])
            inc = pd.read_parquet(c.include_parquet)
            fovs = sorted(fq.merge(inc, on=["file_idx", "file_trench_idx"])["fov"].unique().tolist())
            if self.n_shards:
                fovs = [v for i, v in enumerate(fovs) if i % int(self.n_shards) == int(self.shard)]
            if not self.force:
                fovs = [v for v in fovs if not os.path.exists(f"{c.signals_dir}/linked_fov{v}.parquet")]
        os.makedirs(c.logs_dir, exist_ok=True)
        log = os.path.join(c.logs_dir, "fish_signals.log")

        def one(fov):
            cmd = _mod("fish_link_v6", "--fish-qc-parquet", f"{ky}/fish_qc.parquet",
                       "--include-parquet", c.include_parquet, "--fish-dir", c["fish_dir"], "--fov", fov,
                       "--channels", ",".join(f["channels"]), "--n-rounds", f["n_rounds"],
                       "--half-y", f["half_y"], "--half-x", f["half_x"], "--quantile", f["quantile"],
                       "--out-dir", c.signals_dir)
            cmd = [str(x) for x in cmd]
            if self.dry:
                self.commands.append(" ".join(shlex.quote(x) for x in cmd))
                if not self.quiet:
                    print("  $ " + self.commands[-1])
                return 0
            with open(log, "a") as fh:
                return subprocess.run(cmd, env={**os.environ, **THREADS}, stdout=fh, stderr=subprocess.STDOUT).returncode

        if not self.quiet:
            print(f"  {len(fovs)} fields to read, {self.w} at a time; log: {log}", flush=True)
        with ThreadPoolExecutor(self.w) as ex:
            bad = [v for v, rc in zip(fovs, ex.map(one, fovs)) if rc]
        if bad:
            raise SystemExit(f"fish_signals failed for fields {bad[:20]}; see {log}")

    def fish_bits(self):
        c, f = self.c, self.c["fish"]
        self.sh(_mod("rebit_v3", "--in-linked", c.signals_dir, "--out-linked", c.bits_dir,
                     "--n-rounds", f["n_rounds"], "--ff-grid", f["flatfield_grid"], "--ff-min-per-block", f["flatfield_min_per_block"], "--block-grid", f["block_grid"],
                     "--min-per-block", f["min_per_block"], "--channels", ",".join(f["channels"]),
                     "--frame-h", f["frame_height"], "--frame-w", f["frame_width"]))

    def decode(self):
        c, cb, f, d = self.c, self.c["codebook"], self.c["fish"], self.c["decode"]
        order = cb["bit_order"] if isinstance(cb["bit_order"], str) else ",".join(map(str, cb["bit_order"]))
        cmd = _mod("decode", "--bits-dir", c.bits_dir, "--codebook", cb["path"], "--out", c.decode_parquet,
                   "--barcode-column", cb["barcode_column"], "--label-column", cb["label_column"],
                   "--bit-order", order, "--n-channels", len(f["channels"]), "--n-rounds", f["n_rounds"],
                   "--max-hamming", d["max_hamming"])
        if cb["keep_columns"]:
            cmd += ["--keep", ",".join(cb["keep_columns"])]
        if d["allow_unique_hamming2"]:
            cmd += ["--allow-unique-hamming2"]
        self.sh(cmd)

    def tables(self):
        c, t, tb = self.c, self.c["timing"], self.c["tables"]
        cmd = _mod("tables", "--features-dir", c.features_dir, "--out-dir", c.tables_dir, "--qc", c.qc_parquet,
                   "--metadata", f"{c.kymograph_dir}/metadata.parquet", "--percentile", tb["percentile"],
                   "--percentile-by-feature", json.dumps(tb["percentile_by_feature"] or {}),
                   "--drop-verdicts", ",".join(tb["drop_verdicts"]), "--workers", self.w)
        if c["lineage"]["enabled"]:
            cmd += ["--lineage-dir", c.lineage_dir]
        if c.has_codebook:
            cmd += ["--decode", c.decode_parquet]
        for k, flag in (("split_frame", "--split-frame"), ("end_frame", "--end-frame")):
            if t[k] is not None:
                cmd += [flag, t[k]]
        if not tb["timeseries"]:
            cmd += ["--no-timeseries"]
        self.sh(cmd)


def status(cfg):
    n = lambda pat: len(glob.glob(pat))
    ex = lambda p: "yes" if os.path.exists(p) else "no"
    c, ky = cfg, cfg.kymograph_dir
    rows = [("extract", f"{n(ky + '/kymograph_*.hdf5')} fields"),
            ("align", ex(f"{ky}/fish_alignment.parquet") if c.has_fish else "not applicable (no fish_dir)"),
            ("qc", ex(c.include_parquet)),
            ("segment", f"{n(c.masks_dir + '/masks_*.h5')} fields"),
            ("mask_qc", ex(c.qc_parquet)),
            ("features", f"{n(c.features_dir + '/features_*.h5')} fields"),
            ("lineage_calibrate", ex(c.lineage_dir + "/calibration.json")),
            ("lineage", f"{n(c.lineage_dir + '/trench_*.parquet')} fields"),
            ("fish_signals", f"{n(c.signals_dir + '/linked_fov*.parquet')} fields" if c.has_fish else "not applicable"),
            ("fish_bits", f"{n(c.bits_dir + '/linked_fov*.parquet')} fields" if c.has_fish else "not applicable"),
            ("decode", ex(c.decode_parquet) if c.has_codebook else "not applicable (no codebook)"),
            ("tables", ex(c.tables_dir + "/trenches.parquet"))]
    print(f"output_dir: {c.out}")
    for s, v in rows:
        print(f"  {s:18s} {v:32s} {ABOUT[s]}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="trenchable", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the pipeline, or part of it")
    r.add_argument("config")
    r.add_argument("--only", nargs="+", choices=STAGES, metavar="STAGE", help="run just these stages")
    r.add_argument("--from", dest="start", choices=STAGES, metavar="STAGE")
    r.add_argument("--to", dest="stop", choices=STAGES, metavar="STAGE")
    r.add_argument("--fovs", default=None, help="override `fovs` for the extract stage (all | first:N | 0,1,2)")
    r.add_argument("--workers", type=int, default=None)
    r.add_argument("--shard", type=int, default=None, help="with --n-shards: this task's share of the fields")
    r.add_argument("--n-shards", type=int, default=None)
    r.add_argument("--pilot", action="store_true",
                   help="extract only: find the rows and write their records and previews, crop nothing")
    r.add_argument("--force", action="store_true", help="do the work again even where the outputs exist")
    r.add_argument("--dry-run", action="store_true", help="print the commands and stop")
    s = sub.add_parser("status", help="what is on disk for each stage")
    s.add_argument("config")
    sub.add_parser("stages", help="list the stages")
    a = ap.parse_args(argv)
    if a.cmd == "stages":
        for st in STAGES:
            print(f"  {st:18s} {ABOUT[st]}")
        return
    cfg = CFG.load(a.config)
    if a.cmd == "status":
        return status(cfg)
    if a.workers:
        cfg["workers"] = a.workers
    if (a.shard is None) != (a.n_shards is None):
        ap.error("--shard and --n-shards go together")
    todo = list(a.only) if a.only else STAGES[STAGES.index(a.start) if a.start else 0:
                                              (STAGES.index(a.stop) + 1) if a.stop else None]
    run = Runner(cfg, a.dry_run, a.force, a.shard, a.n_shards, a.fovs, a.pilot)
    os.makedirs(cfg.out, exist_ok=True)
    for st in [s for s in STAGES if s in todo]:
        if not run.applies(st):
            print(f"[trenchable] {st}: skipped (not configured)", flush=True)
            continue
        if not a.dry_run and run.up_to_date(st):
            print(f"[trenchable] {st}: up to date, nothing to do (--force to run it again)", flush=True)
            continue
        print(f"[trenchable] {st}: {ABOUT[st]}", flush=True)
        t0 = time.time()
        getattr(run, st)()
        print(f"[trenchable] {st}: done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
