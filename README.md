# trenchtable

A mother machine movie goes in, tables of per trench measurements come out. If the chip was also
imaged by sequential FISH, each trench is matched to its barcode and the tables carry the identity
of what grew there.

The pipeline cuts every trench out of the movie, segments the cells with Cellpose, measures 38
shape and intensity features per cell per frame, tracks the cells to get growth and division, and
reduces all of it to one row per trench and one row per trench per frame. It stops there: what to
test, and how, is left to the analysis.

It descends from [TrenchRipper](https://github.com/paulssonlab/TrenchRipper) (Daniel Eaton,
Paulsson lab), which it does not import. The crop file layout and the MARLIN barcode bit order
follow TrenchRipper; the code is a separate implementation. If you use the trench extraction or the
FISH conventions, please cite TrenchRipper as well.

## What you need

* A time lapse in Nikon `.nd2` format with one fluorescent channel that fills the cells (the
  default name is `mCherry`). Trenches run vertically in the image, in horizontal rows.
* A GPU for segmentation. Every other stage runs on CPUs.
* Optional, for decoding: a folder of FISH images, one file per field, channel and round, named
  `fov=<n>_config=<channel>_t=<round>.hdf5` with the image in dataset `data`, and a codebook table
  with one column of barcodes (text of 0 and 1) and one column naming what each barcode identifies.

## Install

```bash
git clone https://github.com/Casih/trenchtable.git && cd trenchtable
conda env create -f environment.yml      # or: pip install -e .
conda activate trenchtable
```

`environment.yml` pins the versions the pipeline was checked with (Python 3.10, Cellpose 3.1,
PyTorch 2.6). Cellpose 4 changed its models and is not supported.

## Run

Copy `config.example.yaml`, set `movie` and `output_dir`, then:

```bash
trenchtable run config.yaml --fovs first:5     # a pilot on five fields
trenchtable status config.yaml                 # what is on disk for each stage
trenchtable run config.yaml                    # everything
```

Every stage prints the exact command it runs, skips work already on disk, and can be run alone:

```bash
trenchtable run config.yaml --only features
trenchtable run config.yaml --from mask_qc --to tables
trenchtable run config.yaml --dry-run          # print the commands, run nothing
```

Look at the pilot before the full run. `kymograph/lanes/` holds, per field, the trench rows that
were found and a preview; if rows are missed or cut, adjust `extract` in the config (trench length,
width, pitch, row brightness). `masks/qc_audit_v3/` holds a scorecard and galleries of flagged
trenches.

### The stages

| stage | what it does | writes (under `output_dir`) |
|---|---|---|
| `extract` | finds the trench rows and trenches of each field, corrects drift, crops each trench through time | `kymograph/kymograph_<fov>.hdf5`, `metadata.parquet`, `lanes/` |
| `align` | FISH only: checks the movie to FISH registration of each field and corrects it | `kymograph/fish_alignment.parquet` |
| `qc` | scores each crop (occupied, one column of cells, not split) and lists the usable trenches; with FISH also requires FISH signal | `kymograph/extraction_qc.parquet`, `include.parquet` |
| `segment` | Cellpose masks for every frame of every usable trench | `masks/masks_<fov>.h5` |
| `mask_qc` | focus and mask quality verdict per trench, and which end of the crop is the closed end | `masks/qc_audit_v3/qc_per_trench_v2.parquet` |
| `features` | 38 features per cell per frame, cells ordered from the closed end | `features/features_<fov>.h5` |
| `lineage_calibrate`, `lineage` | tracks cells between frames; growth rate, division rate and tracking quality per trench | `lineage/trench_<fov>.parquet`, `lineage_<fov>.h5` |
| `fish_signals` | FISH only: brightest pixel of each trench in every FISH image | `fish_signals/linked_fov<n>.parquet` |
| `fish_bits` | FISH only: flat fields the signals and calls each bit against nearby trenches | `fish_bits/linked_fov<n>.parquet` |
| `decode` | codebook only: nearest codeword within two bits, with a uniqueness check | `decode/decode.parquet` |
| `tables` | the per trench and per frame tables | `tables/` |

Stages marked FISH only or codebook only are skipped when `fish_dir` or `codebook.path` is not
set, and the tables are then built without identity columns.

## The tables

`tables/trenches.parquet` has one row per segmented trench.

| columns | meaning |
|---|---|
| `file_idx`, `file_trench_idx` | the trench's key in every file of the run: field of view, and index within it |
| `fov`, `row_yc`, `x_centre_fov`, `grid_idx`, `mother_side` | where the trench sits on the camera frame |
| `verdict`, `focus_score`, `closed_end`, `keep` | mask QC. `keep` is false for trenches that were out of focus, cropped, or whose closed end could not be decided |
| `<window>_<feature>` | each feature pooled over all cells and frames of the window, at the 75th percentile by default |
| `occ_<window>`, `ncells_<window>` | fraction of frames with a cell at the closed end; mean cells per frame |
| `<window>_lin_*`, `lin_*` | from tracking: growth rate of the cell at the closed end and of the whole trench (per hour, by length and by volume), division rate, and tracking quality. `lin_status` is `ok` when the trench could be tracked |
| `observed_barcode`, `hamming`, `unique`, `gate`, `decoded`, `label`, ... | the decode, when a codebook was given |

The window is `all` (the whole movie) unless `timing.split_frame` is set, in which case there are
two, `pre` and `post`. The difference between windows is not stored.

`tables/timeseries/fov_<n>.parquet` has one row per trench per frame: the number of cells, each
feature as the median over the trench's cells, and length, area and brightness of the cell at the
closed end. `tables/tables.json` records the settings the tables were built with.

The per cell values behind both are in `features/features_<fov>.h5`: dataset `X` with shape
(trench, position from the closed end, frame, feature), feature names in `X.attrs["features"]`.

### Reading the decode

A barcode is accepted (`decoded`) when it matches a codeword exactly (`gate` H0) or at one bit with
no other label one bit away (H1). A one bit match with two candidate labels is kept as `H1_tied`
and not accepted. Two bit matches that are unique (`H2u`) are reported and can be accepted with
`decode.allow_unique_hamming2: true`; expect them to be much less reliable than H1. When FISH is
configured, trenches with no FISH signal are never segmented, so every row of the table had a
barcode attempt.

## Larger runs

On a cluster, run the heavy stages as job arrays; each task takes its share of the fields.

```bash
trenchtable run config.yaml --to qc
sbatch --array=0-7  --export=ALL,CONFIG=$PWD/config.yaml,NSHARDS=8 examples/slurm/segment_array.sbatch
trenchtable run config.yaml --only mask_qc
sbatch --array=0-19 --export=ALL,CONFIG=$PWD/config.yaml,STAGE=features,NSHARDS=20 examples/slurm/cpu_array.sbatch
trenchtable run config.yaml --only lineage_calibrate
sbatch --array=0-19 --export=ALL,CONFIG=$PWD/config.yaml,STAGE=lineage,NSHARDS=20 examples/slurm/cpu_array.sbatch
trenchtable run config.yaml --from fish_signals
```

On one machine with several GPUs, start one `--only segment --shard i --n-shards n` per GPU with
`CUDA_VISIBLE_DEVICES=i`.

## Optional: illumination correction of the measured channel

Brightness usually runs a smooth dome across the field that is optical. After a first complete
run, fit it and measure again:

```bash
python -m trenchtable.flatfield --trenches out/tables/trenches.parquet --out out/gain.npy
# set features: {pheno-gain: out/gain.npy} in the config, then
trenchtable run config.yaml --only features --force
trenchtable run config.yaml --only tables
```

The fit prints the spread of brightness across the field before and after, on fields it was not
fitted on. Fit it on a window in which brightness should not depend on what a trench carries.

## Settings

`config.example.yaml` shows the common ones and `src/trenchtable/config.py` lists all of them with
their defaults. The sections `extract`, `segment`, `mask_qc` and `features` are passed to the
stage's script as command line options, so anything a script accepts can be set there;
`python -m trenchtable.<script> --help` lists the options. The defaults are the values the pipeline
was developed with: 13 px trenches on a 15 px pitch at 10 minutes per frame, Cellpose
`bact_fluor_cp3` at diameter 24, FISH in three colours and ten rounds on a 2304 by 4096 camera.
Two of them are tied to that setup and worth checking on another one: `mask_qc.focus-cutoff`, and
the frame size in `fish`.

## Tests

```bash
pip install pytest && pytest
```

## License

MIT, see `LICENSE`.
