#!/bin/bash
# A CPU stage as an array (features, lineage or fish_signals).
#   sbatch --array=0-19 --export=ALL,CONFIG=/path/to/config.yaml,STAGE=features,NSHARDS=20 cpu_array.sbatch
# Run `trenchtable run $CONFIG --only lineage_calibrate` once before the lineage array.
#SBATCH --partition=short
#SBATCH --cpus-per-task=20
#SBATCH --mem=64G
#SBATCH --time=08:00:00
set -euo pipefail
: "${CONFIG:?}" "${STAGE:?}" "${NSHARDS:?}"
trenchtable run "$CONFIG" --only "$STAGE" --shard "$SLURM_ARRAY_TASK_ID" --n-shards "$NSHARDS" \
    --workers "${SLURM_CPUS_ON_NODE:-20}"
