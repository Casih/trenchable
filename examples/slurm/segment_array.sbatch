#!/bin/bash
# Segmentation as a GPU array: one task = one share of the fields on one GPU.
#   sbatch --array=0-7 --export=ALL,CONFIG=/path/to/config.yaml,NSHARDS=8 segment_array.sbatch
# NSHARDS must equal the array size. Restart safe: finished fields are skipped.
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
set -euo pipefail
: "${CONFIG:?}" "${NSHARDS:?}"
trenchtable run "$CONFIG" --only segment --shard "$SLURM_ARRAY_TASK_ID" --n-shards "$NSHARDS"
