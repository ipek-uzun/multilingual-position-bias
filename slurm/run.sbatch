#!/bin/bash
# Check the partition name and GPU syntax against your cluster's documentation.
#SBATCH --partition=kama
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --mem=32G
#SBATCH --output=logs/%j.out
# usage: sbatch slurm/run.sbatch Qwen/Qwen2.5-7B-Instruct qwen [extra args]
# Output goes to results/<name>.jsonl. Runs resume if the job is killed (finished questions are skipped).
set -euo pipefail
mkdir -p logs results
python src/run_model.py --model "$1" --out "results/$2.jsonl" "${@:3}"
