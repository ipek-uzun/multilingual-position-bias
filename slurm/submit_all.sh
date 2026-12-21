#!/bin/bash
# Submits every run needed for the paper: 2 models x (ABCD main run, DCBA letter-vs-position control).
# ABCD includes the letter-free option scores (confidence); DCBA only needs the probabilities.
set -euo pipefail
mkdir -p logs results
declare -A MODELS=( [qwen]=Qwen/Qwen2.5-7B-Instruct [llama]=meta-llama/Llama-3.1-8B-Instruct )
for name in "${!MODELS[@]}"; do
  sbatch --job-name="${name}_abcd" slurm/run.sbatch "${MODELS[$name]}" "${name}_abcd"
  sbatch --job-name="${name}_dcba" slurm/run.sbatch "${MODELS[$name]}" "${name}_dcba" --labels DCBA --skip-scores
done
# Optional induced-uncertainty runs (English only, degraded questions), after the main runs:
#   python src/run_degraded.py --model Qwen/Qwen2.5-7B-Instruct --name qwen --outdir results/degraded
