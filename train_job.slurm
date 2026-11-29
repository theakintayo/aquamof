#!/bin/bash
# AquaMOF GPU training on CMU ORCHARD (or any SLURM cluster).
# Runs 3 seeds as a job ARRAY (one GPU job per seed) so each job fits the 30-min Bootstrap queue limit.
# BEFORE SUBMITTING: set --partition (and --account if required) to the names in your ORCHARD access email / wiki.
# Submit with:  sbatch train_job.slurm
#SBATCH --job-name=aquamof-gpt
#SBATCH --array=0-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --partition=CHANGE_ME          # e.g. your Bootstrap / General partition name
##SBATCH --account=CHANGE_ME           # remove one '#' if your cluster requires an account

mkdir -p logs
# module load python cuda             # uncomment if ORCHARD uses modules (check: module avail)
source .venv/bin/activate

SEED=${SLURM_ARRAY_TASK_ID:-0}
python train_gpt.py --data data/ --out runs/gpu_seed$SEED --seed $SEED --kh_bin 0.25 \
    --n_layer 6 --n_embd 256 --n_head 8 --batch 64 --steps 8000 --eval_every 500
