#!/bin/bash
# AquaMOF GPU training on CMU ORCHARD (or any SLURM cluster).
# Runs 3 seeds as a job ARRAY (one GPU job per seed) (seeds 0, 1, 2).
# Submit with:  sbatch train_job.slurm
#SBATCH --job-name=aquamof-gpt
#SBATCH --array=0-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --partition=general            # ORCHARD General queue (12 h max, not preempted)
#SBATCH --account=idabo
#SBATCH --qos=general_qos

mkdir -p logs
source .venv/bin/activate

SEED=${SLURM_ARRAY_TASK_ID:-0}
python train_gpt.py --data data/ --out runs/gpu_v2_seed$SEED --seed $SEED --kh_bin 0.25 \
    --n_layer 6 --n_embd 256 --n_head 8 --batch 64 --steps 8000 --eval_every 500
