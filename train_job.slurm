#!/bin/bash
# Edit the partition / account lines to match your cluster, then submit with:  sbatch train_job.slurm
#SBATCH --job-name=aquamof-gpt
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
##SBATCH --partition=gpu        # <- uncomment / change for your cluster
##SBATCH --account=your_account # <- if required

mkdir -p logs
# module load python cuda        # <- if your cluster uses modules
source .venv/bin/activate 2>/dev/null || true

for SEED in 0 1 2; do
  python train_gpt.py --data data/ --out runs/gpu_seed$SEED --seed $SEED \
      --kh_bin 0.25 --n_layer 6 --n_embd 256 --n_head 8 --batch 64 --steps 8000 --eval_every 500
done
