#!/bin/bash
#SBATCH --job-name=cartpole-mlp-relu-tuning
#SBATCH -t 3-08:00:00
#SBATCH --mem=40G
#SBATCH --cpus-per-task=1
#SBATCH --array=0-749
#SBATCH --output=%x-%A_%a.out

set -e

# Submit from the Hyperparameter Tuning directory.
cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch}"
task_id="${SLURM_ARRAY_TASK_ID:?A Slurm array task ID is required}"

export PATH="$HOME/.conda/envs/:$PATH"
module load Anaconda3/2025.06-1
source activate pytorch2

exec python -u NN_CartPole_continuous_HPC_ReLU_tuning.py \
    --job "$task_id" --threads "${SLURM_CPUS_PER_TASK:-1}"
