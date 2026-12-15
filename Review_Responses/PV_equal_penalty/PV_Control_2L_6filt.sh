#!/bin/bash
#SBATCH --job-name=pv-kan-2L-6filt
#SBATCH -t 3-08:00:00
#SBATCH --mem=40G
#SBATCH --array=0-119
set -e
PATH="$HOME/.conda/envs/:$PATH"
module load Anaconda3/2025.06-1
source activate pytorch2
python -u KAN_PV_Control_architecture_sweep.py train 2L_6filt "$SLURM_ARRAY_TASK_ID"
