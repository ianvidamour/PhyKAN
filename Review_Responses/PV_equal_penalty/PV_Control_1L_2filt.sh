#!/bin/bash
#SBATCH --job-name=pv-kan-1L-2filt
#SBATCH -t 3-08:00:00
#SBATCH --mem=40G
#SBATCH --array=0-119
set -e
PATH="$HOME/.conda/envs/:$PATH"
module load Anaconda3/2025.06-1
source activate pytorch2
python -u KAN_PV_Control_architecture_sweep.py train 1L_2filt "$SLURM_ARRAY_TASK_ID"
