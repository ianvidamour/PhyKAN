#!/bin/bash
#SBATCH -t 3-08:00:00
#SBATCH --mem=40G
#SBATCH --array=0-159
PATH="$HOME/.conda/envs/:$PATH"
module load Anaconda3/2025.06-1
source activate pytorch2
python MLP_PV_Control_continuous_HPC.py --matched-penalty $SLURM_ARRAY_TASK_ID
