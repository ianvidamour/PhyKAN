#!/bin/bash
#SBATCH -t 3-08:00:00
#SBATCH --mem=40G
#SBATCH --array=0-180
PATH="$HOME/.conda/envs/:$PATH"
module load Anaconda3/2022.10
source activate pytorch
python InverseKinematics_HPC_MLP.py $SLURM_ARRAY_TASK_ID
