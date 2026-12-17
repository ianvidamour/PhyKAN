#!/bin/bash
#SBATCH --job-name=PV_tune_MLP_1L_1000
#SBATCH -t 3-08:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1
#SBATCH --array=0-26

set -e
cd "${SLURM_SUBMIT_DIR:-.}"
export PATH="$HOME/.conda/envs/:$PATH"
module load Anaconda3/2025.06-1
source activate pytorch2

driver=PV_LR_Tuning/run_pv_mlp_1l_lr_tuning.py
if [[ -f run_pv_mlp_1l_lr_tuning.py ]]; then
    driver=run_pv_mlp_1l_lr_tuning.py
fi
exec python -u "$driver" tune --width 1000 --job "${SLURM_ARRAY_TASK_ID:?An array task ID is required}" \
    --threads "${SLURM_CPUS_PER_TASK:-1}" "$@"
