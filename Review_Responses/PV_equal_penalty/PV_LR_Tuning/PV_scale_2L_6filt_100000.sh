#!/bin/bash
#SBATCH --job-name=PV_scale_2L_6filt_100000
#SBATCH -t 3-08:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1
#SBATCH --array=0-9

set -e
cd "${SLURM_SUBMIT_DIR:-.}"
export PATH="$HOME/.conda/envs/:$PATH"
module load Anaconda3/2025.06-1
source activate pytorch2

driver=PV_LR_Tuning/run_pv_lr_followups.py
if [[ -f run_pv_lr_followups.py ]]; then
    driver=run_pv_lr_followups.py
fi
exec python -u "$driver" scale --model 2L_6filt --parameter-target 100000 --job "${SLURM_ARRAY_TASK_ID:?An array task ID is required}" \
    --threads "${SLURM_CPUS_PER_TASK:-1}" "$@"
