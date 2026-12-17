#!/bin/bash
#SBATCH --job-name=PV_select_learning_rates
#SBATCH -t 00:10:00
#SBATCH --mem=1G
#SBATCH --cpus-per-task=1
#SBATCH --array=0-0

set -e
cd "${SLURM_SUBMIT_DIR:-.}"
export PATH="$HOME/.conda/envs/:$PATH"
module load Anaconda3/2025.06-1
source activate pytorch2

driver=PV_LR_Tuning/run_pv_lr_followups.py
if [[ -f run_pv_lr_followups.py ]]; then
    driver=run_pv_lr_followups.py
fi
exec python -u "$driver" select \
    --threads "${SLURM_CPUS_PER_TASK:-1}" "$@"
