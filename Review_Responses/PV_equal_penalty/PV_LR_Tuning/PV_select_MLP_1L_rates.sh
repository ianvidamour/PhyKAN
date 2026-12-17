#!/bin/bash
#SBATCH --job-name=PV_select_MLP_1L_rates
#SBATCH -t 00:10:00
#SBATCH --mem=1G
#SBATCH --cpus-per-task=1
#SBATCH --array=0-0

set -e
cd "${SLURM_SUBMIT_DIR:-.}"
export PATH="$HOME/.conda/envs/:$PATH"
module load Anaconda3/2025.06-1
source activate pytorch2

driver=PV_LR_Tuning/run_pv_mlp_1l_lr_tuning.py
if [[ -f run_pv_mlp_1l_lr_tuning.py ]]; then
    driver=run_pv_mlp_1l_lr_tuning.py
fi
exec python -u "$driver" select \
    --threads "${SLURM_CPUS_PER_TASK:-1}" "$@"
