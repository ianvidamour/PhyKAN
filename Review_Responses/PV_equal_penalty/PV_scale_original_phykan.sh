#!/bin/bash
#SBATCH --job-name=PV_scale_original_phykan
#SBATCH --time=3-08:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=1
#SBATCH --array=0-39

set -e
cd "${SLURM_SUBMIT_DIR:-.}"
module load Anaconda3/2025.06-1
source activate pytorch2

widths=(20 56 111 1111)
job=${SLURM_ARRAY_TASK_ID:?An array task ID is required}
width=${widths[job / 10]}
seed=$((30 + job % 10))

exec python -u run_pv_phykan_scaling.py --widths "$width" --seeds "$seed" \
    --episodes 2000 --output-dir HPC_Data/Control/Original_Setting_Scaling
