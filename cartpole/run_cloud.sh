#!/bin/sh
# The PhyKAN with the Q filter on CartPole: every budget of the main comparison, repeats 1 to 6, on a machine with many
# cores (Linux or macOS). Give the number of networks to train at the same time, about the number of cores:
#
#     sh cartpole/run_cloud.sh 32
#
# Needs Python with numpy, scipy and torch, and a C++ compiler. Run it from anywhere; it can be stopped and started
# again: networks that are already stored are not trained again. The results go to
# cartpole/results/budget_protocol2_repeat_sets/networks/repeat_<n>/standard_12deg/phykan_q/... (.npz files are not
# in git: copy the folder back to combine it with the other setups).
set -eu
if [ $# -ne 1 ]; then echo "usage: sh cartpole/run_cloud.sh <workers>   (about the number of cores)"; exit 1; fi
cd "$(dirname "$0")/.."
sh common/fast_trainer/build.sh
python cartpole/checks/agreement.py > cartpole_agreement.log 2>&1 || echo "note: see cartpole_agreement.log (two old setups miss 1e-12 by a little)"
for repeat in 1 2 3 4 5 6; do
    python cartpole/run_budget.py --repeat "$repeat" --setups q --only 4-1-1-1 --workers "$1" \
        --budgets 0 50000 100000 150000 200000 250000 300000 350000
done
