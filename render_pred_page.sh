#!/bin/bash
# Re-render the prediction clips listed in pred07.js (array task i of n), e.g. after a change to render_07_pred.py
#SBATCH -J rendpred -p med -c 2 --mem=8G -t 30 --account=hbharad2_videowm --array=0-7
#SBATCH -o outputs/supp_clusters/logs/render_pred_page_%a.log
set -e
source ./activate.sh >/dev/null 2>&1; export PYTHONUNBUFFERED=1
python -u outputs/supp_clusters/render_07_pred.py $SLURM_ARRAY_TASK_ID 8 --from-js
