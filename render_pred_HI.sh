#!/bin/bash
# Prediction clips of the lowest-ADE strokes of unseen players H and I (select_pred_top.py) -> pred07/{H,I}_<n>.mp4
#SBATCH -J rendHI -p med -c 4 --mem=12G -t 30 --account=hbharad2_videowm
#SBATCH -o outputs/supp_clusters/logs/render_pred_HI.log
set -e
source ./activate.sh >/dev/null 2>&1; export PYTHONUNBUFFERED=1
python -u outputs/supp_clusters/render_07_pred.py 0 1 --folders hi_test_H,hi_test_I --pick "$PICK"
