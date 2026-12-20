#!/bin/bash
#SBATCH -J balldet -p med -c 4 --mem=8G -t 30 --account=hbharad2_videowm --array=0-3
#SBATCH -o outputs/supp_clusters/logs/render_balldet_%a.log
set -e
source ./activate.sh >/dev/null 2>&1
K=(clip1 clip2 clip3 clip5_07); python -u outputs/supp_clusters/render_balldet_clean.py ${K[$SLURM_ARRAY_TASK_ID]}
