#!/bin/bash
# Final strike model (eprw05e2kx5) on players H and I, never seen by it (H: 02_18 4:13-8:03, the same person as B in a
# recording not used for training; I: 02_27 34:42-46:30). Strokes from <player>/final (final ball detector, labels
# skills/ = the same rule as the F / G test sets); backhand / forehand / serve only.
#   -> strike_dataset/hi_test_{H,I}/{strokes.npz, strokes_eval.npz, pred_eprw05e2kx5.npz}
#SBATCH -J predHI -p med -c 4 --mem=12G -t 30 --account=hbharad2_videowm
#SBATCH -o outputs/supp_clusters/logs/pred_HI.log
set -e
source ./activate.sh >/dev/null 2>&1; export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
S=outputs/strike_dataset
for p in H I; do
  O=$S/hi_test_$p
  [ -f $O/strokes.npz ] || python -u src/export_strike_dataset.py --src $p=outputs/player_${p}_autodl/final --out-dir $O | tail -3
  python -u src/predict_strike.py --ckpt $S/ae07_train/final/model_eprw05e2kx5.pt --ext $O --skills backhand,forehand,serve
done
