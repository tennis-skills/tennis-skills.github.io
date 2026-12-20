#!/usr/bin/env bash
# Stroke labels with analyze_skills.py --outgoing-optional (no video) for one player -> <final>/skills_optout/
#   sbatch --array=0-8 relabel_optout.sh       (A..I; H and I from the AutoDL runs in outputs/player_{H,I}_autodl/final)
set -uo pipefail
CT=/home/jhu/jluo56/scratch_hbharad2/users/jluo56/caltennis; source $CT/activate.sh; cd $CT; export MPLBACKEND=Agg
IDS=(A B C D E F G H I); id=${IDS[$SLURM_ARRAY_TASK_ID]}
case $id in H|I) F=outputs/player_${id}_autodl/final ;; *) F=outputs/player_$id/final ;; esac
[ -s $F/joints3d.npz ] || { echo "no final for $id yet ($F)"; exit 1; }
python -u src/analyze_skills.py --joints3d $F/joints3d.npz --ball3d $F/ball3d.npz --east-pose-ball $F/east_labeled.mp4 \
  --out-dir $F/skills_optout --dominant-hand R --skip-overlay --outgoing-optional 2>&1 | grep -v "it/s\]\|f/s\]" | tail -15
echo "=== $id done"
