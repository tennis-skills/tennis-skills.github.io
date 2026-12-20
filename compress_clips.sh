#!/bin/bash
# Re-encode the stroke clips for the page: 400 px high, x264 slow crf 27 (about a third of the original; standalone page under 150 MB). Originals are kept in
# outputs/supp_clusters_extra/clips_orig/ (copied once); the encode always reads from there, so re-running is safe.
#   sbatch outputs/supp_clusters/compress_clips.sh   (from caltennis/)
#SBATCH -J clipz -p med -c 8 --mem=8G -t 40 --account=hbharad2_videowm
#SBATCH -o outputs/supp_clusters/logs/compress_clips.log
set -e
source ./activate.sh >/dev/null 2>&1
D=outputs/supp_clusters/clips; O=outputs/supp_clusters_extra/clips_orig
[ -d "$O" ] || { mkdir -p "$O"; cp -a "$D"/. "$O"/; }
cd "$O"; find . -name '*.mp4' | sort > /tmp/clipz_$SLURM_JOB_ID.txt; cd - >/dev/null
echo "$(wc -l < /tmp/clipz_$SLURM_JOB_ID.txt) clips, $(du -sh $O | cut -f1) before"
xargs -P 8 -I{} sh -c 'ffmpeg -v error -threads 1 -y -i "'$O'/{}" -vf scale=-2:400 -c:v libx264 -preset slow -crf 27 -pix_fmt yuv420p -movflags +faststart -an "'$D'/{}.tmp.mp4" && mv "'$D'/{}.tmp.mp4" "'$D'/{}"' < /tmp/clipz_$SLURM_JOB_ID.txt
echo "done: $(du -sh $D | cut -f1) after"
