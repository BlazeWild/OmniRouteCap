#!/usr/bin/env bash
# Train SigLIP2 cls-only captioning on the 6k/600 PRE-EXTRACTED set.
# Run with:  bash run_siglip6k.sh   [extra hydra overrides...]
set -euo pipefail

cd /home/blaze/Documents/Windows_Backup/Ashok/_AI/_COMPUTER_VISION/____RESEARCH/OmniRouteCap

PT=/home/blaze/Documents/Windows_Backup/Ashok/_AI/_COMPUTER_VISION/____RESEARCH/Distilled-Motion-MAE/dataset/vatex/video_preextracted_pt_new

# Fail loudly if the pt dir is wrong, instead of silently falling back to MP4.
count=$(ls "$PT"/*.pt 2>/dev/null | wc -l)
if [ "$count" -eq 0 ]; then
  echo "ERROR: no .pt files at $PT" >&2
  exit 1
fi
echo ">>> Using $count pre-extracted .pt files from: $PT"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FFPROBE_BIN=/usr/bin/ffprobe

/home/blaze/venvs/main/bin/python tools/train_net.py \
  model.use_preextracted_features=true \
  "train_dataloader.dataset.video_root_pt=$PT" \
  "val_dataloader.dataset.video_root_pt=$PT" \
  trainer.default_root_dir=./logs/vatex_captioning/siglip2_preextract_6k \
  "$@"
