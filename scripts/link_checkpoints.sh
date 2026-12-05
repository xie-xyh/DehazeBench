#!/usr/bin/env bash
set -euo pipefail
BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CKPT="$BASE/checkpoints"
REPOS="$BASE/repos"

ln -sfn "$CKPT/01_2026_BiLaLoRA/extracted/weight" "$REPOS/01_2026_BiLaLoRA/weight"
ln -sfn "$CKPT/shared/clip" "$REPOS/01_2026_BiLaLoRA/clip_model"
ln -sfn "$CKPT/02_2026_StarIR/Dehazing" "$REPOS/02_2026_StarIR/Dehazing/pretrained_models"
mkdir -p "$REPOS/03_2026_MDST-Dehaze/results"
ln -sfn "$CKPT/03_2026_MDST-Dehaze/extracted/checkpoints" "$REPOS/03_2026_MDST-Dehaze/results/checkpoints"
for sub in EMA_model Student_model Teacher_model imagenet_model; do
  ln -sfn "$CKPT/04_2025_CoA/extracted/model/$sub" "$REPOS/04_2025_CoA/model/$sub"
done
ln -sfn "$CKPT/shared/clip" "$REPOS/04_2025_CoA/clip_model"
ln -sfn "$CKPT/05_2025_MB-TaylorFormerV2" "$REPOS/05_2025_MB-TaylorFormerV2/Dehazing/pretrained_models"
ln -sfn "$CKPT/06_2025_WDMamba/extracted/WDMamba_ckpts" "$REPOS/06_2025_WDMamba/pretrained_models"
ln -sfn "$CKPT/07_2025_ASTv2" "$REPOS/07_2025_ASTv2/Dehaze/preTrained"
rm -rf "$REPOS/08_2024_DEA-Net/trained_models"
ln -sfn "$CKPT/08_2024_DEA-Net/trained_models" "$REPOS/08_2024_DEA-Net/trained_models"
ln -sfn "$CKPT/09_2024_ConvIR" "$REPOS/09_2024_ConvIR/Dehazing/ITS/pretrained_models"
ln -sfn "$CKPT/09_2024_ConvIR" "$REPOS/09_2024_ConvIR/Dehazing/OTS/pretrained_models"
mkdir -p "$REPOS/10_2024_CORUN-Colabator/pretrained_weights"
ln -sfn "$CKPT/10_2024_CORUN-Colabator/CORUN.pth" "$REPOS/10_2024_CORUN-Colabator/pretrained_weights/CORUN.pth"
ln -sfn "$CKPT/shared/daclip_ViT-B-32.pt" "$REPOS/10_2024_CORUN-Colabator/pretrained_weights/daclip_ViT-B-32.pt"
echo "All checkpoint symlinks verified/created."
