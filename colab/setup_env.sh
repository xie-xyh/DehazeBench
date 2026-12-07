#!/usr/bin/env bash
# Fast Colab environment bootstrap for DehazeBench (Account A GPU -> Account B Drive).
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/xie-xyh/DehazeBench.git}"
LOCAL_REPO="${LOCAL_REPO:-/content/DehazeBench}"
VENV_DIR="${VENV_DIR:-/content/.venv_dehaze}"
TORCH_PROFILE="${TORCH_PROFILE:-auto}"  # auto | legacy_cu118 | modern_cu124 | blackwell_cu128
INSTALL_EXTRAS="${INSTALL_EXTRAS:-bilalora}"  # bilalora | starir | full

GPU_NAME="CPU"
GPU_CAP="0.0"
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)
  GPU_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d ' ')
  echo "[setup] GPU: ${GPU_NAME} (compute_cap=${GPU_CAP}) | CPUs: $(nproc)"
fi

if [[ ! -d "${LOCAL_REPO}/.git" ]]; then
  echo "[setup] Cloning ${REPO_URL} -> ${LOCAL_REPO} ..."
  git clone --depth 1 "${REPO_URL}" "${LOCAL_REPO}"
else
  echo "[setup] Pulling latest ${LOCAL_REPO} ..."
  git -C "${LOCAL_REPO}" pull --ff-only || true
fi
mkdir -p "${LOCAL_REPO}/datasets" "${LOCAL_REPO}/checkpoints" "${LOCAL_REPO}/outputs"

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
fi

if [[ "${TORCH_PROFILE}" == "auto" ]]; then
  MAJOR="${GPU_CAP%%.*}"
  if [[ "${MAJOR}" -ge 10 ]]; then
    TORCH_PROFILE="blackwell_cu128"
  else
    # T4 (7.5), A100 (8.0), L4 (8.9), H100 (9.0): cu124 is fast, native bf16/TF32, compatible with pyiqa==0.1.16.
    # Override with TORCH_PROFILE=legacy_cu118 to match d533 pip_constraints.txt torch==2.1.1+cu118 exactly.
    TORCH_PROFILE="modern_cu124"
  fi
fi
echo "[setup] PyTorch profile: ${TORCH_PROFILE}"

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  uv venv "${VENV_DIR}" --python 3.10
fi
PY="${VENV_DIR}/bin/python"

if [[ -f "${VENV_DIR}/.deps_${INSTALL_EXTRAS}_${TORCH_PROFILE}_ok" && "${FORCE_REINSTALL:-0}" != "1" ]]; then
  echo "[setup] Dependencies already installed (${INSTALL_EXTRAS}/${TORCH_PROFILE}); skipping pip install."
else
  CONSTRAINTS_FILE="/tmp/dehaze_constraints_${TORCH_PROFILE}.txt"
  case "${TORCH_PROFILE}" in
    legacy_cu118)
      uv pip install --python "${PY}" \
        --index-url https://download.pytorch.org/whl/cu118 \
        torch==2.1.1+cu118 torchvision==0.16.1+cu118 torchaudio==2.1.1+cu118 triton==2.1.0
      printf 'torch==2.1.1+cu118\ntorchvision==0.16.1+cu118\ntorchaudio==2.1.1+cu118\nnumpy==1.26.4\n' > "${CONSTRAINTS_FILE}"
      ;;
    modern_cu124)
      uv pip install --python "${PY}" \
        --index-url https://download.pytorch.org/whl/cu124 \
        torch==2.5.1+cu124 torchvision==0.20.1+cu124 torchaudio==2.5.1+cu124
      printf 'torch==2.5.1+cu124\ntorchvision==0.20.1+cu124\ntorchaudio==2.5.1+cu124\nnumpy==1.26.4\n' > "${CONSTRAINTS_FILE}"
      ;;
    blackwell_cu128)
      uv pip install --python "${PY}" \
        --index-url https://download.pytorch.org/whl/cu128 \
        torch torchvision torchaudio
      "${PY}" -c "import torch, torchvision; print(f'torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\nnumpy>=1.26.4,<2.0')" > "${CONSTRAINTS_FILE}"
      ;;
    *)
      echo "[setup] Unknown TORCH_PROFILE=${TORCH_PROFILE}" >&2
      exit 2
      ;;
  esac

  BASE_PKGS=(
    "numpy==1.26.4"
    einops==0.8.2
    "opencv-python-headless<4.12"
    pillow
    scipy
    scikit-image
    tqdm
    matplotlib
    tensorboard
    pyyaml
    ftfy
    regex
    packaging
    "setuptools<81"
    ipython
    pandas
    lmdb
    natsort
    pyiqa==0.1.16
    lpips==0.1.4
    timm==1.0.30
    swanlab
  )
  if [[ "${INSTALL_EXTRAS}" != "starir" ]]; then
    BASE_PKGS+=("git+https://github.com/openai/CLIP.git")
  fi
  if [[ "${INSTALL_EXTRAS}" == "full" ]]; then
    BASE_PKGS+=(
      open_clip_torch==2.26.1
      PyWavelets==1.6.0
      pytorch-msssim==1.0.0
      torchmetrics==1.4.3
      kornia==0.7.3
      albumentations==1.4.11
      omegaconf==2.4.0
      mat73==0.65
      natsort
      yacs
      thop
      h5py
      gdown
    )
  fi
  # Pin installed torch/torchvision/numpy so downstream packages never overwrite the CUDA wheel
  uv pip install --python "${PY}" \
    --extra-index-url "https://download.pytorch.org/whl/${TORCH_PROFILE##*_}" \
    --index-strategy unsafe-best-match \
    -c "${CONSTRAINTS_FILE}" \
    "${BASE_PKGS[@]}"
  rm -f "${CONSTRAINTS_FILE}"
  touch "${VENV_DIR}/.deps_${INSTALL_EXTRAS}_${TORCH_PROFILE}_ok"
fi

INSTALL_EXTRAS="${INSTALL_EXTRAS}" "${PY}" - << 'PYEOF'
import os, torch, numpy, cv2, einops
if os.environ.get("INSTALL_EXTRAS") != "starir":
    import clip  # noqa: F401
try:
    import swanlab
    sw_ver = getattr(swanlab, "__version__", "ok")
except Exception:
    sw_ver = "missing"
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
if torch.cuda.is_available():
    _ = float((torch.ones(2, 2, device="cuda") @ torch.ones(2, 2, device="cuda")).sum().cpu())
print(
    f"[setup] OK: torch={torch.__version__} cuda={torch.version.cuda} "
    f"numpy={numpy.__version__} cv2={cv2.__version__} swanlab={sw_ver} "
    f"avail={torch.cuda.is_available()} gpu={gpu}"
)
PYEOF
