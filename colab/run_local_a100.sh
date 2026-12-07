#!/usr/bin/env bash
# Local Mac one-command launcher:
#   Account A (Colab GPU: A100 preferred, optional auto-fallback L4 -> T4) pulls
#   MaritimeHazeV2 from Account B (gdrive_b:DehazeBench), trains the selected DehazeBench
#   model (01_2026_BiLaLoRA or 02_2026_StarIR) with online M6_maritime_wide_online haze
#   synthesis, syncs all logs/loss/val/checkpoints to gdrive_b:DehazeBench/output/<run_name>/,
#   optionally logs online to SwanLab, prunes intermediate resume ckpts on success,
#   and ALWAYS terminates the Colab GPU session on exit so zero compute units are wasted!
#
# Usage:
#   ./colab/run_local_a100.sh [run_name] [extra colab_train_runner.py flags...]
# Environment overrides:
#   COLAB_SESSION=dehaze-a100
#   COLAB_GPU=A100|L4|T4|auto        (default: auto -> tries "A100 L4 T4")
#   COLAB_GPU_LIST="A100 L4 T4"      (custom fallback order when COLAB_GPU=auto)
#   SWANLAB_NETRC_LOCAL=~/.swanlab/.netrc  (uploaded securely to /tmp/swanlab_netrc if present)
#
# Examples:
#   # 01 BiLaLoRA smoke test
#   ./colab/run_local_a100.sh smoke_bilalora --stage1-iters 20 --val-freq 20 --val-max-samples 4 --lora-epochs 2 --lora-search-epochs 1 --eval-max-samples 4 --no-eval-pyiqa
#   # 02 StarIR full run (auto fallback A100 -> L4 -> T4 + SwanLab)
#   COLAB_SESSION=dehaze-starir ./colab/run_local_a100.sh 02_2026_StarIR_MHv2_M6online --model 02_2026_StarIR --total-iters 60000 --crop-size 512 --swanlab
set -euo pipefail

RUN_NAME="${1:-01_2026_BiLaLoRA_MHv2_M6online_A100}"
shift || true

SESSION="${COLAB_SESSION:-dehaze-a100}"
GPU="${COLAB_GPU:-A100}"
GPU_LIST="${COLAB_GPU_LIST:-A100 L4 T4}"
RCLONE_LOCAL_CONF="${RCLONE_LOCAL_CONF:-${HOME}/.config/rclone/rclone.conf}"
SWANLAB_NETRC_LOCAL="${SWANLAB_NETRC_LOCAL:-${HOME}/.swanlab/.netrc}"
AUTO_UNASSIGN="${AUTO_UNASSIGN:-1}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ ! -f "${RCLONE_LOCAL_CONF}" ]]; then
  echo "[local] ERROR: Missing ${RCLONE_LOCAL_CONF}. Authorize gdrive_b first." >&2
  exit 1
fi

SESSION_CREATED=0
cleanup() {
  local rc=$?
  echo ""
  if [[ "${SESSION_CREATED}" == "1" ]]; then
    echo "[local] Releasing Colab session '${SESSION}' (rc=${rc})..."
    colab stop -s "${SESSION}" || true
    colab sessions || true
  fi
  exit "${rc}"
}
trap cleanup EXIT

SELECTED_GPU=""
if [[ "${GPU}" == "auto" ]]; then
  for cand in ${GPU_LIST}; do
    echo "[local] Trying Colab ${cand} session '${SESSION}'..."
    if colab new -s "${SESSION}" --gpu "${cand}"; then
      SELECTED_GPU="${cand}"
      SESSION_CREATED=1
      break
    fi
    echo "[local] ${cand} unavailable; trying next GPU tier..."
  done
  if [[ -z "${SELECTED_GPU}" ]]; then
    echo "[local] ERROR: Failed to provision any GPU from list: ${GPU_LIST}" >&2
    exit 1
  fi
else
  echo "[local] Provisioning Colab ${GPU} session '${SESSION}'..."
  colab new -s "${SESSION}" --gpu "${GPU}"
  SELECTED_GPU="${GPU}"
  SESSION_CREATED=1
fi
echo "[local] Allocated Colab GPU: ${SELECTED_GPU} (session='${SESSION}')"

echo "[local] Uploading Account B rclone config -> /tmp/rclone_b.conf ..."
colab upload -s "${SESSION}" "${RCLONE_LOCAL_CONF}" /tmp/rclone_b.conf

if [[ -f "${SWANLAB_NETRC_LOCAL}" && -s "${SWANLAB_NETRC_LOCAL}" ]]; then
  echo "[local] Uploading SwanLab .netrc -> /tmp/swanlab_netrc (mode 600, never logged)..."
  colab upload -s "${SESSION}" "${SWANLAB_NETRC_LOCAL}" /tmp/swanlab_netrc
fi

echo "[local] Uploading colab_train_runner.py -> /content/colab_train_runner.py ..."
colab upload -s "${SESSION}" "${SCRIPT_DIR}/colab_train_runner.py" /content/colab_train_runner.py

EXTRA_ARGS_JSON="$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "$@")"
echo "[local] Starting remote training run '${RUN_NAME}' (args=${EXTRA_ARGS_JSON})..."

colab exec -s "${SESSION}" --timeout 0 \
  --env "RUN_NAME=${RUN_NAME}" \
  --env "EXTRA_ARGS_JSON=${EXTRA_ARGS_JSON}" \
  --env "AUTO_UNASSIGN=${AUTO_UNASSIGN}" << 'PYEOF'
import json, os, subprocess, sys
from pathlib import Path

os.chmod("/tmp/rclone_b.conf", 0o600)
if Path("/tmp/swanlab_netrc").is_file():
    os.chmod("/tmp/swanlab_netrc", 0o600)

extra = json.loads(os.environ.get("EXTRA_ARGS_JSON", "[]"))
cmd = [sys.executable, "-u", "/content/colab_train_runner.py", "--run-name", os.environ["RUN_NAME"]] + extra
rc = 1
try:
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
finally:
    Path("/tmp/swanlab_netrc").unlink(missing_ok=True)
    if rc == 0:
        Path("/tmp/rclone_b.conf").unlink(missing_ok=True)
        if os.environ.get("AUTO_UNASSIGN") == "1":
            try:
                from google.colab import runtime
                print("[colab] Clean completion; calling runtime.unassign()...", flush=True)
                runtime.unassign()
            except Exception:
                pass
sys.exit(rc)
PYEOF
