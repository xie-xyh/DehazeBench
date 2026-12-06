#!/usr/bin/env bash
# Local Mac one-command launcher:
#   Account A (Colab A100) pulls MaritimeHazeV2 from Account B (gdrive_b:DehazeBench),
#   trains 01_2026_BiLaLoRA with online M6 haze synthesis, syncs all logs/loss/val/checkpoints
#   to gdrive_b:DehazeBench/output/<run_name>/, prunes intermediate resume ckpts on success,
#   and ALWAYS terminates the Colab GPU session on exit so zero compute units are wasted!
#
# Usage:
#   ./colab/run_local_a100.sh [run_name] [extra colab_train_runner.py flags...]
# Example (smoke test):
#   ./colab/run_local_a100.sh smoke_bilalora --stage1-iters 20 --val-freq 20 --val-max-samples 4 --lora-epochs 2 --lora-search-epochs 1 --eval-max-samples 4 --no-eval-pyiqa
# Example (full A100 run):
#   ./colab/run_local_a100.sh 01_2026_BiLaLoRA_MHv2_M6online_A100 --stage1-iters 60000 --batch-size 16 --crop-size 512
set -euo pipefail

RUN_NAME="${1:-01_2026_BiLaLoRA_MHv2_M6online_A100}"
shift || true

SESSION="${COLAB_SESSION:-dehaze-a100}"
GPU="${COLAB_GPU:-A100}"
RCLONE_LOCAL_CONF="${RCLONE_LOCAL_CONF:-${HOME}/.config/rclone/rclone.conf}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ ! -f "${RCLONE_LOCAL_CONF}" ]]; then
  echo "[local] ERROR: Missing ${RCLONE_LOCAL_CONF}. Authorize gdrive_b first." >&2
  exit 1
fi

cleanup() {
  local rc=$?
  echo ""
  echo "[local] Releasing Colab session '${SESSION}' (rc=${rc})..."
  colab stop -s "${SESSION}" || true
  colab sessions || true
  exit "${rc}"
}
trap cleanup EXIT

echo "[local] Provisioning Colab ${GPU} session '${SESSION}'..."
colab new -s "${SESSION}" --gpu "${GPU}"

echo "[local] Uploading Account B rclone config -> /tmp/rclone_b.conf ..."
colab upload -s "${SESSION}" "${RCLONE_LOCAL_CONF}" /tmp/rclone_b.conf

echo "[local] Uploading colab_train_runner.py -> /content/colab_train_runner.py ..."
colab upload -s "${SESSION}" "${SCRIPT_DIR}/colab_train_runner.py" /content/colab_train_runner.py

EXTRA_ARGS_JSON="$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "$@")"
echo "[local] Starting remote training run '${RUN_NAME}' (args=${EXTRA_ARGS_JSON})..."

colab exec -s "${SESSION}" --timeout 0 \
  --env "RUN_NAME=${RUN_NAME}" \
  --env "EXTRA_ARGS_JSON=${EXTRA_ARGS_JSON}" << 'PYEOF'
import json, os, subprocess, sys
os.chmod("/tmp/rclone_b.conf", 0o600)
extra = json.loads(os.environ.get("EXTRA_ARGS_JSON", "[]"))
cmd = [sys.executable, "-u", "/content/colab_train_runner.py", "--run-name", os.environ["RUN_NAME"]] + extra
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert p.stdout is not None
for line in p.stdout:
    print(line, end="", flush=True)
rc = p.wait()
sys.exit(rc)
PYEOF
