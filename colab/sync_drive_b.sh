#!/usr/bin/env bash
# Sync MaritimeHazeV2 dataset, DehazeBench code, and training outputs/checkpoints
# between Colab local SSD (Account A) and Google Drive (Account B: gdrive_b:DehazeBench/).
set -euo pipefail

CMD="${1:-help}"
shift || true

RCLONE_CONF="${RCLONE_CONF:-/tmp/rclone_b.conf}"
RCLONE_REMOTE="${RCLONE_REMOTE:-gdrive_b:DehazeBench}"
LOCAL_REPO="${LOCAL_REPO:-/content/DehazeBench}"
LOCAL_PACK_DIR="${LOCAL_PACK_DIR:-/content/.datasets_pack}"
LOCAL_DATA_DIR="${LOCAL_REPO}/datasets"

ensure_rclone() {
  if ! command -v rclone >/dev/null 2>&1; then
    echo "[sync] Installing rclone..."
    curl -fsSL https://rclone.org/install.sh | bash
  fi
  if [[ ! -f "${RCLONE_CONF}" ]]; then
    echo "[sync] ERROR: rclone config not found at ${RCLONE_CONF}" >&2
    exit 1
  fi
}

case "${CMD}" in
  pull-dataset)
    ensure_rclone
    SUBSETS=("$@")
    if [[ ${#SUBSETS[@]} -eq 0 ]]; then
      SUBSETS=(manifests clear depth real_hazy synthetic)
    fi
    if [[ -f "${LOCAL_DATA_DIR}/MaritimeHazeV2/.extracted_ok" && "${FORCE_PULL:-0}" != "1" ]]; then
      echo "[sync] MaritimeHazeV2 already extracted & verified at ${LOCAL_DATA_DIR}/MaritimeHazeV2; skipping pull."
      exit 0
    fi
    mkdir -p "${LOCAL_PACK_DIR}" "${LOCAL_DATA_DIR}"
    echo "[sync] Pulling dataset tarballs from ${RCLONE_REMOTE}/datasets_pack -> ${LOCAL_PACK_DIR} ..."
    rclone copy "${RCLONE_REMOTE}/datasets_pack" "${LOCAL_PACK_DIR}" \
      --config "${RCLONE_CONF}" \
      --transfers 6 \
      --checkers 12 \
      --drive-chunk-size 128M \
      --buffer-size 64M \
      --fast-list \
      --retries 10 \
      --stats 15s

    if [[ -f "${LOCAL_PACK_DIR}/SHA256SUMS.txt" && "${SKIP_SHA256:-0}" != "1" ]]; then
      echo "[sync] Verifying SHA256 checksums..."
      (cd "${LOCAL_PACK_DIR}" && sha256sum -c --ignore-missing SHA256SUMS.txt)
    fi

    echo "[sync] Extracting tarballs -> ${LOCAL_DATA_DIR} ..."
    for sub in "${SUBSETS[@]}"; do
      f="${LOCAL_PACK_DIR}/MaritimeHazeV2_${sub}.tar"
      if [[ -f "${f}" ]]; then
        echo "  -> extracting $(basename "${f}")"
        tar -xf "${f}" -C "${LOCAL_DATA_DIR}"
      else
        echo "  -> ERROR: missing ${f}" >&2
        exit 1
      fi
    done

    if [[ "${KEEP_TARS:-0}" != "1" ]]; then
      rm -rf "${LOCAL_PACK_DIR}"
    fi

    broken=$(find "${LOCAL_DATA_DIR}/MaritimeHazeV2" -xtype l | wc -l)
    total=$(find -L "${LOCAL_DATA_DIR}/MaritimeHazeV2" -type f | wc -l)
    echo "[sync] Extracted MaritimeHazeV2: readable_files=${total}, broken_symlinks=${broken}"
    if [[ "${broken}" -ne 0 ]]; then
      echo "[sync] ERROR: detected ${broken} broken symlinks!" >&2
      exit 1
    fi
    date -Is > "${LOCAL_DATA_DIR}/MaritimeHazeV2/.extracted_ok"
    ;;

  pull-resume)
    ensure_rclone
    RUN_NAME="${1:?Usage: $0 pull-resume <run_name> [local_dir]}"
    DST_DIR="${2:-${LOCAL_REPO}/outputs/${RUN_NAME}}"
    mkdir -p "${DST_DIR}"
    echo "[sync] Checking remote resume state at ${RCLONE_REMOTE}/output/${RUN_NAME} ..."
    rclone copy "${RCLONE_REMOTE}/output/${RUN_NAME}" "${DST_DIR}" \
      --config "${RCLONE_CONF}" \
      --transfers 4 \
      --retries 5 \
      --stats 15s || true
    ;;

  push-output)
    ensure_rclone
    RUN_NAME="${1:?Usage: $0 push-output <run_name> [local_dir]}"
    SRC_DIR="${2:-${LOCAL_REPO}/outputs/${RUN_NAME}}"
    if [[ ! -d "${SRC_DIR}" ]]; then
      echo "[sync] Nothing to push (missing ${SRC_DIR})."
      exit 0
    fi
    echo "[sync] Pushing ${SRC_DIR} -> ${RCLONE_REMOTE}/output/${RUN_NAME} (quota: Account B) ..."
    rclone copy "${SRC_DIR}" "${RCLONE_REMOTE}/output/${RUN_NAME}" \
      --config "${RCLONE_CONF}" \
      --exclude "*.tmp" \
      --transfers 4 \
      --drive-chunk-size 64M \
      --retries 8 \
      --stats 20s
    ;;

  cleanup-remote-resume)
    ensure_rclone
    RUN_NAME="${1:?Usage: $0 cleanup-remote-resume <run_name>}"
    echo "[sync] Pruning intermediate resume checkpoints on Drive: ${RCLONE_REMOTE}/output/${RUN_NAME}/resume ..."
    rclone purge "${RCLONE_REMOTE}/output/${RUN_NAME}/resume" \
      --config "${RCLONE_CONF}" 2>/dev/null || true
    # Also prune redundant raw multi-branch Stage-1 training weights if final Base.pth exists
    for fn in base_train_best_raw.pth base_train_final_ema.pth; do
      rclone deletefile "${RCLONE_REMOTE}/output/${RUN_NAME}/stage1_base/weights/${fn}" \
        --config "${RCLONE_CONF}" 2>/dev/null || true
    done
    echo "[sync] Remote intermediate checkpoint cleanup done."
    ;;

  push-code)
    ensure_rclone
    echo "[sync] Mirroring source code ${LOCAL_REPO} -> ${RCLONE_REMOTE}/code ..."
    rclone sync "${LOCAL_REPO}" "${RCLONE_REMOTE}/code" \
      --config "${RCLONE_CONF}" \
      --exclude "/.git/**" \
      --exclude "/datasets/**" \
      --exclude "/outputs/**" \
      --exclude "/checkpoints/**" \
      --exclude "/.venv*/**" \
      --exclude "**/__pycache__/**" \
      --exclude "**/*.pth" \
      --exclude "**/*.pt" \
      --transfers 8 \
      --fast-list \
      --stats 15s
    ;;

  *)
    cat << 'USAGE'
Usage: ./colab/sync_drive_b.sh <command> [args...]
  pull-dataset [subsets...]          Pull & verify SHA256 & extract MaritimeHazeV2 to local SSD
  pull-resume <run_name> [dir]       Restore prior run artifacts/resume checkpoints from Drive B output/
  push-output <run_name> [dir]       Sync logs/CSVs/plots/val_samples/checkpoints to Drive B output/<run>/
  cleanup-remote-resume <run_name>   Delete intermediate resume/ checkpoints on Drive B after completion
  push-code                          Mirror clean DehazeBench code to Drive B code/
USAGE
    ;;
esac
