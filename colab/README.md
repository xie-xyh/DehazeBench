# DehazeBench Local-Mac Colab Pipeline (`Account A GPU ↔ Account B Drive`)

All Colab operations run strictly from your **local Mac** — zero SSH dependency on `d533` or `hust`.

```text
[Mac: dcolab CLI + launchd] ──(probe A100->H100 / launch / reap)──> [Colab GPU VM]
                                                                       │   │   │
   GitHub main (code) <────────────────────────── git pull ────────────┘   │   │
   gdrive_b:DehazeBench/ (dataset tar + resume + weights + DONE.json) <────┘   │
   SwanLab (xieyh/dehaze live curves, images, swanlab_run_id.txt) <────────────┘
```

## One-Time Prerequisites (Already Configured on Mac)
- `colab` CLI (`~/.local/bin/colab`) signed in to **Account A** (`colab whoami` / `colab usage`).
- `rclone` config (`~/.config/rclone/rclone.conf`) with remote **`gdrive_b:`** (**Account B**).
- SwanLab credentials (`~/.swanlab/.netrc`, `chmod 600`) for online tracking (`xieyh/dehaze`).
- `MaritimeHazeV2` tarballs verified under `gdrive_b:DehazeBench/datasets_pack/` (`5.81 GiB`, `24,852` files, `0` broken symlinks).

## Standard 4-Step Workflow for Any Model (`01`–`10`)

### 1. Adapt Model to `MaritimeHazeV2` (online `M6_maritime_wide_online`)
Create `repos/<model>/train_maritime_online.py` (never edit upstream scripts), reusing:
- `scripts/maritime_synth/` (`OnlineMaritimeHazePairDataset`, `PairedMaritimeEvalDataset`, `UnpairedRealHazyDataset`, `DEFAULT_020A_SYNTH_KWARGS`)
- `scripts/train_common.py` (`SwanLabTracker`, `trim_csv_after_step`, `run_online_synth_sanity`, `forward_padded_or_tiled`, `calc_psnr_rgb`, `calc_ssim_rgb`, `evaluate_paired_generic`, `atomic_torch_save`, `write_done_json`)

Expected standard CLI contract for new `03`–`10` trainers:
- Accepts `--stage`, `--data_root`, `--out_dir`, `--seed`, `--total_iters`, `--batch_size`, `--grad_accum`, `--crop_size`, `--val_freq`, `--save_freq`, `--log_freq`, `--amp_dtype`, `--num_workers`, `--resume`, `--cleanup_resume_on_finish`, and `add_common_swanlab_args(...)`.
- Writes `run_config.json`, `train.log`, `swanlab_run_id.txt`, `resume/`, `final_weights/`, `final_eval/final_summary.json`, and `DONE.json` on clean completion.

### 2. Syntax-Check & Push Code
```bash
git add ... && git commit -m "feat(<model>): add MaritimeHazeV2 online trainer"
./colab/dcolab sync
```

### 3. Fast Ephemeral GPU Smoke Test (~0.3–0.4 CU on T4, auto-stops)
```bash
./colab/dcolab smoke 02_2026_StarIR --gpu T4 --iters 12 --crop 512
```
Pulls latest `origin/main`, sets up `uv` venv, extracts `MaritimeHazeV2`, runs `SynthSanity` + training + val + `final_eval` + cleanup, and **always calls `colab stop`** on exit.

### 4. Queue & Auto-Train Strictly on `A100 → H100` (Zero LLM Tokens)
```bash
# Enqueue a job (02_2026_StarIR_MHv2_M6online is pre-seeded by default)
./colab/dcolab enqueue 02_2026_StarIR 02_2026_StarIR_MHv2_M6online --gpus A100,H100 --iters 60000 -- --arch-preset small

# Verify everything without allocating a VM
./colab/dcolab watch dry-run

# Start 10-min macOS launchd background watcher + idle-session reaper
./colab/dcolab watch start

# Monitor anytime
./colab/dcolab status          # full dashboard incl. Drive B latest step
./colab/dcolab status --fast   # instant local + Colab check
./colab/dcolab watch logs      # tail ~/.config/dehaze-colab/logs/daemon.log

# Pause probing / stop active GPU / disable watcher
./colab/dcolab pause           # stops new probes; idle-VM reaping stays active!
./colab/dcolab resume          # resumes probing & clears crash-loop counter
./colab/dcolab stop            # stops all Colab VMs + auto-pauses queue
./colab/dcolab watch stop      # unloads launchd agent
```

> **Important:** Run **either** `./colab/dcolab watch start` (zero-token `launchd`, recommended) **or** the Antigravity `Colab A100+ GPU Watcher` Automation — don't leave both active simultaneously (both share `~/.config/dehaze-colab/watcher.lock` as a safety net).

## Browser Web UI Fallback (When CLI Hits HTTP 503 Gateway Timeout)
When Google Colab CLI's `POST /tun/m/assign` hits its known 30.5s HTTP 503 timeout for A100/H100:
1. One-time secret setup: run `./colab/dcolab secrets` (copies base64 `rclone.conf` to clipboard without echoing), paste into Colab Secrets as **`RCLONE_CONF_B64`**, and add **`SWANLAB_API_KEY`**.
2. Open `colab/DehazeBench_Universal_Colab.ipynb` in Colab (pick A100/H100 runtime, keep `REQUIRE_MIN_GPU = "A100"` so silent downgrades abort before burning slow CU), choose `MODEL` & `RUN_NAME`, and click **Run All**.
3. Outputs, Drive B resume checkpoints, `DONE.json`, and SwanLab curves are **100% identical** and interoperable with CLI runs (and `d533`/`hust`).

## Mac Lid-Close & Auto-Stop Behavior
- **Training stays alive when Mac lid closes**: `a100_daemon.py` runs `colab_train_runner.py` *synchronously* inside Colab's IPython kernel (keeping status `BUSY` on Google servers — Colab's activity-based liveness maintains the VM even after the Mac websocket closes). Drive B (`rclone`, first sync at 60s then every 5 min) and SwanLab upload directly from the Colab VM.
- **Auto-release GPU**:
  - **Web UI (Pro/Pro+/Ultra Background Execution)**: server-side `runtime.unassign()` terminates the VM immediately upon completion even while your Mac stays closed.
  - **CLI (`dcolab watch`)**: local wrapper checks remote status on exit (`rc==0` or `IDLE` → `colab stop`; still `BUSY` → keeps training alive). If training finishes while Mac is asleep, `runtime.unassign()` runs in Colab's `finally`, and the `launchd` reaper runs `colab stop` automatically once Mac wakes up.
- **Note on polling while Mac lid is closed**: macOS suspends user `launchd` agents while sleeping; probing resumes automatically as soon as the Mac wakes (or continuously while plugged in with an external display in clamshell mode).
- **Multi-session 12–24h auto-resume**: if a Colab runtime expires before `DONE.json` appears (and `PAUSE` is absent), the next tick automatically grabs a fresh `A100`/`H100` and continues with `--resume auto` + the same `swanlab_run_id.txt`. If a job fails in `<5 min` 3 times consecutively, a circuit breaker auto-creates `PAUSE` and sends a macOS alert.
