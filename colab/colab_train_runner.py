#!/usr/bin/env python3
"""Colab remote training orchestrator for DehazeBench -> Account B Google Drive (`output/`).

Designed to run inside a Colab GPU session (Account A, e.g. A100) where `/tmp/rclone_b.conf`
contains Account B's rclone OAuth config. Can be called directly via `colab exec` or Notebook.

Lifecycle:
  1. Clone / update `DehazeBench` from GitHub to `/content/DehazeBench`.
  2. Mirror clean code snapshot to `gdrive_b:DehazeBench/code` (optional).
  3. Run `colab/setup_env.sh` to create Python 3.10 uv venv on local SSD.
  4. Pull `MaritimeHazeV2_*.tar` from `gdrive_b:DehazeBench/datasets_pack`, verify SHA256,
     extract into `/content/DehazeBench/datasets/MaritimeHazeV2`, verify 0 broken symlinks.
  5. Restore prior `gdrive_b:DehazeBench/output/<run_name>` if resuming.
  6. Run `repos/01_2026_BiLaLoRA/train_maritime_online.py` while a daemon thread syncs
     logs, loss CSVs, validation metrics/samples, and rolling resume checkpoints to
     `gdrive_b:DehazeBench/output/<run_name>` every `--sync-interval` seconds.
  7. In `finally`: always run a final `push-output`. If `DONE.json` exists (clean completion)
     and `--cleanup-resume` is enabled, delete both local and remote `resume/` checkpoints!
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path


def run_stream(cmd: list[str] | str, cwd: str | None = None, env: dict | None = None, shell: bool = False) -> int:
    print(f"\n>>> RUN: {cmd}", flush=True)
    p = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        shell=shell,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    return p.wait()


def main() -> None:
    ap = argparse.ArgumentParser(description="Orchestrate BiLaLoRA training on Colab A100 -> Drive B")
    ap.add_argument("--run-name", default="01_2026_BiLaLoRA_MHv2_M6online_A100")
    ap.add_argument("--repo-url", default="https://github.com/xie-xyh/DehazeBench.git")
    ap.add_argument("--local-repo", default="/content/DehazeBench")
    ap.add_argument("--rclone-conf", default="/tmp/rclone_b.conf")
    ap.add_argument("--rclone-remote", default="gdrive_b:DehazeBench")
    ap.add_argument("--torch-profile", default="auto")
    ap.add_argument("--sync-interval", type=int, default=300, help="Background Drive sync period in seconds")
    ap.add_argument("--push-code", action="store_true", default=True)
    ap.add_argument("--no-push-code", action="store_false", dest="push_code")
    ap.add_argument("--cleanup-resume", action="store_true", default=True)
    ap.add_argument("--no-cleanup-resume", action="store_false", dest="cleanup_resume")

    # Training flags forwarded to train_maritime_online.py
    ap.add_argument("--stage", default="all", choices=["all", "base", "reparam", "lora", "eval"])
    ap.add_argument("--stage1-iters", type=int, default=60000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--crop-size", type=int, default=512)
    ap.add_argument("--stage1-lr", type=float, default=2e-4)
    ap.add_argument("--warmup-iters", type=int, default=500)
    ap.add_argument("--val-freq", type=int, default=2500)
    ap.add_argument("--save-freq", type=int, default=1000)
    ap.add_argument("--log-freq", type=int, default=100)
    ap.add_argument("--amp-dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--num-workers", type=int, default=0, help="0 = auto (min(10, cpu_count-2))")
    ap.add_argument("--lora-epochs", type=int, default=30)
    ap.add_argument("--lora-search-epochs", type=int, default=5)
    ap.add_argument("--lora-batch-size", type=int, default=24)
    ap.add_argument("--lora-crop-size", type=int, default=256)
    ap.add_argument("--lora-lr", type=float, default=2e-5)
    ap.add_argument("--val-max-samples", type=int, default=0, help="0 = full meta_info_val_fast200")
    ap.add_argument("--eval-max-samples", type=int, default=0, help="0 = full val (584) & test (583)")
    ap.add_argument("--no-eval-pyiqa", action="store_true", default=False)
    ap.add_argument("--resume", default="auto")
    args = ap.parse_args()

    if not os.path.isfile(args.rclone_conf):
        print(f"ERROR: Missing Account B rclone config at {args.rclone_conf}", file=sys.stderr, flush=True)
        sys.exit(2)

    env = os.environ.copy()
    env["RCLONE_CONF"] = args.rclone_conf
    env["RCLONE_REMOTE"] = args.rclone_remote
    env["LOCAL_REPO"] = args.local_repo
    env["TORCH_PROFILE"] = args.torch_profile
    env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    local_repo = Path(args.local_repo)
    if not (local_repo / ".git").is_dir():
        rc = run_stream(["git", "clone", "--depth", "1", args.repo_url, str(local_repo)], env=env)
        if rc != 0:
            sys.exit(rc)
    else:
        run_stream(["git", "-C", str(local_repo), "pull", "--ff-only"], env=env)

    sync_sh = str(local_repo / "colab" / "sync_drive_b.sh")
    setup_sh = str(local_repo / "colab" / "setup_env.sh")

    # 1. Environment setup
    rc = run_stream(["bash", setup_sh], env=env)
    if rc != 0:
        sys.exit(rc)

    # 2. Mirror clean code snapshot to Account B Drive
    if args.push_code:
        run_stream(["bash", sync_sh, "push-code"], env=env)

    # 3. Pull & extract MaritimeHazeV2
    rc = run_stream(["bash", sync_sh, "pull-dataset"], env=env)
    if rc != 0:
        sys.exit(rc)

    # 4. Pull any existing resume state from Account B Drive
    out_dir = local_repo / "outputs" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.resume != "none":
        run_stream(["bash", sync_sh, "pull-resume", args.run_name, str(out_dir)], env=env)

    # 5. Launch training with background periodic Drive sync
    cpus = os.cpu_count() or 4
    num_workers = args.num_workers if args.num_workers > 0 else max(2, min(10, cpus - 2))
    py = "/content/.venv_dehaze/bin/python"
    train_script = str(local_repo / "repos" / "01_2026_BiLaLoRA" / "train_maritime_online.py")

    t_cmd = [
        py, "-u", train_script,
        "--stage", args.stage,
        "--data_root", str(local_repo / "datasets" / "MaritimeHazeV2"),
        "--out_dir", str(out_dir),
        "--stage1_iters", str(args.stage1_iters),
        "--batch_size", str(args.batch_size),
        "--grad_accum", str(args.grad_accum),
        "--crop_size", str(args.crop_size),
        "--stage1_lr", str(args.stage1_lr),
        "--warmup_iters", str(args.warmup_iters),
        "--val_freq", str(args.val_freq),
        "--save_freq", str(args.save_freq),
        "--log_freq", str(args.log_freq),
        "--amp_dtype", args.amp_dtype,
        "--num_workers", str(num_workers),
        "--lora_epochs", str(args.lora_epochs),
        "--lora_search_epochs", str(args.lora_search_epochs),
        "--lora_batch_size", str(args.lora_batch_size),
        "--lora_crop_size", str(args.lora_crop_size),
        "--lora_lr", str(args.lora_lr),
        "--resume", args.resume,
    ]
    if args.val_max_samples > 0:
        t_cmd.extend(["--val_max_samples", str(args.val_max_samples)])
    if args.eval_max_samples > 0:
        t_cmd.extend(["--eval_max_samples", str(args.eval_max_samples)])
    if args.no_eval_pyiqa:
        t_cmd.append("--no_eval_pyiqa")
    if args.cleanup_resume:
        t_cmd.append("--cleanup_resume_on_finish")

    stop_evt = threading.Event()
    sync_lock = threading.Lock()
    active_bg_proc: dict[str, subprocess.Popen | None] = {"p": None}

    def _bg_sync() -> None:
        while not stop_evt.wait(max(30, args.sync_interval)):
            if sync_lock.acquire(blocking=False):
                try:
                    print(f"\n[runner] Periodic sync -> {args.rclone_remote}/output/{args.run_name} ...", flush=True)
                    p = subprocess.Popen(
                        ["bash", sync_sh, "push-output-fast", args.run_name, str(out_dir)],
                        env=env,
                    )
                    active_bg_proc["p"] = p
                    p.wait()
                finally:
                    active_bg_proc["p"] = None
                    sync_lock.release()

    th = threading.Thread(target=_bg_sync, daemon=True)
    th.start()

    train_rc = 1
    try:
        train_rc = run_stream(t_cmd, cwd=str(local_repo / "repos" / "01_2026_BiLaLoRA"), env=env)
    finally:
        stop_evt.set()
        bg_p = active_bg_proc.get("p")
        if bg_p is not None and bg_p.poll() is None:
            print("\n[runner] Stopping in-flight periodic sync before clean final sync...", flush=True)
            bg_p.terminate()
            try:
                bg_p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                bg_p.kill()
        th.join(timeout=10)
        with sync_lock:
            print(f"\n[runner] Final sync -> {args.rclone_remote}/output/{args.run_name} ...", flush=True)
            subprocess.run(
                ["bash", sync_sh, "push-output", args.run_name, str(out_dir)],
                env=env,
                check=False,
            )
            if train_rc == 0 and args.cleanup_resume and (out_dir / "DONE.json").is_file():
                print("[runner] Clean completion verified (DONE.json present); pruning remote resume checkpoints...", flush=True)
                subprocess.run(
                    ["bash", sync_sh, "cleanup-remote-resume", args.run_name],
                    env=env,
                    check=False,
                )

    print(f"\n[runner] Finished with exit code {train_rc}.", flush=True)
    sys.exit(train_rc)


if __name__ == "__main__":
    main()
