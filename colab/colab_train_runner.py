#!/usr/bin/env python3
"""Colab remote training orchestrator for DehazeBench (`01`–`10`) -> Account B Google Drive.

Runs synchronously inside a Colab GPU Jupyter kernel (Account A) so Colab's activity-based
liveness keeps the session alive even when the local Mac lid is closed. Expects Account B's
rclone config at `/tmp/rclone_b.conf` (and optional SwanLab `.netrc` at `/tmp/swanlab_netrc`).

Supports:
  - `01_2026_BiLaLoRA` (default, 100% backwards-compatible)
  - `02_2026_StarIR` (TPAMI 2026, with optional `--auto-vram-batch`)
  - Any future `repos/<model>/train_maritime_online.py` following the standard CLI contract
    (extra unrecognized flags are forwarded directly to the trainer script).

Lifecycle:
  1. Clone / fast-forward pull `DehazeBench` from GitHub to `/content/DehazeBench`.
  2. Install optional SwanLab `.netrc` (`/tmp/swanlab_netrc` -> `~/.swanlab/.netrc`, mode 600).
  3. Run `colab/setup_env.sh` to create Python 3.10 uv venv on local SSD.
  4. Mirror clean code snapshot to `gdrive_b:DehazeBench/code` (optional).
  5. Pull `MaritimeHazeV2_*.tar` from `gdrive_b:DehazeBench/datasets_pack`, verify SHA256,
     extract into `/content/DehazeBench/datasets/MaritimeHazeV2`, verify 0 broken symlinks.
  6. Restore prior `gdrive_b:DehazeBench/output/<run_name>` if resuming (`--resume auto`).
  7. Run `repos/<model>/train_maritime_online.py` while a daemon thread executes an initial
     fast sync after 60s (so `run_config.json` & `swanlab_run_id.txt` land in Drive promptly)
     and periodic `push-output-fast` every `--sync-interval` seconds.
  8. In `finally`: stop any in-flight periodic sync, run full `push-output` (packing sample
     PNG directories into `.tar`), and if `DONE.json` exists with `--cleanup-resume`, prune
     remote `resume/` and redundant intermediate weights on Drive B.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path


def run_stream(
    cmd: list[str] | str,
    cwd: str | None = None,
    env: dict | None = None,
    shell: bool = False,
    tail_lines: deque[str] | None = None,
) -> int:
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
        if tail_lines is not None:
            tail_lines.append(line)
    return p.wait()


def detect_gpu_info() -> tuple[str, int]:
    """Return (short_tag, vram_mib)."""
    tag = "colab-cpu"
    vram_mib = 0
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip().splitlines()[0]
        parts = [x.strip() for x in out.split(",")]
        name_l = parts[0].lower()
        tag = "colab-gpu"
        for key in ("h100", "a100", "l4", "t4", "g4", "v100", "4090", "3090"):
            if key in name_l:
                tag = f"colab-{key}"
                break
        if len(parts) > 1:
            vram_mib = int(float(parts[1]))
    except Exception:
        pass
    return tag, vram_mib


def resolve_auto_vram_batch(model: str, vram_mib: int) -> tuple[int, int, bool]:
    """Return (batch_size, grad_accum, grad_checkpoint) targeting effective_bs=16 @ crop=512."""
    if model == "01_2026_BiLaLoRA":
        if vram_mib >= 35000:
            return 16, 1, False
        if vram_mib >= 20000:
            return 8, 2, False
        return 4, 4, False
    if model == "02_2026_StarIR":
        # Empirical VRAM for StarIR(small, 3.55M) @ crop=512 bf16 no-ckpt: ~10.2 GiB / sample
        # (A100-40GB OOM'd at bs=4 with 38.57/39.49 GiB in self.refinement).
        if vram_mib >= 70000:
            return 4, 4, False   # ~42 GiB / 80 GiB (A100-80GB / H100-80GB)
        if vram_mib >= 35000:
            return 2, 8, False   # ~21 GiB / 39.5 GiB (A100-40GB, fast no-ckpt)
        if vram_mib >= 20000:
            return 1, 16, False  # ~11-14 GiB / 24 GiB (L4 / 3090, ~25% faster than ckpt)
        return 1, 16, False      # ~13.8 GiB / 14.6 GiB (T4)
    # Sensible default for generic 03-10 models
    if vram_mib >= 70000:
        return 16, 1, False
    if vram_mib >= 35000:
        return 8, 2, False
    if vram_mib >= 20000:
        return 4, 4, False
    return 2, 8, False


def load_and_unlink_bark_cfg(notify_json_path: str) -> dict | None:
    """Load Bark push settings from env (`BARK_URL`) or temp JSON file, then delete temp file."""
    cfg: dict | None = None
    p = Path(notify_json_path) if notify_json_path else None
    if p is not None and p.is_file() and p.stat().st_size > 0:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            b = data.get("bark") if isinstance(data, dict) else None
            if isinstance(b, dict) and b.get("enabled", True) and str(b.get("url", "")).strip():
                cfg = dict(b)
        except Exception:
            cfg = None
        finally:
            p.unlink(missing_ok=True)
    env_url = os.environ.get("BARK_URL", "").strip()
    if cfg is None and env_url:
        cfg = {"enabled": True, "url": env_url, "group": "DehazeBench", "default_sound": "shake", "is_archive": 1}
    if cfg is not None:
        print("[runner] Loaded Bark phone notification config into memory (temp file removed).", flush=True)
    return cfg


def send_bark_remote(cfg: dict | None, title: str, body: str, url: str = "", level: str = "timeSensitive", sound: str = "") -> None:
    if not cfg or not str(cfg.get("url", "")).strip():
        return
    endpoint = str(cfg["url"]).strip().rstrip("/") + "/"
    payload = {
        "title": title,
        "body": body,
        "group": str(cfg.get("group", "DehazeBench")),
        "level": level,
        "isArchive": int(cfg.get("is_archive", 1)),
    }
    snd = sound or str(cfg.get("default_sound", "shake")).strip()
    if snd:
        payload["sound"] = snd
    if url:
        payload["url"] = url
    last_err = ""
    for attempt, delay_s in enumerate((0, 3, 8), start=1):
        if delay_s > 0:
            time.sleep(delay_s)
        try:
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json; charset=utf-8"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                if 200 <= resp.status < 300:
                    print(f"[runner] Bark push sent (HTTP {resp.status}).", flush=True)
                    return
                last_err = f"HTTP {resp.status}"
        except Exception as e:
            last_err = type(e).__name__
    print(f"[runner] Bark push warning after 3 attempts ({last_err}).", flush=True)


def install_swanlab_netrc(src_path: str) -> bool:
    src = Path(src_path)
    if not src.is_file() or src.stat().st_size == 0:
        return False
    dst_dir = Path.home() / ".swanlab"
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / ".netrc"
    shutil.copyfile(src, dst)
    os.chmod(dst, 0o600)
    src.unlink(missing_ok=True)
    print(f"[runner] Installed SwanLab credentials -> {dst} (mode=600; temp file removed).", flush=True)
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Orchestrate DehazeBench training on Colab -> Drive B")
    ap.add_argument("--model", default="01_2026_BiLaLoRA", help="Directory under repos/ containing train_maritime_online.py")
    ap.add_argument("--train-script", default="train_maritime_online.py", help="Trainer script filename inside repos/<model>/")
    ap.add_argument("--run-name", default="")
    ap.add_argument("--repo-url", default="https://github.com/xie-xyh/DehazeBench.git")
    ap.add_argument("--local-repo", default="/content/DehazeBench")
    ap.add_argument("--rclone-conf", default="/tmp/rclone_b.conf")
    ap.add_argument("--rclone-remote", default="gdrive_b:DehazeBench")
    ap.add_argument("--torch-profile", default="auto")
    ap.add_argument("--install-extras", default="", help="Override setup_env.sh INSTALL_EXTRAS (bilalora|starir|full)")
    ap.add_argument("--sync-interval", type=int, default=300, help="Background Drive sync period in seconds")
    ap.add_argument("--initial-sync-delay", type=int, default=60, help="Seconds before first fast Drive sync")
    ap.add_argument("--push-code", action="store_true", default=True)
    ap.add_argument("--no-push-code", action="store_false", dest="push_code")
    ap.add_argument("--cleanup-resume", action="store_true", default=True)
    ap.add_argument("--no-cleanup-resume", action="store_false", dest="cleanup_resume")
    ap.add_argument("--skip-setup", action="store_true", default=False)
    ap.add_argument("--skip-dataset", action="store_true", default=False)
    ap.add_argument("--auto-vram-batch", action="store_true", default=False,
                    help="Auto-select (batch_size, grad_accum) from live VRAM when --batch-size is 0")
    ap.add_argument("--oom-auto-retry", action="store_true", default=True,
                    help="On CUDA OOM, halve --batch_size & double --grad_accum (or enable --grad_checkpoint) on the same VM")
    ap.add_argument("--no-oom-auto-retry", action="store_false", dest="oom_auto_retry")

    # Shared training flags
    ap.add_argument("--stage", default="all")
    ap.add_argument("--stage1-iters", type=int, default=60000)
    ap.add_argument("--total-iters", type=int, default=0, help="Total iters (0 -> reuse --stage1-iters)")
    ap.add_argument("--batch-size", type=int, default=0, help="0 = auto/model default")
    ap.add_argument("--grad-accum", type=int, default=0, help="0 = auto/model default")
    ap.add_argument("--crop-size", type=int, default=512)
    ap.add_argument("--warmup-iters", type=int, default=500)
    ap.add_argument("--val-freq", type=int, default=5000)
    ap.add_argument("--save-freq", type=int, default=1000)
    ap.add_argument("--log-freq", type=int, default=200)
    ap.add_argument("--amp-dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--num-workers", type=int, default=0, help="0 = auto (min(10, max(2, cpu_count-2)))")
    ap.add_argument("--val-max-samples", type=int, default=0, help="0 = full meta_info_val_fast200")
    ap.add_argument("--eval-max-samples", type=int, default=0, help="0 = full val (584) & test (583)")
    ap.add_argument("--no-eval-pyiqa", action="store_true", default=False)
    ap.add_argument("--resume", default="auto")
    ap.add_argument("--seed", type=int, default=3407)

    # 01_2026_BiLaLoRA flags
    ap.add_argument("--stage1-lr", type=float, default=2e-4)
    ap.add_argument("--lora-epochs", type=int, default=30)
    ap.add_argument("--lora-search-epochs", type=int, default=5)
    ap.add_argument("--lora-batch-size", type=int, default=24)
    ap.add_argument("--lora-crop-size", type=int, default=256)
    ap.add_argument("--lora-lr", type=float, default=2e-5)

    # 02_2026_StarIR flags
    ap.add_argument("--arch-preset", default="small", choices=["small", "base"])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--end-lr", type=float, default=1e-7)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--w-l1", type=float, default=1.0)
    ap.add_argument("--w-fft", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=0.01)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--grad-checkpoint", action="store_true", default=False)
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--skip-synth-sanity", action="store_true", default=False)
    ap.add_argument("--benchmark-steps", type=int, default=0)

    # Optional SwanLab tracking flags (shared across all models)
    ap.add_argument("--swanlab", action="store_true", default=False)
    ap.add_argument("--no-swanlab", action="store_false", dest="swanlab")
    ap.add_argument("--swanlab-project", default="dehaze")
    ap.add_argument("--swanlab-name", default="")
    ap.add_argument("--swanlab-mode", default="online", choices=["online", "offline", "local", "disabled"])
    ap.add_argument("--swanlab-tags", default="")
    ap.add_argument("--swanlab-description", default="")
    ap.add_argument("--swanlab-resume-id", default="")
    ap.add_argument("--swanlab-netrc", default="/tmp/swanlab_netrc")
    ap.add_argument("--notify-json", default="/tmp/notify_b.json",
                    help="Optional temp JSON with Bark URL (loaded into memory and immediately removed)")

    args, passthrough_args = ap.parse_known_args()
    if passthrough_args and passthrough_args[0] == "--":
        passthrough_args = passthrough_args[1:]

    if not args.run_name:
        args.run_name = f"{args.model}_MHv2_M6online"

    if not os.path.isfile(args.rclone_conf):
        print(f"ERROR: Missing Account B rclone config at {args.rclone_conf}", file=sys.stderr, flush=True)
        sys.exit(2)

    if args.swanlab_netrc:
        install_swanlab_netrc(args.swanlab_netrc)
    bark_cfg = load_and_unlink_bark_cfg(args.notify_json)

    env = os.environ.copy()
    env["RCLONE_CONF"] = args.rclone_conf
    env["RCLONE_REMOTE"] = args.rclone_remote
    env["LOCAL_REPO"] = args.local_repo
    env["TORCH_PROFILE"] = args.torch_profile
    env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if args.install_extras:
        env["INSTALL_EXTRAS"] = args.install_extras
    elif "INSTALL_EXTRAS" not in env:
        if args.model == "01_2026_BiLaLoRA":
            env["INSTALL_EXTRAS"] = "bilalora"
        elif args.model == "02_2026_StarIR":
            env["INSTALL_EXTRAS"] = "starir"
        else:
            env["INSTALL_EXTRAS"] = "full"

    local_repo = Path(args.local_repo)
    if not (local_repo / ".git").is_dir():
        rc = run_stream(["git", "clone", "--depth", "1", args.repo_url, str(local_repo)], env=env)
        if rc != 0:
            sys.exit(rc)
    else:
        run_stream(["git", "-C", str(local_repo), "pull", "--ff-only"], env=env)

    train_cwd_path = local_repo / "repos" / args.model
    train_script_path = train_cwd_path / args.train_script
    if not train_script_path.is_file():
        print(f"ERROR: Missing trainer script: {train_script_path}", file=sys.stderr, flush=True)
        sys.exit(2)

    sync_sh = str(local_repo / "colab" / "sync_drive_b.sh")
    setup_sh = str(local_repo / "colab" / "setup_env.sh")

    # 1. Environment setup
    if not args.skip_setup:
        rc = run_stream(["bash", setup_sh], env=env)
        if rc != 0:
            sys.exit(rc)

    # 2. Mirror clean code snapshot to Account B Drive
    if args.push_code:
        run_stream(["bash", sync_sh, "push-code"], env=env)

    # 3. Pull & extract MaritimeHazeV2
    if not args.skip_dataset and args.benchmark_steps <= 0:
        rc = run_stream(["bash", sync_sh, "pull-dataset"], env=env)
        if rc != 0:
            sys.exit(rc)

    # 4. Restore any existing resume state from Account B Drive
    out_dir = local_repo / "outputs" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.resume != "none" and args.benchmark_steps <= 0:
        run_stream(["bash", sync_sh, "pull-resume", args.run_name, str(out_dir)], env=env)
        rid_p = out_dir / "swanlab_run_id.txt"
        restored_rid = rid_p.read_text(encoding="utf-8").strip() if rid_p.is_file() else ""
        resume_pths = sorted((out_dir / "resume").glob("*.pth")) if (out_dir / "resume").is_dir() else []
        if restored_rid or resume_pths:
            print(
                f"[runner] Restored Drive B resume state: ckpts={[p.name for p in resume_pths]}, "
                f"swanlab_run_id={restored_rid or '(none)'} (will resume same run via resume='must').",
                flush=True,
            )

    # 5. Build model-specific or generic training command
    cpus = os.cpu_count() or 2
    num_workers = args.num_workers if args.num_workers > 0 else (2 if cpus <= 2 else max(2, min(10, cpus - 2)))
    py = "/content/.venv_dehaze/bin/python"
    gpu_tag, vram_mib = detect_gpu_info()
    auto_bs, auto_ga, auto_ckpt = resolve_auto_vram_batch(args.model, vram_mib)
    print(f"[runner] Detected hardware: tag={gpu_tag} vram={vram_mib}MiB cpus={cpus} num_workers={num_workers}", flush=True)

    total_iters = args.total_iters if args.total_iters > 0 else args.stage1_iters
    train_script = str(train_script_path)
    train_cwd = str(train_cwd_path)

    if args.model == "01_2026_BiLaLoRA":
        bs = args.batch_size if args.batch_size > 0 else (auto_bs if args.auto_vram_batch else 16)
        ga = args.grad_accum if args.grad_accum > 0 else (auto_ga if args.auto_vram_batch else 1)
        t_cmd = [
            py, "-u", train_script,
            "--stage", args.stage,
            "--data_root", str(local_repo / "datasets" / "MaritimeHazeV2"),
            "--out_dir", str(out_dir),
            "--seed", str(args.seed),
            "--stage1_iters", str(total_iters),
            "--batch_size", str(bs),
            "--grad_accum", str(ga),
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
        default_tags = f"DehazeBench,BiLaLoRA,MaritimeHazeV2,M6online,{gpu_tag}"
    elif args.model == "02_2026_StarIR":
        bs = args.batch_size if args.batch_size > 0 else (auto_bs if args.auto_vram_batch else 4)
        ga = args.grad_accum if args.grad_accum > 0 else (auto_ga if args.auto_vram_batch else 4)
        use_ckpt = args.grad_checkpoint or (args.auto_vram_batch and args.batch_size == 0 and auto_ckpt)
        stage_arg = "train" if args.stage == "base" else args.stage
        t_cmd = [
            py, "-u", train_script,
            "--stage", stage_arg,
            "--arch_preset", args.arch_preset,
            "--data_root", str(local_repo / "datasets" / "MaritimeHazeV2"),
            "--out_dir", str(out_dir),
            "--seed", str(args.seed),
            "--total_iters", str(total_iters),
            "--batch_size", str(bs),
            "--grad_accum", str(ga),
            "--crop_size", str(args.crop_size),
            "--lr", str(args.lr),
            "--end_lr", str(args.end_lr),
            "--warmup_iters", str(args.warmup_iters),
            "--weight_decay", str(args.weight_decay),
            "--w_l1", str(args.w_l1),
            "--w_fft", str(args.w_fft),
            "--grad_clip", str(args.grad_clip),
            "--ema_decay", str(args.ema_decay),
            "--val_freq", str(args.val_freq),
            "--save_freq", str(args.save_freq),
            "--log_freq", str(args.log_freq),
            "--amp_dtype", args.amp_dtype,
            "--num_workers", str(num_workers),
            "--resume", args.resume,
        ]
        if use_ckpt:
            t_cmd.append("--grad_checkpoint")
        if args.init_ckpt:
            t_cmd.extend(["--init_ckpt", args.init_ckpt])
        if args.skip_synth_sanity:
            t_cmd.append("--skip_synth_sanity")
        if args.benchmark_steps > 0:
            t_cmd.extend(["--benchmark_steps", str(args.benchmark_steps)])
        default_tags = f"DehazeBench,StarIR,MaritimeHazeV2,M6online,{args.arch_preset},{gpu_tag}"
    else:
        # Generic contract for 03..10 `repos/<model>/train_maritime_online.py`
        bs = args.batch_size if args.batch_size > 0 else auto_bs
        ga = args.grad_accum if args.grad_accum > 0 else auto_ga
        short_model = args.model.split("_", 2)[-1]
        t_cmd = [
            py, "-u", train_script,
            "--stage", args.stage,
            "--data_root", str(local_repo / "datasets" / "MaritimeHazeV2"),
            "--out_dir", str(out_dir),
            "--seed", str(args.seed),
            "--total_iters", str(total_iters),
            "--batch_size", str(bs),
            "--grad_accum", str(ga),
            "--crop_size", str(args.crop_size),
            "--val_freq", str(args.val_freq),
            "--save_freq", str(args.save_freq),
            "--log_freq", str(args.log_freq),
            "--amp_dtype", args.amp_dtype,
            "--num_workers", str(num_workers),
            "--resume", args.resume,
        ]
        if args.init_ckpt:
            t_cmd.extend(["--init_ckpt", args.init_ckpt])
        default_tags = f"DehazeBench,{short_model},MaritimeHazeV2,M6online,{gpu_tag}"

    if args.val_max_samples > 0:
        t_cmd.extend(["--val_max_samples", str(args.val_max_samples)])
    if args.eval_max_samples > 0:
        t_cmd.extend(["--eval_max_samples", str(args.eval_max_samples)])
    if args.no_eval_pyiqa:
        t_cmd.append("--no_eval_pyiqa")
    if args.cleanup_resume:
        t_cmd.append("--cleanup_resume_on_finish")

    if args.swanlab and args.benchmark_steps <= 0:
        t_cmd.extend([
            "--swanlab",
            "--swanlab_project", args.swanlab_project,
            "--swanlab_mode", args.swanlab_mode,
            "--swanlab_tags", args.swanlab_tags if args.swanlab_tags else default_tags,
        ])
        if args.swanlab_name:
            t_cmd.extend(["--swanlab_name", args.swanlab_name])
        if args.swanlab_description:
            t_cmd.extend(["--swanlab_description", args.swanlab_description])
        if args.swanlab_resume_id:
            t_cmd.extend(["--swanlab_resume_id", args.swanlab_resume_id])

    if passthrough_args:
        t_cmd.extend(passthrough_args)

    if args.benchmark_steps > 0:
        rc = run_stream(t_cmd, cwd=train_cwd, env=env)
        sys.exit(rc)

    stop_evt = threading.Event()
    sync_lock = threading.Lock()
    active_bg_proc: dict[str, subprocess.Popen | None] = {"p": None}

    def _run_fast_sync(label: str) -> None:
        if sync_lock.acquire(blocking=False):
            try:
                print(f"\n[runner] {label} -> {args.rclone_remote}/output/{args.run_name} ...", flush=True)
                p = subprocess.Popen(
                    ["bash", sync_sh, "push-output-fast", args.run_name, str(out_dir)],
                    env=env,
                )
                active_bg_proc["p"] = p
                p.wait()
            finally:
                active_bg_proc["p"] = None
                sync_lock.release()

    def _bg_sync() -> None:
        first_wait = max(15, min(args.initial_sync_delay, max(30, args.sync_interval)))
        if not stop_evt.wait(first_wait):
            _run_fast_sync("Initial sync")
        while not stop_evt.wait(max(30, args.sync_interval)):
            _run_fast_sync("Periodic sync")

    th = threading.Thread(target=_bg_sync, daemon=True)
    th.start()

    def _has_trained_steps() -> bool:
        for rel in ("train/loss.csv", "stage1_base/loss_stage1.csv"):
            lp = out_dir / rel
            if lp.is_file() and lp.stat().st_size > 0:
                lines = [ln for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if len(lines) > 1:
                    return True
        return False

    def _adjust_cmd_on_oom(cmd_list: list[str]) -> list[str] | None:
        new_cmd = list(cmd_list)
        try:
            bi = new_cmd.index("--batch_size")
            gi = new_cmd.index("--grad_accum")
            cur_bs = int(new_cmd[bi + 1])
            cur_ga = int(new_cmd[gi + 1])
        except (ValueError, IndexError):
            return None
        if cur_bs >= 2 and cur_bs % 2 == 0:
            nxt_bs = cur_bs // 2
            nxt_ga = cur_ga * 2
            new_cmd[bi + 1] = str(nxt_bs)
            new_cmd[gi + 1] = str(nxt_ga)
            print(
                f"\n[runner][OOM-RETRY] Detected CUDA OOM at bs={cur_bs}x{cur_ga}; "
                f"retrying on the SAME GPU with bs={nxt_bs}x{nxt_ga} (eff_bs={nxt_bs*nxt_ga})...",
                flush=True,
            )
            return new_cmd
        if args.model == "02_2026_StarIR" and "--grad_checkpoint" not in new_cmd:
            new_cmd.append("--grad_checkpoint")
            print(
                f"\n[runner][OOM-RETRY] Detected CUDA OOM at bs={cur_bs}x{cur_ga}; "
                f"enabling --grad_checkpoint and retrying on the SAME GPU...",
                flush=True,
            )
            return new_cmd
        return None

    train_rc = 1
    try:
        max_attempts = 4 if args.oom_auto_retry else 1
        cur_cmd = list(t_cmd)
        for attempt_idx in range(1, max_attempts + 1):
            tail_buf: deque[str] = deque(maxlen=60)
            train_rc = run_stream(cur_cmd, cwd=train_cwd, env=env, tail_lines=tail_buf)
            if train_rc == 0:
                break
            tail_txt = "".join(tail_buf)
            is_oom = ("OutOfMemoryError" in tail_txt) or ("CUDA out of memory" in tail_txt)
            if not (args.oom_auto_retry and is_oom and attempt_idx < max_attempts):
                break
            nxt_cmd = _adjust_cmd_on_oom(cur_cmd)
            if nxt_cmd is None:
                break
            # If OOM happened before step 1 on a brand-new run, drop empty crashed swanlab_run_id.txt
            has_resume_ckpt = (out_dir / "resume").is_dir() and any((out_dir / "resume").glob("*.pth"))
            if not _has_trained_steps() and not has_resume_ckpt:
                (out_dir / "swanlab_run_id.txt").unlink(missing_ok=True)
            cur_cmd = nxt_cmd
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

        if bark_cfg is not None:
            rid_file = out_dir / "swanlab_run_id.txt"
            rid = rid_file.read_text(encoding="utf-8").strip() if rid_file.is_file() else ""
            sw_url = (
                f"https://swanlab.cn/@xieyh/{args.swanlab_project}/runs/{rid}/chart"
                if rid
                else f"https://swanlab.cn/@xieyh/{args.swanlab_project}"
            )
            done_ok = (train_rc == 0) and (out_dir / "DONE.json").is_file()
            if done_ok:
                metric_note = ""
                sf = out_dir / "final_eval" / "final_summary.json"
                if sf.is_file():
                    try:
                        sd = json.loads(sf.read_text(encoding="utf-8"))
                        arms = sd.get("arms", {})
                        first_arm = next(iter(arms.keys()), "")
                        if first_arm:
                            sv = arms[first_arm].get("syn_val", {}).get("psnr")
                            st_v = arms[first_arm].get("syn_test", {}).get("psnr")
                            metric_note = f"\n{first_arm}: val={sv} dB, test={st_v} dB"
                    except Exception:
                        pass
                sw_note = f"\nSwanLab: {rid}" if rid else ""
                send_bark_remote(
                    bark_cfg,
                    f"Colab 训练全部完成 ({gpu_tag})",
                    f"{args.run_name} 已验证 DONE.json，同步 Drive B 并清理中间续训权重。{metric_note}{sw_note}",
                    url=sw_url,
                    level="timeSensitive",
                    sound="shake",
                )
            else:
                reason = f"退出码 rc={train_rc}" if train_rc != 0 else "未生成 DONE.json（未完全训练完成）"
                sw_note = f"SwanLab 保持接续 {rid}" if rid else "SwanLab 未绑定 ID"
                send_bark_remote(
                    bark_cfg,
                    f"Colab 训练中断/未完成 ({gpu_tag})",
                    f"{args.run_name} {reason}，已完成最终 Drive B 同步。\n本地守护将继续监控并自动续训（{sw_note}）。",
                    url=sw_url,
                    level="timeSensitive",
                    sound="shake",
                )

    print(f"\n[runner] Finished with exit code {train_rc}.", flush=True)
    sys.exit(train_rc)


if __name__ == "__main__":
    main()
