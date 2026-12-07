#!/usr/bin/env python3
"""StarIR (IEEE TPAMI 2026) MaritimeHazeV2 online-synthesis training script.

Does NOT modify any upstream StarIR files (`StarIR_arch.py`, `losses.py`, `basicsr/train.py`).

Implements faithful StarIR supervised dehazing aligned with BasicSR 020a (`M6_maritime_wide_online`):
  1. Online Synthesis: shared `scripts/maritime_synth.OnlineMaritimeHazePairDataset`
     (`M6_maritime_wide_online` + `DEFAULT_020A_SYNTH_KWARGS` + 1,045 real maritime airlight priors),
     raw RGB in [0, 1] (`input_norm="none"`), proportional resize `short in [512, 768]`,
     `max_synth_long_side=1600`, random `crop_size=512` (multiple of 32), horizontal flip only.
     Runs an explicit online-synthesis sanity check on startup (verifying non-repeating OS-entropy
     re-synthesis, saving 8 `LQ_online | GT` visual pairs + `train/synth_sanity.json`).
  2. Architecture (`StarIR`):
     - `small` (default): official `OTS.yml` / `ITS.yml` / `Dense-Haze.yml` / `NH-HAZE.yml` /
       `SateHaze1k-*.yml` config (`dim=32, num_blocks=[2,3,6], num_refinement_blocks=4,
       ffn_expansion_factor=3, bias=False`, **3.55M** params; matches `agent.md` Table 3 and
       comparable parameter budget to `BiLaLoRA` 3.76M and `MaritimeSFNet-V2` 4.65M).
     - `base`: official `RESIDE-6K.yml` / `Haze4k.yml` config (`dim=48, num_blocks=[3,3,7]`,
       **8.82M** params).
     - Optional non-invasive activation checkpointing (`--grad_checkpoint`) preserving exact
       `StarIR` `state_dict` keys (`strict=True`).
  3. Loss & Optimization (faithful to official StarIR TPAMI 2026):
     - `1.0 * L1Loss + 0.1 * FFTLoss` (`torch.fft.fft2` unnormalized stacked `[real, imag]` L1),
       always computed in FP32 outside autocast for numerical safety under `bf16`/`fp16` AMP.
     - `AdamW(lr=1e-3 -> 1e-7, betas=(0.9, 0.9), weight_decay=1e-3)` with linear warmup (`500` iters)
       + cosine annealing, official `clip_grad_norm=0.01`, `EMA(0.999)`, and non-finite step guard.
  4. Validation & Final Evaluation:
     - Full-image reflect padding (`pad_mult=32`) with feathered overlap tiling (`tile_size=1024`,
       `tile_overlap=64`, `max_pixels_full=2_200_000`) in FP32/TF32 matching `zeroshot_eval/common.py`.
     - Periodic eval on frozen `meta_info_val_fast200.txt` (both `raw` and `ema`).
     - Final eval on frozen `synthetic/val` (584), `synthetic/test` (583), `real_hazy/val` (47),
       and `real_hazy/test` (47) with per-image CSVs, side-by-side PNGs, and `final_summary.json`.
  5. Logging, Checkpoints, Resume & Cleanup:
     - `train.log`, `run_config.json`, `train/synth_sanity.json`, `train/loss.csv`, `train/val.csv`
       (auto-trimmed monotonically on resume), TensorBoard (`train/tb/`), `train/curves.png`,
       `train/val_samples/`, optional SwanLab online/offline tracking (`swanlab_run_id.txt` + CSV
       backfill on resume).
     - Official-compatible checkpoints (`{"params": state_dict, "network_g": ..., "meta": ...}`),
       rolling atomic `resume/train_resume_latest.pth`, immediate update of `final_weights/StarIR_best.pth`,
       and optional `--cleanup_resume_on_finish` writing `DONE.json`.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import datetime
import importlib.util
import json
import logging
import math
import os
import random
import shutil
import subprocess
import sys
import time
import types
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torch.utils.checkpoint as torch_ckpt

# Ensure both `repos/02_2026_StarIR` and `<DehazeBench>/scripts` are importable
THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

def _load_starir_cls():
    """Load `StarIR` directly from StarIR_arch.py without triggering unused `basicsr.utils` (lmdb) imports."""
    arch_path = THIS_DIR / "basicsr" / "models" / "archs" / "StarIR_arch.py"
    spec = importlib.util.spec_from_file_location("starir_arch_direct", str(arch_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not locate {arch_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.StarIR


StarIR = _load_starir_cls()
from maritime_synth import (
    DEFAULT_020A_PRIORS_JSON,
    DEFAULT_020A_SYNTH_KWARGS,
    OnlineMaritimeHazePairDataset,
    PairedMaritimeEvalDataset,
    UnpairedRealHazyDataset,
)

ARCH_PRESETS: Dict[str, Dict[str, object]] = {
    # Official ITS / OTS / Dense-Haze / NH-HAZE / SateHaze1k config (3.55M params)
    "small": {
        "inp_channels": 3,
        "out_channels": 3,
        "dim": 32,
        "num_blocks": [2, 3, 6],
        "num_refinement_blocks": 4,
        "ffn_expansion_factor": 3,
        "bias": False,
    },
    # Official RESIDE-6K / Haze4k config (8.82M params)
    "base": {
        "inp_channels": 3,
        "out_channels": 3,
        "dim": 48,
        "num_blocks": [3, 3, 7],
        "num_refinement_blocks": 4,
        "ffn_expansion_factor": 3,
        "bias": False,
    },
}

_SSIM_WINDOW_CACHE: Dict[Tuple[int, str, torch.dtype], torch.Tensor] = {}


# ---------------------------------------------------------------------------
# Logging, AMP compat, seeding, and CSV utilities
# ---------------------------------------------------------------------------

def setup_logger(log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("starir_mhv2")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger


def set_seed(seed: int) -> None:
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def make_worker_init_fn(base_seed: int):
    def _init_fn(worker_id: int) -> None:
        cv2.setNumThreads(0)
        cv2.ocl.setUseOpenCL(False)
        # Mix OS entropy so resume/epochs never replay identical crop/resize sequences
        w_seed = (base_seed + worker_id * 10007 + int.from_bytes(os.urandom(4), "little")) % (2**32)
        random.seed(w_seed)
        np.random.seed(w_seed)
        torch.manual_seed(w_seed)

    return _init_fn


def amp_autocast(enabled: bool, dtype: torch.dtype):
    if not enabled:
        return contextlib.nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=True, dtype=dtype)
    return torch.cuda.amp.autocast(enabled=True, dtype=dtype)


def make_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def get_git_sha(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def append_csv(path: Path, row: Dict[str, object], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            w.writeheader()
        w.writerow(row)


def trim_csv_after_step(path: Path, step_col: str, max_step: int, logger: logging.Logger) -> None:
    """Remove trailing CSV rows with step > max_step so resumed runs keep clean monotonic logs."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        if not fieldnames or step_col not in fieldnames:
            return
        rows = list(reader)
    kept = []
    dropped = 0
    for r in rows:
        try:
            sv = int(float(r[step_col]))
        except (TypeError, ValueError):
            kept.append(r)
            continue
        if sv <= max_step:
            kept.append(r)
        else:
            dropped += 1
    if dropped > 0:
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(kept)
        os.replace(tmp, path)
        logger.info(f"[CSV] Trimmed {dropped} row(s) with {step_col}>{max_step} from {path.name}")


def atomic_torch_save(obj: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# SwanLab Tracker (fault-tolerant, resume ID persistence, CSV backfill)
# ---------------------------------------------------------------------------

class SwanLabTracker:
    """Optional fault-tolerant SwanLab experiment logger (supports resume ID + CSV backfill)."""

    def __init__(
        self,
        args: argparse.Namespace,
        out_dir: Path,
        config: Dict[str, object],
        logger: logging.Logger,
    ) -> None:
        self.logger = logger
        self.enabled = bool(getattr(args, "swanlab", False)) and getattr(args, "swanlab_mode", "online") != "disabled"
        self._swanlab = None
        self.run = None
        self.resumed_existing = False
        self.run_id_file = out_dir / "swanlab_run_id.txt"
        self.cloud_url = ""
        self.mode_used = getattr(args, "swanlab_mode", "disabled")
        if not self.enabled:
            return

        try:
            import swanlab
        except ImportError as e:
            logger.warning(f"[SwanLab] Requested --swanlab but package is not installed ({e}); continuing without SwanLab.")
            self.enabled = False
            return

        self._swanlab = swanlab
        exp_name = args.swanlab_name.strip() if getattr(args, "swanlab_name", "").strip() else out_dir.name
        tags = [t.strip() for t in str(getattr(args, "swanlab_tags", "")).split(",") if t.strip()]

        def _build_kwargs(mode: str, allow_resume: bool) -> Dict[str, object]:
            kw: Dict[str, object] = {
                "project": args.swanlab_project,
                "name": exp_name,
                "mode": mode,
                "config": config,
                "log_dir": str(out_dir / "swanlog"),
            }
            if tags:
                kw["tags"] = tags
            if getattr(args, "swanlab_workspace", "").strip():
                kw["workspace"] = args.swanlab_workspace.strip()
            if getattr(args, "swanlab_description", "").strip():
                kw["description"] = args.swanlab_description.strip()
            if allow_resume:
                resume_id = getattr(args, "swanlab_resume_id", "").strip()
                if not resume_id and args.resume != "none" and self.run_id_file.is_file():
                    resume_id = self.run_id_file.read_text(encoding="utf-8").strip()
                if resume_id:
                    kw["resume"] = "must"
                    kw["id"] = resume_id
            return kw

        def _resolve_workspace() -> str:
            ws = getattr(args, "swanlab_workspace", "").strip()
            if ws:
                return ws
            try:
                from swanlab.api import Api
                api_obj = Api()
                for attr in ("username", "default_workspace"):
                    v = getattr(api_obj, attr, "")
                    if isinstance(v, str) and v.strip():
                        return v.strip()
            except Exception:
                pass
            netrc_p = Path.home() / ".swanlab" / ".netrc"
            if netrc_p.is_file():
                try:
                    import netrc
                    nr = netrc.netrc(str(netrc_p))
                    for host in ("api.swanlab.cn", "swanlab.cn"):
                        auth = nr.authenticators(host)
                        if auth and auth[0]:
                            return str(auth[0]).strip()
                except Exception:
                    pass
            return ""

        def _has_local_csv_history() -> bool:
            for rel in ("train/loss.csv", "stage1_base/loss_stage1.csv"):
                lp = out_dir / rel
                if lp.is_file() and lp.stat().st_size > 0:
                    try:
                        lines = [ln for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
                        if len(lines) > 1:
                            return True
                    except Exception:
                        pass
            return False

        def _try_delete_cloud_run(run_id_to_del: str) -> bool:
            ws = _resolve_workspace()
            if not ws or not run_id_to_del:
                return False
            try:
                from swanlab.api import Api
                ok_del = bool(Api().run(f"{ws}/{args.swanlab_project}/{run_id_to_del}").delete(commit=True))
                if ok_del:
                    logger.warning(
                        f"[SwanLab] Deleted unresumable cloud run {ws}/{args.swanlab_project}/{run_id_to_del} "
                        f"so a single clean replacement run can be backfilled from CSV."
                    )
                return ok_del
            except Exception as de:
                logger.warning(f"[SwanLab] Could not delete cloud run {run_id_to_del}: {de}")
                return False

        init_kwargs = _build_kwargs(args.swanlab_mode, allow_resume=True)
        requested_resume_id = str(init_kwargs.get("id", "")).strip() if init_kwargs.get("resume") == "must" else ""
        last_err: Optional[Exception] = None
        max_init_tries = 3 if args.swanlab_mode == "online" else 1
        for attempt_i in range(max_init_tries):
            try:
                self.run = swanlab.init(**init_kwargs)
                self.resumed_existing = bool(requested_resume_id)
                self.mode_used = args.swanlab_mode
                last_err = None
                break
            except Exception as e:
                last_err = e
                err_l = str(e).lower()
                is_missing = any(k in err_l for k in ("does not exist", "404", "not found", "disabled_resource"))
                is_auth = any(k in err_l for k in ("401", "403", "unauthorized", "forbidden", "api key"))
                if is_missing or is_auth or attempt_i + 1 >= max_init_tries:
                    break
                wait_s = 3 * (attempt_i + 1)
                logger.warning(
                    f"[SwanLab] Online init attempt {attempt_i+1}/{max_init_tries} failed ({e}); retrying in {wait_s}s..."
                )
                time.sleep(wait_s)

        if last_err is not None:
            if args.swanlab_mode == "online":
                err_l = str(last_err).lower()
                is_missing = bool(requested_resume_id) and any(
                    k in err_l for k in ("does not exist", "404", "not found", "disabled_resource")
                )
                is_net_or_auth = any(
                    k in err_l
                    for k in ("connection", "timeout", "timed out", "dns", "401", "403", "unauthorized", "forbidden", "netrc", "api key", "max retries")
                )
                allow_fresh_online = False
                if is_missing:
                    logger.warning(
                        f"[SwanLab] Previous run '{requested_resume_id}' no longer exists on cloud ({last_err}); "
                        f"creating a single fresh online run to backfill from CSV."
                    )
                    allow_fresh_online = True
                elif (
                    requested_resume_id
                    and not is_net_or_auth
                    and getattr(args, "swanlab_replace_on_resume_fail", True)
                    and _has_local_csv_history()
                ):
                    logger.warning(
                        f"[SwanLab] resume='must' failed for '{requested_resume_id}' ({last_err}); "
                        f"attempting delete-and-replace so the dashboard keeps only ONE run..."
                    )
                    allow_fresh_online = _try_delete_cloud_run(requested_resume_id)

                if allow_fresh_online:
                    try:
                        self.run = swanlab.init(**_build_kwargs("online", allow_resume=False))
                        self.resumed_existing = False
                        self.mode_used = "online"
                        last_err = None
                    except Exception as e_rep:
                        last_err = e_rep

                if last_err is not None:
                    logger.warning(
                        f"[SwanLab] Online init failed ({last_err}); falling back to mode='offline' "
                        f"(preserving existing swanlab_run_id.txt to avoid duplicate cloud runs; "
                        f"local logs saved under {out_dir / 'swanlog'})."
                    )
                    try:
                        self.run = swanlab.init(**_build_kwargs("offline", allow_resume=False))
                        self.resumed_existing = False
                        self.mode_used = "offline"
                    except Exception as e2:
                        logger.warning(f"[SwanLab] Offline fallback also failed ({e2}); disabling SwanLab.")
                        self.enabled = False
                        return
            else:
                logger.warning(f"[SwanLab] Init failed ({last_err}); disabling SwanLab.")
                self.enabled = False
                return

        rid = (getattr(self.run, "id", "") or requested_resume_id or "").strip()
        if rid and self.mode_used == "online":
            self.run_id_file.write_text(str(rid) + "\n", encoding="utf-8")
        public_info = getattr(self.run, "public", None)
        if public_info is not None:
            cloud_obj = getattr(public_info, "cloud", None)
            if cloud_obj is not None:
                self.cloud_url = getattr(cloud_obj, "experiment_url", "") or ""
        if not self.cloud_url:
            self.cloud_url = str(getattr(self.run, "url", "") or "")
        url_str = f" | url={self.cloud_url}" if self.cloud_url else ""
        logger.info(
            f"[SwanLab] Initialized project={args.swanlab_project} name={exp_name} "
            f"mode={self.mode_used} id={rid} resumed={self.resumed_existing}{url_str}"
        )

    def log(self, data: Dict[str, object], step: Optional[int] = None) -> None:
        if not self.enabled or self._swanlab is None or not data:
            return
        try:
            if step is not None:
                self._swanlab.log(data, step=int(step))
            else:
                self._swanlab.log(data)
        except Exception as e:
            self.logger.warning(f"[SwanLab] log(step={step}) skipped due to error: {e}")

    def log_images(self, key: str, img_paths: List[Path], step: Optional[int] = None, max_items: int = 4) -> None:
        if not self.enabled or self._swanlab is None:
            return
        imgs = []
        for p in img_paths[:max_items]:
            if p.is_file():
                imgs.append(self._swanlab.Image(str(p), caption=p.stem))
        if not imgs:
            return
        payload: Dict[str, object] = {key: imgs if len(imgs) > 1 else imgs[0]}
        self.log(payload, step=step)

    def backfill_csv(self, loss_csv: Path, val_csv: Path, max_step: int) -> None:
        """Replay prior CSV history into a newly created SwanLab run in monotonic step order."""
        if not self.enabled or self.resumed_existing or max_step <= 0:
            return
        by_step: Dict[int, Dict[str, float]] = {}
        if loss_csv.is_file():
            with open(loss_csv, "r", newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    try:
                        s = int(float(r["step"]))
                        if s <= 0 or s > max_step:
                            continue
                        d = by_step.setdefault(s, {})
                        for col, key in (
                            ("loss_total", "train/loss_total"),
                            ("loss_l1", "train/loss_l1"),
                            ("loss_fft", "train/loss_fft"),
                            ("grad_norm", "train/grad_norm"),
                            ("lr", "train/lr"),
                            ("sec_per_iter", "train/sec_per_iter"),
                            ("data_sec", "train/data_sec"),
                            ("vram_gb", "train/vram_gb"),
                        ):
                            if r.get(col) not in (None, ""):
                                d[key] = float(r[col])
                    except (KeyError, TypeError, ValueError):
                        continue
        if val_csv.is_file():
            with open(val_csv, "r", newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    try:
                        s = int(float(r["step"]))
                        if s <= 0 or s > max_step:
                            continue
                        d = by_step.setdefault(s, {})
                        for col, key in (
                            ("psnr_raw", "val/psnr_raw"),
                            ("ssim_raw", "val/ssim_raw"),
                            ("psnr_ema", "val/psnr_ema"),
                            ("ssim_ema", "val/ssim_ema"),
                            ("best_psnr", "val/best_psnr"),
                            ("best_ssim", "val/best_ssim"),
                        ):
                            if r.get(col) not in (None, ""):
                                d[key] = float(r[col])
                    except (KeyError, TypeError, ValueError):
                        continue
        if not by_step:
            return
        steps_sorted = sorted(by_step.keys())
        for s in steps_sorted:
            self.log(by_step[s], step=s)
        self.logger.info(
            f"[SwanLab] Backfilled {len(steps_sorted)} historical step(s) "
            f"({steps_sorted[0]}..{steps_sorted[-1]}) from CSV."
        )

    def finish(self, state: str = "success", error: Optional[str] = None) -> None:
        if not self.enabled or self._swanlab is None:
            return
        try:
            if state == "crashed" and error:
                self._swanlab.finish(state="crashed", error=error[:500])
            else:
                self._swanlab.finish(state=state)
        except Exception as e:
            self.logger.warning(f"[SwanLab] finish() warning: {e}")


# ---------------------------------------------------------------------------
# Model helpers, losses, metrics, plotting, and visualization
# ---------------------------------------------------------------------------

def build_network_cfg(args: argparse.Namespace) -> Dict[str, object]:
    cfg = copy.deepcopy(ARCH_PRESETS[args.arch_preset])
    if args.dim is not None and args.dim > 0:
        cfg["dim"] = int(args.dim)
    if args.num_blocks:
        parts = [int(x.strip()) for x in args.num_blocks.split(",") if x.strip()]
        if len(parts) != 3:
            raise ValueError(f"--num_blocks must have 3 comma-separated integers, got {args.num_blocks!r}")
        cfg["num_blocks"] = parts
    if args.num_refinement_blocks is not None and args.num_refinement_blocks > 0:
        cfg["num_refinement_blocks"] = int(args.num_refinement_blocks)
    if args.ffn_expansion_factor is not None and args.ffn_expansion_factor > 0:
        cfg["ffn_expansion_factor"] = args.ffn_expansion_factor
    return cfg


def enable_starir_grad_checkpointing(model: StarIR) -> None:
    """Enable per-StarBlock activation checkpointing without altering state_dict keys."""

    def _ckpt_seq_forward(self: nn.Sequential, x: torch.Tensor) -> torch.Tensor:
        for mod in self:
            if self.training and torch.is_grad_enabled() and x.requires_grad:
                x = torch_ckpt.checkpoint(mod, x, use_reentrant=False)
            else:
                x = mod(x)
        return x

    stage_names = (
        "encoder_level1",
        "encoder_level2",
        "encoder_level3",
        "decoder_level3",
        "decoder_level2",
        "decoder_level1",
        "refinement",
    )
    for name in stage_names:
        seq = getattr(model, name, None)
        if isinstance(seq, nn.Sequential):
            seq.forward = types.MethodType(_ckpt_seq_forward, seq)  # type: ignore[method-assign]


def fft_l1_loss_fp32(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Exact official StarIR `FFTLoss` (basicsr/models/losses/losses.py), cast to FP32 for AMP safety."""
    pred_f = pred.float()
    target_f = target.float()
    pred_fft = torch.fft.fft2(pred_f, dim=(-2, -1))
    pred_fft = torch.stack([pred_fft.real, pred_fft.imag], dim=-1)
    target_fft = torch.fft.fft2(target_f, dim=(-2, -1))
    target_fft = torch.stack([target_fft.real, target_fft.imag], dim=-1)
    return F.l1_loss(pred_fft, target_fft, reduction="mean")


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        msd = model.state_dict()
        for k, v in ema_model.state_dict().items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(decay).add_(src.to(v.dtype), alpha=1.0 - decay)
            else:
                v.copy_(src)


def get_warmup_cosine_lr(step: int, total_steps: int, warmup_steps: int, start_lr: float, end_lr: float) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return start_lr * float(step) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return end_lr + 0.5 * (start_lr - end_lr) * (1.0 + math.cos(math.pi * progress))


def calc_psnr_rgb(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """Strict RGB PSNR on float32 tensors in [0, 1] (crop_border=0)."""
    diff = pred.float().clamp(0.0, 1.0) - gt.float().clamp(0.0, 1.0)
    mse = float(torch.mean(diff * diff).item())
    if mse <= 1e-12:
        return 100.0
    return 10.0 * math.log10(1.0 / mse)


def _get_ssim_window(channel: int, device: torch.device, dtype: torch.dtype, window_size: int = 11) -> torch.Tensor:
    key = (channel, str(device), dtype)
    win = _SSIM_WINDOW_CACHE.get(key)
    if win is None:
        coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
        g = torch.exp(-(coords * coords) / (2.0 * 1.5 * 1.5))
        g = g / g.sum()
        w2d = (g[:, None] @ g[None, :]).unsqueeze(0).unsqueeze(0)
        win = w2d.expand(channel, 1, window_size, window_size).contiguous().to(device=device, dtype=dtype)
        _SSIM_WINDOW_CACHE[key] = win
    return win


def calc_ssim_rgb(pred: torch.Tensor, gt: torch.Tensor, window_size: int = 11) -> float:
    """GPU Gaussian RGB SSIM (window=11, sigma=1.5), matching 01_2026_BiLaLoRA validation metric."""
    img1 = pred.float().clamp(0.0, 1.0)
    img2 = gt.float().clamp(0.0, 1.0)
    channel = img1.shape[1]
    win = _get_ssim_window(channel, img1.device, img1.dtype, window_size=window_size)
    pad = window_size // 2
    mu1 = F.conv2d(img1, win, padding=pad, groups=channel)
    mu2 = F.conv2d(img2, win, padding=pad, groups=channel)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.conv2d(img1 * img1, win, padding=pad, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, win, padding=pad, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, win, padding=pad, groups=channel) - mu1_mu2
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return float(ssim_map.mean().item())


def calc_upper_sky_b_minus_r(img_rgb_01: torch.Tensor) -> float:
    """Diagnostic mean(B - R) in top 25% strip to monitor blue-sky color shift."""
    img = img_rgb_01[0] if img_rgb_01.ndim == 4 else img_rgb_01
    h_top = max(1, img.shape[1] // 4)
    top = img[:, :h_top, :].float().clamp(0.0, 1.0)
    return float((top[2].mean() - top[0].mean()).item())


@torch.no_grad()
def forward_padded_or_tiled(
    model: nn.Module,
    x: torch.Tensor,
    pad_mult: int = 32,
    max_pixels_full: int = 2_200_000,
    tile_size: int = 1024,
    tile_overlap: int = 64,
) -> torch.Tensor:
    """StarIR inference with reflect padding (mult of 32) and feathered overlap tiling for huge images.

    Parameters match `scripts/zeroshot_eval/common.py` for `02_2026_StarIR`.
    """
    b, _, h, w = x.shape
    if h * w <= max_pixels_full:
        ph = (pad_mult - h % pad_mult) % pad_mult
        pw = (pad_mult - w % pad_mult) % pad_mult
        xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
        out = model(xp)
        if isinstance(out, (tuple, list)):
            out = out[-1]
        return out[:, :, :h, :w].float().clamp(0.0, 1.0)

    ts = (tile_size // pad_mult) * pad_mult
    ov = min(tile_overlap, ts // 4)
    stride = ts - ov
    acc = torch.zeros((b, 3, h, w), device=x.device, dtype=torch.float32)
    w_acc = torch.zeros((1, 1, h, w), device=x.device, dtype=torch.float32)

    ys = list(range(0, max(1, h - ts + 1), stride))
    if ys[-1] + ts < h:
        ys.append(max(0, h - ts))
    xs = list(range(0, max(1, w - ts + 1), stride))
    if xs[-1] + ts < w:
        xs.append(max(0, w - ts))

    for y0 in ys:
        y1 = min(h, y0 + ts)
        for x0 in xs:
            x1 = min(w, x0 + ts)
            patch = x[:, :, y0:y1, x0:x1]
            ph_t, pw_t = patch.shape[2], patch.shape[3]
            pad_h = (pad_mult - ph_t % pad_mult) % pad_mult
            pad_w = (pad_mult - pw_t % pad_mult) % pad_mult
            pp = F.pad(patch, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h or pad_w) else patch
            po = model(pp)
            if isinstance(po, (tuple, list)):
                po = po[-1]
            po = po[:, :, :ph_t, :pw_t].float()
            wy = torch.ones(ph_t, device=x.device)
            wx = torch.ones(pw_t, device=x.device)
            if y0 > 0 and ov > 0:
                wy[:ov] = torch.linspace(0.0, 1.0, ov, device=x.device)
            if y1 < h and ov > 0:
                wy[-ov:] = torch.linspace(1.0, 0.0, ov, device=x.device)
            if x0 > 0 and ov > 0:
                wx[:ov] = torch.linspace(0.0, 1.0, ov, device=x.device)
            if x1 < w and ov > 0:
                wx[-ov:] = torch.linspace(1.0, 0.0, ov, device=x.device)
            win = (wy[:, None] * wx[None, :]).view(1, 1, ph_t, pw_t).clamp_min(1e-3)
            acc[:, :, y0:y1, x0:x1] += po * win
            w_acc[:, :, y0:y1, x0:x1] += win

    return (acc / w_acc).clamp(0.0, 1.0)


def save_side_by_side(
    raw_lq_01: torch.Tensor,
    pred_01: torch.Tensor,
    out_path: Path,
    gt_01: Optional[torch.Tensor] = None,
    max_width: int = 1920,
) -> None:
    p_lq = raw_lq_01[0] if raw_lq_01.ndim == 4 else raw_lq_01
    p_pr = pred_01[0] if pred_01.ndim == 4 else pred_01
    panels = [p_lq, p_pr]
    if gt_01 is not None:
        panels.append(gt_01[0] if gt_01.ndim == 4 else gt_01)
    cat = torch.cat([p.float().clamp(0.0, 1.0).cpu() for p in panels], dim=2)
    rgb = (cat.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    h, w = rgb.shape[:2]
    if w > max_width:
        nh = max(1, int(round(h * max_width / float(w))))
        rgb = cv2.resize(rgb, (max_width, nh), interpolation=cv2.INTER_AREA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def plot_curves(loss_csv: Path, val_csv: Path, out_png: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.2))
        if loss_csv.exists():
            steps, l_tot, l_l1, l_fft = [], [], [], []
            with open(loss_csv, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    steps.append(int(row["step"]))
                    l_tot.append(float(row["loss_total"]))
                    l_l1.append(float(row["loss_l1"]))
                    l_fft.append(float(row["loss_fft"]))
            if steps:
                axes[0].plot(steps, l_l1, linewidth=1.3, color="#1f77b4", label="L1")
                axes[0].plot(steps, l_tot, linewidth=1.0, color="#ff7f0e", alpha=0.8, label="Total (L1+0.1*FFT)")
                axes[0].set_title("StarIR Training Loss (L1 & Total)")
                axes[0].set_xlabel("Iteration")
                axes[0].set_ylabel("Loss")
                axes[0].legend()
                axes[0].grid(True, alpha=0.3)

                axes[1].plot(steps, l_fft, linewidth=1.2, color="#9467bd", label="FFT L1 (unweighted)")
                axes[1].set_title("StarIR Training FFT Loss")
                axes[1].set_xlabel("Iteration")
                axes[1].set_ylabel("FFT L1")
                axes[1].legend()
                axes[1].grid(True, alpha=0.3)

        if val_csv.exists():
            steps, psnrs, psnrs_ema = [], [], []
            with open(val_csv, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    steps.append(int(row["step"]))
                    psnrs.append(float(row["psnr_raw"]))
                    psnrs_ema.append(float(row["psnr_ema"]))
            if steps:
                axes[2].plot(steps, psnrs, "o--", label="Raw", alpha=0.75)
                axes[2].plot(steps, psnrs_ema, "s-", label="EMA (0.999)", linewidth=2)
                axes[2].set_title("MaritimeHazeV2 val_fast200 PSNR (dB)")
                axes[2].set_xlabel("Iteration")
                axes[2].set_ylabel("PSNR (dB)")
                axes[2].legend()
                axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        fig.savefig(out_png, dpi=140)
        plt.close(fig)
    except Exception:
        pass


def save_checkpoint_starir(
    state_dict: Dict[str, torch.Tensor],
    network_g: Dict[str, object],
    meta: Dict[str, object],
    path: Path,
) -> None:
    """Save official StarIR-compatible checkpoint (`ck['params']`) with full metadata."""
    clean_sd = OrderedDict((k.replace("module.", ""), v.detach().cpu()) for k, v in state_dict.items())
    atomic_torch_save({"params": clean_sd, "network_g": network_g, "meta": meta}, path)


# ---------------------------------------------------------------------------
# Online synthesis verification
# ---------------------------------------------------------------------------

def run_online_synth_sanity(
    train_ds: OnlineMaritimeHazePairDataset,
    train_dir: Path,
    logger: logging.Logger,
    sw: Optional[SwanLabTracker] = None,
    n_check: int = 16,
    n_save: int = 8,
) -> Dict[str, object]:
    """Verify live M6_maritime_wide_online synthesis on startup and save visual LQ|GT strips."""
    sanity_dir = train_dir / "synth_sanity"
    sanity_json = train_dir / "synth_sanity.json"
    if sanity_json.is_file() and sanity_dir.is_dir() and any(sanity_dir.glob("*.png")):
        try:
            cached = json.loads(sanity_json.read_text(encoding="utf-8"))
            logger.info(
                f"[SynthSanity] Reusing existing audit: repeat_idx0_diff={cached.get('repeat_idx0_diff')}, "
                f"mean_dl1={cached.get('mean_abs_diff')}, airlight_bank={cached.get('airlight_bank_size')}"
            )
            return cached
        except Exception:
            pass

    sanity_dir.mkdir(parents=True, exist_ok=True)
    bank_n = 0 if train_ds.synthesizer.airlight_bank is None else len(train_ds.synthesizer.airlight_bank)

    # Confirm two fresh calls on index 0 produce distinct online haze realizations
    # (temporarily hold crop deterministic? Even without, full-frame synth uses OS entropy; compare raw synth!)
    _, gt_p0, dep_p0 = train_ds.items[0]
    gt0 = cv2.cvtColor(cv2.imread(gt_p0, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    dep0_raw = cv2.imread(dep_p0, cv2.IMREAD_UNCHANGED)
    if dep0_raw.ndim == 3:
        dep0_raw = dep0_raw[:, :, 0]
    dep0 = dep0_raw.astype(np.float32) / (65535.0 if dep0_raw.dtype == np.uint16 else 255.0)
    if dep0.shape[:2] != gt0.shape[:2]:
        dep0 = cv2.resize(dep0, (gt0.shape[1], gt0.shape[0]), interpolation=cv2.INTER_LINEAR)
    # Resize small for fast double-call check
    h0, w0 = gt0.shape[:2]
    scale0 = min(1.0, 512.0 / float(max(h0, w0)))
    if scale0 < 1.0:
        nh0, nw0 = max(64, int(round(h0 * scale0))), max(64, int(round(w0 * scale0)))
        gt0_s = cv2.resize(gt0, (nw0, nh0), interpolation=cv2.INTER_AREA)
        dep0_s = cv2.resize(dep0, (nw0, nh0), interpolation=cv2.INTER_LINEAR)
    else:
        gt0_s, dep0_s = gt0, dep0
    repeat_diff = 0.0
    meta_a, meta_b = {}, {}
    for _ in range(5):
        lq_a, meta_a = train_ds.synthesizer.synthesize(
            gt0_s, dep0_s, method=train_ds.synth_method, seed=None, defer_jpeg=False, custom_cfg=train_ds.synth_kwargs
        )
        lq_b, meta_b = train_ds.synthesizer.synthesize(
            gt0_s, dep0_s, method=train_ds.synth_method, seed=None, defer_jpeg=False, custom_cfg=train_ds.synth_kwargs
        )
        repeat_diff = float(np.mean(np.abs(lq_a.astype(np.float32) - lq_b.astype(np.float32))) / 255.0)
        if repeat_diff > 1e-6:
            break

    dl1s: List[float] = []
    lq_ranges: List[Tuple[float, float]] = []
    step_stride = max(1, train_ds.num_unique // max(1, n_check))
    saved_paths: List[Path] = []
    for i in range(min(n_check, train_ds.num_unique)):
        idx = (i * step_stride) % train_ds.num_unique
        t_lq, t_gt = train_ds[idx]
        if i == 0:
            assert t_lq.shape == t_gt.shape and t_lq.ndim == 3 and t_lq.shape[0] == 3, f"Bad tensor shape {t_lq.shape}"
        dl1 = float((t_lq - t_gt).abs().mean().item())
        dl1s.append(dl1)
        lq_ranges.append((float(t_lq.min().item()), float(t_lq.max().item())))
        if i < n_save:
            out_p = sanity_dir / f"synth_{i:02d}_dl1_{dl1:.3f}.png"
            save_side_by_side(t_lq, t_gt, out_p, max_width=1280)
            saved_paths.append(out_p)

    arr = np.array(dl1s, dtype=np.float64)
    stats: Dict[str, object] = {
        "synth_method": train_ds.synth_method,
        "synth_kwargs": train_ds.synth_kwargs,
        "num_unique_gt_depth": train_ds.num_unique,
        "enlarge_ratio": train_ds.enlarge_ratio,
        "airlight_bank_size": bank_n,
        "crop_size": train_ds.crop_size,
        "resize_short_side_range": list(train_ds.resize_short_side_range) if train_ds.resize_short_side_range else None,
        "max_synth_long_side": train_ds.max_synth_long_side,
        "input_norm": "none (RGB [0,1])",
        "n_checked": len(dl1s),
        "mean_abs_diff": round(float(arr.mean()), 5),
        "p50_abs_diff": round(float(np.median(arr)), 5),
        "min_abs_diff": round(float(arr.min()), 5),
        "max_abs_diff": round(float(arr.max()), 5),
        "near_identity_frac": round(float(np.mean(arr < 1e-3)), 4),
        "lq_min": round(min(r[0] for r in lq_ranges), 5),
        "lq_max": round(max(r[1] for r in lq_ranges), 5),
        "repeat_idx0_diff": round(repeat_diff, 5),
        "sample_meta_keys": sorted(list(meta_a.keys())) if isinstance(meta_a, dict) else [],
        "sample_regime_a": meta_a.get("regime") if isinstance(meta_a, dict) else None,
        "sample_regime_b": meta_b.get("regime") if isinstance(meta_b, dict) else None,
    }
    sanity_json.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        f"[SynthSanity] OK | method={train_ds.synth_method} | pairs={train_ds.num_unique} | "
        f"airlight_bank={bank_n} | repeat_idx0_diff={repeat_diff:.4f} | "
        f"dL1 mean={stats['mean_abs_diff']:.4f} [min={stats['min_abs_diff']:.4f}, "
        f"p50={stats['p50_abs_diff']:.4f}, max={stats['max_abs_diff']:.4f}] | "
        f"range=[{stats['lq_min']:.3f}, {stats['lq_max']:.3f}] | saved={len(saved_paths)} PNGs"
    )
    if repeat_diff <= 1e-6:
        raise RuntimeError(
            f"Online synthesis sanity failed: two unseeded synthesize() calls produced identical output (diff={repeat_diff})!"
        )
    if bank_n <= 0:
        raise RuntimeError("Online synthesis sanity failed: real_haze_priors airlight_bank is empty!")
    if sw is not None and saved_paths:
        sw.log_images("train/synth_sanity", saved_paths, step=0, max_items=4)
    return stats


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_paired(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    per_image_csv: Optional[Path] = None,
    sample_dir: Optional[Path] = None,
    max_samples_save: int = 8,
    max_pixels_full: int = 2_200_000,
    tile_size: int = 1024,
    tile_overlap: int = 64,
) -> Tuple[float, float]:
    model.eval()
    psnrs: List[float] = []
    ssims: List[float] = []
    rows: List[Dict[str, object]] = []

    for idx, (x, y, rels) in enumerate(loader):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        pred = forward_padded_or_tiled(
            model,
            x,
            pad_mult=32,
            max_pixels_full=max_pixels_full,
            tile_size=tile_size,
            tile_overlap=tile_overlap,
        )
        p_val = calc_psnr_rgb(pred, y)
        s_val = calc_ssim_rgb(pred, y)
        psnrs.append(p_val)
        ssims.append(s_val)
        name = rels[0] if isinstance(rels, (list, tuple)) else str(rels)
        rows.append({"image": name, "psnr": round(p_val, 4), "ssim": round(s_val, 5)})
        if sample_dir is not None and idx < max_samples_save:
            stem = Path(name).stem
            save_side_by_side(x, pred, sample_dir / f"{idx:02d}_{stem}.png", gt_01=y)

    if per_image_csv is not None and rows:
        per_image_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(per_image_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["image", "psnr", "ssim"])
            w.writeheader()
            w.writerows(rows)

    return float(np.mean(psnrs)), float(np.mean(ssims))


@torch.no_grad()
def evaluate_real_hazy(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    per_image_csv: Optional[Path] = None,
    sample_dir: Optional[Path] = None,
    max_samples_save: int = 10,
    use_pyiqa: bool = False,
    max_pixels_full: int = 2_200_000,
    tile_size: int = 1024,
    tile_overlap: int = 64,
) -> Dict[str, float]:
    model.eval()
    iqa_metrics = {}
    if use_pyiqa:
        try:
            import pyiqa

            for m_name in ("musiq", "niqe", "clipiqa"):
                try:
                    iqa_metrics[m_name] = pyiqa.create_metric(m_name, device=device)
                except Exception:
                    pass
        except ImportError:
            pass

    rows: List[Dict[str, object]] = []
    agg: Dict[str, List[float]] = {
        "mean_dl1": [],
        "delta_sky_br": [],
        "sky_br_out": [],
        "sky_br_in": [],
    }
    for k in iqa_metrics:
        agg[k] = []

    for idx, (x_norm, x_raw, rels) in enumerate(loader):
        x_in = x_norm.to(device, non_blocking=True)
        x_raw = x_raw.to(device, non_blocking=True)
        pred = forward_padded_or_tiled(
            model,
            x_in,
            pad_mult=32,
            max_pixels_full=max_pixels_full,
            tile_size=tile_size,
            tile_overlap=tile_overlap,
        )
        dl1 = float((pred - x_raw).abs().mean().item())
        br_in = calc_upper_sky_b_minus_r(x_raw)
        br_out = calc_upper_sky_b_minus_r(pred)
        dbr = br_out - br_in

        name = rels[0] if isinstance(rels, (list, tuple)) else str(rels)
        row: Dict[str, object] = {
            "image": name,
            "mean_dl1": round(dl1, 5),
            "sky_br_in": round(br_in, 5),
            "sky_br_out": round(br_out, 5),
            "delta_sky_br": round(dbr, 5),
        }
        agg["mean_dl1"].append(dl1)
        agg["sky_br_in"].append(br_in)
        agg["sky_br_out"].append(br_out)
        agg["delta_sky_br"].append(dbr)

        for k, fn in iqa_metrics.items():
            try:
                val = float(fn(pred).item())
                row[k] = round(val, 4)
                agg[k].append(val)
            except Exception:
                row[k] = ""

        rows.append(row)
        if sample_dir is not None and idx < max_samples_save:
            safe_name = name.replace("/", "__")
            save_side_by_side(x_raw, pred, sample_dir / f"{idx:02d}_{Path(safe_name).stem}.png")

    if per_image_csv is not None and rows:
        per_image_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(per_image_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    return {k: round(float(np.mean(v)), 5) for k, v in agg.items() if v}


# ---------------------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------------------

def run_train(
    args: argparse.Namespace,
    network_g: Dict[str, object],
    out_dir: Path,
    device: torch.device,
    logger: logging.Logger,
    sw: Optional[SwanLabTracker] = None,
) -> Tuple[Path, Path]:
    if args.crop_size % 32 != 0:
        raise ValueError(f"StarIR requires crop_size to be a multiple of 32, got {args.crop_size}")

    train_dir = out_dir / "train"
    ckpt_dir = train_dir / "weights"
    resume_dir = out_dir / "resume"
    sample_dir = train_dir / "val_samples"
    final_weights_dir = out_dir / "final_weights"
    for d in (train_dir, ckpt_dir, resume_dir, sample_dir, final_weights_dir):
        d.mkdir(parents=True, exist_ok=True)

    loss_csv = train_dir / "loss.csv"
    val_csv = train_dir / "val.csv"
    resume_path = resume_dir / "train_resume_latest.pth"
    best_raw_path = ckpt_dir / "starir_best_raw.pth"
    best_ema_path = ckpt_dir / "starir_best_ema.pth"
    final_best_path = final_weights_dir / "StarIR_best.pth"
    final_last_path = final_weights_dir / "StarIR_final.pth"

    data_root = Path(args.data_root)
    priors_path = Path(args.priors_json)
    if not priors_path.is_file():
        raise FileNotFoundError(f"Missing real_haze_priors.json at {priors_path}")

    synth_kwargs = dict(DEFAULT_020A_SYNTH_KWARGS)
    train_ds = OnlineMaritimeHazePairDataset(
        dataroot_gt=str(data_root / "synthetic" / "train" / "gt"),
        dataroot_depth=str(data_root / "synthetic" / "train" / "depth"),
        meta_info_file=str(data_root / "synthetic" / "meta_info_train.txt"),
        priors_json=str(priors_path),
        synth_method="M6_maritime_wide_online",
        synth_kwargs=synth_kwargs,
        resize_short_side_range=(args.resize_short_min, args.resize_short_max),
        max_synth_long_side=args.max_synth_long_side,
        crop_size=args.crop_size,
        use_hflip=True,
        use_rot=False,
        input_norm="none",
        enlarge_ratio=10,
    )

    if not args.skip_synth_sanity:
        run_online_synth_sanity(train_ds, train_dir, logger, sw=sw, n_check=16, n_save=8)

    val_meta = data_root / "synthetic" / args.val_meta
    val_ds = PairedMaritimeEvalDataset(
        dataroot_lq=str(data_root / "synthetic" / "val" / "lq"),
        dataroot_gt=str(data_root / "synthetic" / "val" / "gt"),
        meta_info_file=str(val_meta) if val_meta.exists() else None,
        input_norm="none",
        max_samples=args.val_max_samples,
    )

    loader_train = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=2 if args.num_workers > 0 else None,
        worker_init_fn=make_worker_init_fn(args.seed),
    )
    loader_val = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=min(4, args.num_workers),
        pin_memory=(device.type == "cuda"),
    )

    model = StarIR(**network_g).to(device)
    if args.init_ckpt:
        ck_init = torch.load(args.init_ckpt, map_location="cpu")
        sd_init = ck_init["params"] if (isinstance(ck_init, dict) and "params" in ck_init) else ck_init
        sd_init = OrderedDict((k.replace("module.", ""), v) for k, v in sd_init.items())
        model.load_state_dict(sd_init, strict=True)
        logger.info(f"[Train] Initialized StarIR from {args.init_ckpt}")

    ema_model = copy.deepcopy(model).to(device).eval()
    for p in ema_model.parameters():
        p.requires_grad = False

    if args.grad_checkpoint:
        enable_starir_grad_checkpointing(model)
        logger.info("[Train] Enabled non-invasive per-StarBlock activation checkpointing.")

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(
        f"[Train] StarIR({args.arch_preset}) params={n_params:,} ({n_params/1e6:.2f}M) | "
        f"network_g={network_g} | train_unique={train_ds.num_unique} | val={len(val_ds)}"
    )
    logger.info(
        f"[Train] Hyperparams: iters={args.total_iters}, bs={args.batch_size}x{args.grad_accum} "
        f"(eff={args.batch_size * args.grad_accum}), crop={args.crop_size}, "
        f"resize_short=[{args.resize_short_min},{args.resize_short_max}], "
        f"AdamW lr={args.lr}->{args.end_lr} (warmup={args.warmup_iters}, betas=({args.beta1},{args.beta2}), "
        f"wd={args.weight_decay}), loss={args.w_l1}*L1+{args.w_fft}*FFT, "
        f"grad_clip={args.grad_clip}, ema={args.ema_decay}, amp={args.amp_dtype}, "
        f"grad_ckpt={args.grad_checkpoint}"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        weight_decay=args.weight_decay,
    )
    use_amp = args.amp_dtype in ("bf16", "fp16") and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    scaler = make_grad_scaler(enabled=(args.amp_dtype == "fp16" and device.type == "cuda"))

    start_step = 0
    best_psnr = -1.0
    best_ssim = -1.0
    best_source = "ema"

    if args.resume != "none":
        rp = resume_path if args.resume == "auto" else Path(args.resume)
        if rp.exists():
            ck = torch.load(rp, map_location=device)
            model.load_state_dict(ck["model"], strict=True)
            ema_model.load_state_dict(ck["ema_model"], strict=True)
            optimizer.load_state_dict(ck["optimizer"])
            if "scaler" in ck and ck["scaler"] and scaler.is_enabled():
                scaler.load_state_dict(ck["scaler"])
            start_step = int(ck["step"])
            best_psnr = float(ck.get("best_psnr", -1.0))
            best_ssim = float(ck.get("best_ssim", -1.0))
            best_source = str(ck.get("best_source", "ema"))
            logger.info(
                f"[Train] Resumed from {rp} at step {start_step}/{args.total_iters} "
                f"(best_psnr={best_psnr:.4f}, best_ssim={best_ssim:.4f}, src={best_source})"
            )
            trim_csv_after_step(loss_csv, "step", start_step, logger)
            trim_csv_after_step(val_csv, "step", start_step, logger)
            if sw is not None and getattr(args, "swanlab_backfill_csv", True):
                sw.backfill_csv(loss_csv, val_csv, start_step)

    if start_step >= args.total_iters:
        logger.info("[Train] Already completed target iterations; skipping training loop.")
        if not final_best_path.exists() and best_ema_path.exists():
            shutil.copy2(best_ema_path, final_best_path)
        if not final_last_path.exists():
            save_checkpoint_starir(
                ema_model.state_dict(),
                network_g,
                {"step": start_step, "source": "ema", "arch_preset": args.arch_preset},
                final_last_path,
            )
        return final_best_path, final_last_path

    tb_writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter

        tb_writer = SummaryWriter(log_dir=str(train_dir / "tb"))
    except Exception:
        pass

    loss_fields = [
        "step",
        "loss_total",
        "loss_l1",
        "loss_fft",
        "grad_norm",
        "lr",
        "sec_per_iter",
        "data_sec",
        "vram_gb",
    ]
    val_fields = [
        "step",
        "psnr_raw",
        "ssim_raw",
        "psnr_ema",
        "ssim_ema",
        "best_psnr",
        "best_ssim",
        "best_source",
    ]

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    train_iter = iter(loader_train)
    t_window = time.perf_counter()
    data_time_sum = 0.0
    tot_sum = 0.0
    l1_sum = 0.0
    fft_sum = 0.0
    gn_sum = 0.0
    count_sum = 0
    consec_nonfinite = 0

    for step in range(start_step + 1, args.total_iters + 1):
        model.train()
        lr = get_warmup_cosine_lr(step, args.total_iters, args.warmup_iters, args.lr, args.end_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_tot = 0.0
        step_l1 = 0.0
        step_fft = 0.0
        bad_step = False

        for _ in range(args.grad_accum):
            td0 = time.perf_counter()
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(loader_train)
                x, y = next(train_iter)
            data_time_sum += time.perf_counter() - td0

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with amp_autocast(enabled=use_amp, dtype=amp_dtype):
                pred = model(x)
            # Compute L1 and FFT losses strictly in FP32 outside autocast
            l1_val = F.l1_loss(pred.float(), y.float(), reduction="mean")
            fft_val = fft_l1_loss_fp32(pred, y) if args.w_fft > 0 else torch.zeros((), device=device)
            loss = (args.w_l1 * l1_val + args.w_fft * fft_val) / float(args.grad_accum)

            if not torch.isfinite(loss):
                bad_step = True
                break

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            step_tot += float(loss.item())
            step_l1 += float(l1_val.item()) / float(args.grad_accum)
            step_fft += float(fft_val.item()) / float(args.grad_accum)

        if bad_step:
            consec_nonfinite += 1
            optimizer.zero_grad(set_to_none=True)
            logger.warning(f"[Train] Step {step}: non-finite loss detected (streak={consec_nonfinite}/10); skipping.")
            if consec_nonfinite >= 10:
                raise RuntimeError("Aborting after 10 consecutive non-finite loss steps!")
            continue

        if scaler.is_enabled():
            scaler.unscale_(optimizer)

        if args.grad_clip > 0:
            gn_t = nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            grad_norm = float(gn_t.item()) if torch.is_tensor(gn_t) else float(gn_t)
        else:
            grad_norm = 0.0

        if not math.isfinite(grad_norm):
            consec_nonfinite += 1
            logger.warning(
                f"[Train] Step {step}: non-finite grad_norm={grad_norm} (streak={consec_nonfinite}/10); skipping."
            )
            if scaler.is_enabled():
                scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if consec_nonfinite >= 10:
                raise RuntimeError("Aborting after 10 consecutive non-finite gradient steps!")
            continue

        consec_nonfinite = 0
        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        update_ema(ema_model, model, args.ema_decay)

        tot_sum += step_tot
        l1_sum += step_l1
        fft_sum += step_fft
        gn_sum += grad_norm
        count_sum += 1

        if step % args.log_freq == 0 or step == 1 or step == args.total_iters:
            dt = time.perf_counter() - t_window
            sec_per_step = dt / max(1, count_sum)
            data_per_step = data_time_sum / max(1, count_sum)
            avg_tot = tot_sum / max(1, count_sum)
            avg_l1 = l1_sum / max(1, count_sum)
            avg_fft = fft_sum / max(1, count_sum)
            avg_gn = gn_sum / max(1, count_sum)
            eta_h = (args.total_iters - step) * sec_per_step / 3600.0
            mem_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            logger.info(
                f"[Train] step {step:>6d}/{args.total_iters} | tot={avg_tot:.5f} "
                f"(l1={avg_l1:.5f}, fft={avg_fft:.4f}) | gn={avg_gn:.3f} | lr={lr:.3e} | "
                f"s/it={sec_per_step:.3f} (data={data_per_step:.3f}) | vram={mem_gb:.2f}GB | eta={eta_h:.2f}h"
            )
            append_csv(
                loss_csv,
                {
                    "step": step,
                    "loss_total": round(avg_tot, 6),
                    "loss_l1": round(avg_l1, 6),
                    "loss_fft": round(avg_fft, 6),
                    "grad_norm": round(avg_gn, 4),
                    "lr": f"{lr:.6e}",
                    "sec_per_iter": round(sec_per_step, 4),
                    "data_sec": round(data_per_step, 4),
                    "vram_gb": round(mem_gb, 2),
                },
                loss_fields,
            )
            if tb_writer is not None:
                tb_writer.add_scalar("train/loss_total", avg_tot, step)
                tb_writer.add_scalar("train/loss_l1", avg_l1, step)
                tb_writer.add_scalar("train/loss_fft", avg_fft, step)
                tb_writer.add_scalar("train/grad_norm", avg_gn, step)
                tb_writer.add_scalar("train/lr", lr, step)
            if sw is not None:
                sw.log(
                    {
                        "train/loss_total": avg_tot,
                        "train/loss_l1": avg_l1,
                        "train/loss_fft": avg_fft,
                        "train/grad_norm": avg_gn,
                        "train/lr": lr,
                        "train/sec_per_iter": sec_per_step,
                        "train/data_sec": data_per_step,
                        "train/vram_gb": mem_gb,
                    },
                    step=step,
                )
            t_window = time.perf_counter()
            data_time_sum = 0.0
            tot_sum = 0.0
            l1_sum = 0.0
            fft_sum = 0.0
            gn_sum = 0.0
            count_sum = 0

        if step % args.save_freq == 0 and step % args.val_freq != 0:
            atomic_torch_save(
                {
                    "step": step,
                    "network_g": network_g,
                    "arch_preset": args.arch_preset,
                    "model": model.state_dict(),
                    "ema_model": ema_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict() if scaler.is_enabled() else {},
                    "best_psnr": best_psnr,
                    "best_ssim": best_ssim,
                    "best_source": best_source,
                },
                resume_path,
            )
            logger.info(f"[Train] Saved rolling resume checkpoint @ step {step}")

        if step % args.val_freq == 0 or step == args.total_iters:
            tv0 = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            psnr_raw, ssim_raw = evaluate_paired(
                model,
                loader_val,
                device,
                max_pixels_full=args.val_max_pixels,
                tile_size=args.val_tile_size,
                tile_overlap=args.val_tile_overlap,
            )
            step_vis_dir = sample_dir / f"step_{step:06d}"
            psnr_ema, ssim_ema = evaluate_paired(
                ema_model,
                loader_val,
                device,
                sample_dir=step_vis_dir if args.save_val_samples else None,
                max_samples_save=6,
                max_pixels_full=args.val_max_pixels,
                tile_size=args.val_tile_size,
                tile_overlap=args.val_tile_overlap,
            )
            is_best = False
            cand_psnr, cand_ssim, cand_src = (
                (psnr_ema, ssim_ema, "ema") if psnr_ema >= psnr_raw else (psnr_raw, ssim_raw, "raw")
            )
            if cand_psnr > best_psnr:
                best_psnr = cand_psnr
                best_ssim = cand_ssim
                best_source = cand_src
                is_best = True
                meta_raw = {"step": step, "psnr": round(psnr_raw, 4), "ssim": round(ssim_raw, 5), "source": "raw", "arch_preset": args.arch_preset}
                meta_ema = {"step": step, "psnr": round(psnr_ema, 4), "ssim": round(ssim_ema, 5), "source": "ema", "arch_preset": args.arch_preset}
                save_checkpoint_starir(model.state_dict(), network_g, meta_raw, best_raw_path)
                save_checkpoint_starir(ema_model.state_dict(), network_g, meta_ema, best_ema_path)
                best_sd = ema_model.state_dict() if cand_src == "ema" else model.state_dict()
                best_meta = meta_ema if cand_src == "ema" else meta_raw
                save_checkpoint_starir(best_sd, network_g, best_meta, final_best_path)

            val_sec = time.perf_counter() - tv0
            logger.info(
                f"[Train][VAL] step {step:>6d} ({val_sec:.1f}s) | "
                f"raw: {psnr_raw:.4f} dB / {ssim_raw:.4f} | "
                f"ema: {psnr_ema:.4f} dB / {ssim_ema:.4f} | "
                f"best: {best_psnr:.4f} dB ({best_source}) {'*NEW BEST*' if is_best else ''}"
            )
            append_csv(
                val_csv,
                {
                    "step": step,
                    "psnr_raw": round(psnr_raw, 4),
                    "ssim_raw": round(ssim_raw, 5),
                    "psnr_ema": round(psnr_ema, 4),
                    "ssim_ema": round(ssim_ema, 5),
                    "best_psnr": round(best_psnr, 4),
                    "best_ssim": round(best_ssim, 5),
                    "best_source": best_source,
                },
                val_fields,
            )
            if tb_writer is not None:
                tb_writer.add_scalar("val/psnr_raw", psnr_raw, step)
                tb_writer.add_scalar("val/ssim_raw", ssim_raw, step)
                tb_writer.add_scalar("val/psnr_ema", psnr_ema, step)
                tb_writer.add_scalar("val/ssim_ema", ssim_ema, step)
                tb_writer.add_scalar("val/best_psnr", best_psnr, step)

            atomic_torch_save(
                {
                    "step": step,
                    "network_g": network_g,
                    "arch_preset": args.arch_preset,
                    "model": model.state_dict(),
                    "ema_model": ema_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict() if scaler.is_enabled() else {},
                    "best_psnr": best_psnr,
                    "best_ssim": best_ssim,
                    "best_source": best_source,
                },
                resume_path,
            )
            curve_path = train_dir / "curves.png"
            plot_curves(loss_csv, val_csv, curve_path)
            if sw is not None:
                sw.log(
                    {
                        "val/psnr_raw": psnr_raw,
                        "val/ssim_raw": ssim_raw,
                        "val/psnr_ema": psnr_ema,
                        "val/ssim_ema": ssim_ema,
                        "val/best_psnr": best_psnr,
                        "val/best_ssim": best_ssim,
                    },
                    step=step,
                )
                if args.save_val_samples and step_vis_dir.is_dir():
                    sw.log_images("val/samples", sorted(step_vis_dir.glob("*.png")), step=step, max_items=4)
                if curve_path.is_file():
                    sw.log_images("val/curves", [curve_path], step=step, max_items=1)

            # Reset timing window so validation time does not inflate the next training s/it estimate
            t_window = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    save_checkpoint_starir(
        ema_model.state_dict(),
        network_g,
        {"step": args.total_iters, "psnr": round(best_psnr, 4), "source": "ema_final", "arch_preset": args.arch_preset},
        final_last_path,
    )
    if not final_best_path.exists():
        shutil.copy2(final_last_path, final_best_path)

    if tb_writer is not None:
        tb_writer.close()

    logger.info(
        f"[Train] Completed {args.total_iters} steps! best_psnr={best_psnr:.4f} dB ({best_source}) | "
        f"Best={final_best_path}, Final={final_last_path}"
    )
    return final_best_path, final_last_path


# ---------------------------------------------------------------------------
# Final Full Evaluation on MaritimeHazeV2 synthetic val/test + real_hazy val/test
# ---------------------------------------------------------------------------

def run_final_eval(
    args: argparse.Namespace,
    network_g: Dict[str, object],
    ckpt_arms: Dict[str, Path],
    out_dir: Path,
    device: torch.device,
    logger: logging.Logger,
    sw: Optional[SwanLabTracker] = None,
) -> Dict[str, object]:
    eval_dir = out_dir / "final_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root)

    summary: Dict[str, object] = {
        "model": "02_2026_StarIR",
        "arch_preset": args.arch_preset,
        "network_g": network_g,
        "dataset": "MaritimeHazeV2",
        "synth_method": "M6_maritime_wide_online",
        "evaluated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "arms": {},
    }

    for arm_name, ck_path in ckpt_arms.items():
        if not ck_path.is_file():
            logger.warning(f"[Eval] Skipping missing arm {arm_name}: {ck_path}")
            continue
        logger.info(f"[Eval] Evaluating arm: {arm_name} ({ck_path.name})")
        ck = torch.load(ck_path, map_location="cpu")
        nc = dict(ck["network_g"]) if (isinstance(ck, dict) and "network_g" in ck) else dict(network_g)
        sd = ck["params"] if (isinstance(ck, dict) and "params" in ck) else ck
        sd = OrderedDict((k.replace("module.", ""), v) for k, v in sd.items())
        m = StarIR(**nc).to(device).eval()
        m.load_state_dict(sd, strict=True)

        arm_res: Dict[str, object] = {}
        for split_name, meta_name in [("syn_val", "meta_info_val.txt"), ("syn_test", "meta_info_test.txt")]:
            sub = "val" if split_name == "syn_val" else "test"
            meta_p = data_root / "synthetic" / meta_name
            ds = PairedMaritimeEvalDataset(
                dataroot_lq=str(data_root / "synthetic" / sub / "lq"),
                dataroot_gt=str(data_root / "synthetic" / sub / "gt"),
                meta_info_file=str(meta_p) if meta_p.exists() else None,
                input_norm="none",
                max_samples=args.eval_max_samples,
            )
            dl = DataLoader(
                ds,
                batch_size=1,
                shuffle=False,
                num_workers=min(4, args.num_workers),
                pin_memory=(device.type == "cuda"),
            )
            psnr_v, ssim_v = evaluate_paired(
                m,
                dl,
                device,
                per_image_csv=eval_dir / f"{arm_name}_{split_name}.csv",
                sample_dir=eval_dir / "samples" / f"{arm_name}_{split_name}",
                max_samples_save=10,
                max_pixels_full=args.val_max_pixels,
                tile_size=args.val_tile_size,
                tile_overlap=args.val_tile_overlap,
            )
            arm_res[split_name] = {"n": len(ds), "psnr": round(psnr_v, 4), "ssim": round(ssim_v, 5)}
            logger.info(f"  {arm_name} | {split_name} (n={len(ds)}): PSNR={psnr_v:.4f} dB, SSIM={ssim_v:.5f}")

        for rsplit in ("val", "test"):
            rdir = data_root / "real_hazy" / rsplit
            if not rdir.is_dir():
                continue
            ds_r = UnpairedRealHazyDataset(root=str(rdir), crop_size=None, train=False, input_norm="none")
            if args.eval_max_samples is not None and args.eval_max_samples > 0:
                ds_r.paths = ds_r.paths[: args.eval_max_samples]
            dl_r = DataLoader(
                ds_r,
                batch_size=1,
                shuffle=False,
                num_workers=min(2, args.num_workers),
                pin_memory=(device.type == "cuda"),
            )
            rstats = evaluate_real_hazy(
                m,
                dl_r,
                device,
                per_image_csv=eval_dir / f"{arm_name}_real_{rsplit}.csv",
                sample_dir=eval_dir / "samples" / f"{arm_name}_real_{rsplit}",
                max_samples_save=10,
                use_pyiqa=args.eval_pyiqa,
                max_pixels_full=args.val_max_pixels,
                tile_size=args.val_tile_size,
                tile_overlap=args.val_tile_overlap,
            )
            rstats["n"] = len(ds_r)
            arm_res[f"real_{rsplit}"] = rstats
            logger.info(f"  {arm_name} | real_{rsplit} (n={len(ds_r)}): {rstats}")

        summary["arms"][arm_name] = arm_res
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    sum_path = eval_dir / "final_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"[Eval] Summary written -> {sum_path}")

    if sw is not None:
        eval_step = int(args.total_iters) + 1
        flat_metrics: Dict[str, object] = {}
        for arm_name, arm_dict in summary.get("arms", {}).items():
            if not isinstance(arm_dict, dict):
                continue
            for sp_name, sp_dict in arm_dict.items():
                if not isinstance(sp_dict, dict):
                    continue
                for mk, mv in sp_dict.items():
                    if isinstance(mv, (int, float)) and mk != "n":
                        flat_metrics[f"final_eval/{arm_name}/{sp_name}_{mk}"] = float(mv)
        if flat_metrics:
            sw.log(flat_metrics, step=eval_step)
    return summary


# ---------------------------------------------------------------------------
# Fast Synthetic Benchmark Mode (for micro-batch / VRAM tuning on target GPU)
# ---------------------------------------------------------------------------

def run_benchmark(
    args: argparse.Namespace,
    network_g: Dict[str, object],
    device: torch.device,
    logger: logging.Logger,
) -> None:
    model = StarIR(**network_g).to(device).train()
    if args.grad_checkpoint:
        enable_starir_grad_checkpointing(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(args.beta1, args.beta2), weight_decay=args.weight_decay)
    use_amp = args.amp_dtype in ("bf16", "fp16") and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    scaler = make_grad_scaler(enabled=(args.amp_dtype == "fp16" and device.type == "cuda"))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    n_steps = max(2, int(args.benchmark_steps))
    t0 = 0.0
    for i in range(n_steps + 1):
        if i == 1:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            x = torch.rand(args.batch_size, 3, args.crop_size, args.crop_size, device=device)
            y = torch.rand(args.batch_size, 3, args.crop_size, args.crop_size, device=device)
            with amp_autocast(enabled=use_amp, dtype=amp_dtype):
                pred = model(x)
            l1_v = F.l1_loss(pred.float(), y.float())
            fft_v = fft_l1_loss_fp32(pred, y)
            loss = (args.w_l1 * l1_v + args.w_fft * fft_v) / float(args.grad_accum)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
        if scaler.is_enabled():
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(opt)
            scaler.update()
        else:
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()

    if device.type == "cuda":
        torch.cuda.synchronize()
        vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    else:
        vram_gb = 0.0
    sec_per_step = (time.perf_counter() - t0) / float(n_steps)
    eta_60k_h = 60000.0 * sec_per_step / 3600.0
    logger.info(
        f"[Benchmark] preset={args.arch_preset} bs={args.batch_size}x{args.grad_accum} "
        f"crop={args.crop_size} amp={args.amp_dtype} ckpt={args.grad_checkpoint} | "
        f"s/it={sec_per_step:.3f} | vram={vram_gb:.2f}GB | est_60k={eta_60k_h:.2f}h"
    )


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="StarIR (TPAMI 2026) MaritimeHazeV2 online-synthesis trainer")
    ap.add_argument("--stage", choices=["all", "train", "eval"], default="all")
    ap.add_argument("--data_root", type=str, default=str(REPO_ROOT / "datasets" / "MaritimeHazeV2"))
    ap.add_argument("--priors_json", type=str, default=DEFAULT_020A_PRIORS_JSON)
    ap.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "outputs" / "02_2026_StarIR_MHv2_M6online"))
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--resume", type=str, default="auto", help="'auto', 'none', or explicit resume checkpoint path")
    ap.add_argument("--cleanup_resume_on_finish", action="store_true",
                    help="Delete rolling resume/ checkpoints after clean completion (DONE.json)")
    ap.add_argument("--skip_synth_sanity", action="store_true", default=False)
    ap.add_argument("--benchmark_steps", type=int, default=0,
                    help="If >0, run N synthetic training steps to measure VRAM & s/it then exit")

    # Architecture
    ap.add_argument("--arch_preset", choices=["small", "base"], default="small",
                    help="small=OTS/ITS 3.55M (dim=32,[2,3,6]); base=RESIDE-6K/Haze4k 8.82M (dim=48,[3,3,7])")
    ap.add_argument("--dim", type=int, default=None)
    ap.add_argument("--num_blocks", type=str, default="", help="Override 3 comma-separated block counts, e.g. 2,3,6")
    ap.add_argument("--num_refinement_blocks", type=int, default=None)
    ap.add_argument("--ffn_expansion_factor", type=float, default=None)
    ap.add_argument("--grad_checkpoint", action="store_true", default=False,
                    help="Enable non-invasive per-StarBlock activation checkpointing")
    ap.add_argument("--init_ckpt", type=str, default="", help="Optional pretrained StarIR .pth path")

    # Training hyperparameters (M6_maritime_wide_online aligned with 020a + official StarIR loss/AdamW)
    ap.add_argument("--total_iters", type=int, default=60000)
    ap.add_argument("--batch_size", type=int, default=4, help="Micro-batch size per forward/backward")
    ap.add_argument("--grad_accum", type=int, default=4, help="Accumulation steps (default 4x4=16 eff_bs)")
    ap.add_argument("--crop_size", type=int, default=512, help="Must be divisible by 32")
    ap.add_argument("--resize_short_min", type=int, default=512)
    ap.add_argument("--resize_short_max", type=int, default=768)
    ap.add_argument("--max_synth_long_side", type=int, default=1600)
    ap.add_argument("--lr", type=float, default=1e-3, help="Official StarIR AdamW lr (1e-3)")
    ap.add_argument("--end_lr", type=float, default=1e-7, help="Official StarIR cosine eta_min (1e-7)")
    ap.add_argument("--warmup_iters", type=int, default=500)
    ap.add_argument("--weight_decay", type=float, default=1e-3, help="Official StarIR AdamW weight_decay (1e-3)")
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.9, help="Official StarIR AdamW beta2 (0.9)")
    ap.add_argument("--w_l1", type=float, default=1.0)
    ap.add_argument("--w_fft", type=float, default=0.1, help="Official StarIR FFTLoss weight (0.1)")
    ap.add_argument("--grad_clip", type=float, default=0.01, help="Official StarIR clip_grad_norm (0.01)")
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--amp_dtype", choices=["bf16", "fp16", "fp32"], default="bf16")

    # Logging & Validation
    ap.add_argument("--log_freq", type=int, default=100)
    ap.add_argument("--val_freq", type=int, default=2500)
    ap.add_argument("--save_freq", type=int, default=1000)
    ap.add_argument("--val_meta", type=str, default="meta_info_val_fast200.txt")
    ap.add_argument("--val_max_samples", type=int, default=None)
    ap.add_argument("--val_max_pixels", type=int, default=2_200_000)
    ap.add_argument("--val_tile_size", type=int, default=1024)
    ap.add_argument("--val_tile_overlap", type=int, default=64)
    ap.add_argument("--save_val_samples", action="store_true", default=True)
    ap.add_argument("--no_save_val_samples", action="store_false", dest="save_val_samples")

    # Final eval
    ap.add_argument("--eval_ckpt", type=str, default="", help="Optional explicit checkpoint for --stage eval")
    ap.add_argument("--eval_max_samples", type=int, default=None)
    ap.add_argument("--eval_pyiqa", action="store_true", default=True)
    ap.add_argument("--no_eval_pyiqa", action="store_false", dest="eval_pyiqa")

    # SwanLab experiment tracking (optional, opt-in)
    ap.add_argument("--swanlab", action="store_true", default=False, help="Enable SwanLab cloud/local tracking")
    ap.add_argument("--swanlab_project", type=str, default="dehaze")
    ap.add_argument("--swanlab_name", type=str, default="", help="Defaults to out_dir basename")
    ap.add_argument("--swanlab_mode", choices=["online", "offline", "local", "disabled"], default="online")
    ap.add_argument("--swanlab_workspace", type=str, default="")
    ap.add_argument("--swanlab_tags", type=str, default="DehazeBench,StarIR,MaritimeHazeV2,M6online")
    ap.add_argument("--swanlab_description", type=str, default="")
    ap.add_argument("--swanlab_resume_id", type=str, default="")
    ap.add_argument("--swanlab_backfill_csv", action="store_true", default=True)
    ap.add_argument("--no_swanlab_backfill_csv", action="store_false", dest="swanlab_backfill_csv")
    ap.add_argument(
        "--swanlab_replace_on_resume_fail",
        action="store_true",
        default=True,
        help="If resume='must' is rejected by server (not network/auth), delete old cloud run and backfill CSV into one fresh run",
    )
    ap.add_argument("--no_swanlab_replace_on_resume_fail", action="store_false", dest="swanlab_replace_on_resume_fail")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    network_g = build_network_cfg(args)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(out_dir / "train.log")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_info: Dict[str, object] = {"type": device.type}
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        gpu_name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if args.amp_dtype == "bf16" and cap < (8, 0):
            logger.warning(f"GPU {gpu_name} (sm_{cap[0]}{cap[1]}) lacks native bf16; falling back to fp16.")
            args.amp_dtype = "fp16"
        gpu_info.update({
            "name": gpu_name,
            "compute_cap": f"{cap[0]}.{cap[1]}",
            "vram_gb": round(vram_gb, 2),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        })
        logger.info(f"Device: {gpu_name} (sm_{cap[0]}{cap[1]}, {vram_gb:.1f} GB VRAM) | torch={torch.__version__}")
    else:
        logger.warning("Running on CPU (CUDA unavailable).")

    if args.benchmark_steps > 0:
        run_benchmark(args, network_g, device, logger)
        return

    run_cfg_payload = {
        "model": "02_2026_StarIR",
        "git_sha": get_git_sha(REPO_ROOT),
        "device": gpu_info,
        "network_g": network_g,
        "args": vars(args),
        "synth_kwargs": DEFAULT_020A_SYNTH_KWARGS,
        "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(run_cfg_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    sw = SwanLabTracker(args, out_dir, run_cfg_payload, logger)
    t_total = time.perf_counter()
    sw_state = "success"
    sw_err: Optional[str] = None

    final_weights_dir = out_dir / "final_weights"
    best_path = Path(args.eval_ckpt) if args.eval_ckpt else (final_weights_dir / "StarIR_best.pth")
    last_path = final_weights_dir / "StarIR_final.pth"

    try:
        if args.stage in ("all", "train"):
            best_path, last_path = run_train(args, network_g, out_dir, device, logger, sw=sw)

        if args.stage in ("all", "eval"):
            arms: Dict[str, Path] = {}
            if best_path.is_file():
                arms["starir_best"] = best_path
            if last_path.is_file() and last_path.resolve() != best_path.resolve():
                arms["starir_final"] = last_path
            if not arms:
                raise FileNotFoundError(f"No StarIR checkpoint found for evaluation under {final_weights_dir}")
            run_final_eval(args, network_g, arms, out_dir, device, logger, sw=sw)

        if args.cleanup_resume_on_finish:
            resume_dir = out_dir / "resume"
            if resume_dir.exists():
                shutil.rmtree(resume_dir, ignore_errors=True)
                logger.info(f"[Cleanup] Removed intermediate resume directory: {resume_dir}")
            if args.stage == "all" and best_path.is_file():
                tw = out_dir / "train" / "weights"
                if tw.exists():
                    for fn in ("starir_best_raw.pth", "starir_best_ema.pth"):
                        p = tw / fn
                        if p.exists():
                            p.unlink()
                    logger.info(f"[Cleanup] Pruned redundant intermediate weights in {tw}")

        (out_dir / "DONE.json").write_text(
            json.dumps(
                {
                    "status": "completed",
                    "model": "02_2026_StarIR",
                    "arch_preset": args.arch_preset,
                    "stage": args.stage,
                    "elapsed_hours": round((time.perf_counter() - t_total) / 3600.0, 3),
                    "finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        logger.info(f"ALL DONE in {(time.perf_counter() - t_total) / 3600.0:.2f} hours -> {out_dir}")
    except KeyboardInterrupt:
        sw_state = "aborted"
        raise
    except Exception as exc:
        sw_state = "crashed"
        sw_err = f"{type(exc).__name__}: {exc}"
        logger.exception(f"[FATAL] Training failed: {sw_err}")
        raise
    finally:
        sw.finish(state=sw_state, error=sw_err)


if __name__ == "__main__":
    main()
