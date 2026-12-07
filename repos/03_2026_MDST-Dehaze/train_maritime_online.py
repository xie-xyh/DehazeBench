#!/usr/bin/env python3
"""MDST-Dehaze (PR 2026) MaritimeHazeV2 end-to-end 3-stage training script.

Does NOT modify any upstream MDST-Dehaze files (`models/*`, `metrics/*`, `scripts/*`).

Implements the faithful 3-stage Fourier Multi-Domain Haze Style Transfer pipeline on MaritimeHazeV2
(`synthetic/train/gt`: 4,635 clear + `real_hazy/train`: 356 unpaired real maritime hazy images),
fixing upstream bugs:
  - Unpaired filename assertion (`assert haze_names == clear_names` in `myutils/dataloader.py`).
  - GPU autograd memory leak (`images_output.append(output)` in `scripts/train_C2C.py`).
  - Missing `encoder.train()` after validation (`scripts/train_H2C.py` line 144).
  - `atan2(0, 0)` gradient singularity in Fourier phase cosine loss (uses exact normalized complex dot).
  - Duplicate VGG19 instantiation & redundant `c_c`/`s_s` passes during C2H inference.
  - Strict FP32 execution (`FreBlock` / `SkipConnection` use `torch.fft.rfft2` + `torch.complex`
    without autocast support, matching `scripts/zeroshot_eval/common.py` `precision: strict_fp32`).

Stages (`--stage all|c2h|bank|c2c|h2c|eval`):
  1. `c2h`: Train `MDSTNet` + `MultiDiscriminator` (`D_P`) + `MultiDiscriminator_feature` (`D_F`)
     on unpaired `clear` ↔ `real_hazy/train` with exact official PR 2026 loss weights:
       `1.0*content + 1.0*style + 50.0*id_p + 1.0*id_f + 10.0*id_pha + 5.0*gan_p + 0.5*gan_f`
     Saves 5 curriculum generator snapshots at `[75%, 80%, 85%, 90%, 95%]` (matching official
     `stylized150..190` / `200`) plus final `C2H.pth`.
  2. `bank`: Generate compact stylized negative bank (`s1..s5`, `--bank_size` images each) using the
     5 C2H snapshots for the 5 unaligned negative candidates in official `ContrastLoss`.
     (Skipped only when `--haze_source m6` — in `m6` mode negatives come from online M6 synthesis.)
  3. `c2c`: Train teacher autoencoder `DSNet.Encoder` (`Ten`) + `DSNet.Decoder` (`Tde`) on clear
     images (`1.0*L1 + 0.1*VGG19_Percep`), saving best PSNR (`Ten.pth`, `Tde.pth`) and best SSIM.
  4. `h2c`: Train student encoder `DSNet.Encoder` (`Sen`) with frozen `Ten` + `Tde` using exact
     official losses:
       `10.0*L1 + 1.0*SelfPercep(Ten) + 1.0*VGG19_Percep + 0.1*CurriculumContrastLoss(5 negatives)`
     Default `--haze_source c2h` applies frozen `C2H.pth` **on-the-fly** to every `(clear_crop,
     random real_haze_crop)` pair for unlimited style×content diversity (optional `--haze_source m6`
     or `hybrid` integrates shared `scripts/maritime_synth.OnlineMaritimeHazePairDataset`).
  5. `eval`: Strict FP32 full-resolution evaluation (`pad_mult=16`, feathered overlap tiling matching
     `scripts/zeroshot_eval/common.py`) of `sen_best_psnr`, `sen_best_ssim`, and `sen_final` paired
     with `Tde.pth` on frozen `synthetic/val` (584), `synthetic/test` (583), `real_hazy/val` (47),
     and `real_hazy/test` (47).

Saved weights in `<out_dir>/final_weights/{C2H,Ten,Tde,Sen,Sen_best_psnr,Sen_best_ssim,Sen_final}.pth`
are plain `state_dict`s strictly loadable by `scripts/inference_H2C.py` and
`scripts/zeroshot_eval/infer_worker.py` (`strict=True`).
"""

from __future__ import annotations

import argparse
import copy
import csv
import datetime
import json
import logging
import math
import os
import random
import shutil
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from models import DSNet
from models.Discriminator import MultiDiscriminator, MultiDiscriminator_feature
from models.MDSTNet import MDSTNet
from models.VGG19 import VGG19
from metrics.losses import calc_content_loss, calc_self_perceptual_loss, calc_style_loss
from maritime_synth import (
    DEFAULT_020A_PRIORS_JSON,
    DEFAULT_020A_SYNTH_KWARGS,
    OnlineMaritimeHazePairDataset,
    PairedMaritimeEvalDataset,
    UnpairedRealHazyDataset,
)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VGG_LAYERS = ("relu1_1", "relu2_1", "relu3_1", "relu4_1", "relu5_1")
VGG_WEIGHTS = (1.0 / 32.0, 1.0 / 16.0, 1.0 / 8.0, 1.0 / 4.0, 1.0)
_SSIM_WINDOW_CACHE: Dict[Tuple[int, str, torch.dtype], torch.Tensor] = {}


# ---------------------------------------------------------------------------
# Logging, seeding, CSV, and atomic save utilities
# ---------------------------------------------------------------------------

def setup_logger(log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("mdst_mhv2")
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
        w_seed = (base_seed + worker_id * 10007 + int.from_bytes(os.urandom(4), "little")) % (2**32)
        random.seed(w_seed)
        np.random.seed(w_seed)
        torch.manual_seed(w_seed)

    return _init_fn


def get_git_sha(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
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
    if not path.exists() or path.stat().st_size == 0:
        return
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        if not fieldnames or step_col not in fieldnames:
            return
        rows = list(reader)
    kept, dropped = [], 0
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


def clean_state_dict(sd: Dict[str, torch.Tensor]) -> OrderedDict:
    return OrderedDict((k.replace("module.", ""), v.detach().cpu().clone()) for k, v in sd.items())


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        msd = model.state_dict()
        for k, v in ema_model.state_dict().items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(decay).add_(src.to(v.dtype), alpha=1.0 - decay)
            else:
                v.copy_(src)


def get_linear_decay_lr(step: int, total_steps: int, decay_start: int, base_lr: float, min_lr: float = 1e-6) -> float:
    """Official MDST-Dehaze linear LR schedule (constant until decay_start, linear decay to min_lr)."""
    if step <= decay_start or total_steps <= decay_start:
        return base_lr
    frac = float(step - decay_start) / float(max(1, total_steps - decay_start))
    frac = min(max(frac, 0.0), 1.0)
    return max(min_lr, base_lr * (1.0 - frac))


# ---------------------------------------------------------------------------
# SwanLab Tracker (fault-tolerant, resume ID persistence, CSV backfill)
# ---------------------------------------------------------------------------

class SwanLabTracker:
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
            logger.warning(f"[SwanLab] Package missing ({e}); continuing without SwanLab.")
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

        init_kwargs = _build_kwargs(args.swanlab_mode, allow_resume=True)
        try:
            self.run = swanlab.init(**init_kwargs)
            self.resumed_existing = bool(init_kwargs.get("resume") == "must")
            self.mode_used = args.swanlab_mode
        except Exception as e:
            if args.swanlab_mode == "online":
                logger.warning(f"[SwanLab] Online init failed ({e}); falling back to offline mode.")
                try:
                    self.run = swanlab.init(**_build_kwargs("offline", allow_resume=False))
                    self.resumed_existing = False
                    self.mode_used = "offline"
                except Exception as e2:
                    logger.warning(f"[SwanLab] Offline fallback failed ({e2}); disabling SwanLab.")
                    self.enabled = False
                    return
            else:
                logger.warning(f"[SwanLab] Init failed ({e}); disabling SwanLab.")
                self.enabled = False
                return

        rid = getattr(self.run, "id", "") or ""
        if rid and self.mode_used == "online":
            self.run_id_file.write_text(str(rid) + "\n", encoding="utf-8")
        pub = getattr(self.run, "public", None)
        if pub is not None:
            cloud = getattr(pub, "cloud", None)
            if cloud is not None:
                self.cloud_url = getattr(cloud, "experiment_url", "") or ""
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
            self.logger.warning(f"[SwanLab] log(step={step}) skipped: {e}")

    def log_images(self, key: str, img_paths: List[Path], step: Optional[int] = None, max_items: int = 4) -> None:
        if not self.enabled or self._swanlab is None:
            return
        imgs = [self._swanlab.Image(str(p), caption=p.stem) for p in img_paths[:max_items] if p.is_file()]
        if not imgs:
            return
        self.log({key: imgs if len(imgs) > 1 else imgs[0]}, step=step)

    def backfill_all(self, out_dir: Path, c2h_offset: int, c2c_offset: int, h2c_offset: int) -> None:
        if not self.enabled or self.resumed_existing:
            return
        by_step: Dict[int, Dict[str, float]] = {}

        def _ingest(csv_path: Path, offset: int, col_map: Dict[str, str]) -> None:
            if not csv_path.is_file():
                return
            with open(csv_path, "r", newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    try:
                        s = offset + int(float(r["step"]))
                        d = by_step.setdefault(s, {})
                        for col, key in col_map.items():
                            if r.get(col) not in (None, ""):
                                d[key] = float(r[col])
                    except (KeyError, TypeError, ValueError):
                        continue

        _ingest(out_dir / "stage1_c2h" / "loss_c2h.csv", c2h_offset, {
            "loss_g": "c2h/loss_g", "loss_dp": "c2h/loss_dp", "loss_df": "c2h/loss_df",
            "loss_c": "c2h/loss_c", "loss_s": "c2h/loss_s", "loss_id_p": "c2h/loss_id_p",
            "loss_id_pha": "c2h/loss_id_pha", "lr": "c2h/lr",
        })
        _ingest(out_dir / "stage2_c2c" / "loss_c2c.csv", c2c_offset, {
            "loss": "c2c/loss", "loss_l1": "c2c/loss_l1", "loss_per": "c2c/loss_per", "lr": "c2c/lr",
        })
        _ingest(out_dir / "stage2_c2c" / "val_c2c.csv", c2c_offset, {
            "psnr": "c2c_val/psnr", "ssim": "c2c_val/ssim",
        })
        _ingest(out_dir / "stage3_h2c" / "loss_h2c.csv", h2c_offset, {
            "loss": "h2c/loss", "loss_l1": "h2c/loss_l1", "loss_self_per": "h2c/loss_self_per",
            "loss_per": "h2c/loss_per", "loss_cl": "h2c/loss_cl", "lr": "h2c/lr",
        })
        _ingest(out_dir / "stage3_h2c" / "val_h2c.csv", h2c_offset, {
            "syn_psnr_raw": "h2c_val/syn_psnr_raw", "syn_ssim_raw": "h2c_val/syn_ssim_raw",
            "syn_psnr_ema": "h2c_val/syn_psnr_ema", "syn_ssim_ema": "h2c_val/syn_ssim_ema",
            "best_psnr": "h2c_val/best_psnr", "real_dl1": "h2c_val/real_dl1",
            "real_delta_sky_br": "h2c_val/real_delta_sky_br",
        })
        if not by_step:
            return
        steps_sorted = sorted(by_step.keys())
        for s in steps_sorted:
            self.log(by_step[s], step=s)
        self.logger.info(f"[SwanLab] Backfilled {len(steps_sorted)} step(s) ({steps_sorted[0]}..{steps_sorted[-1]}) from CSV.")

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
# Datasets (proportional scale + crop, recursive real_hazy, negative bank)
# ---------------------------------------------------------------------------

def _read_rgb_u8(path: str) -> np.ndarray:
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to read RGB image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _resize_and_random_crop(rgb: np.ndarray, crop_size: int, short_range: Tuple[int, int], use_hflip: bool = True) -> np.ndarray:
    h, w = rgb.shape[:2]
    s_lo, s_hi = short_range
    target_short = random.randint(max(crop_size, s_lo), max(crop_size, s_hi))
    short = min(h, w)
    if short != target_short:
        ratio = float(target_short) / float(short)
        nh = max(crop_size, int(round(h * ratio)))
        nw = max(crop_size, int(round(w * ratio)))
        interp = cv2.INTER_AREA if ratio < 1.0 else cv2.INTER_CUBIC
        rgb = cv2.resize(rgb, (nw, nh), interpolation=interp)
        h, w = nh, nw
    top = random.randint(0, h - crop_size)
    left = random.randint(0, w - crop_size)
    patch = rgb[top : top + crop_size, left : left + crop_size]
    if use_hflip and random.random() < 0.5:
        patch = np.flip(patch, axis=1)
    return np.ascontiguousarray(patch)


def _u8_hwc_to_tensor(rgb: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0


def list_clear_paths(gt_dir: Path, meta_info: Optional[Path] = None) -> List[str]:
    if meta_info is not None and meta_info.is_file():
        rels = [ln.strip() for ln in meta_info.read_text(encoding="utf-8").splitlines() if ln.strip()]
        paths = [str(gt_dir / r) for r in rels if (gt_dir / r).exists()]
    else:
        paths = []
        for dp, _, fns in os.walk(str(gt_dir), followlinks=True):
            for fn in sorted(fns):
                if Path(fn).suffix.lower() in IMG_EXTS:
                    paths.append(os.path.join(dp, fn))
        paths.sort()
    if not paths:
        raise RuntimeError(f"Found 0 clear images under {gt_dir}")
    return paths


def list_recursive_images(root: Path) -> List[str]:
    paths: List[str] = []
    for dp, _, fns in os.walk(str(root), followlinks=True):
        for fn in sorted(fns):
            if Path(fn).suffix.lower() in IMG_EXTS:
                paths.append(os.path.join(dp, fn))
    paths.sort()
    if not paths:
        raise RuntimeError(f"Found 0 images under {root}")
    return paths


class ClearImageCropDataset(Dataset):
    """Single-domain clear image crop dataset (used for C2C teacher autoencoder & bank generation)."""

    def __init__(
        self,
        clear_paths: Sequence[str],
        crop_size: int = 256,
        short_range: Tuple[int, int] = (288, 512),
        use_hflip: bool = True,
        enlarge_ratio: int = 4,
    ) -> None:
        self.clear_paths = list(clear_paths)
        self.crop_size = int(crop_size)
        self.short_range = short_range
        self.use_hflip = bool(use_hflip)
        self.enlarge_ratio = max(1, int(enlarge_ratio))

    def __len__(self) -> int:
        return len(self.clear_paths) * self.enlarge_ratio

    def __getitem__(self, index: int) -> torch.Tensor:
        cv2.setNumThreads(0)
        cv2.ocl.setUseOpenCL(False)
        p = self.clear_paths[index % len(self.clear_paths)]
        rgb = _read_rgb_u8(p)
        patch = _resize_and_random_crop(rgb, self.crop_size, self.short_range, use_hflip=self.use_hflip)
        return _u8_hwc_to_tensor(patch)


class UnpairedClearHazeDataset(Dataset):
    """Unpaired clear (content) ↔ real hazy (style) dataset (fixes upstream equal-name assert)."""

    def __init__(
        self,
        clear_paths: Sequence[str],
        style_paths: Sequence[str],
        crop_size: int = 256,
        short_range: Tuple[int, int] = (288, 512),
        use_hflip: bool = True,
        enlarge_ratio: int = 4,
    ) -> None:
        self.clear_paths = list(clear_paths)
        self.style_paths = list(style_paths)
        self.crop_size = int(crop_size)
        self.short_range = short_range
        self.use_hflip = bool(use_hflip)
        self.enlarge_ratio = max(1, int(enlarge_ratio))

    def __len__(self) -> int:
        return len(self.clear_paths) * self.enlarge_ratio

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        cv2.setNumThreads(0)
        cv2.ocl.setUseOpenCL(False)
        cp = self.clear_paths[index % len(self.clear_paths)]
        sp = self.style_paths[random.randint(0, len(self.style_paths) - 1)]
        c_rgb = _resize_and_random_crop(_read_rgb_u8(cp), self.crop_size, self.short_range, use_hflip=self.use_hflip)
        s_rgb = _resize_and_random_crop(_read_rgb_u8(sp), self.crop_size, self.short_range, use_hflip=self.use_hflip)
        return _u8_hwc_to_tensor(c_rgb), _u8_hwc_to_tensor(s_rgb)


class H2CTrainDataset(Dataset):
    """Stage 3 H2C dataset supporting `c2h` (faithful online C2H), `m6`, and `hybrid` modes.

    Always returns `(clear, style_or_m6_haze, is_m6_flag, negs_stack[5,3,H,W])`.
      - When `is_m6_flag == 0`: caller applies frozen `C2H(clear, style)` on GPU to obtain `haze`.
      - When `is_m6_flag == 1`: `style_or_m6_haze` is already the online M6 synthesized hazy tensor.
    """

    def __init__(
        self,
        haze_source: str,
        clear_paths: Sequence[str],
        style_paths: Sequence[str],
        neg_bank_dirs: Sequence[Path],
        m6_ds: Optional[OnlineMaritimeHazePairDataset] = None,
        m6_prob: float = 0.5,
        crop_size: int = 256,
        short_range: Tuple[int, int] = (288, 512),
        use_hflip: bool = True,
        enlarge_ratio: int = 8,
    ) -> None:
        self.haze_source = haze_source
        self.clear_paths = list(clear_paths)
        self.style_paths = list(style_paths)
        self.m6_ds = m6_ds
        self.m6_prob = float(m6_prob)
        self.crop_size = int(crop_size)
        self.short_range = short_range
        self.use_hflip = bool(use_hflip)
        self.enlarge_ratio = max(1, int(enlarge_ratio))

        self.neg_lists: List[List[str]] = []
        for d in neg_bank_dirs:
            if d.is_dir():
                imgs = sorted(str(d / fn) for fn in os.listdir(d) if Path(fn).suffix.lower() in IMG_EXTS)
                if imgs:
                    self.neg_lists.append(imgs)

        # Match official Randomized_Style_Version: shuffle order of 5 snapshots if present
        if len(self.neg_lists) == 5:
            order = list(range(5))
            random.shuffle(order)
            self.neg_lists = [self.neg_lists[i] for i in order]

    def __len__(self) -> int:
        return len(self.clear_paths) * self.enlarge_ratio

    def _sample_neg(self, slot: int) -> torch.Tensor:
        if len(self.neg_lists) >= 5:
            pool = self.neg_lists[slot]
            p = pool[random.randint(0, len(pool) - 1)]
            rgb = _read_rgb_u8(p)
            if rgb.shape[0] != self.crop_size or rgb.shape[1] != self.crop_size:
                rgb = _resize_and_random_crop(rgb, self.crop_size, (self.crop_size, self.crop_size), use_hflip=True)
            elif self.use_hflip and random.random() < 0.5:
                rgb = np.ascontiguousarray(np.flip(rgb, axis=1))
            return _u8_hwc_to_tensor(rgb)
        # Fallback for m6-only mode without C2H bank: sample real hazy crop as unaligned negative
        sp = self.style_paths[random.randint(0, len(self.style_paths) - 1)]
        rgb = _resize_and_random_crop(_read_rgb_u8(sp), self.crop_size, self.short_range, use_hflip=True)
        return _u8_hwc_to_tensor(rgb)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
        cv2.setNumThreads(0)
        cv2.ocl.setUseOpenCL(False)
        use_m6 = (
            self.haze_source == "m6"
            or (self.haze_source == "hybrid" and random.random() < self.m6_prob)
        )
        if use_m6:
            assert self.m6_ds is not None
            t_lq, t_gt = self.m6_ds[index % len(self.m6_ds)]
            negs = torch.stack([self._sample_neg(k) for k in range(5)], dim=0)
            return t_gt, t_lq, 1, negs

        cp = self.clear_paths[index % len(self.clear_paths)]
        sp = self.style_paths[random.randint(0, len(self.style_paths) - 1)]
        c_rgb = _resize_and_random_crop(_read_rgb_u8(cp), self.crop_size, self.short_range, use_hflip=self.use_hflip)
        s_rgb = _resize_and_random_crop(_read_rgb_u8(sp), self.crop_size, self.short_range, use_hflip=self.use_hflip)
        negs = torch.stack([self._sample_neg(k) for k in range(5)], dim=0)
        return _u8_hwc_to_tensor(c_rgb), _u8_hwc_to_tensor(s_rgb), 0, negs


# ---------------------------------------------------------------------------
# Faithful losses, safe Fourier phase loss, C2H fast inference, metrics
# ---------------------------------------------------------------------------

def safe_phase_cos_loss(img1: torch.Tensor, img2: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Exact `-mean(cos(angle(fft(img1)) - angle(fft(img2))))` without atan2(0, 0) NaN gradients."""
    f1 = torch.fft.fft2(img1.float(), dim=(-2, -1))
    f2 = torch.fft.fft2(img2.float(), dim=(-2, -1))
    r1, i1 = f1.real, f1.imag
    r2, i2 = f2.real, f2.imag
    denom = torch.sqrt(r1 * r1 + i1 * i1 + eps) * torch.sqrt(r2 * r2 + i2 * i2 + eps)
    cos_diff = (r1 * r2 + i1 * i2) / denom
    return -cos_diff.mean()


def vgg_perceptual_from_feats(x_vgg: Dict[str, torch.Tensor], y_vgg: Dict[str, torch.Tensor]) -> torch.Tensor:
    loss = torch.zeros((), device=x_vgg["relu1_1"].device, dtype=torch.float32)
    for w, layer in zip(VGG_WEIGHTS, VGG_LAYERS):
        loss = loss + w * F.l1_loss(x_vgg[layer], y_vgg[layer].detach())
    return loss


def curriculum_weights_official(difficulty_psnr: float, cl_lambda: float = 0.25) -> List[float]:
    """Exact `curriculum_weight` from upstream `scripts/train_H2C.py` lines 44-49."""
    diff_list = [18.0, 20.0, 25.0, 27.0, 32.0]
    weights = [(1.0 + cl_lambda) if difficulty_psnr > x else (1.0 - cl_lambda) for x in diff_list]
    weights.append(float(len(diff_list)))
    s = sum(weights)
    return [w / s for w in weights]


def vgg_contrast_from_feats(
    a_vgg: Dict[str, torch.Tensor],
    p_vgg: Dict[str, torch.Tensor],
    inp_vgg: Dict[str, torch.Tensor],
    neg_vggs: Sequence[Dict[str, torch.Tensor]],
    weights: Sequence[float],
) -> torch.Tensor:
    """Exact `ContrastLoss` from upstream `metrics/losses.py` reusing a single shared VGG19."""
    n1_w, n2_w, n3_w, n4_w, n5_w, inp_w = weights
    loss = torch.zeros((), device=a_vgg["relu1_1"].device, dtype=torch.float32)
    for lw, layer in zip(VGG_WEIGHTS, VGG_LAYERS):
        af = a_vgg[layer]
        d_ap = F.l1_loss(af, p_vgg[layer].detach())
        d_inp = F.l1_loss(af, inp_vgg[layer].detach())
        d_an1 = F.l1_loss(af, neg_vggs[0][layer].detach())
        d_an2 = F.l1_loss(af, neg_vggs[1][layer].detach())
        d_an3 = F.l1_loss(af, neg_vggs[2][layer].detach())
        d_an4 = F.l1_loss(af, neg_vggs[3][layer].detach())
        d_an5 = F.l1_loss(af, neg_vggs[4][layer].detach())
        denom = d_an1 * n1_w + d_an2 * n2_w + d_an3 * n3_w + d_an4 * n4_w + d_an5 * n5_w + d_inp * inp_w + 1e-7
        loss = loss + lw * (d_ap / denom)
    return loss


@torch.no_grad()
def c2h_stylize_only(gen: MDSTNet, content: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
    """Bit-identical to `gen(content, style)[0].clamp(0, 1)` without unused identity branches."""
    c_feats = gen.encoder(content)
    s_feats = gen.encoder(style)
    stylized = gen.transform(c_feats[3], s_feats[3], c_feats[4], s_feats[4])
    out = gen.decoder(stylized, c_feats[1], c_feats[0])
    return out.clamp(0.0, 1.0)


def calc_psnr_rgb(pred: torch.Tensor, gt: torch.Tensor) -> float:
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
    img1 = pred.float().clamp(0.0, 1.0)
    img2 = gt.float().clamp(0.0, 1.0)
    ch = img1.shape[1]
    win = _get_ssim_window(ch, img1.device, img1.dtype, window_size=window_size)
    pad = window_size // 2
    mu1 = F.conv2d(img1, win, padding=pad, groups=ch)
    mu2 = F.conv2d(img2, win, padding=pad, groups=ch)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    s1_sq = F.conv2d(img1 * img1, win, padding=pad, groups=ch) - mu1_sq
    s2_sq = F.conv2d(img2 * img2, win, padding=pad, groups=ch) - mu2_sq
    s12 = F.conv2d(img1 * img2, win, padding=pad, groups=ch) - mu1_mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float((((2.0 * mu1_mu2 + c1) * (2.0 * s12 + c2)) / ((mu1_sq + mu2_sq + c1) * (s1_sq + s2_sq + c2))).mean().item())


def calc_upper_sky_b_minus_r(img_rgb_01: torch.Tensor) -> float:
    img = img_rgb_01[0] if img_rgb_01.ndim == 4 else img_rgb_01
    h_top = max(1, img.shape[1] // 4)
    top = img[:, :h_top, :].float().clamp(0.0, 1.0)
    return float((top[2].mean() - top[0].mean()).item())


@torch.no_grad()
def forward_dsnet_padded_or_tiled(
    enc: nn.Module,
    dec: nn.Module,
    x: torch.Tensor,
    pad_mult: int = 16,
    max_pixels_full: int = 3_500_000,
    tile_size: int = 1536,
    tile_overlap: int = 128,
) -> torch.Tensor:
    """Strict FP32 inference matching `scripts/zeroshot_eval/common.py` for `03_2026_MDST-Dehaze`."""
    b, _, h, w = x.shape
    if h * w <= max_pixels_full:
        ph = (pad_mult - h % pad_mult) % pad_mult
        pw = (pad_mult - w % pad_mult) % pad_mult
        xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
        f, x1, x2 = enc(xp)
        out = dec(f, x1, x2)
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
            x1_c = min(w, x0 + ts)
            patch = x[:, :, y0:y1, x0:x1_c]
            ph_t, pw_t = patch.shape[2], patch.shape[3]
            pad_h = (pad_mult - ph_t % pad_mult) % pad_mult
            pad_w = (pad_mult - pw_t % pad_mult) % pad_mult
            pp = F.pad(patch, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h or pad_w) else patch
            f, f1, f2 = enc(pp)
            po = dec(f, f1, f2)[:, :, :ph_t, :pw_t].float()
            wy = torch.ones(ph_t, device=x.device)
            wx = torch.ones(pw_t, device=x.device)
            if y0 > 0 and ov > 0:
                wy[:ov] = torch.linspace(0.0, 1.0, ov, device=x.device)
            if y1 < h and ov > 0:
                wy[-ov:] = torch.linspace(1.0, 0.0, ov, device=x.device)
            if x0 > 0 and ov > 0:
                wx[:ov] = torch.linspace(0.0, 1.0, ov, device=x.device)
            if x1_c < w and ov > 0:
                wx[-ov:] = torch.linspace(1.0, 0.0, ov, device=x.device)
            win = (wy[:, None] * wx[None, :]).view(1, 1, ph_t, pw_t).clamp_min(1e-3)
            acc[:, :, y0:y1, x0:x1_c] += po * win
            w_acc[:, :, y0:y1, x0:x1_c] += win
    return (acc / w_acc).clamp(0.0, 1.0)


def save_strip(tensors: Sequence[torch.Tensor], out_path: Path, max_width: int = 1920) -> None:
    panels = [(t[0] if t.ndim == 4 else t).detach().float().clamp(0.0, 1.0).cpu() for t in tensors]
    cat = torch.cat(panels, dim=2)
    rgb = (cat.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    h, w = rgb.shape[:2]
    if w > max_width:
        nh = max(1, int(round(h * max_width / float(w))))
        rgb = cv2.resize(rgb, (max_width, nh), interpolation=cv2.INTER_AREA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def plot_c2h_curves(loss_csv: Path, out_png: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        if not loss_csv.is_file():
            return
        steps, lg, ldp, ldf, lc, ls, lid = [], [], [], [], [], [], []
        with open(loss_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                steps.append(int(r["step"]))
                lg.append(float(r["loss_g"]))
                ldp.append(float(r["loss_dp"]))
                ldf.append(float(r["loss_df"]))
                lc.append(float(r["loss_c"]))
                ls.append(float(r["loss_s"]))
                lid.append(float(r["loss_id_p"]))
        if not steps:
            return
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.0))
        axes[0].plot(steps, lg, label="Gen Total")
        axes[0].set_title("Stage 1 C2H Generator Loss")
        axes[0].grid(True, alpha=0.3); axes[0].legend()
        axes[1].plot(steps, ldp, label="D_pixel")
        axes[1].plot(steps, ldf, label="D_feat")
        axes[1].set_title("Stage 1 C2H Discriminator Loss")
        axes[1].grid(True, alpha=0.3); axes[1].legend()
        axes[2].plot(steps, lc, label="content")
        axes[2].plot(steps, ls, label="style")
        axes[2].plot(steps, lid, label="id_pixel (x50)")
        axes[2].set_title("Stage 1 C2H Perceptual/ID Terms")
        axes[2].grid(True, alpha=0.3); axes[2].legend()
        plt.tight_layout()
        fig.savefig(out_png, dpi=140)
        plt.close(fig)
    except Exception:
        pass


def plot_c2c_curves(loss_csv: Path, val_csv: Path, out_png: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
        if loss_csv.is_file():
            s, l, ll1 = [], [], []
            with open(loss_csv, "r", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    s.append(int(r["step"])); l.append(float(r["loss"])); ll1.append(float(r["loss_l1"]))
            if s:
                axes[0].plot(s, l, label="Total")
                axes[0].plot(s, ll1, label="L1")
                axes[0].set_title("Stage 2 C2C Teacher Autoencoder Loss")
                axes[0].grid(True, alpha=0.3); axes[0].legend()
        if val_csv.is_file():
            s, p = [], []
            with open(val_csv, "r", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    s.append(int(r["step"])); p.append(float(r["psnr"]))
            if s:
                axes[1].plot(s, p, "o-", color="#2ca02c", label="Recon PSNR")
                axes[1].set_title("Stage 2 C2C val_fast200 Clear Recon PSNR")
                axes[1].set_ylabel("PSNR (dB)")
                axes[1].grid(True, alpha=0.3); axes[1].legend()
        plt.tight_layout()
        fig.savefig(out_png, dpi=140)
        plt.close(fig)
    except Exception:
        pass


def plot_h2c_curves(loss_csv: Path, val_csv: Path, out_png: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.0))
        if loss_csv.is_file():
            s, lt, ll1, lsp, lcl = [], [], [], [], []
            with open(loss_csv, "r", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    s.append(int(r["step"])); lt.append(float(r["loss"])); ll1.append(float(r["loss_l1"]))
                    lsp.append(float(r["loss_self_per"])); lcl.append(float(r["loss_cl"]))
            if s:
                axes[0].plot(s, lt, label="Total")
                axes[0].plot(s, ll1, label="10*L1")
                axes[0].plot(s, lsp, label="SelfPer")
                axes[0].plot(s, lcl, label="0.1*CL")
                axes[0].set_title("Stage 3 H2C Training Losses")
                axes[0].grid(True, alpha=0.3); axes[0].legend()
        if val_csv.is_file():
            s, pr, pe, dl1, sky = [], [], [], [], []
            with open(val_csv, "r", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    s.append(int(r["step"]))
                    pr.append(float(r["syn_psnr_raw"])); pe.append(float(r["syn_psnr_ema"]))
                    dl1.append(float(r["real_dl1"])); sky.append(float(r["real_delta_sky_br"]))
            if s:
                axes[1].plot(s, pr, "o--", alpha=0.75, label="Raw")
                axes[1].plot(s, pe, "s-", linewidth=2, label="EMA (0.999)")
                axes[1].set_title("Stage 3 H2C Synthetic val_fast200 PSNR")
                axes[1].set_ylabel("PSNR (dB)")
                axes[1].grid(True, alpha=0.3); axes[1].legend()
                axes[2].plot(s, dl1, "o-", label="Real val mean dL1")
                axes[2].plot(s, sky, "^--", label="Real val Δsky(B-R)")
                axes[2].set_title("Stage 3 H2C Real Maritime Val Diagnostics")
                axes[2].grid(True, alpha=0.3); axes[2].legend()
        plt.tight_layout()
        fig.savefig(out_png, dpi=140)
        plt.close(fig)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Stage 1: C2H (Unpaired Fourier Multi-Domain Haze Style Transfer)
# ---------------------------------------------------------------------------

def run_stage1_c2h(
    args: argparse.Namespace,
    clear_paths: List[str],
    style_paths: List[str],
    out_dir: Path,
    device: torch.device,
    logger: logging.Logger,
    tb_writer=None,
    sw: Optional[SwanLabTracker] = None,
) -> Tuple[Path, List[Path]]:
    s1_dir = out_dir / "stage1_c2h"
    w_dir = s1_dir / "weights"
    vis_dir = s1_dir / "samples"
    resume_dir = out_dir / "resume"
    for d in (s1_dir, w_dir, vis_dir, resume_dir):
        d.mkdir(parents=True, exist_ok=True)

    final_c2h = out_dir / "final_weights" / "C2H.pth"
    snap_fracs = (0.75, 0.80, 0.85, 0.90, 0.95)
    snap_steps = sorted({max(1, int(round(args.c2h_iters * fr))) for fr in snap_fracs})
    while len(snap_steps) < 5:
        snap_steps.append(args.c2h_iters)
    snap_steps = snap_steps[:5]
    snap_paths = [w_dir / f"C2H_s{idx + 1}.pth" for idx in range(5)]

    loss_csv = s1_dir / "loss_c2h.csv"
    resume_path = resume_dir / "c2h_resume_latest.pth"

    ds = UnpairedClearHazeDataset(
        clear_paths=clear_paths,
        style_paths=style_paths,
        crop_size=args.c2h_crop_size,
        short_range=(args.resize_short_min, args.resize_short_max),
        use_hflip=True,
        enlarge_ratio=8,
    )
    loader = DataLoader(
        ds,
        batch_size=args.c2h_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=2 if args.num_workers > 0 else None,
        worker_init_fn=make_worker_init_fn(args.seed + 101),
    )

    gen = MDSTNet().to(device).train()
    gen.encoder.eval()  # keep frozen VGG19 strictly eval
    d_p = MultiDiscriminator().to(device).train()
    d_f = MultiDiscriminator_feature().to(device).train()

    gen_trainable = [p for p in gen.parameters() if p.requires_grad]
    n_gen = sum(p.numel() for p in gen_trainable)
    n_dp = sum(p.numel() for p in d_p.parameters() if p.requires_grad)
    n_df = sum(p.numel() for p in d_f.parameters() if p.requires_grad)
    logger.info(
        f"[Stage1:C2H] params(trainable): Gen={n_gen:,} ({n_gen/1e6:.2f}M), "
        f"D_P={n_dp:,}, D_F={n_df:,} | clear={len(clear_paths)}, real_haze={len(style_paths)} | "
        f"iters={args.c2h_iters}, bs={args.c2h_batch_size}, crop={args.c2h_crop_size}, "
        f"lr={args.c2h_lr}, snapshots@{snap_steps}"
    )

    opt_g = torch.optim.Adam(gen_trainable, lr=args.c2h_lr, betas=(0.5, 0.999))
    opt_dp = torch.optim.Adam(d_p.parameters(), lr=args.c2h_lr, betas=(0.5, 0.999))
    opt_df = torch.optim.Adam(d_f.parameters(), lr=args.c2h_lr, betas=(0.5, 0.999))

    start_step = 0
    if args.resume != "none" and resume_path.is_file():
        ck = torch.load(resume_path, map_location=device)
        gen.load_state_dict(ck["gen"], strict=True)
        d_p.load_state_dict(ck["d_p"], strict=True)
        d_f.load_state_dict(ck["d_f"], strict=True)
        opt_g.load_state_dict(ck["opt_g"])
        opt_dp.load_state_dict(ck["opt_dp"])
        opt_df.load_state_dict(ck["opt_df"])
        start_step = int(ck["step"])
        logger.info(f"[Stage1:C2H] Resumed from step {start_step}/{args.c2h_iters}")
        trim_csv_after_step(loss_csv, "step", start_step, logger)
    elif args.resume != "none" and final_c2h.is_file() and all(p.is_file() for p in snap_paths):
        logger.info(f"[Stage1:C2H] Found completed {final_c2h} and 5 snapshots; skipping.")
        return final_c2h, snap_paths

    if start_step >= args.c2h_iters:
        if not final_c2h.is_file():
            atomic_torch_save(clean_state_dict(gen.state_dict()), final_c2h)
        for sp in snap_paths:
            if not sp.is_file():
                shutil.copy2(final_c2h, sp)
        logger.info("[Stage1:C2H] Already completed target iterations.")
        return final_c2h, snap_paths

    mse_loss = nn.MSELoss()
    label_real = torch.ones([1], dtype=torch.float32, device=device)
    label_fake = torch.zeros([1], dtype=torch.float32, device=device)
    decay_start = args.c2h_iters // 2  # official: decay_epoch=100 / num_epoch=200

    # Deterministic fixed visual probes (4 clear x 4 real_hazy) to track C2H style progression
    probe_c, probe_s = [], []
    for k in range(4):
        cp = clear_paths[(k * max(1, len(clear_paths) // 4)) % len(clear_paths)]
        sp = style_paths[(k * max(1, len(style_paths) // 4)) % len(style_paths)]
        c_img = cv2.resize(_read_rgb_u8(cp), (args.c2h_crop_size, args.c2h_crop_size), interpolation=cv2.INTER_AREA)
        s_img = cv2.resize(_read_rgb_u8(sp), (args.c2h_crop_size, args.c2h_crop_size), interpolation=cv2.INTER_AREA)
        probe_c.append(_u8_hwc_to_tensor(c_img))
        probe_s.append(_u8_hwc_to_tensor(s_img))
    probe_c_t = torch.stack(probe_c, dim=0).to(device)
    probe_s_t = torch.stack(probe_s, dim=0).to(device)

    fields = [
        "step", "loss_g", "loss_dp", "loss_df", "loss_c", "loss_s",
        "loss_id_p", "loss_id_f", "loss_id_pha", "loss_gan_p", "loss_gan_f",
        "lr", "sec_per_iter", "data_sec", "vram_gb",
    ]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    it = iter(loader)
    t_win = time.perf_counter()
    acc = {k: 0.0 for k in fields[1:11]}
    data_sum, cnt, consec_bad = 0.0, 0, 0

    for step in range(start_step + 1, args.c2h_iters + 1):
        gen.train()
        gen.encoder.eval()
        d_p.train()
        d_f.train()
        lr = get_linear_decay_lr(step, args.c2h_iters, decay_start, args.c2h_lr, min_lr=1e-6)
        for opt in (opt_g, opt_dp, opt_df):
            for pg in opt.param_groups:
                pg["lr"] = lr

        td0 = time.perf_counter()
        try:
            content, style = next(it)
        except StopIteration:
            it = iter(loader)
            content, style = next(it)
        data_sum += time.perf_counter() - td0

        content = content.to(device, non_blocking=True)
        style = style.to(device, non_blocking=True)

        out, out_feats, content_feats, style_feats, c_c, s_s, c_c_feats, s_s_feats = gen(content, style)

        # Discriminators (exact official LSGAN MultiDiscriminator)
        loss_dp = d_p.compute_loss(style, label_real) + d_p.compute_loss(out.detach(), label_fake)
        loss_df = d_f.compute_loss(style_feats[2].detach(), label_real) + d_f.compute_loss(out_feats[2].detach(), label_fake)

        if not (torch.isfinite(loss_dp) and torch.isfinite(loss_df)):
            consec_bad += 1
            logger.warning(f"[Stage1:C2H] step {step}: non-finite D loss (streak={consec_bad}/20); skipping.")
            if consec_bad >= 20:
                raise RuntimeError("Stage1 C2H aborted after 20 consecutive non-finite steps.")
            continue

        opt_dp.zero_grad(set_to_none=True)
        loss_dp.backward()
        if args.grad_clip > 0:
            nn.utils.clip_grad_norm_(d_p.parameters(), args.grad_clip)
        opt_dp.step()

        opt_df.zero_grad(set_to_none=True)
        loss_df.backward()
        if args.grad_clip > 0:
            nn.utils.clip_grad_norm_(d_f.parameters(), args.grad_clip)
        opt_df.step()

        # Generator (exact official PR 2026 weights: 1, 1, 50, 1, 10, 5, 0.5)
        loss_gan_p = d_p.compute_loss(out, label_real) * 5.0
        loss_gan_f = d_f.compute_loss(out_feats[2], label_real) * 0.5
        loss_c = calc_content_loss(out_feats, content_feats, norm=True) * 1.0
        loss_s = calc_style_loss(out_feats, style_feats) * 1.0
        loss_id_p = (mse_loss(c_c, content) + mse_loss(s_s, style)) * 50.0
        loss_id_f = (calc_content_loss(c_c_feats, content_feats) + calc_content_loss(s_s_feats, style_feats)) * 1.0
        loss_id_pha = (safe_phase_cos_loss(c_c, content) + safe_phase_cos_loss(s_s, style)) * 10.0
        loss_g = loss_gan_p + loss_gan_f + loss_c + loss_s + loss_id_p + loss_id_f + loss_id_pha

        if not torch.isfinite(loss_g):
            consec_bad += 1
            opt_g.zero_grad(set_to_none=True)
            logger.warning(f"[Stage1:C2H] step {step}: non-finite G loss (streak={consec_bad}/20); skipping.")
            if consec_bad >= 20:
                raise RuntimeError("Stage1 C2H aborted after 20 consecutive non-finite steps.")
            continue

        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        gn = float(nn.utils.clip_grad_norm_(gen_trainable, args.grad_clip).item()) if args.grad_clip > 0 else 0.0
        if not math.isfinite(gn):
            consec_bad += 1
            opt_g.zero_grad(set_to_none=True)
            logger.warning(f"[Stage1:C2H] step {step}: non-finite G grad_norm (streak={consec_bad}/20); skipping.")
            if consec_bad >= 20:
                raise RuntimeError("Stage1 C2H aborted after 20 consecutive non-finite grad steps.")
            continue

        consec_bad = 0
        opt_g.step()

        acc["loss_g"] += float(loss_g.item())
        acc["loss_dp"] += float(loss_dp.item())
        acc["loss_df"] += float(loss_df.item())
        acc["loss_c"] += float(loss_c.item())
        acc["loss_s"] += float(loss_s.item())
        acc["loss_id_p"] += float(loss_id_p.item())
        acc["loss_id_f"] += float(loss_id_f.item())
        acc["loss_id_pha"] += float(loss_id_pha.item())
        acc["loss_gan_p"] += float(loss_gan_p.item())
        acc["loss_gan_f"] += float(loss_gan_f.item())
        cnt += 1

        if step % args.log_freq == 0 or step == 1 or step == args.c2h_iters:
            dt = time.perf_counter() - t_win
            s_it = dt / max(1, cnt)
            d_it = data_sum / max(1, cnt)
            avg = {k: v / max(1, cnt) for k, v in acc.items()}
            vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            eta_h = (args.c2h_iters - step) * s_it / 3600.0
            logger.info(
                f"[Stage1:C2H] step {step:>6d}/{args.c2h_iters} | G={avg['loss_g']:.3f} "
                f"(c={avg['loss_c']:.2f}, s={avg['loss_s']:.2f}, id_p={avg['loss_id_p']:.2f}, "
                f"pha={avg['loss_id_pha']:.2f}, gp={avg['loss_gan_p']:.2f}, gf={avg['loss_gan_f']:.2f}) | "
                f"Dp={avg['loss_dp']:.3f} Df={avg['loss_df']:.3f} | lr={lr:.2e} | "
                f"s/it={s_it:.3f} (data={d_it:.3f}) | vram={vram:.2f}GB | eta={eta_h:.2f}h"
            )
            row = {"step": step, **{k: round(v, 5) for k, v in avg.items()},
                   "lr": f"{lr:.6e}", "sec_per_iter": round(s_it, 4), "data_sec": round(d_it, 4), "vram_gb": round(vram, 2)}
            append_csv(loss_csv, row, fields)
            if tb_writer is not None:
                for k, v in avg.items():
                    tb_writer.add_scalar(f"c2h/{k}", v, step)
                tb_writer.add_scalar("c2h/lr", lr, step)
            if sw is not None:
                sw.log({f"c2h/{k}": v for k, v in avg.items()} | {
                    "c2h/lr": lr, "c2h/sec_per_iter": s_it, "c2h/vram_gb": vram,
                }, step=step)
            t_win = time.perf_counter()
            acc = {k: 0.0 for k in acc}
            data_sum, cnt = 0.0, 0

        # Curriculum snapshots (matching official stylized150, 160, 170, 180, 190)
        for s_idx, target_s in enumerate(snap_steps):
            if step == target_s:
                atomic_torch_save(clean_state_dict(gen.state_dict()), snap_paths[s_idx])
                logger.info(f"[Stage1:C2H] Saved curriculum snapshot {snap_paths[s_idx].name} @ step {step}")

        if step % args.c2h_vis_freq == 0 or step == args.c2h_iters:
            gen.eval()
            with torch.no_grad():
                p_out, _, _, _, p_cc, p_ss, _, _ = gen(probe_c_t, probe_s_t)
            step_dir = vis_dir / f"step_{step:06d}"
            saved = []
            for k in range(probe_c_t.shape[0]):
                op = step_dir / f"probe_{k:02d}_C_S_Out_CC_SS.png"
                save_strip([probe_c_t[k], probe_s_t[k], p_out[k], p_cc[k], p_ss[k]], op, max_width=1600)
                saved.append(op)
            curve_p = s1_dir / "curves_c2h.png"
            plot_c2h_curves(loss_csv, curve_p)
            if sw is not None:
                sw.log_images("c2h/samples", saved, step=step, max_items=4)
                if curve_p.is_file():
                    sw.log_images("c2h/curves", [curve_p], step=step, max_items=1)
            t_win = time.perf_counter()

        if step % args.save_freq == 0 or step == args.c2h_iters:
            atomic_torch_save({
                "step": step,
                "gen": clean_state_dict(gen.state_dict()),
                "d_p": clean_state_dict(d_p.state_dict()),
                "d_f": clean_state_dict(d_f.state_dict()),
                "opt_g": opt_g.state_dict(),
                "opt_dp": opt_dp.state_dict(),
                "opt_df": opt_df.state_dict(),
            }, resume_path)
            logger.info(f"[Stage1:C2H] Saved rolling resume @ step {step}")

    atomic_torch_save(clean_state_dict(gen.state_dict()), final_c2h)
    for sp in snap_paths:
        if not sp.is_file():
            shutil.copy2(final_c2h, sp)
    logger.info(f"[Stage1:C2H] Done! Saved final C2H -> {final_c2h}")
    del gen, d_p, d_f, opt_g, opt_dp, opt_df
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return final_c2h, snap_paths


# ---------------------------------------------------------------------------
# Compact Stylized Negative Bank (from 5 C2H snapshots for Curriculum ContrastLoss)
# ---------------------------------------------------------------------------

def build_negative_bank(
    args: argparse.Namespace,
    snap_paths: List[Path],
    clear_paths: List[str],
    style_paths: List[str],
    out_dir: Path,
    device: torch.device,
    logger: logging.Logger,
) -> List[Path]:
    bank_root = out_dir / "stylized_bank"
    dirs = [bank_root / f"s{i + 1}" for i in range(5)]
    done_flag = bank_root / ".bank_ok"
    if done_flag.is_file() and all(d.is_dir() and len(list(d.glob("*.png"))) >= args.bank_size for d in dirs):
        logger.info(f"[Bank] Reusing existing 5-snapshot negative bank ({args.bank_size} imgs/slot) at {bank_root}")
        return dirs

    t0 = time.perf_counter()
    gen = MDSTNet().to(device).eval()
    bs = max(4, args.c2h_batch_size)
    cs = args.h2c_crop_size
    rng = random.Random(args.seed + 777)

    for s_idx, (sp_ckpt, dst_dir) in enumerate(zip(snap_paths, dirs)):
        dst_dir.mkdir(parents=True, exist_ok=True)
        existing = len(list(dst_dir.glob("*.png")))
        if existing >= args.bank_size:
            continue
        gen.load_state_dict(torch.load(sp_ckpt, map_location=device), strict=True)
        gen.eval()
        idx_out = existing
        while idx_out < args.bank_size:
            cur_bs = min(bs, args.bank_size - idx_out)
            c_list, s_list = [], []
            for _ in range(cur_bs):
                cp = clear_paths[rng.randint(0, len(clear_paths) - 1)]
                sp = style_paths[rng.randint(0, len(style_paths) - 1)]
                c_list.append(_u8_hwc_to_tensor(_resize_and_random_crop(_read_rgb_u8(cp), cs, (args.resize_short_min, args.resize_short_max))))
                s_list.append(_u8_hwc_to_tensor(_resize_and_random_crop(_read_rgb_u8(sp), cs, (args.resize_short_min, args.resize_short_max))))
            ct = torch.stack(c_list, dim=0).to(device)
            st = torch.stack(s_list, dim=0).to(device)
            out = c2h_stylize_only(gen, ct, st).cpu()
            for j in range(cur_bs):
                arr = (out[j].permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
                cv2.imwrite(str(dst_dir / f"neg_{idx_out:05d}.png"), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
                idx_out += 1
        logger.info(f"[Bank] Generated slot s{s_idx + 1}: {idx_out} stylized {cs}x{cs} PNGs from {sp_ckpt.name}")

    done_flag.write_text(f"bank_size={args.bank_size} crop={cs}\n", encoding="utf-8")
    logger.info(f"[Bank] Completed 5x{args.bank_size} stylized negative bank in {time.perf_counter() - t0:.1f}s")
    del gen
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return dirs


# ---------------------------------------------------------------------------
# Stage 2: C2C (Teacher Encoder Ten + Shared Decoder Tde Clear Reconstruction)
# ---------------------------------------------------------------------------

def run_stage2_c2c(
    args: argparse.Namespace,
    clear_paths: List[str],
    out_dir: Path,
    device: torch.device,
    logger: logging.Logger,
    vgg: VGG19,
    step_offset: int,
    tb_writer=None,
    sw: Optional[SwanLabTracker] = None,
) -> Tuple[Path, Path]:
    s2_dir = out_dir / "stage2_c2c"
    w_dir = s2_dir / "weights"
    vis_dir = s2_dir / "val_samples"
    resume_dir = out_dir / "resume"
    for d in (s2_dir, w_dir, vis_dir, resume_dir):
        d.mkdir(parents=True, exist_ok=True)

    final_ten = out_dir / "final_weights" / "Ten.pth"
    final_tde = out_dir / "final_weights" / "Tde.pth"
    best_ssim_ten = w_dir / "Ten_Best_SSIM.pth"
    best_ssim_tde = w_dir / "Tde_Best_SSIM.pth"
    loss_csv = s2_dir / "loss_c2c.csv"
    val_csv = s2_dir / "val_c2c.csv"
    resume_path = resume_dir / "c2c_resume_latest.pth"

    data_root = Path(args.data_root)
    val_meta = data_root / "synthetic" / args.val_meta
    val_ds = PairedMaritimeEvalDataset(
        dataroot_lq=str(data_root / "synthetic" / "val" / "gt"),
        dataroot_gt=str(data_root / "synthetic" / "val" / "gt"),
        meta_info_file=str(val_meta) if val_meta.exists() else None,
        input_norm="none",
        max_samples=args.val_max_samples,
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=min(2, args.num_workers), pin_memory=(device.type == "cuda"))

    ds = ClearImageCropDataset(
        clear_paths=clear_paths,
        crop_size=args.h2c_crop_size,
        short_range=(args.resize_short_min, args.resize_short_max),
        use_hflip=True,
        enlarge_ratio=8,
    )
    loader = DataLoader(
        ds,
        batch_size=args.c2c_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=2 if args.num_workers > 0 else None,
        worker_init_fn=make_worker_init_fn(args.seed + 202),
    )

    ten = DSNet.Encoder().to(device).train()
    tde = DSNet.Decoder().to(device).train()
    n_ten = sum(p.numel() for p in ten.parameters())
    n_tde = sum(p.numel() for p in tde.parameters())
    logger.info(
        f"[Stage2:C2C] params: Ten={n_ten:,}, Tde={n_tde:,}, total={n_ten + n_tde:,} ({(n_ten + n_tde)/1e6:.2f}M) | "
        f"iters={args.c2c_iters}, bs={args.c2c_batch_size}, crop={args.h2c_crop_size}, lr={args.c2c_lr}, val={len(val_ds)}"
    )

    opt_ten = torch.optim.Adam(ten.parameters(), lr=args.c2c_lr, betas=(0.5, 0.999))
    opt_tde = torch.optim.Adam(tde.parameters(), lr=args.c2c_lr, betas=(0.5, 0.999))

    start_step, best_psnr, best_ssim = 0, -1.0, -1.0
    if args.resume != "none" and resume_path.is_file():
        ck = torch.load(resume_path, map_location=device)
        ten.load_state_dict(ck["ten"], strict=True)
        tde.load_state_dict(ck["tde"], strict=True)
        opt_ten.load_state_dict(ck["opt_ten"])
        opt_tde.load_state_dict(ck["opt_tde"])
        start_step = int(ck["step"])
        best_psnr = float(ck.get("best_psnr", -1.0))
        best_ssim = float(ck.get("best_ssim", -1.0))
        logger.info(f"[Stage2:C2C] Resumed from step {start_step}/{args.c2c_iters} (best_psnr={best_psnr:.2f})")
        trim_csv_after_step(loss_csv, "step", start_step, logger)
        trim_csv_after_step(val_csv, "step", start_step, logger)
    elif args.resume != "none" and final_ten.is_file() and final_tde.is_file():
        logger.info(f"[Stage2:C2C] Found completed {final_ten} & {final_tde}; skipping.")
        return final_ten, final_tde

    if start_step >= args.c2c_iters:
        if not final_ten.is_file():
            atomic_torch_save(clean_state_dict(ten.state_dict()), final_ten)
            atomic_torch_save(clean_state_dict(tde.state_dict()), final_tde)
        logger.info("[Stage2:C2C] Already completed target iterations.")
        return final_ten, final_tde

    decay_start = args.c2c_iters // 2  # official: decay_epoch=50 / num_epoch=100
    l_fields = ["step", "loss", "loss_l1", "loss_per", "lr", "sec_per_iter", "data_sec", "vram_gb"]
    v_fields = ["step", "psnr", "ssim", "best_psnr", "best_ssim"]

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    it = iter(loader)
    t_win = time.perf_counter()
    s_tot = s_l1 = s_per = d_sum = 0.0
    cnt = consec_bad = 0

    for step in range(start_step + 1, args.c2c_iters + 1):
        ten.train()
        tde.train()
        lr = get_linear_decay_lr(step, args.c2c_iters, decay_start, args.c2c_lr, min_lr=1e-6)
        for pg in opt_ten.param_groups:
            pg["lr"] = lr
        for pg in opt_tde.param_groups:
            pg["lr"] = lr

        td0 = time.perf_counter()
        try:
            x = next(it)
        except StopIteration:
            it = iter(loader)
            x = next(it)
        d_sum += time.perf_counter() - td0

        x = x.to(device, non_blocking=True)
        feat, x1, x2 = ten(x)
        out = tde(feat, x1, x2)
        loss_l1 = F.l1_loss(out, x) * 1.0
        loss_per = vgg_perceptual_from_feats(vgg(out), vgg(x)) * 0.1
        loss = loss_l1 + loss_per

        if not torch.isfinite(loss):
            consec_bad += 1
            opt_ten.zero_grad(set_to_none=True); opt_tde.zero_grad(set_to_none=True)
            logger.warning(f"[Stage2:C2C] step {step}: non-finite loss (streak={consec_bad}/20); skipping.")
            if consec_bad >= 20:
                raise RuntimeError("Stage2 C2C aborted after 20 consecutive non-finite steps.")
            continue

        opt_ten.zero_grad(set_to_none=True)
        opt_tde.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            gn = float(nn.utils.clip_grad_norm_(list(ten.parameters()) + list(tde.parameters()), args.grad_clip).item())
            if not math.isfinite(gn):
                consec_bad += 1
                opt_ten.zero_grad(set_to_none=True); opt_tde.zero_grad(set_to_none=True)
                continue
        consec_bad = 0
        opt_ten.step()
        opt_tde.step()

        s_tot += float(loss.item())
        s_l1 += float(loss_l1.item())
        s_per += float(loss_per.item())
        cnt += 1

        if step % args.log_freq == 0 or step == 1 or step == args.c2c_iters:
            dt = time.perf_counter() - t_win
            s_it = dt / max(1, cnt)
            d_it = d_sum / max(1, cnt)
            at, al1, ap = s_tot / max(1, cnt), s_l1 / max(1, cnt), s_per / max(1, cnt)
            vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            eta_h = (args.c2c_iters - step) * s_it / 3600.0
            logger.info(
                f"[Stage2:C2C] step {step:>6d}/{args.c2c_iters} | loss={at:.5f} (l1={al1:.5f}, per={ap:.5f}) | "
                f"lr={lr:.2e} | s/it={s_it:.3f} (data={d_it:.3f}) | vram={vram:.2f}GB | eta={eta_h:.2f}h"
            )
            append_csv(loss_csv, {
                "step": step, "loss": round(at, 6), "loss_l1": round(al1, 6), "loss_per": round(ap, 6),
                "lr": f"{lr:.6e}", "sec_per_iter": round(s_it, 4), "data_sec": round(d_it, 4), "vram_gb": round(vram, 2),
            }, l_fields)
            g_step = step_offset + step
            if tb_writer is not None:
                tb_writer.add_scalar("c2c/loss", at, step)
                tb_writer.add_scalar("c2c/loss_l1", al1, step)
                tb_writer.add_scalar("c2c/loss_per", ap, step)
            if sw is not None:
                sw.log({"c2c/loss": at, "c2c/loss_l1": al1, "c2c/loss_per": ap, "c2c/lr": lr, "c2c/sec_per_iter": s_it, "c2c/vram_gb": vram}, step=g_step)
            t_win = time.perf_counter()
            s_tot = s_l1 = s_per = d_sum = 0.0
            cnt = 0

        if step % args.c2c_val_freq == 0 or step == args.c2c_iters:
            tv0 = time.perf_counter()
            ten.eval(); tde.eval()
            psnrs, ssims, saved = [], [], []
            sdir = vis_dir / f"step_{step:06d}"
            with torch.no_grad():
                for idx_v, (xv, yv, rels) in enumerate(val_loader):
                    xv = xv.to(device, non_blocking=True)
                    yv = yv.to(device, non_blocking=True)
                    pv = forward_dsnet_padded_or_tiled(ten, tde, xv)
                    psnrs.append(calc_psnr_rgb(pv, yv))
                    ssims.append(calc_ssim_rgb(pv, yv))
                    if idx_v < 4:
                        nm = rels[0] if isinstance(rels, (list, tuple)) else str(rels)
                        op = sdir / f"{idx_v:02d}_{Path(nm).stem}.png"
                        save_strip([xv, pv], op, max_width=1600)
                        saved.append(op)
            mp, ms = float(np.mean(psnrs)), float(np.mean(ssims))
            is_best = mp > best_psnr
            if is_best:
                best_psnr = mp
                atomic_torch_save(clean_state_dict(ten.state_dict()), final_ten)
                atomic_torch_save(clean_state_dict(tde.state_dict()), final_tde)
            if ms > best_ssim:
                best_ssim = ms
                atomic_torch_save(clean_state_dict(ten.state_dict()), best_ssim_ten)
                atomic_torch_save(clean_state_dict(tde.state_dict()), best_ssim_tde)
            logger.info(
                f"[Stage2:C2C][VAL] step {step:>6d} ({time.perf_counter()-tv0:.1f}s) | "
                f"recon PSNR={mp:.4f} dB / SSIM={ms:.5f} | best={best_psnr:.4f} dB {'*BEST*' if is_best else ''}"
            )
            append_csv(val_csv, {
                "step": step, "psnr": round(mp, 4), "ssim": round(ms, 5),
                "best_psnr": round(best_psnr, 4), "best_ssim": round(best_ssim, 5),
            }, v_fields)
            curve_p = s2_dir / "curves_c2c.png"
            plot_c2c_curves(loss_csv, val_csv, curve_p)
            g_step = step_offset + step
            if tb_writer is not None:
                tb_writer.add_scalar("c2c_val/psnr", mp, step)
                tb_writer.add_scalar("c2c_val/ssim", ms, step)
            if sw is not None:
                sw.log({"c2c_val/psnr": mp, "c2c_val/ssim": ms, "c2c_val/best_psnr": best_psnr}, step=g_step)
                sw.log_images("c2c/val_samples", saved, step=g_step, max_items=4)
                if curve_p.is_file():
                    sw.log_images("c2c/curves", [curve_p], step=g_step, max_items=1)
            t_win = time.perf_counter()

        if step % args.save_freq == 0 or step == args.c2c_iters:
            atomic_torch_save({
                "step": step,
                "ten": clean_state_dict(ten.state_dict()),
                "tde": clean_state_dict(tde.state_dict()),
                "opt_ten": opt_ten.state_dict(),
                "opt_tde": opt_tde.state_dict(),
                "best_psnr": best_psnr,
                "best_ssim": best_ssim,
            }, resume_path)

    if not final_ten.is_file():
        atomic_torch_save(clean_state_dict(ten.state_dict()), final_ten)
        atomic_torch_save(clean_state_dict(tde.state_dict()), final_tde)
    logger.info(f"[Stage2:C2C] Done! best_recon_psnr={best_psnr:.4f} dB -> {final_ten}, {final_tde}")
    del ten, tde, opt_ten, opt_tde
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return final_ten, final_tde


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_paired(
    enc: nn.Module,
    dec: nn.Module,
    loader: DataLoader,
    device: torch.device,
    per_image_csv: Optional[Path] = None,
    sample_dir: Optional[Path] = None,
    max_samples_save: int = 8,
) -> Tuple[float, float]:
    enc.eval(); dec.eval()
    psnrs, ssims, rows = [], [], []
    for idx, (x, y, rels) in enumerate(loader):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        pred = forward_dsnet_padded_or_tiled(enc, dec, x)
        pv, sv = calc_psnr_rgb(pred, y), calc_ssim_rgb(pred, y)
        psnrs.append(pv); ssims.append(sv)
        name = rels[0] if isinstance(rels, (list, tuple)) else str(rels)
        rows.append({"image": name, "psnr": round(pv, 4), "ssim": round(sv, 5)})
        if sample_dir is not None and idx < max_samples_save:
            save_strip([x, pred, y], sample_dir / f"{idx:02d}_{Path(name).stem}.png", max_width=1920)
    if per_image_csv is not None and rows:
        per_image_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(per_image_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["image", "psnr", "ssim"])
            w.writeheader(); w.writerows(rows)
    return float(np.mean(psnrs)), float(np.mean(ssims))


@torch.no_grad()
def evaluate_real_hazy(
    enc: nn.Module,
    dec: nn.Module,
    loader: DataLoader,
    device: torch.device,
    per_image_csv: Optional[Path] = None,
    sample_dir: Optional[Path] = None,
    max_samples_save: int = 10,
    use_pyiqa: bool = False,
) -> Dict[str, float]:
    enc.eval(); dec.eval()
    iqa = {}
    if use_pyiqa:
        try:
            import pyiqa
            for mn in ("musiq", "niqe", "clipiqa"):
                try:
                    iqa[mn] = pyiqa.create_metric(mn, device=device)
                except Exception:
                    pass
        except ImportError:
            pass
    agg: Dict[str, List[float]] = {"mean_dl1": [], "delta_sky_br": [], "sky_br_in": [], "sky_br_out": []}
    for k in iqa:
        agg[k] = []
    rows = []
    for idx, (xn, xr, rels) in enumerate(loader):
        xn = xn.to(device, non_blocking=True)
        xr = xr.to(device, non_blocking=True)
        pred = forward_dsnet_padded_or_tiled(enc, dec, xn)
        dl1 = float((pred - xr).abs().mean().item())
        bri = calc_upper_sky_b_minus_r(xr)
        bro = calc_upper_sky_b_minus_r(pred)
        dbr = bro - bri
        name = rels[0] if isinstance(rels, (list, tuple)) else str(rels)
        row: Dict[str, object] = {
            "image": name, "mean_dl1": round(dl1, 5),
            "sky_br_in": round(bri, 5), "sky_br_out": round(bro, 5), "delta_sky_br": round(dbr, 5),
        }
        agg["mean_dl1"].append(dl1); agg["sky_br_in"].append(bri)
        agg["sky_br_out"].append(bro); agg["delta_sky_br"].append(dbr)
        for k, fn in iqa.items():
            try:
                v = float(fn(pred).item())
                row[k] = round(v, 4); agg[k].append(v)
            except Exception:
                row[k] = ""
        rows.append(row)
        if sample_dir is not None and idx < max_samples_save:
            safe = name.replace("/", "__")
            save_strip([xr, pred], sample_dir / f"{idx:02d}_{Path(safe).stem}.png", max_width=1920)
    if per_image_csv is not None and rows:
        per_image_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(per_image_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    return {k: round(float(np.mean(v)), 5) for k, v in agg.items() if v}


# ---------------------------------------------------------------------------
# Stage 3: H2C (Student Encoder Sen with Frozen Ten/Tde + Curriculum ContrastLoss)
# ---------------------------------------------------------------------------

def run_stage3_h2c(
    args: argparse.Namespace,
    clear_paths: List[str],
    style_paths: List[str],
    c2h_path: Optional[Path],
    ten_path: Path,
    tde_path: Path,
    neg_bank_dirs: List[Path],
    out_dir: Path,
    device: torch.device,
    logger: logging.Logger,
    vgg: VGG19,
    step_offset: int,
    tb_writer=None,
    sw: Optional[SwanLabTracker] = None,
) -> Dict[str, Path]:
    s3_dir = out_dir / "stage3_h2c"
    vis_dir = s3_dir / "val_samples"
    sanity_dir = s3_dir / "synth_sanity"
    resume_dir = out_dir / "resume"
    fw_dir = out_dir / "final_weights"
    for d in (s3_dir, vis_dir, sanity_dir, resume_dir, fw_dir):
        d.mkdir(parents=True, exist_ok=True)

    best_psnr_p = fw_dir / "Sen_best_psnr.pth"
    best_ssim_p = fw_dir / "Sen_best_ssim.pth"
    final_sen_p = fw_dir / "Sen_final.pth"
    canon_sen_p = fw_dir / "Sen.pth"  # mirrors best PSNR for drop-in infer_worker.py compatibility
    loss_csv = s3_dir / "loss_h2c.csv"
    val_csv = s3_dir / "val_h2c.csv"
    resume_path = resume_dir / "h2c_resume_latest.pth"

    data_root = Path(args.data_root)
    m6_ds = None
    if args.haze_source in ("m6", "hybrid"):
        m6_ds = OnlineMaritimeHazePairDataset(
            dataroot_gt=str(data_root / "synthetic" / "train" / "gt"),
            dataroot_depth=str(data_root / "synthetic" / "train" / "depth"),
            meta_info_file=str(data_root / "synthetic" / "meta_info_train.txt"),
            priors_json=args.priors_json,
            synth_method="M6_maritime_wide_online",
            synth_kwargs=dict(DEFAULT_020A_SYNTH_KWARGS),
            resize_short_side_range=(args.resize_short_min, args.resize_short_max),
            max_synth_long_side=1600,
            crop_size=args.h2c_crop_size,
            use_hflip=True,
            use_rot=False,
            input_norm="none",
            enlarge_ratio=8,
        )

    train_ds = H2CTrainDataset(
        haze_source=args.haze_source,
        clear_paths=clear_paths,
        style_paths=style_paths,
        neg_bank_dirs=neg_bank_dirs,
        m6_ds=m6_ds,
        m6_prob=args.m6_prob,
        crop_size=args.h2c_crop_size,
        short_range=(args.resize_short_min, args.resize_short_max),
        use_hflip=True,
        enlarge_ratio=10,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.h2c_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=2 if args.num_workers > 0 else None,
        worker_init_fn=make_worker_init_fn(args.seed + 303),
    )

    val_meta = data_root / "synthetic" / args.val_meta
    syn_val_ds = PairedMaritimeEvalDataset(
        dataroot_lq=str(data_root / "synthetic" / "val" / "lq"),
        dataroot_gt=str(data_root / "synthetic" / "val" / "gt"),
        meta_info_file=str(val_meta) if val_meta.exists() else None,
        input_norm="none",
        max_samples=args.val_max_samples,
    )
    syn_val_loader = DataLoader(syn_val_ds, batch_size=1, shuffle=False, num_workers=min(2, args.num_workers), pin_memory=(device.type == "cuda"))

    real_val_ds = UnpairedRealHazyDataset(root=str(data_root / "real_hazy" / "val"), crop_size=None, train=False, input_norm="none")
    if args.val_max_samples is not None and args.val_max_samples > 0:
        real_val_ds.paths = real_val_ds.paths[: args.val_max_samples]
    real_val_loader = DataLoader(real_val_ds, batch_size=1, shuffle=False, num_workers=min(2, args.num_workers), pin_memory=(device.type == "cuda"))

    # Frozen C2H generator for online style transfer
    gen_c2h: Optional[MDSTNet] = None
    if args.haze_source in ("c2h", "hybrid"):
        assert c2h_path is not None and c2h_path.is_file(), f"Missing C2H.pth at {c2h_path}"
        gen_c2h = MDSTNet().to(device).eval()
        gen_c2h.load_state_dict(torch.load(c2h_path, map_location=device), strict=True)
        for p in gen_c2h.parameters():
            p.requires_grad = False

    # Frozen Teacher Ten & Shared Decoder Tde
    ten = DSNet.Encoder().to(device).eval()
    tde = DSNet.Decoder().to(device).eval()
    ten.load_state_dict(torch.load(ten_path, map_location=device), strict=True)
    tde.load_state_dict(torch.load(tde_path, map_location=device), strict=True)
    for p in list(ten.parameters()) + list(tde.parameters()):
        p.requires_grad = False

    # Trainable Student Encoder Sen + EMA copy
    sen = DSNet.Encoder().to(device).train()
    sen_ema = copy.deepcopy(sen).to(device).eval()
    for p in sen_ema.parameters():
        p.requires_grad = False

    n_sen = sum(p.numel() for p in sen.parameters())
    logger.info(
        f"[Stage3:H2C] Sen params={n_sen:,} ({n_sen/1e6:.2f}M) | haze_source={args.haze_source} "
        f"(neg_bank_slots={len(train_ds.neg_lists)}) | iters={args.h2c_iters}, bs={args.h2c_batch_size}, "
        f"crop={args.h2c_crop_size}, lr={args.h2c_lr}, syn_val={len(syn_val_ds)}, real_val={len(real_val_ds)}"
    )

    opt_sen = torch.optim.Adam(sen.parameters(), lr=args.h2c_lr, betas=(0.5, 0.999))
    start_step, best_psnr, best_ssim, best_src = 0, -1.0, -1.0, "raw"

    if args.resume != "none" and resume_path.is_file():
        ck = torch.load(resume_path, map_location=device)
        sen.load_state_dict(ck["sen"], strict=True)
        sen_ema.load_state_dict(ck["sen_ema"], strict=True)
        opt_sen.load_state_dict(ck["opt_sen"])
        start_step = int(ck["step"])
        best_psnr = float(ck.get("best_psnr", -1.0))
        best_ssim = float(ck.get("best_ssim", -1.0))
        best_src = str(ck.get("best_src", "raw"))
        logger.info(f"[Stage3:H2C] Resumed from step {start_step}/{args.h2c_iters} (best_psnr={best_psnr:.4f} [{best_src}])")
        trim_csv_after_step(loss_csv, "step", start_step, logger)
        trim_csv_after_step(val_csv, "step", start_step, logger)

    if start_step >= args.h2c_iters:
        if not final_sen_p.is_file():
            atomic_torch_save(clean_state_dict(sen.state_dict()), final_sen_p)
        if not best_psnr_p.is_file():
            shutil.copy2(final_sen_p, best_psnr_p)
        if not canon_sen_p.is_file():
            shutil.copy2(best_psnr_p, canon_sen_p)
        return {"sen_best_psnr": best_psnr_p, "sen_best_ssim": best_ssim_p, "sen_final": final_sen_p}

    # Save 6 visual online haze-pair sanity samples on fresh start
    sanity_json = s3_dir / "synth_sanity.json"
    if not sanity_json.is_file():
        s_paths, dl1s = [], []
        for k in range(min(6, len(train_ds))):
            cg, sm, is_m6, _ = train_ds[k * max(1, len(clear_paths) // 6)]
            cg_b = cg.unsqueeze(0).to(device)
            sm_b = sm.unsqueeze(0).to(device)
            hz_b = sm_b if is_m6 else c2h_stylize_only(gen_c2h, cg_b, sm_b)  # type: ignore[arg-type]
            d = float((hz_b - cg_b).abs().mean().item())
            dl1s.append(d)
            op = sanity_dir / f"pair_{k:02d}_{'m6' if is_m6 else 'c2h'}_dl1_{d:.3f}.png"
            save_strip([hz_b, cg_b] if is_m6 else [cg_b, sm_b, hz_b], op, max_width=1280)
            s_paths.append(op)
        s_info = {"haze_source": args.haze_source, "mean_dl1": round(float(np.mean(dl1s)), 5), "n": len(dl1s)}
        sanity_json.write_text(json.dumps(s_info, indent=2), encoding="utf-8")
        logger.info(f"[Stage3:H2C][SynthSanity] {s_info} (saved {len(s_paths)} PNGs)")
        if sw is not None:
            sw.log_images("h2c/synth_sanity", s_paths, step=step_offset, max_items=4)

    decay_start = args.h2c_iters // 4  # official configs_trainH2C.py: decay_epoch=50 / num_epoch=200
    l_fields = ["step", "loss", "loss_l1", "loss_self_per", "loss_per", "loss_cl", "lr", "sec_per_iter", "data_sec", "vram_gb"]
    v_fields = ["step", "syn_psnr_raw", "syn_ssim_raw", "syn_psnr_ema", "syn_ssim_ema", "best_psnr", "best_ssim", "best_src", "real_dl1", "real_delta_sky_br"]

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    it = iter(train_loader)
    t_win = time.perf_counter()
    s_tot = s_l1 = s_sp = s_per = s_cl = d_sum = 0.0
    cnt = consec_bad = 0

    for step in range(start_step + 1, args.h2c_iters + 1):
        sen.train()  # fixes upstream bug where encoder stayed in eval() after first val!
        ten.eval()
        tde.eval()
        lr = get_linear_decay_lr(step, args.h2c_iters, decay_start, args.h2c_lr, min_lr=1e-6)
        for pg in opt_sen.param_groups:
            pg["lr"] = lr

        td0 = time.perf_counter()
        try:
            clear, style_or_m6, is_m6_flags, negs = next(it)
        except StopIteration:
            it = iter(train_loader)
            clear, style_or_m6, is_m6_flags, negs = next(it)
        d_sum += time.perf_counter() - td0

        clear = clear.to(device, non_blocking=True)
        style_or_m6 = style_or_m6.to(device, non_blocking=True)
        negs = negs.to(device, non_blocking=True)  # [B, 5, 3, H, W]

        # Produce hazy input `x`
        if args.haze_source == "m6":
            x = style_or_m6
        elif args.haze_source == "c2h":
            x = c2h_stylize_only(gen_c2h, clear, style_or_m6)  # type: ignore[arg-type]
        else:
            x = style_or_m6.clone()
            mask_c2h = (is_m6_flags == 0).to(device)
            if mask_c2h.any():
                x[mask_c2h] = c2h_stylize_only(gen_c2h, clear[mask_c2h], style_or_m6[mask_c2h])  # type: ignore[arg-type]

        feat, x1, x2 = sen(x)
        with torch.no_grad():
            feat_gt, x1_gt, x2_gt = ten(clear)
        out = tde(feat, x1, x2)

        # Shared single VGG19 forward passes (identical math to upstream, 2x fewer passes)
        a_vgg = vgg(out)
        with torch.no_grad():
            p_vgg = vgg(clear)
            inp_vgg = vgg(x)
            neg_vggs = [vgg(negs[:, k]) for k in range(5)]

        cur_w = curriculum_weights_official(max(0.0, best_psnr), cl_lambda=args.cl_lambda)
        loss_l1 = F.l1_loss(out, clear) * 10.0
        loss_sp = calc_self_perceptual_loss([x1, x2, feat], [x1_gt, x2_gt, feat_gt]) * 1.0
        loss_per = vgg_perceptual_from_feats(a_vgg, p_vgg) * 1.0
        loss_cl = vgg_contrast_from_feats(a_vgg, p_vgg, inp_vgg, neg_vggs, cur_w) * 0.1
        loss = loss_l1 + loss_sp + loss_per + loss_cl

        if not torch.isfinite(loss):
            consec_bad += 1
            opt_sen.zero_grad(set_to_none=True)
            logger.warning(f"[Stage3:H2C] step {step}: non-finite loss (streak={consec_bad}/20); skipping.")
            if consec_bad >= 20:
                raise RuntimeError("Stage3 H2C aborted after 20 consecutive non-finite steps.")
            continue

        opt_sen.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            gn = float(nn.utils.clip_grad_norm_(sen.parameters(), args.grad_clip).item())
            if not math.isfinite(gn):
                consec_bad += 1
                opt_sen.zero_grad(set_to_none=True)
                continue
        consec_bad = 0
        opt_sen.step()
        update_ema(sen_ema, sen, args.ema_decay)

        s_tot += float(loss.item())
        s_l1 += float(loss_l1.item())
        s_sp += float(loss_sp.item())
        s_per += float(loss_per.item())
        s_cl += float(loss_cl.item())
        cnt += 1

        if step % args.log_freq == 0 or step == 1 or step == args.h2c_iters:
            dt = time.perf_counter() - t_win
            s_it = dt / max(1, cnt)
            d_it = d_sum / max(1, cnt)
            at, al1, asp, ap, acl = s_tot / cnt, s_l1 / cnt, s_sp / cnt, s_per / cnt, s_cl / cnt
            vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            eta_h = (args.h2c_iters - step) * s_it / 3600.0
            logger.info(
                f"[Stage3:H2C] step {step:>6d}/{args.h2c_iters} | loss={at:.4f} "
                f"(10*l1={al1:.4f}, self={asp:.4f}, per={ap:.4f}, 0.1*cl={acl:.4f}) | "
                f"lr={lr:.2e} | s/it={s_it:.3f} (data={d_it:.3f}) | vram={vram:.2f}GB | eta={eta_h:.2f}h"
            )
            append_csv(loss_csv, {
                "step": step, "loss": round(at, 5), "loss_l1": round(al1, 5),
                "loss_self_per": round(asp, 5), "loss_per": round(ap, 5), "loss_cl": round(acl, 5),
                "lr": f"{lr:.6e}", "sec_per_iter": round(s_it, 4), "data_sec": round(d_it, 4), "vram_gb": round(vram, 2),
            }, l_fields)
            g_step = step_offset + step
            if tb_writer is not None:
                tb_writer.add_scalar("h2c/loss", at, step)
                tb_writer.add_scalar("h2c/loss_l1", al1, step)
                tb_writer.add_scalar("h2c/loss_self_per", asp, step)
                tb_writer.add_scalar("h2c/loss_per", ap, step)
                tb_writer.add_scalar("h2c/loss_cl", acl, step)
            if sw is not None:
                sw.log({
                    "h2c/loss": at, "h2c/loss_l1": al1, "h2c/loss_self_per": asp,
                    "h2c/loss_per": ap, "h2c/loss_cl": acl, "h2c/lr": lr,
                    "h2c/sec_per_iter": s_it, "h2c/data_sec": d_it, "h2c/vram_gb": vram,
                }, step=g_step)
            t_win = time.perf_counter()
            s_tot = s_l1 = s_sp = s_per = s_cl = d_sum = 0.0
            cnt = 0

        if step % args.h2c_val_freq == 0 or step == args.h2c_iters:
            tv0 = time.perf_counter()
            pr, sr = evaluate_paired(sen, tde, syn_val_loader, device)
            syn_sdir = vis_dir / f"step_{step:06d}_syn"
            real_sdir = vis_dir / f"step_{step:06d}_real"
            pe, se = evaluate_paired(
                sen_ema, tde, syn_val_loader, device,
                sample_dir=syn_sdir if args.save_val_samples else None, max_samples_save=4,
            )
            use_ema_cur = pe >= pr
            eval_enc = sen_ema if use_ema_cur else sen
            rstats = evaluate_real_hazy(
                eval_enc, tde, real_val_loader, device,
                sample_dir=real_sdir if args.save_val_samples else None, max_samples_save=4, use_pyiqa=False,
            )
            cand_p, cand_s, cand_src = (pe, se, "ema") if use_ema_cur else (pr, sr, "raw")
            new_bp = cand_p > best_psnr
            if new_bp:
                best_psnr, best_src = cand_p, cand_src
                sd = clean_state_dict(eval_enc.state_dict())
                atomic_torch_save(sd, best_psnr_p)
                atomic_torch_save(sd, canon_sen_p)
            cand_s_max, cand_s_enc = (se, sen_ema) if se >= sr else (sr, sen)
            if cand_s_max > best_ssim:
                best_ssim = cand_s_max
                atomic_torch_save(clean_state_dict(cand_s_enc.state_dict()), best_ssim_p)

            rdl1 = float(rstats.get("mean_dl1", 0.0))
            rsky = float(rstats.get("delta_sky_br", 0.0))
            logger.info(
                f"[Stage3:H2C][VAL] step {step:>6d} ({time.perf_counter()-tv0:.1f}s) | "
                f"syn raw={pr:.4f}/{sr:.4f}, ema={pe:.4f}/{se:.4f} (best={best_psnr:.4f} [{best_src}]) | "
                f"real dL1={rdl1:.4f}, Δsky(B-R)={rsky:+.4f} {'*BEST*' if new_bp else ''}"
            )
            append_csv(val_csv, {
                "step": step, "syn_psnr_raw": round(pr, 4), "syn_ssim_raw": round(sr, 5),
                "syn_psnr_ema": round(pe, 4), "syn_ssim_ema": round(se, 5),
                "best_psnr": round(best_psnr, 4), "best_ssim": round(best_ssim, 5), "best_src": best_src,
                "real_dl1": round(rdl1, 5), "real_delta_sky_br": round(rsky, 5),
            }, v_fields)
            curve_p = s3_dir / "curves_h2c.png"
            plot_h2c_curves(loss_csv, val_csv, curve_p)
            g_step = step_offset + step
            if tb_writer is not None:
                tb_writer.add_scalar("h2c_val/syn_psnr_raw", pr, step)
                tb_writer.add_scalar("h2c_val/syn_psnr_ema", pe, step)
                tb_writer.add_scalar("h2c_val/real_dl1", rdl1, step)
                tb_writer.add_scalar("h2c_val/real_delta_sky_br", rsky, step)
            if sw is not None:
                sw.log({
                    "h2c_val/syn_psnr_raw": pr, "h2c_val/syn_ssim_raw": sr,
                    "h2c_val/syn_psnr_ema": pe, "h2c_val/syn_ssim_ema": se,
                    "h2c_val/best_psnr": best_psnr, "h2c_val/best_ssim": best_ssim,
                    "h2c_val/real_dl1": rdl1, "h2c_val/real_delta_sky_br": rsky,
                }, step=g_step)
                if args.save_val_samples:
                    sw.log_images("h2c/val_syn_samples", sorted(syn_sdir.glob("*.png")), step=g_step, max_items=4)
                    sw.log_images("h2c/val_real_samples", sorted(real_sdir.glob("*.png")), step=g_step, max_items=4)
                if curve_p.is_file():
                    sw.log_images("h2c/curves", [curve_p], step=g_step, max_items=1)
            t_win = time.perf_counter()

        if step % args.save_freq == 0 or step == args.h2c_iters:
            atomic_torch_save({
                "step": step,
                "sen": clean_state_dict(sen.state_dict()),
                "sen_ema": clean_state_dict(sen_ema.state_dict()),
                "opt_sen": opt_sen.state_dict(),
                "best_psnr": best_psnr,
                "best_ssim": best_ssim,
                "best_src": best_src,
            }, resume_path)
            logger.info(f"[Stage3:H2C] Saved rolling resume @ step {step}")

    atomic_torch_save(clean_state_dict(sen_ema.state_dict()), final_sen_p)
    if not best_psnr_p.is_file():
        shutil.copy2(final_sen_p, best_psnr_p)
    if not best_ssim_p.is_file():
        shutil.copy2(best_psnr_p, best_ssim_p)
    if not canon_sen_p.is_file():
        shutil.copy2(best_psnr_p, canon_sen_p)
    logger.info(f"[Stage3:H2C] Done! best_psnr={best_psnr:.4f} dB ({best_src}), best_ssim={best_ssim:.5f}")
    return {"sen_best_psnr": best_psnr_p, "sen_best_ssim": best_ssim_p, "sen_final": final_sen_p}


# ---------------------------------------------------------------------------
# Stage 4: Final Full Evaluation on MaritimeHazeV2
# ---------------------------------------------------------------------------

def run_final_eval(
    args: argparse.Namespace,
    tde_path: Path,
    sen_arms: Dict[str, Path],
    out_dir: Path,
    device: torch.device,
    logger: logging.Logger,
    eval_step: int,
    sw: Optional[SwanLabTracker] = None,
) -> Dict[str, object]:
    eval_dir = out_dir / "final_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root)

    tde = DSNet.Decoder().to(device).eval()
    tde.load_state_dict(torch.load(tde_path, map_location=device), strict=True)

    summary: Dict[str, object] = {
        "model": "03_2026_MDST-Dehaze",
        "haze_source": args.haze_source,
        "dataset": "MaritimeHazeV2",
        "precision": "strict_fp32",
        "evaluated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "arms": {},
    }

    for arm_name, sp in sen_arms.items():
        if not sp.is_file():
            continue
        logger.info(f"[Eval] Evaluating arm: {arm_name} ({sp.name} + {tde_path.name})")
        enc = DSNet.Encoder().to(device).eval()
        enc.load_state_dict(torch.load(sp, map_location=device), strict=True)

        arm_res: Dict[str, object] = {}
        for split_name, meta_name in [("syn_val", "meta_info_val.txt"), ("syn_test", "meta_info_test.txt")]:
            sub = "val" if split_name == "syn_val" else "test"
            mp = data_root / "synthetic" / meta_name
            ds = PairedMaritimeEvalDataset(
                dataroot_lq=str(data_root / "synthetic" / sub / "lq"),
                dataroot_gt=str(data_root / "synthetic" / sub / "gt"),
                meta_info_file=str(mp) if mp.exists() else None,
                input_norm="none",
                max_samples=args.eval_max_samples,
            )
            dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=min(2, args.num_workers), pin_memory=(device.type == "cuda"))
            pv, sv = evaluate_paired(
                enc, tde, dl, device,
                per_image_csv=eval_dir / f"{arm_name}_{split_name}.csv",
                sample_dir=eval_dir / "samples" / f"{arm_name}_{split_name}",
                max_samples_save=10,
            )
            arm_res[split_name] = {"n": len(ds), "psnr": round(pv, 4), "ssim": round(sv, 5)}
            logger.info(f"  {arm_name} | {split_name} (n={len(ds)}): PSNR={pv:.4f} dB, SSIM={sv:.5f}")

        for rsplit in ("val", "test"):
            rdir = data_root / "real_hazy" / rsplit
            if not rdir.is_dir():
                continue
            ds_r = UnpairedRealHazyDataset(root=str(rdir), crop_size=None, train=False, input_norm="none")
            if args.eval_max_samples is not None and args.eval_max_samples > 0:
                ds_r.paths = ds_r.paths[: args.eval_max_samples]
            dl_r = DataLoader(ds_r, batch_size=1, shuffle=False, num_workers=min(2, args.num_workers), pin_memory=(device.type == "cuda"))
            rstats = evaluate_real_hazy(
                enc, tde, dl_r, device,
                per_image_csv=eval_dir / f"{arm_name}_real_{rsplit}.csv",
                sample_dir=eval_dir / "samples" / f"{arm_name}_real_{rsplit}",
                max_samples_save=10,
                use_pyiqa=args.eval_pyiqa,
            )
            rstats["n"] = len(ds_r)
            arm_res[f"real_{rsplit}"] = rstats
            logger.info(f"  {arm_name} | real_{rsplit} (n={len(ds_r)}): {rstats}")

        summary["arms"][arm_name] = arm_res
        del enc
        if device.type == "cuda":
            torch.cuda.empty_cache()

    sum_path = eval_dir / "final_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"[Eval] Summary written -> {sum_path}")

    if sw is not None:
        flat: Dict[str, object] = {}
        for an, ad in summary["arms"].items():  # type: ignore[union-attr]
            for sn, sd in ad.items():
                for mk, mv in sd.items():
                    if isinstance(mv, (int, float)) and mk != "n":
                        flat[f"final_eval/{an}/{sn}_{mk}"] = float(mv)
        if flat:
            sw.log(flat, step=eval_step)
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="MDST-Dehaze (PR 2026) 3-stage MaritimeHazeV2 trainer")
    ap.add_argument("--stage", choices=["all", "c2h", "bank", "c2c", "h2c", "eval"], default="all")
    ap.add_argument("--haze_source", choices=["c2h", "m6", "hybrid"], default="c2h",
                    help="c2h=faithful PR 2026 online Fourier haze transfer; m6=020a physics; hybrid=mix")
    ap.add_argument("--m6_prob", type=float, default=0.5, help="M6 mix prob when --haze_source hybrid")
    ap.add_argument("--data_root", type=str, default=str(REPO_ROOT / "datasets" / "MaritimeHazeV2"))
    ap.add_argument("--priors_json", type=str, default=DEFAULT_020A_PRIORS_JSON)
    ap.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "outputs" / "03_2026_MDST_Dehaze_MHv2_C2Honline"))
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--resume", type=str, default="auto", choices=["auto", "none"])
    ap.add_argument("--cleanup_resume_on_finish", action="store_true", default=False)
    ap.add_argument("--resize_short_min", type=int, default=288)
    ap.add_argument("--resize_short_max", type=int, default=512)
    ap.add_argument("--grad_clip", type=float, default=5.0)
    ap.add_argument("--log_freq", type=int, default=100)
    ap.add_argument("--save_freq", type=int, default=2000)

    # Stage 1: C2H
    ap.add_argument("--c2h_iters", type=int, default=20000)
    ap.add_argument("--c2h_batch_size", type=int, default=8)
    ap.add_argument("--c2h_crop_size", type=int, default=256)
    ap.add_argument("--c2h_lr", type=float, default=1e-4)
    ap.add_argument("--c2h_vis_freq", type=int, default=2000)
    ap.add_argument("--bank_size", type=int, default=600, help="Stylized negatives per C2H snapshot (x5)")

    # Stage 2: C2C
    ap.add_argument("--c2c_iters", type=int, default=10000)
    ap.add_argument("--c2c_batch_size", type=int, default=16)
    ap.add_argument("--c2c_lr", type=float, default=1e-4)
    ap.add_argument("--c2c_val_freq", type=int, default=2000)

    # Stage 3: H2C
    ap.add_argument("--h2c_iters", type=int, default=40000)
    ap.add_argument("--h2c_batch_size", type=int, default=8)
    ap.add_argument("--h2c_crop_size", type=int, default=256)
    ap.add_argument("--h2c_lr", type=float, default=1e-4)
    ap.add_argument("--cl_lambda", type=float, default=0.25)
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--h2c_val_freq", type=int, default=2000)
    ap.add_argument("--val_meta", type=str, default="meta_info_val_fast200.txt")
    ap.add_argument("--val_max_samples", type=int, default=None)
    ap.add_argument("--save_val_samples", action="store_true", default=True)
    ap.add_argument("--no_save_val_samples", action="store_false", dest="save_val_samples")

    # Final eval
    ap.add_argument("--eval_max_samples", type=int, default=None)
    ap.add_argument("--eval_pyiqa", action="store_true", default=True)
    ap.add_argument("--no_eval_pyiqa", action="store_false", dest="eval_pyiqa")

    # SwanLab
    ap.add_argument("--swanlab", action="store_true", default=False)
    ap.add_argument("--swanlab_project", type=str, default="dehaze")
    ap.add_argument("--swanlab_name", type=str, default="")
    ap.add_argument("--swanlab_mode", choices=["online", "offline", "local", "disabled"], default="online")
    ap.add_argument("--swanlab_workspace", type=str, default="")
    ap.add_argument("--swanlab_tags", type=str, default="DehazeBench,MDST-Dehaze,MaritimeHazeV2,C2Honline")
    ap.add_argument("--swanlab_description", type=str, default="")
    ap.add_argument("--swanlab_resume_id", type=str, default="")
    ap.add_argument("--swanlab_backfill_csv", action="store_true", default=True)
    ap.add_argument("--no_swanlab_backfill_csv", action="store_false", dest="swanlab_backfill_csv")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "final_weights").mkdir(parents=True, exist_ok=True)
    logger = setup_logger(out_dir / "train.log")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_info: Dict[str, object] = {"type": device.type}
    if device.type == "cuda":
        # Strict FP32 matching zeroshot_eval/common.py for MDST-Dehaze (FFT + angle safety)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        gname = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        gpu_info.update({"name": gname, "compute_cap": f"{cap[0]}.{cap[1]}", "vram_gb": round(vram, 2), "torch": torch.__version__})
        logger.info(f"Device: {gname} (sm_{cap[0]}{cap[1]}, {vram:.1f} GB VRAM, strict_fp32) | torch={torch.__version__}")

    data_root = Path(args.data_root)
    clear_paths = list_clear_paths(data_root / "synthetic" / "train" / "gt", data_root / "synthetic" / "meta_info_train.txt")
    style_paths = list_recursive_images(data_root / "real_hazy" / "train")
    logger.info(f"Dataset MaritimeHazeV2: clear={len(clear_paths)}, real_hazy/train={len(style_paths)} | haze_source={args.haze_source}")

    run_cfg = {
        "model": "03_2026_MDST-Dehaze",
        "git_sha": get_git_sha(REPO_ROOT),
        "device": gpu_info,
        "num_clear_train": len(clear_paths),
        "num_real_hazy_train": len(style_paths),
        "args": vars(args),
        "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    c2h_off = 0
    c2c_off = args.c2h_iters if args.haze_source in ("c2h", "hybrid") else 0
    h2c_off = c2c_off + args.c2c_iters
    eval_step = h2c_off + args.h2c_iters + 1

    sw = SwanLabTracker(args, out_dir, run_cfg, logger)
    if args.resume != "none" and args.swanlab_backfill_csv:
        sw.backfill_all(out_dir, c2h_off, c2c_off, h2c_off)

    tb_writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb_writer = SummaryWriter(log_dir=str(out_dir / "tb"))
    except Exception:
        pass

    t0 = time.perf_counter()
    sw_state, sw_err = "success", None
    c2h_path = out_dir / "final_weights" / "C2H.pth"
    snap_paths = [out_dir / "stage1_c2h" / "weights" / f"C2H_s{i + 1}.pth" for i in range(5)]
    ten_path = out_dir / "final_weights" / "Ten.pth"
    tde_path = out_dir / "final_weights" / "Tde.pth"
    neg_dirs = [out_dir / "stylized_bank" / f"s{i + 1}" for i in range(5)]
    sen_arms = {
        "sen_best_psnr": out_dir / "final_weights" / "Sen_best_psnr.pth",
        "sen_best_ssim": out_dir / "final_weights" / "Sen_best_ssim.pth",
        "sen_final": out_dir / "final_weights" / "Sen_final.pth",
    }

    try:
        if args.stage in ("all", "c2h") and args.haze_source in ("c2h", "hybrid"):
            c2h_path, snap_paths = run_stage1_c2h(args, clear_paths, style_paths, out_dir, device, logger, tb_writer=tb_writer, sw=sw)

        if args.stage in ("all", "bank") and args.haze_source in ("c2h", "hybrid"):
            neg_dirs = build_negative_bank(args, snap_paths, clear_paths, style_paths, out_dir, device, logger)

        shared_vgg: Optional[VGG19] = None
        if args.stage in ("all", "c2c", "h2c"):
            shared_vgg = VGG19().to(device).eval()
            for p in shared_vgg.parameters():
                p.requires_grad = False

        if args.stage in ("all", "c2c"):
            assert shared_vgg is not None
            ten_path, tde_path = run_stage2_c2c(args, clear_paths, out_dir, device, logger, shared_vgg, c2c_off, tb_writer=tb_writer, sw=sw)

        if args.stage in ("all", "h2c"):
            assert shared_vgg is not None
            sen_arms = run_stage3_h2c(
                args, clear_paths, style_paths,
                c2h_path if args.haze_source in ("c2h", "hybrid") else None,
                ten_path, tde_path, neg_dirs, out_dir, device, logger, shared_vgg, h2c_off,
                tb_writer=tb_writer, sw=sw,
            )

        if shared_vgg is not None:
            del shared_vgg
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if args.stage in ("all", "eval"):
            run_final_eval(args, tde_path, sen_arms, out_dir, device, logger, eval_step, sw=sw)

        if args.cleanup_resume_on_finish:
            for rel in ("resume", "stylized_bank"):
                p = out_dir / rel
                if p.exists():
                    shutil.rmtree(p, ignore_errors=True)
                    logger.info(f"[Cleanup] Removed {p}")

        (out_dir / "DONE.json").write_text(json.dumps({
            "status": "completed",
            "model": "03_2026_MDST-Dehaze",
            "haze_source": args.haze_source,
            "stage": args.stage,
            "elapsed_hours": round((time.perf_counter() - t0) / 3600.0, 3),
            "finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
        }, indent=2), encoding="utf-8")
        logger.info(f"ALL DONE in {(time.perf_counter() - t0) / 3600.0:.2f} hours -> {out_dir}")
    except KeyboardInterrupt:
        sw_state = "aborted"
        raise
    except Exception as exc:
        sw_state = "crashed"
        sw_err = f"{type(exc).__name__}: {exc}"
        logger.exception(f"[FATAL] Training failed: {sw_err}")
        raise
    finally:
        if tb_writer is not None:
            tb_writer.close()
        sw.finish(state=sw_state, error=sw_err)


if __name__ == "__main__":
    main()
