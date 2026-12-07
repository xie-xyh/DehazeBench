"""Shared MaritimeHazeV2 online-synthesis training utilities for DehazeBench (`01`–`10`).

Centralizes boilerplate so adapting any new repo (`repos/<model>/train_maritime_online.py`)
to the exact BasicSR 020a `M6_maritime_wide_online` + Colab A-to-B + Drive B + SwanLab
protocol only requires model construction, loss definition, and model-specific stages.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import datetime
import json
import logging
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

_SSIM_WINDOW_CACHE: Dict[Tuple[int, str, torch.dtype], torch.Tensor] = {}


def setup_logger(log_file: Path, name: str = "dehazebench_train") -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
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
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def make_worker_init_fn(base_seed: int) -> Callable[[int], None]:
    """Ensure independent OS-entropy RNG per DataLoader worker and disable OpenCV thread thrash."""

    def _init_fn(worker_id: int) -> None:
        cv2.setNumThreads(1)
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
        return subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def append_csv(path: Path, row: Dict[str, object], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames))
        if write_header:
            w.writeheader()
        w.writerow(row)


def trim_csv_after_step(path: Path, step_col: str, max_step: int, logger: logging.Logger) -> None:
    """Drop trailing CSV rows with step > max_step so resumed runs stay strictly monotonic."""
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


def write_done_json(out_dir: Path, payload: Dict[str, object]) -> Path:
    data = dict(payload)
    data.setdefault("status", "completed")
    data.setdefault("finished_at", datetime.datetime.now().isoformat(timespec="seconds"))
    p = out_dir / "DONE.json"
    tmp = out_dir / "DONE.json.tmp"
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)
    return p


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
    """GPU Gaussian RGB SSIM (window=11, sigma=1.5), aligned across DehazeBench trainers."""
    img1 = pred.float().clamp(0.0, 1.0)
    img2 = gt.float().clamp(0.0, 1.0)
    channel = img1.shape[1]
    win = _get_ssim_window(channel, img1.device, img1.dtype, window_size=window_size)
    pad = window_size // 2
    mu1 = F.conv2d(img1, win, padding=pad, groups=channel)
    mu2 = F.conv2d(img2, win, padding=pad, groups=channel)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = F.conv2d(img1 * img1, win, padding=pad, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, win, padding=pad, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, win, padding=pad, groups=channel) - mu1_mu2
    c1, c2 = 0.01**2, 0.03**2
    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return float(ssim_map.mean().item())


def calc_upper_sky_b_minus_r(img_rgb_01: torch.Tensor) -> float:
    img = img_rgb_01[0] if img_rgb_01.ndim == 4 else img_rgb_01
    h_top = max(1, img.shape[1] // 4)
    top = img[:, :h_top, :].float().clamp(0.0, 1.0)
    return float((top[2].mean() - top[0].mean()).item())


@torch.no_grad()
def forward_padded_or_tiled(
    forward_fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    pad_mult: int = 16,
    max_pixels_full: int = 2_200_000,
    tile_size: int = 1024,
    tile_overlap: int = 64,
) -> torch.Tensor:
    """Reflect-pad to `pad_mult` with smooth feathered overlap tiling for ultra-high-res images."""
    b, _, h, w = x.shape
    if h * w <= max_pixels_full:
        ph = (pad_mult - h % pad_mult) % pad_mult
        pw = (pad_mult - w % pad_mult) % pad_mult
        xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
        out = forward_fn(xp)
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
            po = forward_fn(pp)[:, :, :ph_t, :pw_t].float()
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


class SwanLabTracker:
    """Fault-tolerant SwanLab logger with online->offline fallback, resume ID, and CSV backfill."""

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
            logger.warning(f"[SwanLab] Package unavailable ({e}); continuing without SwanLab.")
            self.enabled = False
            return

        self._swanlab = swanlab
        exp_name = args.swanlab_name.strip() if getattr(args, "swanlab_name", "").strip() else out_dir.name
        tags = [t.strip() for t in str(getattr(args, "swanlab_tags", "")).split(",") if t.strip()]

        def _kw(mode: str, allow_resume: bool) -> Dict[str, object]:
            d: Dict[str, object] = {
                "project": args.swanlab_project,
                "name": exp_name,
                "mode": mode,
                "config": config,
                "log_dir": str(out_dir / "swanlog"),
            }
            if tags:
                d["tags"] = tags
            if getattr(args, "swanlab_workspace", "").strip():
                d["workspace"] = args.swanlab_workspace.strip()
            if getattr(args, "swanlab_description", "").strip():
                d["description"] = args.swanlab_description.strip()
            if allow_resume:
                rid = getattr(args, "swanlab_resume_id", "").strip()
                if not rid and getattr(args, "resume", "auto") != "none" and self.run_id_file.is_file():
                    rid = self.run_id_file.read_text(encoding="utf-8").strip()
                if rid:
                    d["resume"] = "must"
                    d["id"] = rid
            return d

        kw = _kw(args.swanlab_mode, allow_resume=True)
        try:
            self.run = swanlab.init(**kw)
            self.resumed_existing = bool(kw.get("resume") == "must")
            self.mode_used = args.swanlab_mode
        except Exception as e:
            if args.swanlab_mode == "online":
                logger.warning(f"[SwanLab] Online init failed ({e}); falling back to offline mode.")
                try:
                    self.run = swanlab.init(**_kw("offline", allow_resume=False))
                    self.mode_used = "offline"
                except Exception as e2:
                    logger.warning(f"[SwanLab] Offline fallback failed ({e2}); disabling.")
                    self.enabled = False
                    return
            else:
                logger.warning(f"[SwanLab] Init failed ({e}); disabling.")
                self.enabled = False
                return

        rid = getattr(self.run, "id", "") or ""
        if rid and self.mode_used == "online":
            self.run_id_file.write_text(str(rid) + "\n", encoding="utf-8")
        pub = getattr(self.run, "public", None)
        cloud = getattr(pub, "cloud", None) if pub is not None else None
        self.cloud_url = getattr(cloud, "experiment_url", "") or "" if cloud is not None else ""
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

    def log_images(self, key: str, img_paths: Sequence[Path], step: Optional[int] = None, max_items: int = 4) -> None:
        if not self.enabled or self._swanlab is None:
            return
        imgs = [self._swanlab.Image(str(p), caption=p.stem) for p in list(img_paths)[:max_items] if p.is_file()]
        if imgs:
            self.log({key: imgs if len(imgs) > 1 else imgs[0]}, step=step)

    def backfill_csv(
        self,
        loss_csv: Path,
        val_csv: Path,
        max_step: int,
        loss_map: Sequence[Tuple[str, str]],
        val_map: Sequence[Tuple[str, str]],
    ) -> None:
        if not self.enabled or self.resumed_existing or max_step <= 0:
            return
        by_step: Dict[int, Dict[str, float]] = {}
        for csv_path, mapping in ((loss_csv, loss_map), (val_csv, val_map)):
            if not csv_path.is_file():
                continue
            with open(csv_path, "r", newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    try:
                        s = int(float(r["step"]))
                    except (KeyError, TypeError, ValueError):
                        continue
                    if s <= 0 or s > max_step:
                        continue
                    d = by_step.setdefault(s, {})
                    for col, key in mapping:
                        if r.get(col) not in (None, ""):
                            try:
                                d[key] = float(r[col])
                            except ValueError:
                                pass
        if not by_step:
            return
        steps = sorted(by_step.keys())
        for s in steps:
            self.log(by_step[s], step=s)
        self.logger.info(f"[SwanLab] Backfilled {len(steps)} step(s) ({steps[0]}..{steps[-1]}) from CSV.")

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


def add_common_swanlab_args(ap: argparse.ArgumentParser, default_tags: str) -> None:
    """Register unified SwanLab CLI arguments shared by all DehazeBench online trainers."""
    ap.add_argument("--swanlab", action="store_true", default=False)
    ap.add_argument("--swanlab_project", type=str, default="dehaze")
    ap.add_argument("--swanlab_name", type=str, default="")
    ap.add_argument("--swanlab_mode", choices=["online", "offline", "local", "disabled"], default="online")
    ap.add_argument("--swanlab_workspace", type=str, default="")
    ap.add_argument("--swanlab_tags", type=str, default=default_tags)
    ap.add_argument("--swanlab_description", type=str, default="")
    ap.add_argument("--swanlab_resume_id", type=str, default="")
    ap.add_argument("--swanlab_backfill_csv", action="store_true", default=True)
    ap.add_argument("--no_swanlab_backfill_csv", action="store_false", dest="swanlab_backfill_csv")


def run_online_synth_sanity(
    train_ds,
    train_dir: Path,
    logger: logging.Logger,
    sw: Optional[SwanLabTracker] = None,
    unnorm_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    n_check: int = 16,
    n_save: int = 8,
) -> Dict[str, object]:
    """Verify non-repeating live online synthesis on startup and save `LQ_online | GT` sample strips."""
    sanity_dir = train_dir / "synth_sanity"
    sanity_json = train_dir / "synth_sanity.json"
    if sanity_json.is_file() and sanity_dir.is_dir() and any(sanity_dir.glob("*.png")):
        try:
            cached = json.loads(sanity_json.read_text(encoding="utf-8"))
            logger.info(
                f"[SynthSanity] Reusing audit: repeat_idx0_diff={cached.get('repeat_idx0_diff')}, "
                f"mean_dl1={cached.get('mean_abs_diff')}, bank={cached.get('airlight_bank_size')}"
            )
            return cached
        except Exception:
            pass

    sanity_dir.mkdir(parents=True, exist_ok=True)
    bank_n = 0 if train_ds.synthesizer.airlight_bank is None else len(train_ds.synthesizer.airlight_bank)
    _, gt_p0, dep_p0 = train_ds.items[0]
    gt0 = cv2.cvtColor(cv2.imread(gt_p0, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    dep0_raw = cv2.imread(dep_p0, cv2.IMREAD_UNCHANGED)
    if dep0_raw.ndim == 3:
        dep0_raw = dep0_raw[:, :, 0]
    dep0 = dep0_raw.astype(np.float32) / (65535.0 if dep0_raw.dtype == np.uint16 else 255.0)
    if dep0.shape[:2] != gt0.shape[:2]:
        dep0 = cv2.resize(dep0, (gt0.shape[1], gt0.shape[0]), interpolation=cv2.INTER_LINEAR)
    h0, w0 = gt0.shape[:2]
    sc = min(1.0, 512.0 / float(max(h0, w0)))
    if sc < 1.0:
        nh, nw = max(64, int(round(h0 * sc))), max(64, int(round(w0 * sc)))
        gt0_s = cv2.resize(gt0, (nw, nh), interpolation=cv2.INTER_AREA)
        dep0_s = cv2.resize(dep0, (nw, nh), interpolation=cv2.INTER_LINEAR)
    else:
        gt0_s, dep0_s = gt0, dep0

    repeat_diff = 0.0
    for _ in range(5):
        a, _ = train_ds.synthesizer.synthesize(
            gt0_s, dep0_s, method=train_ds.synth_method, seed=None, defer_jpeg=False, custom_cfg=train_ds.synth_kwargs
        )
        b, _ = train_ds.synthesizer.synthesize(
            gt0_s, dep0_s, method=train_ds.synth_method, seed=None, defer_jpeg=False, custom_cfg=train_ds.synth_kwargs
        )
        repeat_diff = float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))) / 255.0)
        if repeat_diff > 1e-6:
            break

    dl1s: List[float] = []
    saved: List[Path] = []
    stride = max(1, train_ds.num_unique // max(1, n_check))
    for i in range(min(n_check, train_ds.num_unique)):
        t_lq, t_gt = train_ds[(i * stride) % train_ds.num_unique]
        vis_lq = unnorm_fn(t_lq) if unnorm_fn is not None else t_lq
        dl1 = float((vis_lq - t_gt).abs().mean().item())
        dl1s.append(dl1)
        if i < n_save:
            p = sanity_dir / f"synth_{i:02d}_dl1_{dl1:.3f}.png"
            save_side_by_side(vis_lq, t_gt, p, max_width=1280)
            saved.append(p)

    arr = np.array(dl1s, dtype=np.float64)
    stats: Dict[str, object] = {
        "synth_method": train_ds.synth_method,
        "num_unique_gt_depth": train_ds.num_unique,
        "airlight_bank_size": bank_n,
        "crop_size": train_ds.crop_size,
        "mean_abs_diff": round(float(arr.mean()), 5),
        "p50_abs_diff": round(float(np.median(arr)), 5),
        "min_abs_diff": round(float(arr.min()), 5),
        "max_abs_diff": round(float(arr.max()), 5),
        "repeat_idx0_diff": round(repeat_diff, 5),
    }
    sanity_json.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        f"[SynthSanity] OK | method={train_ds.synth_method} | pairs={train_ds.num_unique} | "
        f"bank={bank_n} | repeat_diff={repeat_diff:.4f} | dL1 mean={stats['mean_abs_diff']:.4f}"
    )
    if repeat_diff <= 1e-6:
        raise RuntimeError(f"Online synthesis returned identical output across 5 retries (diff={repeat_diff})!")
    if bank_n <= 0:
        raise RuntimeError("Online synthesis airlight_bank is empty!")
    if sw is not None and saved:
        sw.log_images("train/synth_sanity", saved, step=0, max_items=4)
    return stats


@torch.no_grad()
def evaluate_paired_generic(
    forward_fn: Callable[[torch.Tensor], torch.Tensor],
    loader: DataLoader,
    device: torch.device,
    pad_mult: int = 16,
    per_image_csv: Optional[Path] = None,
    sample_dir: Optional[Path] = None,
    unnorm_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    max_samples_save: int = 8,
    max_pixels_full: int = 2_200_000,
    tile_size: int = 1024,
    tile_overlap: int = 64,
) -> Tuple[float, float]:
    psnrs, ssims, rows = [], [], []
    for idx, (x, y, rels) in enumerate(loader):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        pred = forward_padded_or_tiled(
            forward_fn, x, pad_mult=pad_mult, max_pixels_full=max_pixels_full, tile_size=tile_size, tile_overlap=tile_overlap
        )
        pv, sv = calc_psnr_rgb(pred, y), calc_ssim_rgb(pred, y)
        psnrs.append(pv)
        ssims.append(sv)
        name = rels[0] if isinstance(rels, (list, tuple)) else str(rels)
        rows.append({"image": name, "psnr": round(pv, 4), "ssim": round(sv, 5)})
        if sample_dir is not None and idx < max_samples_save:
            vis_x = unnorm_fn(x) if unnorm_fn is not None else x
            save_side_by_side(vis_x, pred, sample_dir / f"{idx:02d}_{Path(name).stem}.png", gt_01=y)
    if per_image_csv is not None and rows:
        per_image_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(per_image_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["image", "psnr", "ssim"])
            w.writeheader()
            w.writerows(rows)
    return float(np.mean(psnrs)), float(np.mean(ssims))
