#!/usr/bin/env python3
"""Unified Full-Reference (FR) + No-Reference (NR) + Physical Diagnostics evaluator.

Evaluates one or more `(arm_id, split_id)` jobs in a single persistent GPU process
(so MUSIQ / MANIQA / CLIPIQA / LPIPS / NIQE / BRISQUE models are loaded only ONCE).
Strict RGB protocol matching BasicSR and research/019_maritime_haze/eval_019b_domain_gap.py:
  - FR (paired splits, native resolution): PSNR, SSIM, LPIPS (VGG), CIEDE2000
  - NR (ALL 6 splits, >3MP capped to 2.5MP for NR-IQA): FADE, NIQE, BRISQUE, MUSIQ, MANIQA, CLIP-IQA
  - Physical/Artifact diagnostics (ALL 6 splits): dL1_vs_hazy, dcp_drop, dY_mean, y_std,
    sky_b_minus_r_delta, dark_clip_pct, bright_clip_pct, sat_mean, smooth_hf
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import argparse
import concurrent.futures
import csv
import fcntl
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import lpips
import numpy as np
import pyiqa
import torch
from pyfade import fade_array
from skimage.color import deltaE_ciede2000, rgb2lab

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

BASICSR_ROOT = Path("/home/xieyuhang/Learn/BasicSR")
if str(BASICSR_ROOT) not in sys.path:
    sys.path.insert(0, str(BASICSR_ROOT))

from basicsr.metrics.psnr_ssim import calculate_psnr_pt, calculate_ssim_pt
from common import ARMS_BY_ID, OUT_ROOT, SPLITS, list_split_items, pred_img_path


def _init_cpu_worker():
    cv2.setNumThreads(0)


def _compute_physical_stats(out_rgb: np.ndarray, hazy_rgb: np.ndarray) -> dict:
    """Physical, photometric, dark-channel & sky-cast diagnostics (all RGB uint8)."""
    out_f = out_rgb.astype(np.float32) / 255.0
    haz_f = hazy_rgb.astype(np.float32) / 255.0
    if out_f.shape != haz_f.shape:
        haz_f = cv2.resize(haz_f, (out_f.shape[1], out_f.shape[0]), interpolation=cv2.INTER_AREA)

    y_out = 0.299 * out_f[..., 0] + 0.587 * out_f[..., 1] + 0.114 * out_f[..., 2]
    y_haz = 0.299 * haz_f[..., 0] + 0.587 * haz_f[..., 1] + 0.114 * haz_f[..., 2]

    hf = y_out - cv2.GaussianBlur(y_out, (5, 5), 1.0)
    sm = cv2.GaussianBlur(y_out, (9, 9), 2.0)
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    mask = grad < np.percentile(grad, 40)
    smooth_hf = float(np.abs(hf[mask]).mean() * 1000.0) if mask.any() else float("nan")

    k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    dcp = cv2.erode(out_f.min(axis=2), k)
    dcp_haz = cv2.erode(haz_f.min(axis=2), k)

    top_h = max(1, out_f.shape[0] // 4)
    sky_out = out_f[:top_h]
    sky_haz = haz_f[:top_h]
    sky_b_minus_r = float((sky_out[..., 2] - sky_out[..., 0]).mean())
    sky_b_minus_r_delta = float(
        ((sky_out[..., 2] - sky_out[..., 0]) - (sky_haz[..., 2] - sky_haz[..., 0])).mean()
    )

    return {
        "dL1_vs_hazy": float(np.abs(out_f - haz_f).mean()),
        "dY_mean": float((y_out - y_haz).mean()),
        "y_std": float(y_out.std()),
        "dcp_mean": float(dcp.mean()),
        "dcp_drop": float(dcp_haz.mean() - dcp.mean()),
        "dark_clip_pct": float((out_f < 0.02).mean() * 100.0),
        "bright_clip_pct": float((out_f > 0.98).mean() * 100.0),
        "sat_mean": float((out_f.max(axis=2) - out_f.min(axis=2)).mean()),
        "smooth_hf": smooth_hf,
        "sky_b_minus_r": sky_b_minus_r,
        "sky_b_minus_r_delta": sky_b_minus_r_delta,
    }


def _cpu_metrics_job(args_tuple):
    """Run FADE (NR), optional CIEDE2000 (FR), and physical diagnostics on CPU worker."""
    pred_u8, eval_nr_u8, hazy_u8, gt_u8 = args_tuple
    out = {}
    try:
        out["fade"] = float(fade_array(np.ascontiguousarray(eval_nr_u8)))
    except Exception:
        out["fade"] = float("nan")

    if gt_u8 is not None:
        try:
            out["ciede2000"] = float(deltaE_ciede2000(rgb2lab(pred_u8), rgb2lab(gt_u8)).mean())
        except Exception:
            out["ciede2000"] = float("nan")

    try:
        out.update(_compute_physical_stats(pred_u8, hazy_u8))
    except Exception:
        pass
    return out


def _cap_for_nr(rgb_u8: np.ndarray) -> np.ndarray:
    """Match eval_019b_domain_gap.py: cap >3MP images to 2.5MP for NR-IQA memory safety."""
    h, w = rgb_u8.shape[:2]
    if h * w > 3_000_000:
        sc = (2_500_000.0 / float(h * w)) ** 0.5
        return cv2.resize(
            rgb_u8,
            (int(round(w * sc)), int(round(h * sc))),
            interpolation=cv2.INTER_AREA,
        )
    return rgb_u8


def _aggregate_group(recs: list, numeric_keys: list) -> dict:
    means, stds, p10s, p50s, p90s, cnts = {}, {}, {}, {}, {}, {}
    for k in numeric_keys:
        vals = [float(r[k]) for r in recs if k in r and isinstance(r[k], (int, float)) and np.isfinite(r[k])]
        cnts[k] = len(vals)
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            means[k] = round(float(arr.mean()), 4)
            stds[k] = round(float(arr.std()), 4)
            p10s[k] = round(float(np.percentile(arr, 10)), 4)
            p50s[k] = round(float(np.percentile(arr, 50)), 4)
            p90s[k] = round(float(np.percentile(arr, 90)), 4)
    return {
        "n": len(recs),
        "means": means,
        "stds": stds,
        "p10": p10s,
        "p50": p50s,
        "p90": p90s,
        "cnts": cnts,
    }


def eval_one_job(
    arm_id: str,
    split_id: str,
    out_root: Path,
    device: torch.device,
    models: dict,
    cpu_pool: concurrent.futures.ProcessPoolExecutor,
    limit: int = 0,
    overwrite: bool = False,
):
    sp = SPLITS[split_id]
    arm = ARMS_BY_ID[arm_id]
    is_baseline = bool(arm.get("is_baseline", False))
    paired = bool(sp["paired"])

    json_path = out_root / "metrics_json" / f"{arm_id}__{split_id}.json"
    csv_path = out_root / "metrics_csv" / f"{arm_id}__{split_id}.csv"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    items = list_split_items(split_id, limit=(limit if limit > 0 else None))
    if not overwrite and json_path.is_file() and csv_path.is_file():
        try:
            prev = json.loads(json_path.read_text(encoding="utf-8"))
            if prev.get("status") == "DONE" and prev.get("n_eval") == len(items):
                print(f"[METRIC SKIP] {arm_id} | {split_id} already DONE ({len(items)})", flush=True)
                return
        except Exception:
            pass

    t0 = time.time()
    pending = []
    records = []

    def _flush(block_all=False):
        nonlocal pending
        keep = []
        for rec, fut in pending:
            if block_all or fut.done():
                rec.update(fut.result())
                records.append(rec)
            else:
                keep.append((rec, fut))
        pending = keep

    for idx, it in enumerate(items, 1):
        hazy_bgr = cv2.imread(it["lq_path"], cv2.IMREAD_COLOR)
        if hazy_bgr is None:
            raise RuntimeError(f"Failed reading LQ {it['lq_path']}")
        hazy_rgb = cv2.cvtColor(hazy_bgr, cv2.COLOR_BGR2RGB)

        if is_baseline:
            pred_rgb = hazy_rgb
        else:
            p_pred = pred_img_path(arm_id, split_id, it["stem"], out_root)
            pred_bgr = cv2.imread(str(p_pred), cv2.IMREAD_COLOR)
            if pred_bgr is None:
                raise RuntimeError(f"Missing predicted image: {p_pred}")
            pred_rgb = cv2.cvtColor(pred_bgr, cv2.COLOR_BGR2RGB)

        gt_rgb = None
        if paired:
            gt_bgr = cv2.imread(it["gt_path"], cv2.IMREAD_COLOR)
            if gt_bgr is None:
                raise RuntimeError(f"Failed reading GT {it['gt_path']}")
            gt_rgb = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)
            if pred_rgb.shape != gt_rgb.shape:
                raise ValueError(f"Shape mismatch on {it['name']}: pred={pred_rgb.shape} gt={gt_rgb.shape}")

        h, w = pred_rgb.shape[:2]
        eval_nr_rgb = _cap_for_nr(pred_rgb)

        # GPU tensors
        t_pred = (
            torch.from_numpy(np.ascontiguousarray(pred_rgb))
            .permute(2, 0, 1)
            .float()
            .div_(255.0)
            .unsqueeze(0)
            .to(device, non_blocking=True)
        )
        t_nr = (
            t_pred
            if eval_nr_rgb is pred_rgb
            else torch.from_numpy(np.ascontiguousarray(eval_nr_rgb))
            .permute(2, 0, 1)
            .float()
            .div_(255.0)
            .unsqueeze(0)
            .to(device, non_blocking=True)
        )

        gpu_scores = {}
        with torch.inference_mode():
            # FR metrics on GPU (full native resolution)
            if paired:
                t_gt = (
                    torch.from_numpy(np.ascontiguousarray(gt_rgb))
                    .permute(2, 0, 1)
                    .float()
                    .div_(255.0)
                    .unsqueeze(0)
                    .to(device, non_blocking=True)
                )
                mse = torch.mean((t_pred.to(torch.float64) - t_gt.to(torch.float64)) ** 2).item()
                gpu_scores["psnr"] = float(10.0 * np.log10(1.0 / mse)) if mse > 0 else 100.0
                gpu_scores["ssim"] = float(calculate_ssim_pt(t_pred, t_gt, crop_border=0, test_y_channel=False).item())
                try:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        gpu_scores["lpips"] = float(models["lpips"](t_pred * 2.0 - 1.0, t_gt * 2.0 - 1.0).item())
                except Exception as e:
                    gpu_scores["lpips"] = float("nan")
                    print(f"[WARN] lpips {arm_id}/{split_id}/{it['name']}: {e}", flush=True)

            # NR metrics on GPU: NIQE & BRISQUE in FP32; MUSIQ, MANIQA, CLIP-IQA in FP16
            for mk in ("niqe", "brisque"):
                try:
                    val = float(models[mk](t_nr).item())
                    gpu_scores[mk] = val if np.isfinite(val) else float("nan")
                except Exception:
                    gpu_scores[mk] = float("nan")

            with torch.amp.autocast("cuda", dtype=torch.float16):
                for mk in ("musiq", "maniqa", "clipiqa"):
                    try:
                        val = float(models[mk](t_nr).item())
                        gpu_scores[mk] = val if np.isfinite(val) else float("nan")
                    except Exception:
                        gpu_scores[mk] = float("nan")

        rec = {
            "name": it["name"],
            "stem": it["stem"],
            "source": it["source"],
            "regime": it["regime"],
            "tier": it["tier"],
            "h": h,
            "w": w,
            **gpu_scores,
        }
        fut = cpu_pool.submit(_cpu_metrics_job, (pred_rgb, eval_nr_rgb, hazy_rgb, gt_rgb))
        pending.append((rec, fut))

        if len(pending) >= 24:
            rec0, fut0 = pending.pop(0)
            rec0.update(fut0.result())
            records.append(rec0)
            _flush(block_all=False)

        if idx % 200 == 0 or idx == len(items):
            _flush(block_all=(idx == len(items)))
            dt = time.time() - t0
            rate = idx / max(dt, 1e-6)
            eta_m = (len(items) - idx) / max(rate, 1e-6) / 60.0
            msg = f"[METRIC {arm_id} | {split_id}] {idx}/{len(items)} ({rate:.2f} img/s, ETA {eta_m:.1f}m)"
            if records:
                if paired:
                    mp = np.nanmean([r["psnr"] for r in records])
                    ms = np.nanmean([r["ssim"] for r in records])
                    ml = np.nanmean([r["lpips"] for r in records])
                    mc = np.nanmean([r["ciede2000"] for r in records])
                    msg += f" | PSNR={mp:.2f} SSIM={ms:.4f} LPIPS={ml:.4f} dE={mc:.2f}"
                mf = np.nanmean([r["fade"] for r in records])
                mn = np.nanmean([r["niqe"] for r in records])
                mmu = np.nanmean([r["musiq"] for r in records])
                msg += f" | FADE={mf:.3f} NIQE={mn:.3f} MUSIQ={mmu:.2f}"
            print(msg, flush=True)

    _flush(block_all=True)
    records.sort(key=lambda r: r["name"])

    # Write per-image CSV atomically
    meta_cols = ["name", "stem", "source", "regime", "tier", "h", "w"]
    numeric_keys = []
    for r in records:
        for k in r.keys():
            if k not in meta_cols and k not in numeric_keys:
                numeric_keys.append(k)
    fieldnames = meta_cols + numeric_keys
    tmp_csv = str(csv_path) + ".tmp"
    with open(tmp_csv, "w", newline="", encoding="utf-8") as fp:
        wtr = csv.DictWriter(fp, fieldnames=fieldnames)
        wtr.writeheader()
        for r in records:
            wtr.writerow({
                k: (round(v, 5) if isinstance(v, float) and np.isfinite(v) else v)
                for k, v in r.items()
            })
    os.replace(tmp_csv, str(csv_path))

    # Build aggregated summary JSON (overall + per_regime / per_tier / per_source)
    summary = {
        "arm_id": arm_id,
        "short": arm["short"],
        "category": arm["category"],
        "ckpt_label": arm["ckpt_label"],
        "split_id": split_id,
        "paired": paired,
        "status": "DONE",
        "n_eval": len(records),
        "elapsed_sec": round(time.time() - t0, 2),
        "overall": _aggregate_group(records, numeric_keys),
    }

    if split_id == "MaritimeHaze_test":
        for group_col in ("regime", "tier", "source"):
            groups = defaultdict(list)
            for r in records:
                groups[r[group_col]].append(r)
            summary[f"per_{group_col}"] = {
                gk: _aggregate_group(gv, numeric_keys) for gk, gv in sorted(groups.items())
            }
    elif split_id == "MaritimeHaze_real_test":
        groups = defaultdict(list)
        for r in records:
            groups[r["source"]].append(r)
        summary["per_source"] = {
            gk: _aggregate_group(gv, numeric_keys) for gk, gv in sorted(groups.items())
        }

    tmp_json = str(json_path) + ".tmp"
    Path(tmp_json).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_json, str(json_path))
    print(
        f"[METRIC DONE] {arm_id} | {split_id} ({len(records)} imgs in {summary['elapsed_sec']}s) "
        f"| {summary['overall']['means']}",
        flush=True,
    )


def _claim_next_job(queue_file: Path):
    """Pop one `arm_id,split_id` line atomically from a shared queue file using flock."""
    lock_file = queue_file.with_suffix(".lock")
    with open(lock_file, "a+") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        if not queue_file.is_file():
            return None
        lines = [ln.strip() for ln in queue_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            return None
        first = lines[0]
        queue_file.write_text("\n".join(lines[1:]) + ("\n" if len(lines) > 1 else ""), encoding="utf-8")
        return tuple(first.split(",", 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", nargs="*", help="List of arm_id,split_id pairs to run")
    ap.add_argument("--queue-file", default="", help="Shared job queue file for multi-worker dynamic pulling")
    ap.add_argument("--out-root", default=str(OUT_ROOT))
    ap.add_argument("--cpu-workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    t_init = time.time()
    models = {
        "niqe": pyiqa.create_metric("niqe", device=device),
        "brisque": pyiqa.create_metric("brisque", device=device),
        "musiq": pyiqa.create_metric("musiq", device=device),
        "maniqa": pyiqa.create_metric("maniqa", device=device),
        "clipiqa": pyiqa.create_metric("clipiqa", device=device),
        "lpips": lpips.LPIPS(net="vgg").to(device).eval(),
    }
    print(f"[METRIC WORKER pid={os.getpid()}] Loaded 6 GPU metric networks in {time.time() - t_init:.1f}s", flush=True)

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.cpu_workers, initializer=_init_cpu_worker) as pool:
        if args.queue_file:
            qf = Path(args.queue_file)
            while True:
                job = _claim_next_job(qf)
                if job is None:
                    break
                arm_id, split_id = job
                eval_one_job(arm_id, split_id, out_root, device, models, pool, limit=args.limit, overwrite=args.overwrite)
        else:
            for spec_str in (args.jobs or []):
                arm_id, split_id = spec_str.split(",", 1)
                eval_one_job(arm_id, split_id, out_root, device, models, pool, limit=args.limit, overwrite=args.overwrite)

    print(f"[METRIC WORKER pid={os.getpid()}] Finished all assigned jobs.", flush=True)


if __name__ == "__main__":
    main()
