#!/usr/bin/env python3
"""Unified decoupled PNG evaluator for DehazeBench v2 paper benchmark.

Every model (Zero-Shot, Re-trained, Ours Base/LoRA) exports lossless RGB PNGs to a folder,
and this single script computes 100% bit-for-bit identical metrics across all methods:
  - Paired splits (`syn_test_m61`, `syn_val_m61`, `owh_paired_2711`):
    RGB PSNR (crop_border=0), SSIM (skimage/Gaussian 11x11), LPIPS (AlexNet via pyiqa),
    per-regime breakdown, and identity PSNR (`idPSNR` on `is_identity=1`).
  - Unpaired real splits (`real_test`, `real_val`, `owh_real_test`):
    FADE (pyfade), NIQE, BRISQUE, NIQE@640w, BRISQUE@640w, MUSIQ, MANIQA, CLIPIQA
    (with >3MP -> 2.5MP INTER_AREA cap), plus maritime physical safety audits:
    sky_dBR, smooth_hf (sHF), dark_clip_pct, bright_clip_pct, dL1, dY, y_std, sat, dcp_mean/drop.
"""
from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import concurrent.futures
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from splits import REPO_ROOT, load_split


def _read_rgb_f32(path: str) -> np.ndarray:
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def _compute_psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    mse = float(np.mean((pred - gt) ** 2))
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * math.log10(1.0 / mse))


def _compute_ssim_rgb(pred: np.ndarray, gt: np.ndarray) -> float:
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    s_sum = 0.0
    for ch in range(3):
        a = pred[:, :, ch].astype(np.float64)
        b = gt[:, :, ch].astype(np.float64)
        mu1 = cv2.GaussianBlur(a, (11, 11), 1.5)
        mu2 = cv2.GaussianBlur(b, (11, 11), 1.5)
        s1 = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu1 * mu1
        s2 = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu2 * mu2
        s12 = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu1 * mu2
        num = (2.0 * mu1 * mu2 + c1) * (2.0 * s12 + c2)
        den = (mu1 * mu1 + mu2 * mu2 + c1) * (s1 + s2 + c2)
        s_sum += float(np.mean(num / np.maximum(den, 1e-12)))
    return s_sum / 3.0


def _cap_for_nriqa(rgb_f32: np.ndarray, max_pixels: int = 3_000_000, target_pixels: int = 2_500_000) -> np.ndarray:
    h, w = rgb_f32.shape[:2]
    if h * w <= max_pixels:
        return rgb_f32
    scale = math.sqrt(target_pixels / float(h * w))
    nh = max(64, int(round(h * scale)))
    nw = max(64, int(round(w * scale)))
    return cv2.resize(rgb_f32, (nw, nh), interpolation=cv2.INTER_AREA)


def _resize_640w(rgb_f32: np.ndarray) -> np.ndarray:
    h, w = rgb_f32.shape[:2]
    if w <= 640:
        return rgb_f32
    nh = max(64, int(round(h * (640.0 / float(w)))))
    return cv2.resize(rgb_f32, (640, nh), interpolation=cv2.INTER_AREA)


def _cpu_real_diagnostics(args_tuple: Tuple[int, str, str]) -> Tuple[int, Dict[str, float]]:
    idx, pred_path, lq_path = args_tuple
    cv2.setNumThreads(1)
    pred = _read_rgb_f32(pred_path)
    lq = _read_rgb_f32(lq_path)
    if pred.shape != lq.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs lq {lq.shape} ({pred_path})")

    # FADE via pyfade.fade_array (capped >3MP -> 2.5MP, exact parity with paper protocol)
    from pyfade import fade_array
    pred_nr = _cap_for_nriqa(pred)
    u8_pred = np.clip(np.round(pred_nr * 255.0), 0, 255).astype(np.uint8)
    fade_val = float(fade_array(np.ascontiguousarray(u8_pred)))

    # Luminance & contrast
    y_p = 0.299 * pred[:, :, 0] + 0.587 * pred[:, :, 1] + 0.114 * pred[:, :, 2]
    y_x = 0.299 * lq[:, :, 0] + 0.587 * lq[:, :, 1] + 0.114 * lq[:, :, 2]
    dL1 = float(np.mean(np.abs(pred - lq)))
    dY = float(np.mean(y_p - y_x))
    y_std = float(np.std(y_p))

    # Dark channel
    k15 = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    dc_p = float(np.mean(cv2.erode(np.min(pred, axis=2), k15)))
    dc_x = float(np.mean(cv2.erode(np.min(lq, axis=2), k15)))

    # Clipping & HSV saturation
    dark_pct = float(np.mean(y_p < 0.02) * 100.0)
    bright_pct = float(np.mean(y_p > 0.98) * 100.0)
    mx = np.max(pred, axis=2)
    mn = np.min(pred, axis=2)
    sat = float(np.mean((mx - mn) / np.maximum(mx, 1e-4)))

    # Smooth-region HF noise amplification ratio (sHF)
    gx_x = cv2.Sobel(y_x, cv2.CV_32F, 1, 0, ksize=3)
    gy_x = cv2.Sobel(y_x, cv2.CV_32F, 0, 1, ksize=3)
    gmag_x = np.sqrt(gx_x * gx_x + gy_x * gy_x)
    lap_x = np.abs(cv2.Laplacian(y_x, cv2.CV_32F, ksize=3))
    lap_p = np.abs(cv2.Laplacian(y_p, cv2.CV_32F, ksize=3))
    smooth_mask = gmag_x < np.percentile(gmag_x, 35)
    denom = float(np.mean(lap_x[smooth_mask])) + 1e-5
    shf = float(np.mean(lap_p[smooth_mask]) / denom)

    # Upper-30% sky B-R color cast delta
    h_top = max(1, int(pred.shape[0] * 0.30))
    sky_br_p = float(np.mean(pred[:h_top, :, 2] - pred[:h_top, :, 0]))
    sky_br_x = float(np.mean(lq[:h_top, :, 2] - lq[:h_top, :, 0]))

    return idx, {
        "fade": fade_val,
        "dL1_vs_hazy": dL1,
        "dY_mean": dY,
        "y_std": y_std,
        "dcp_mean": dc_p,
        "dcp_drop": dc_x - dc_p,
        "dark_clip_pct": dark_pct,
        "bright_clip_pct": bright_pct,
        "sat_mean": sat,
        "smooth_hf": shf,
        "sky_b_minus_r": sky_br_p,
        "sky_b_minus_r_delta": sky_br_p - sky_br_x,
    }


def _find_pred_file(pred_dir: Path, item: Dict) -> Path:
    cands = [
        pred_dir / f"{item['name']}.png",
        pred_dir / f"{Path(item['rel']).stem}.png",
        pred_dir / item["rel"],
        pred_dir / Path(item["rel"]).with_suffix(".png"),
    ]
    for c in cands:
        if c.is_file():
            return c
    raise FileNotFoundError(f"Prediction PNG missing for {item['name']} in {pred_dir}")


def evaluate_png_dir(
    pred_dir: Path,
    split_id: str,
    arm: str,
    track: str,
    out_json: Path,
    out_csv: Path,
    device: torch.device,
    cpu_workers: int = 4,
    metrics_gpu: Optional[Dict] = None,
) -> Dict:
    import pyiqa

    is_paired, items = load_split(split_id)
    t0 = time.time()

    # Verify all prediction PNGs exist upfront
    pred_paths = [_find_pred_file(pred_dir, it) for it in items]

    if metrics_gpu is None:
        metrics_gpu = {}
        if is_paired:
            metrics_gpu["lpips"] = pyiqa.create_metric("lpips", device=device)
        else:
            for k in ("niqe", "brisque", "musiq", "maniqa", "clipiqa"):
                metrics_gpu[k] = pyiqa.create_metric(k, device=device)

    rows: List[Dict] = []

    if is_paired:
        for i, (it, pp) in enumerate(zip(items, pred_paths)):
            pred = _read_rgb_f32(str(pp))
            gt = _read_rgb_f32(it["gt"])
            if pred.shape != gt.shape:
                raise ValueError(f"Shape mismatch: {pp} {pred.shape} vs {it['gt']} {gt.shape}")
            psnr = _compute_psnr(pred, gt)
            ssim = _compute_ssim_rgb(pred, gt)
            with torch.no_grad():
                tp = torch.from_numpy(pred.transpose(2, 0, 1)).unsqueeze(0).to(device)
                tg = torch.from_numpy(gt.transpose(2, 0, 1)).unsqueeze(0).to(device)
                lpips = float(metrics_gpu["lpips"](tp, tg).item())
            rows.append({
                "arm": arm,
                "name": it["name"],
                "source": it["source"],
                "regime": it["regime"],
                "is_identity": it["is_identity"],
                "psnr": psnr,
                "ssim": ssim,
                "lpips": lpips,
            })
            if (i + 1) % 200 == 0 or (i + 1) == len(items):
                print(
                    f"  [{track}/{arm} | {split_id}] {i+1}/{len(items)} "
                    f"PSNR={np.mean([r['psnr'] for r in rows]):.2f} "
                    f"SSIM={np.mean([r['ssim'] for r in rows]):.4f} "
                    f"LPIPS={np.mean([r['lpips'] for r in rows]):.4f}",
                    flush=True,
                )

        means = {
            "psnr": round(float(np.mean([r["psnr"] for r in rows])), 4),
            "ssim": round(float(np.mean([r["ssim"] for r in rows])), 4),
            "lpips": round(float(np.mean([r["lpips"] for r in rows])), 4),
        }
        id_rows = [r for r in rows if r["is_identity"] == 1]
        if id_rows:
            means["id_psnr"] = round(float(np.mean([r["psnr"] for r in id_rows])), 4)
            means["id_ssim"] = round(float(np.mean([r["ssim"] for r in id_rows])), 4)
            means["id_count"] = len(id_rows)

        by_regime = {}
        reg_buckets = defaultdict(list)
        for r in rows:
            reg_buckets[r["regime"]].append(r)
        for reg, rlist in sorted(reg_buckets.items()):
            by_regime[reg] = {
                "n": len(rlist),
                "psnr": round(float(np.mean([r["psnr"] for r in rlist])), 4),
                "ssim": round(float(np.mean([r["ssim"] for r in rlist])), 4),
                "lpips": round(float(np.mean([r["lpips"] for r in rlist])), 4),
            }
        if split_id == "owh_paired_2711" and len(by_regime) == 3:
            means["macro_psnr"] = round(float(np.mean([v["psnr"] for v in by_regime.values()])), 4)
            means["macro_ssim"] = round(float(np.mean([v["ssim"] for v in by_regime.values()])), 4)

        summary = {
            "track": track,
            "arm": arm,
            "split": split_id,
            "n": len(rows),
            "protocol": "unified_png_v2_rgb_cb0",
            "elapsed_sec": round(time.time() - t0, 1),
            "means": means,
            "by_regime": by_regime,
        }
    else:
        # Parallel CPU FADE + physical diagnostics
        cpu_jobs = [(i, str(pred_paths[i]), items[i]["lq"]) for i in range(len(items))]
        cpu_res: Dict[int, Dict[str, float]] = {}
        with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, cpu_workers)) as ex:
            futs = [ex.submit(_cpu_real_diagnostics, job) for job in cpu_jobs]
            # Compute GPU NR-IQA concurrently on main process!
            gpu_res: Dict[int, Dict[str, float]] = {}
            for i, pp in enumerate(pred_paths):
                rgb = _read_rgb_f32(str(pp))
                rgb_cap = _cap_for_nriqa(rgb)
                rgb_640 = _resize_640w(rgb)
                t_cap = torch.from_numpy(rgb_cap.transpose(2, 0, 1)).unsqueeze(0).to(device)
                t_640 = torch.from_numpy(rgb_640.transpose(2, 0, 1)).unsqueeze(0).to(device)
                with torch.no_grad():
                    g = {
                        "niqe": float(metrics_gpu["niqe"](t_cap).item()),
                        "brisque": float(metrics_gpu["brisque"](t_cap).item()),
                        "niqe_640w": float(metrics_gpu["niqe"](t_640).item()),
                        "brisque_640w": float(metrics_gpu["brisque"](t_640).item()),
                        "musiq": float(metrics_gpu["musiq"](t_cap).item()),
                        "maniqa": float(metrics_gpu["maniqa"](t_cap).item()),
                        "clipiqa": float(metrics_gpu["clipiqa"](t_cap).item()),
                    }
                gpu_res[i] = g
                if (i + 1) % 100 == 0 or (i + 1) == len(items):
                    print(f"  [{track}/{arm} | {split_id}] GPU {i+1}/{len(items)}", flush=True)
            for fut in concurrent.futures.as_completed(futs):
                idx, d = fut.result()
                cpu_res[idx] = d

        metric_keys = [
            "fade", "niqe", "brisque", "niqe_640w", "brisque_640w", "musiq", "maniqa", "clipiqa",
            "dL1_vs_hazy", "dY_mean", "y_std", "dcp_mean", "dcp_drop",
            "dark_clip_pct", "bright_clip_pct", "sat_mean", "smooth_hf", "sky_b_minus_r", "sky_b_minus_r_delta",
        ]
        for i, it in enumerate(items):
            r = {"arm": arm, "name": it["name"], "source": it["source"]}
            r.update(gpu_res[i])
            r.update(cpu_res[i])
            rows.append(r)

        means = {k: round(float(np.nanmean([r[k] for r in rows])), 4) for k in metric_keys}
        by_source = {}
        src_buckets = defaultdict(list)
        for r in rows:
            src_buckets[r["source"]].append(r)
        for src, rlist in sorted(src_buckets.items()):
            by_source[src] = {
                "n": len(rlist),
                "fade": round(float(np.nanmean([r["fade"] for r in rlist])), 3),
                "niqe": round(float(np.nanmean([r["niqe"] for r in rlist])), 3),
                "brisque": round(float(np.nanmean([r["brisque"] for r in rlist])), 2),
                "brisque_640w": round(float(np.nanmean([r["brisque_640w"] for r in rlist])), 2),
                "musiq": round(float(np.nanmean([r["musiq"] for r in rlist])), 2),
                "sky_dBR": round(float(np.nanmean([r["sky_b_minus_r_delta"] for r in rlist])), 4),
            }

        summary = {
            "track": track,
            "arm": arm,
            "split": split_id,
            "n": len(rows),
            "protocol": "unified_png_v2_pyiqa0116_pyfade100",
            "elapsed_sec": round(time.time() - t0, 1),
            "means": means,
            "by_source": by_source,
        }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    print(f"[SAVED] {out_json} ({summary['elapsed_sec']}s) -> {summary['means']}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser(description="Unified PNG evaluator for DehazeBench v2.")
    ap.add_argument("--pred_dir", type=str, required=True)
    ap.add_argument("--split", type=str, required=True,
                    choices=["syn_test_m61", "syn_val_m61", "real_test", "real_val", "owh_real_test", "owh_paired_2711"])
    ap.add_argument("--arm", type=str, required=True)
    ap.add_argument("--track", type=str, default="retrained", choices=["zeroshot", "retrained", "ours"])
    ap.add_argument("--out_json", type=str, default=None)
    ap.add_argument("--out_csv", type=str, default=None)
    ap.add_argument("--cpu_workers", type=int, default=4)
    args = ap.parse_args()

    out_json = Path(args.out_json) if args.out_json else (REPO_ROOT / "benchmark_results" / args.track / f"{args.arm}__{args.split}.json")
    out_csv = Path(args.out_csv) if args.out_csv else (REPO_ROOT / "outputs" / "benchmark_v2" / "csv" / args.track / f"{args.arm}__{args.split}.csv")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    evaluate_png_dir(Path(args.pred_dir), args.split, args.arm, args.track, out_json, out_csv, device, cpu_workers=args.cpu_workers)


if __name__ == "__main__":
    main()
