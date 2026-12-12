#!/usr/bin/env python3
"""Fair MaritimeHazeV2 (M6.1) online-synthesis trainer for 06_2025_WDMamba (IEEE TCSVT 2025).

Faithful to official WDMamba:
  - WaveMamba(in_chn=3, wf=16, n_l_blocks=[1, 2, 2, 4], ffn_scale=2.0).
  - Official L1 + 0.25*(1 - SSIM) + 0.1*FFT loss, AdamW cosine annealing, EMA=0.999.
  - Strict M6.1 online synthesis (800k seen images = bs*grad_accum*iters).
  - Strict validation-only checkpoint selection on frozen `synthetic/val/lq_m61` (N=584).
  - Auto-resume (`--resume auto`).
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(THIS_DIR))

from scripts.maritime_synth import (
    OnlineMaritimeHazePairDataset,
    PairedMaritimeEvalDataset,
    get_synth_preset,
)
from scripts.train_common import make_worker_init_fn, set_seed, setup_logger


def _ssim_loss(x: torch.Tensor, y: torch.Tensor, k: int = 11) -> torch.Tensor:
    p = k // 2
    xp = F.pad(x, (p, p, p, p), mode="reflect")
    yp = F.pad(y, (p, p, p, p), mode="reflect")
    mu_x = F.avg_pool2d(xp, k, stride=1)
    mu_y = F.avg_pool2d(yp, k, stride=1)
    vx = F.avg_pool2d(xp * xp, k, stride=1) - mu_x * mu_x
    vy = F.avg_pool2d(yp * yp, k, stride=1) - mu_y * mu_y
    vxy = F.avg_pool2d(xp * yp, k, stride=1) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = ((2 * mu_x * mu_y + c1) * (2 * vxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (vx + vy + c2) + 1e-8)
    return (1.0 - ssim.clamp(-1.0, 1.0)).mean()


def _fft_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    fx = torch.fft.rfft2(x.float(), norm="ortho")
    fy = torch.fft.rfft2(y.float(), norm="ortho")
    return F.l1_loss(torch.view_as_real(fx), torch.view_as_real(fy))


def _eval_paired_psnr(net: nn.Module, val_loader: DataLoader, device: torch.device, pad_mult: int = 8) -> float:
    net.eval()
    psnrs = []
    with torch.inference_mode():
        for lq, gt, _ in val_loader:
            lq = lq.to(device)
            gt = gt.to(device)
            _, _, h, w = lq.shape
            ph = (pad_mult - h % pad_mult) % pad_mult
            pw = (pad_mult - w % pad_mult) % pad_mult
            inp = F.pad(lq, (0, pw, 0, ph), mode="reflect") if (ph or pw) else lq
            raw = net.restoration_network(inp)
            out = (raw[-1] if isinstance(raw, (tuple, list)) else raw)[:, :, :h, :w].clamp(0.0, 1.0)
            mse = float(F.mse_loss(out, gt).item())
            psnrs.append(100.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse))
    net.train()
    return float(np.mean(psnrs))


def parse_args():
    ap = argparse.ArgumentParser(description="06_2025_WDMamba unified M6.1 fair trainer")
    ap.add_argument("--protocol", choices=["m61", "m6"], default="m61")
    ap.add_argument("--data_root", type=str, default=str(REPO_ROOT / "datasets" / "MaritimeHazeV2"))
    ap.add_argument("--priors_json", type=str, default="")
    ap.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "outputs" / "benchmark_v2" / "train" / "06_2025_WDMamba_m61"))
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--total_iters", type=int, default=100000)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--crop_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr_min", type=float, default=1e-6)
    ap.add_argument("--warmup_iters", type=int, default=500)
    ap.add_argument("--ssim_weight", type=float, default=0.25)
    ap.add_argument("--fft_weight", type=float, default=0.1)
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--log_freq", type=int, default=200)
    ap.add_argument("--val_freq", type=int, default=5000)
    ap.add_argument("--save_freq", type=int, default=5000)
    ap.add_argument("--val_max_samples", type=int, default=200)
    ap.add_argument("--resume", choices=["auto", "none"], default="auto")
    args = ap.parse_args()
    preset = get_synth_preset(args.protocol)
    args.synth_method = str(preset["synth_method"])
    args.synth_kwargs = dict(preset["synth_kwargs"])
    args.lq_subdir = str(preset["lq_subdir"])
    if not args.priors_json:
        args.priors_json = str(preset["priors_json"])
    return args


def main():
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    (out_dir / "resume").mkdir(parents=True, exist_ok=True)
    logger = setup_logger(out_dir / "train.log", name="wdmamba_m61")
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from basicsr.archs.wavemamba_arch import WaveMamba, DWT
    dwt_fn = DWT().to(device)

    data_root = Path(args.data_root)
    tr_ds = OnlineMaritimeHazePairDataset(
        dataroot_gt=str(data_root / "synthetic" / "train" / "gt"),
        dataroot_depth=str(data_root / "synthetic" / "train" / "depth"),
        meta_info_file=str(data_root / "synthetic" / "meta_info_train.txt"),
        priors_json=args.priors_json,
        synth_method=args.synth_method,
        synth_kwargs=args.synth_kwargs,
        crop_size=args.crop_size,
        input_norm="none",
        enlarge_ratio=50,
    )
    val_ds = PairedMaritimeEvalDataset(
        dataroot_lq=str(data_root / "synthetic" / "val" / args.lq_subdir),
        dataroot_gt=str(data_root / "synthetic" / "val" / "gt"),
        meta_info_file=str(data_root / "synthetic" / "meta_info_val.txt"),
        input_norm="none",
        max_samples=args.val_max_samples if args.val_max_samples > 0 else None,
    )
    tr_loader = DataLoader(
        tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        pin_memory=True, drop_last=True, worker_init_fn=make_worker_init_fn(args.seed),
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2)

    net = WaveMamba(in_chn=3, wf=16, n_l_blocks=[1, 2, 2, 4], ffn_scale=2.0).to(device)
    ema_net = copy.deepcopy(net).eval()
    for p in ema_net.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-4)

    start_step = 0
    best_psnr = -1.0
    res_p = out_dir / "resume" / "resume_latest.pth"
    if args.resume == "auto" and res_p.is_file():
        ck = torch.load(res_p, map_location="cpu")
        net.load_state_dict(ck["model"])
        ema_net.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        start_step = int(ck["step"])
        best_psnr = float(ck.get("best_psnr", -1.0))
        logger.info(f"[RESUME] Loaded step={start_step}, best_psnr={best_psnr:.4f}")

    (out_dir / "run_config.json").write_text(json.dumps({
        "model": "06_2025_WDMamba",
        "protocol": args.protocol,
        "synth_method": args.synth_method,
        "synth_kwargs": args.synth_kwargs,
        "seen_images": args.total_iters * args.batch_size * args.grad_accum,
        "args": vars(args),
    }, indent=2, default=str))

    logger.info(
        f"[START] 06_2025_WDMamba | protocol={args.protocol} | total_iters={args.total_iters} "
        f"| eff_bs={args.batch_size*args.grad_accum} (seen={args.total_iters*args.batch_size*args.grad_accum}) "
        f"| crop={args.crop_size} | val_n={len(val_ds)}"
    )

    val_csv = out_dir / "val_history.csv"
    if not val_csv.is_file():
        with open(val_csv, "w", newline="") as f:
            csv.writer(f).writerow(["step", "val_psnr_ema", "best_psnr"])

    it = iter(tr_loader)
    t0 = time.time()
    loss_acc = 0.0
    for step in range(start_step + 1, args.total_iters + 1):
        if step <= args.warmup_iters:
            lr = args.lr * float(step) / float(max(1, args.warmup_iters))
        else:
            prog = float(step - args.warmup_iters) / float(max(1, args.total_iters - args.warmup_iters))
            lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            try:
                lq, gt = next(it)
            except StopIteration:
                it = iter(tr_loader)
                lq, gt = next(it)
            lq = lq.to(device, non_blocking=True)
            gt = gt.to(device, non_blocking=True)
            raw = net(lq)
            if isinstance(raw, (tuple, list)) and len(raw) == 3:
                pred_ll, pred_s1, out = raw
            elif isinstance(raw, (tuple, list)):
                pred_ll, pred_s1, out = None, None, raw[-1]
            else:
                pred_ll, pred_s1, out = None, None, raw
            loss = F.l1_loss(out, gt)
            if args.ssim_weight > 0:
                loss = loss + args.ssim_weight * _ssim_loss(out, gt)
            if args.fft_weight > 0:
                loss = loss + args.fft_weight * _fft_loss(out, gt)
            if pred_ll is not None:
                gt_ll = dwt_fn(gt)[: gt.shape[0]]
                loss = loss + F.l1_loss(pred_ll, gt_ll)
            if pred_s1 is not None and pred_s1.shape == gt.shape:
                loss = loss + 0.5 * F.l1_loss(pred_s1, gt)
            loss = loss / float(args.grad_accum)
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()

        with torch.no_grad():
            d = args.ema_decay
            for p_e, p_m in zip(ema_net.parameters(), net.parameters()):
                p_e.data.mul_(d).add_(p_m.data, alpha=1.0 - d)
            for b_e, b_m in zip(ema_net.buffers(), net.buffers()):
                b_e.data.copy_(b_m.data)

        loss_acc += step_loss
        if step % args.log_freq == 0 or step == 1:
            dt = max(time.time() - t0, 1e-6)
            ips = (step - start_step) / dt
            eta_h = (args.total_iters - step) / max(ips, 1e-6) / 3600.0
            logger.info(f"[step {step:6d}/{args.total_iters}] loss={loss_acc / min(step, args.log_freq):.5f} lr={lr:.2e} ({ips:.2f} it/s, ETA {eta_h:.2f}h)")
            loss_acc = 0.0

        if step % args.val_freq == 0 or step == args.total_iters:
            vpsnr = _eval_paired_psnr(ema_net, val_loader, device, pad_mult=8)
            is_best = vpsnr > best_psnr
            if is_best:
                best_psnr = vpsnr
                torch.save({"params": ema_net.state_dict(), "step": step, "val_psnr": vpsnr}, out_dir / "best_ema.pth")
            with open(val_csv, "a", newline="") as f:
                csv.writer(f).writerow([step, f"{vpsnr:.4f}", f"{best_psnr:.4f}"])
            logger.info(f"[VAL step {step}] EMA PSNR={vpsnr:.4f} dB (best={best_psnr:.4f} dB){' *BEST*' if is_best else ''}")

        if step % args.save_freq == 0 or step == args.total_iters:
            torch.save({"step": step, "model": net.state_dict(), "ema": ema_net.state_dict(), "opt": opt.state_dict(), "best_psnr": best_psnr}, res_p)

    torch.save({"params": ema_net.state_dict(), "step": args.total_iters, "best_psnr": best_psnr}, out_dir / "last_ema.pth")
    (out_dir / "DONE.json").write_text(json.dumps({
        "model": "06_2025_WDMamba",
        "protocol": args.protocol,
        "best_val_psnr": best_psnr,
        "best_ckpt": str(out_dir / "best_ema.pth"),
        "finished_at": datetime.datetime.now().isoformat(),
    }, indent=2) + "\n")
    logger.info("[DONE] 06_2025_WDMamba training complete!")


if __name__ == "__main__":
    main()
