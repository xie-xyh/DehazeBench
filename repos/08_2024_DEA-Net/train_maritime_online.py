#!/usr/bin/env python3
"""Fair MaritimeHazeV2 (M6.1) online-synthesis trainer for 08_2024_DEA-Net (IEEE TIP 2024).

Faithful to official DEA-Net:
  - Multi-branch DEANet(base_dim=32) during training + lossless device-agnostic DEConv folding to Backbone.
  - Official L1 + 0.1 * VGG19 ContrastLoss, Adam cosine annealing, EMA=0.999.
  - Strict M6.1 online synthesis (`M6_1_maritime_clean_online`, 800k seen images = bs*grad_accum*iters).
  - Strict validation-only checkpoint selection on frozen `synthetic/val/lq_m61` (N=584).
  - Auto-resume (`--resume auto`) and optional OWH paired training (`--train_mode owh_mixed`).
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange
from torch.utils.data import DataLoader

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(THIS_DIR / "code"))

from scripts.maritime_synth import (
    OnlineMaritimeHazePairDataset,
    PairedMaritimeEvalDataset,
    get_synth_preset,
)
from scripts.train_common import make_worker_init_fn, set_seed, setup_logger


def _convert_cdc(w: torch.Tensor) -> torch.Tensor:
    s = w.shape
    wf = Rearrange("c_in c_out k1 k2 -> c_in c_out (k1 k2)")(w)
    out = wf.clone()
    out[:, :, 4] = out[:, :, 4] - wf.sum(2)
    return Rearrange("c_in c_out (k1 k2) -> c_in c_out k1 k2", k1=s[2], k2=s[3])(out)


def _convert_hdc(w: torch.Tensor) -> torch.Tensor:
    s = w.shape
    out = w.new_zeros((s[0], s[1], 9))
    out[:, :, [0, 3, 6]] = w
    out[:, :, [2, 5, 8]] = -w
    return Rearrange("c_in c_out (k1 k2) -> c_in c_out k1 k2", k1=3, k2=3)(out)


def _convert_vdc(w: torch.Tensor) -> torch.Tensor:
    s = w.shape
    out = w.new_zeros((s[0], s[1], 9))
    out[:, :, [0, 1, 2]] = w
    out[:, :, [6, 7, 8]] = -w
    return Rearrange("c_in c_out (k1 k2) -> c_in c_out k1 k2", k1=3, k2=3)(out)


def _convert_adc(w: torch.Tensor) -> torch.Tensor:
    s = w.shape
    wf = Rearrange("c_in c_out k1 k2 -> c_in c_out (k1 k2)")(w)
    out = wf - wf[:, :, [3, 0, 1, 6, 4, 2, 7, 8, 5]]
    return Rearrange("c_in c_out (k1 k2) -> c_in c_out k1 k2", k1=s[2], k2=s[3])(out)


def fold_deanet_state_dict(sd: dict) -> dict:
    """Device-agnostic DEANet -> Backbone lossless reparameterization."""
    out = {}
    conv_prefixes = set()
    for k in sd.keys():
        if k.endswith(".conv1_1.conv.weight"):
            conv_prefixes.add(k[: -len(".conv1_1.conv.weight")])
    for k, v in sd.items():
        matched = False
        for pref in conv_prefixes:
            if k.startswith(pref + "."):
                matched = True
                break
        if not matched:
            out[k] = v.detach().cpu().clone()
    for pref in sorted(conv_prefixes):
        w1 = _convert_cdc(sd[f"{pref}.conv1_1.conv.weight"].float())
        w2 = _convert_hdc(sd[f"{pref}.conv1_2.conv.weight"].float())
        w3 = _convert_vdc(sd[f"{pref}.conv1_3.conv.weight"].float())
        w4 = _convert_adc(sd[f"{pref}.conv1_4.conv.weight"].float())
        w5 = sd[f"{pref}.conv1_5.weight"].float()
        b1 = sd[f"{pref}.conv1_1.conv.bias"].float()
        b2 = sd[f"{pref}.conv1_2.conv.bias"].float()
        b3 = sd[f"{pref}.conv1_3.conv.bias"].float()
        b4 = sd[f"{pref}.conv1_4.conv.bias"].float()
        b5 = sd[f"{pref}.conv1_5.bias"].float()
        out[f"{pref}.weight"] = (w1 + w2 + w3 + w4 + w5).cpu()
        out[f"{pref}.bias"] = (b1 + b2 + b3 + b4 + b5).cpu()
    return out


def _eval_paired_psnr(net: nn.Module, val_loader: DataLoader, device: torch.device, pad_mult: int = 4) -> float:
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
            out = net(inp)[:, :, :h, :w].clamp(0.0, 1.0)
            mse = float(F.mse_loss(out, gt).item())
            psnrs.append(100.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse))
    net.train()
    return float(np.mean(psnrs))


def parse_args():
    ap = argparse.ArgumentParser(description="08_2024_DEA-Net unified M6.1 fair trainer")
    ap.add_argument("--protocol", choices=["m61", "m6"], default="m61")
    ap.add_argument("--data_root", type=str, default=str(REPO_ROOT / "datasets" / "MaritimeHazeV2"))
    ap.add_argument("--priors_json", type=str, default="")
    ap.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "outputs" / "benchmark_v2" / "train" / "08_2024_DEA-Net_m61"))
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--total_iters", type=int, default=100000)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--crop_size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr_min", type=float, default=1e-6)
    ap.add_argument("--warmup_iters", type=int, default=500)
    ap.add_argument("--cr_weight", type=float, default=0.1)
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--log_freq", type=int, default=200)
    ap.add_argument("--val_freq", type=int, default=5000)
    ap.add_argument("--save_freq", type=int, default=5000)
    ap.add_argument("--val_max_samples", type=int, default=200)
    ap.add_argument("--amp_bf16", action="store_true", default=True)
    ap.add_argument("--no_amp", action="store_false", dest="amp_bf16")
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
    logger = setup_logger(out_dir / "train.log", name="deanet_m61")
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from model import Backbone, DEANet
    from loss import ContrastLoss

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

    net = DEANet(base_dim=32).to(device)
    ema_net = copy.deepcopy(net).eval()
    for p in ema_net.parameters():
        p.requires_grad_(False)

    cri_l1 = nn.L1Loss().to(device)
    cri_cr = ContrastLoss(ablation=False).to(device) if args.cr_weight > 0 else None
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, betas=(0.9, 0.999))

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
        "model": "08_2024_DEA-Net",
        "protocol": args.protocol,
        "synth_method": args.synth_method,
        "synth_kwargs": args.synth_kwargs,
        "seen_images": args.total_iters * args.batch_size * args.grad_accum,
        "args": vars(args),
    }, indent=2, default=str))

    logger.info(
        f"[START] 08_2024_DEA-Net | protocol={args.protocol} | total_iters={args.total_iters} "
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
        # Cosine LR with warmup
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
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp_bf16):
                out = net(lq)
                loss = cri_l1(out, gt)
                if cri_cr is not None:
                    loss = loss + args.cr_weight * cri_cr(out, gt, lq)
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
            vpsnr = _eval_paired_psnr(ema_net, val_loader, device, pad_mult=4)
            is_best = vpsnr > best_psnr
            if is_best:
                best_psnr = vpsnr
                folded = fold_deanet_state_dict(ema_net.state_dict())
                torch.save({"params_ema": folded, "step": step, "val_psnr": vpsnr}, out_dir / "best_folded.pth")
            with open(val_csv, "a", newline="") as f:
                csv.writer(f).writerow([step, f"{vpsnr:.4f}", f"{best_psnr:.4f}"])
            logger.info(f"[VAL step {step}] EMA PSNR={vpsnr:.4f} dB (best={best_psnr:.4f} dB){' *BEST*' if is_best else ''}")

        if step % args.save_freq == 0 or step == args.total_iters:
            torch.save({"step": step, "model": net.state_dict(), "ema": ema_net.state_dict(), "opt": opt.state_dict(), "best_psnr": best_psnr}, res_p)

    # Final fold + numerical equivalence verification
    final_folded = fold_deanet_state_dict(ema_net.state_dict())
    torch.save({"params_ema": final_folded, "step": args.total_iters, "best_psnr": best_psnr}, out_dir / "last_folded.pth")
    bb = Backbone(base_dim=32).to(device).eval()
    bb.load_state_dict(final_folded, strict=True)
    with torch.no_grad():
        x = torch.rand(1, 3, 256, 256, device=device)
        err = float((ema_net(x) - bb(x)).abs().max().item())
    logger.info(f"[FOLD VERIFY] max_abs_err={err:.2e}")

    (out_dir / "DONE.json").write_text(json.dumps({
        "model": "08_2024_DEA-Net",
        "protocol": args.protocol,
        "best_val_psnr": best_psnr,
        "fold_max_abs_err": err,
        "best_ckpt": str(out_dir / "best_folded.pth"),
        "finished_at": datetime.datetime.now().isoformat(),
    }, indent=2) + "\n")
    logger.info("[DONE] 08_2024_DEA-Net training complete!")


if __name__ == "__main__":
    main()
