#!/usr/bin/env python3
"""Replay completed DehazeBench (01-05+) and BasicSR logs into a clean unified SwanLab project.

Reads existing lossless local CSVs / `final_summary.json` (and optional BasicSR `train_*.log`)
WITHOUT modifying any training output, downsamples to a unified stride (`log_freq=200`,
`val_freq=5000` by default), and logs ONLY the compact keys defined in `scripts/swanlab_schema.py`.

Examples:
  # 1. Dry-run preview against all finished & running experiments under ./outputs
  python3 scripts/sync_swanlab_clean.py --mode dry_run --include_running

  # 2. Upload all finished runs (DONE.json present) into a brand-new clean project
  python3 scripts/sync_swanlab_clean.py --project dehaze-bench --mode online

  # 3. Split CoA into separate 0..100k Teacher & Student_KD_EMA runs for direct overlay
  python3 scripts/sync_swanlab_clean.py --project dehaze-bench --split_coa_stages --mode online

  # 4. Also upload BasicSR 020a training logs into the same project
  python3 scripts/sync_swanlab_clean.py --project dehaze-bench --mode online \\
      --basicsr_log /path/to/train_020a_*.log \\
      --basicsr_name 020a_MaritimeSFNetV2_M6online_100k

  # 5. Override the primary final_eval arm for a specific run
  python3 scripts/sync_swanlab_clean.py --project dehaze-bench --mode online \\
      --arm_override 01_2026_BiLaLoRA_MHv2_M6online=base_reparam
"""

from __future__ import annotations

import argparse
import csv
import datetime
import glob
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from swanlab_schema import (  # noqa: E402
    CLEAN_SWANLAB_PROJECT,
    PRIMARY_ARM_PRIORITY,
    UNIFIED_LOG_FREQ,
    UNIFIED_VAL_FREQ,
    VIS_VAL_REAL,
    VIS_VAL_SYN,
    _to_finite_float,
    format_final_eval,
    format_train_log,
    format_val_log,
    select_primary_val,
)


@dataclass
class ReplayRun:
    name: str
    layout: str
    source_dir: Optional[Path]
    is_done: bool
    train_raw_count: int = 0
    val_raw_count: int = 0
    train_points: Dict[int, Dict[str, float]] = field(default_factory=dict)
    val_points: Dict[int, Dict[str, float]] = field(default_factory=dict)
    image_points: Dict[int, Dict[str, List[Path]]] = field(default_factory=dict)
    final_step: Optional[int] = None
    final_arm: Optional[str] = None
    final_metrics: Dict[str, float] = field(default_factory=dict)
    available_arms: List[str] = field(default_factory=list)
    config: Dict[str, Any] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def all_scalar_keys(self) -> List[str]:
        keys = set()
        for d in self.train_points.values():
            keys.update(d.keys())
        for d in self.val_points.values():
            keys.update(d.keys())
        keys.update(self.final_metrics.keys())
        return sorted(keys)

    def merged_steps(self) -> List[Tuple[int, Dict[str, float]]]:
        merged: Dict[int, Dict[str, float]] = {}
        for s, d in self.train_points.items():
            merged.setdefault(s, {}).update(d)
        for s, d in self.val_points.items():
            merged.setdefault(s, {}).update(d)
        if self.final_metrics:
            fs = self.final_step
            if fs is None:
                fs = (max(merged.keys()) + 1) if merged else 1
            elif merged and fs <= max(merged.keys()):
                fs = max(merged.keys()) + 1
            merged.setdefault(fs, {}).update(self.final_metrics)
        return sorted(merged.items(), key=lambda kv: kv[0])


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _read_csv_dedup(csv_path: Path, step_col: str = "step") -> List[Tuple[int, Dict[str, str]]]:
    """Read CSV and deduplicate by integer step (last row wins across resumes)."""
    if not csv_path.is_file():
        return []
    by_step: Dict[int, Dict[str, str]] = {}
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fv = _to_finite_float(r.get(step_col))
            if fv is None:
                continue
            s = int(round(fv))
            if s <= 0:
                continue
            by_step[s] = r
    return sorted(by_step.items(), key=lambda kv: kv[0])


def _downsample_train(
    points: Dict[int, Dict[str, float]],
    log_freq: int,
    exact_stride: bool = False,
) -> Tuple[Dict[int, Dict[str, float]], Optional[str]]:
    """Keep step 1, final step, and multiples of `log_freq` (or nearest bucket if incompatible)."""
    if not points or log_freq <= 0:
        return dict(points), None
    steps = sorted(points.keys())
    first_s, last_s = steps[0], steps[-1]
    exact = {s: points[s] for s in steps if s == 1 or s == first_s or s == last_s or s % log_freq == 0}
    if exact_stride or len(steps) <= 3:
        return exact, None

    expected_ticks = max(1, (last_s // log_freq))
    interior_exact = sum(1 for s in exact if s % log_freq == 0)
    if interior_exact >= max(1, expected_ticks // 2):
        return exact, None

    # Fallback when logged steps do not align with log_freq (e.g., stride 150 vs target 200)
    picked: Dict[int, Dict[str, float]] = {first_s: points[first_s], last_s: points[last_s]}
    for tick in range(log_freq, last_s + 1, log_freq):
        best_s = min(steps, key=lambda s: (abs(s - tick), s))
        if abs(best_s - tick) <= log_freq // 2:
            picked[best_s] = points[best_s]
    note = f"train stride nearest-match to {log_freq} ({len(steps)}->{len(picked)} pts)"
    return dict(sorted(picked.items())), note


def _downsample_val(
    points: Dict[int, Dict[str, float]],
    val_freq: int,
    exact_stride: bool = False,
) -> Tuple[Dict[int, Dict[str, float]], Optional[str]]:
    """Downsample validation rows to `val_freq` while keeping real on-disk step indices."""
    if not points or val_freq <= 0:
        return dict(points), None
    steps = sorted(points.keys())
    last_s = steps[-1]
    if last_s < val_freq or len(steps) <= 2:
        return dict(points), None

    exact = {s: points[s] for s in steps if s % val_freq == 0 or s == last_s}
    if exact_stride:
        return exact, None

    expected_ticks = list(range(val_freq, last_s + 1, val_freq))
    matched_ticks = sum(1 for t in expected_ticks if t in points)
    if matched_ticks == len(expected_ticks):
        return exact, None

    # For each k * val_freq tick, keep the exact step if present; otherwise pick the
    # closest actual validation row within val_freq // 2 (never fabricates step numbers).
    # Handles incompatible historical strides such as 03_MDST's 2k grid vs target 5k.
    picked: Dict[int, Dict[str, float]] = {last_s: points[last_s]}
    used_nearest = False
    for tick in expected_ticks:
        if tick in points:
            picked[tick] = points[tick]
        else:
            best_s = min(steps, key=lambda s: (abs(s - tick), s))
            if abs(best_s - tick) <= val_freq // 2:
                picked[best_s] = points[best_s]
                if best_s != tick:
                    used_nearest = True
    note = (
        f"val stride aligned to {val_freq} ({len(steps)}->{len(picked)} pts, real steps kept)"
        if used_nearest
        else None
    )
    return dict(sorted(picked.items())), note


def _load_paired_val_csv(
    csv_path: Path,
    raw_p_col: str = "psnr_raw",
    raw_s_col: str = "ssim_raw",
    ema_p_col: str = "psnr_ema",
    ema_s_col: str = "ssim_ema",
    include_real_cols: bool = False,
    step_offset: int = 0,
    track_best: bool = True,
) -> Dict[int, Dict[str, float]]:
    rows = _read_csv_dedup(csv_path, "step")
    out: Dict[int, Dict[str, float]] = {}
    run_bp = -1.0
    run_bs = -1.0
    for s, r in rows:
        cp, cs = select_primary_val(r.get(raw_p_col), r.get(raw_s_col), r.get(ema_p_col), r.get(ema_s_col))
        if cp is None:
            continue
        bp_csv = _to_finite_float(r.get("best_psnr"))
        bs_csv = _to_finite_float(r.get("best_ssim"))
        if cp > run_bp:
            run_bp = cp
            if cs is not None:
                run_bs = max(run_bs, cs)
        if bp_csv is not None and bp_csv > run_bp:
            run_bp = bp_csv
        if bs_csv is not None and bs_csv > run_bs:
            run_bs = bs_csv
        payload = format_val_log(
            cp,
            cs,
            best_psnr=(run_bp if (track_best and run_bp > 0) else None),
            best_ssim=(run_bs if (track_best and run_bs > 0) else None),
            real_dl1=(r.get("real_dl1") if include_real_cols else None),
            real_delta_sky_br=(r.get("real_delta_sky_br") if include_real_cols else None),
        )
        if payload:
            out[step_offset + s] = payload
    return out


def _collect_val_images(
    val_steps: Iterable[int],
    step_offset: int,
    syn_dir_fn=None,
    real_dir_fn=None,
    max_items: int = 4,
) -> Dict[int, Dict[str, List[Path]]]:
    out: Dict[int, Dict[str, List[Path]]] = {}
    for g_step in val_steps:
        local_s = g_step - step_offset
        if local_s <= 0:
            continue
        if syn_dir_fn is not None:
            sd = syn_dir_fn(local_s)
            if sd is not None and sd.is_dir():
                imgs = sorted(sd.glob("*.png"))[:max_items]
                if imgs:
                    out.setdefault(g_step, {})[VIS_VAL_SYN] = imgs
        if real_dir_fn is not None:
            rd = real_dir_fn(local_s)
            if rd is not None and rd.is_dir():
                imgs = sorted(rd.glob("*.png"))[:max_items]
                if imgs:
                    out.setdefault(g_step, {})[VIS_VAL_REAL] = imgs
    return out


def _compact_config(run_cfg: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {}
    for k in ("model", "arch_preset", "arch_size", "dataset", "synth_method", "haze_source", "precision"):
        if k in run_cfg and run_cfg[k] is not None:
            cfg[k] = run_cfg[k]
    args_d = run_cfg.get("args")
    if isinstance(args_d, dict):
        for k in (
            "stage", "total_iters", "stage1_iters", "h2c_iters", "teacher_iters", "kd_iters",
            "ema_iters", "lora_epochs", "batch_size", "grad_accum", "crop_size",
            "lr", "stage1_lr", "h2c_lr", "teacher_lr", "kd_lr", "lora_lr",
            "amp_dtype", "teacher_amp", "seed", "log_freq", "val_freq", "h2c_val_freq",
        ):
            if k in args_d and args_d[k] is not None:
                cfg[f"orig_{k}" if k in ("log_freq", "val_freq") else k] = args_d[k]
    cfg.update(extra)
    return cfg


def _attach_final_eval(
    run: ReplayRun,
    out_dir: Path,
    model_key: Optional[str],
    preferred_arms: Optional[Sequence[str]],
    arm_override: Optional[str],
) -> None:
    sum_path = out_dir / "final_eval" / "final_summary.json"
    summary = _read_json(sum_path)
    if not summary:
        return
    arms = summary.get("arms")
    if isinstance(arms, dict):
        run.available_arms = sorted(arms.keys())
    try:
        chosen, metrics = format_final_eval(
            summary,
            preferred_arms=preferred_arms,
            arm_override=arm_override,
            model_key=model_key,
        )
    except KeyError as e:
        run.notes.append(f"WARN: {e}; skipping final/*")
        return
    run.final_arm = chosen
    run.final_metrics = metrics
    if chosen:
        run.config["primary_arm"] = chosen


def detect_layout(out_dir: Path) -> Optional[str]:
    if (out_dir / "stage1_base").is_dir() or (out_dir / "stage2_lora").is_dir():
        return "01_BiLaLoRA"
    if (out_dir / "stage3_h2c").is_dir() or (out_dir / "stage1_c2h").is_dir() or (out_dir / "stage2_c2c").is_dir():
        return "03_MDST-Dehaze"
    if (out_dir / "stage1_teacher").is_dir() or (out_dir / "stage2_kd").is_dir() or (out_dir / "stage3_ema").is_dir():
        return "04_CoA"
    if (out_dir / "train" / "loss.csv").is_file() or (out_dir / "train" / "val.csv").is_file():
        return "single_stage"
    if (out_dir / "final_eval" / "final_summary.json").is_file():
        return "eval_only"
    return None


def parse_output_dir(
    out_dir: Path,
    log_freq: int,
    val_freq: int,
    exact_stride: bool,
    upload_images: bool,
    split_coa_stages: bool,
    arm_overrides: Dict[str, str],
) -> List[ReplayRun]:
    layout = detect_layout(out_dir)
    if layout is None:
        return []

    run_name = out_dir.name
    is_done = (out_dir / "DONE.json").is_file()
    run_cfg = _read_json(out_dir / "run_config.json")
    args_d = run_cfg.get("args", {}) if isinstance(run_cfg.get("args"), dict) else {}
    model_str = str(run_cfg.get("model", ""))
    base_tags = ["DehazeBench", "unified_schema", "MaritimeHazeV2"]
    override_arm = arm_overrides.get(run_name)

    if layout == "01_BiLaLoRA":
        run = ReplayRun(
            name=run_name,
            layout=layout,
            source_dir=out_dir,
            is_done=is_done,
            tags=base_tags + ["BiLaLoRA"],
        )
        s1_loss = out_dir / "stage1_base" / "loss_stage1.csv"
        s1_val = out_dir / "stage1_base" / "val_stage1.csv"
        s2_val = out_dir / "stage2_lora" / "val_stage2.csv"

        s1_train_raw: Dict[int, Dict[str, float]] = {}
        for s, r in _read_csv_dedup(s1_loss, "step"):
            p = format_train_log(r.get("loss_l1"), r.get("lr"), loss_l1=r.get("loss_l1"))
            if p:
                s1_train_raw[s] = p
        s1_val_raw = _load_paired_val_csv(s1_val)

        has_s1 = bool(s1_train_raw or s1_val_raw)
        s1_train_ds, n1 = _downsample_train(s1_train_raw, log_freq, exact_stride)
        s1_val_ds, n2 = _downsample_val(s1_val_raw, val_freq, exact_stride)
        if n1:
            run.notes.append(f"s1 {n1}")
        if n2:
            run.notes.append(f"s1 {n2}")
        run.train_raw_count += len(s1_train_raw)
        run.val_raw_count += len(s1_val_raw)
        run.train_points.update(s1_train_ds)
        run.val_points.update(s1_val_ds)

        if upload_images and s1_val_ds:
            s1_sdir = out_dir / "stage1_base" / "val_samples"
            run.image_points.update(
                _collect_val_images(s1_val_ds.keys(), 0, syn_dir_fn=lambda s: s1_sdir / f"step_{s:06d}")
            )

        s2_rows = _read_csv_dedup(s2_val, "epoch")
        if s2_rows:
            s1_offset = (
                int(args_d.get("stage1_iters") or max(list(s1_train_raw.keys()) + list(s1_val_raw.keys())))
                if has_s1
                else 0
            )
            if not has_s1:
                run.notes.append("standalone Stage-2 LoRA run: x-axis = epoch")
            lora_lr = _to_finite_float(args_d.get("lora_lr"))
            s2_best_p = -1.0
            s2_best_s = -1.0
            s2_steps: List[int] = []
            for ep, r in s2_rows:
                g_step = s1_offset + ep
                s2_steps.append(g_step)
                tp = format_train_log(r.get("avg_clip_loss"), lora_lr)
                if tp:
                    run.train_points[g_step] = tp
                sp = _to_finite_float(r.get("syn_val_psnr"))
                ss = _to_finite_float(r.get("syn_val_ssim"))
                if not has_s1 and sp is not None and sp > s2_best_p:
                    s2_best_p = sp
                    if ss is not None:
                        s2_best_s = ss
                vp = format_val_log(
                    sp,
                    ss,
                    best_psnr=(s2_best_p if (not has_s1 and s2_best_p > 0) else None),
                    best_ssim=(s2_best_s if (not has_s1 and s2_best_s > 0) else None),
                    real_dl1=r.get("real_val_dl1"),
                    real_delta_sky_br=r.get("real_val_delta_sky_br"),
                )
                if vp:
                    run.val_points[g_step] = vp
            run.train_raw_count += len(s2_rows)
            run.val_raw_count += len(s2_rows)
            if upload_images and s2_steps:
                s2_sdir = out_dir / "stage2_lora" / "val_samples"
                run.image_points.update(
                    _collect_val_images(s2_steps, s1_offset, real_dir_fn=lambda e: s2_sdir / f"epoch_{e:03d}")
                )

        run.config = _compact_config(
            run_cfg,
            {"model": "01_2026_BiLaLoRA", "synced_log_freq": log_freq, "synced_val_freq": val_freq, "source_dir": str(out_dir)},
        )
        _attach_final_eval(
            run, out_dir, "01_2026_BiLaLoRA", PRIMARY_ARM_PRIORITY["01_2026_BiLaLoRA"], override_arm
        )
        return [run]

    if layout == "03_MDST-Dehaze":
        run = ReplayRun(
            name=run_name,
            layout=layout,
            source_dir=out_dir,
            is_done=is_done,
            tags=base_tags + ["MDST-Dehaze", str(run_cfg.get("haze_source", args_d.get("haze_source", ""))) or "H2C"],
        )
        run.notes.append("Stage-1 C2H & Stage-2 C2C skipped (Stage-3 H2C logged at native step; loss_l1 /= 10)")
        h2c_loss = out_dir / "stage3_h2c" / "loss_h2c.csv"
        h2c_val = out_dir / "stage3_h2c" / "val_h2c.csv"

        tr_raw: Dict[int, Dict[str, float]] = {}
        for s, r in _read_csv_dedup(h2c_loss, "step"):
            l1_w = _to_finite_float(r.get("loss_l1"))
            p = format_train_log(r.get("loss"), r.get("lr"), loss_l1=(l1_w / 10.0 if l1_w is not None else None))
            if p:
                tr_raw[s] = p
        va_raw = _load_paired_val_csv(
            h2c_val,
            raw_p_col="syn_psnr_raw",
            raw_s_col="syn_ssim_raw",
            ema_p_col="syn_psnr_ema",
            ema_s_col="syn_ssim_ema",
            include_real_cols=True,
        )
        tr_ds, n1 = _downsample_train(tr_raw, log_freq, exact_stride)
        va_ds, n2 = _downsample_val(va_raw, val_freq, exact_stride)
        if n1:
            run.notes.append(n1)
        if n2:
            run.notes.append(n2)
        run.train_raw_count = len(tr_raw)
        run.val_raw_count = len(va_raw)
        run.train_points = tr_ds
        run.val_points = va_ds

        if upload_images and va_ds:
            vdir = out_dir / "stage3_h2c" / "val_samples"
            run.image_points.update(
                _collect_val_images(
                    va_ds.keys(),
                    0,
                    syn_dir_fn=lambda s: vdir / f"step_{s:06d}_syn",
                    real_dir_fn=lambda s: vdir / f"step_{s:06d}_real",
                )
            )

        run.config = _compact_config(
            run_cfg,
            {"model": "03_2026_MDST-Dehaze", "synced_log_freq": log_freq, "synced_val_freq": val_freq, "source_dir": str(out_dir)},
        )
        _attach_final_eval(
            run, out_dir, "03_2026_MDST-Dehaze", PRIMARY_ARM_PRIORITY["03_2026_MDST-Dehaze"], override_arm
        )
        return [run]

    if layout == "04_CoA":
        def _read_coa_loss(csv_p: Path, has_gt_l1: bool, offset: int) -> Dict[int, Dict[str, float]]:
            d: Dict[int, Dict[str, float]] = {}
            for s, r in _read_csv_dedup(csv_p, "step"):
                p = format_train_log(r.get("loss"), r.get("lr"), loss_l1=(r.get("l1") if has_gt_l1 else None))
                if p:
                    d[offset + s] = p
            return d

        t_loss_raw = _read_coa_loss(out_dir / "stage1_teacher" / "loss_teacher.csv", True, 0)
        t_val_raw = _load_paired_val_csv(out_dir / "stage1_teacher" / "val_teacher.csv")
        k_loss_raw = _read_coa_loss(out_dir / "stage2_kd" / "loss_kd.csv", True, 0)
        k_val_raw = _load_paired_val_csv(out_dir / "stage2_kd" / "val_kd.csv")
        e_loss_raw = _read_coa_loss(out_dir / "stage3_ema" / "loss_ema.csv", False, 0)
        e_val_raw = _load_paired_val_csv(
            out_dir / "stage3_ema" / "val_ema.csv",
            include_real_cols=True,
            track_best=False,
        )

        t_iters = int(args_d.get("teacher_iters") or (max(t_loss_raw.keys()) if t_loss_raw else 100000))
        k_iters = int(args_d.get("kd_iters") or (max(k_loss_raw.keys()) if k_loss_raw else 100000))

        t_loss_ds, nt1 = _downsample_train(t_loss_raw, log_freq, exact_stride)
        t_val_ds, nt2 = _downsample_val(t_val_raw, val_freq, exact_stride)
        k_loss_ds, nk1 = _downsample_train(k_loss_raw, log_freq, exact_stride)
        k_val_ds, nk2 = _downsample_val(k_val_raw, val_freq, exact_stride)
        e_loss_ds, ne1 = _downsample_train(e_loss_raw, log_freq, exact_stride)
        e_val_ds, ne2 = _downsample_val(e_val_raw, val_freq, exact_stride)

        if split_coa_stages:
            results: List[ReplayRun] = []
            if t_loss_ds or t_val_ds:
                r_t = ReplayRun(
                    name=f"{run_name}__Teacher",
                    layout="04_CoA(teacher)",
                    source_dir=out_dir,
                    is_done=is_done,
                    train_raw_count=len(t_loss_raw),
                    val_raw_count=len(t_val_raw),
                    train_points=t_loss_ds,
                    val_points=t_val_ds,
                    tags=base_tags + ["CoA", "Stage1_Teacher"],
                )
                for n in (nt1, nt2):
                    if n:
                        r_t.notes.append(n)
                if upload_images and t_val_ds:
                    sd = out_dir / "stage1_teacher" / "val_samples"
                    r_t.image_points.update(_collect_val_images(t_val_ds.keys(), 0, syn_dir_fn=lambda s: sd / f"step_{s:06d}"))
                r_t.config = _compact_config(
                    run_cfg,
                    {"model": "04_2025_CoA", "coa_split": "teacher", "synced_log_freq": log_freq, "synced_val_freq": val_freq, "source_dir": str(out_dir)},
                )
                _attach_final_eval(r_t, out_dir, "04_2025_CoA", ("teacher_best",), arm_overrides.get(r_t.name))
                results.append(r_t)

            if k_loss_ds or k_val_ds or e_loss_ds or e_val_ds:
                r_s = ReplayRun(
                    name=f"{run_name}__Student_KD_EMA",
                    layout="04_CoA(kd+ema)",
                    source_dir=out_dir,
                    is_done=is_done,
                    train_raw_count=len(k_loss_raw) + len(e_loss_raw),
                    val_raw_count=len(k_val_raw) + len(e_val_raw),
                    tags=base_tags + ["CoA", "Stage2_KD", "Stage3_EMA"],
                )
                r_s.train_points.update(k_loss_ds)
                r_s.val_points.update(k_val_ds)
                for s, d in e_loss_ds.items():
                    r_s.train_points[k_iters + s] = d
                for s, d in e_val_ds.items():
                    r_s.val_points[k_iters + s] = d
                for label, n in (("kd", nk1), ("kd", nk2), ("ema", ne1), ("ema", ne2)):
                    if n:
                        r_s.notes.append(f"{label} {n}")
                if upload_images:
                    if k_val_ds:
                        ksd = out_dir / "stage2_kd" / "val_samples"
                        r_s.image_points.update(_collect_val_images(k_val_ds.keys(), 0, syn_dir_fn=lambda s: ksd / f"step_{s:06d}"))
                    if e_val_ds:
                        esd = out_dir / "stage3_ema" / "val_samples"
                        r_s.image_points.update(
                            _collect_val_images([k_iters + s for s in e_val_ds.keys()], k_iters, real_dir_fn=lambda s: esd / f"step_{s:06d}_real")
                        )
                r_s.config = _compact_config(
                    run_cfg,
                    {"model": "04_2025_CoA", "coa_split": "student_kd_ema", "synced_log_freq": log_freq, "synced_val_freq": val_freq, "source_dir": str(out_dir)},
                )
                _attach_final_eval(
                    r_s,
                    out_dir,
                    "04_2025_CoA",
                    ("ema_best_r", "student_kd_r", "ema_final_r", "ema_best_clip_r"),
                    arm_overrides.get(r_s.name) or override_arm,
                )
                results.append(r_s)
            return results

        run = ReplayRun(
            name=run_name,
            layout=layout,
            source_dir=out_dir,
            is_done=is_done,
            train_raw_count=len(t_loss_raw) + len(k_loss_raw) + len(e_loss_raw),
            val_raw_count=len(t_val_raw) + len(k_val_raw) + len(e_val_raw),
            tags=base_tags + ["CoA"],
        )
        run.train_points.update(t_loss_ds)
        run.val_points.update(t_val_ds)
        for s, d in k_loss_ds.items():
            run.train_points[t_iters + s] = d
        for s, d in k_val_ds.items():
            run.val_points[t_iters + s] = d
        for s, d in e_loss_ds.items():
            run.train_points[t_iters + k_iters + s] = d
        for s, d in e_val_ds.items():
            run.val_points[t_iters + k_iters + s] = d
        for label, n in (("teacher", nt1), ("teacher", nt2), ("kd", nk1), ("kd", nk2), ("ema", ne1), ("ema", ne2)):
            if n:
                run.notes.append(f"{label} {n}")
        if upload_images:
            if t_val_ds:
                sd = out_dir / "stage1_teacher" / "val_samples"
                run.image_points.update(_collect_val_images(t_val_ds.keys(), 0, syn_dir_fn=lambda s: sd / f"step_{s:06d}"))
            if k_val_ds:
                ksd = out_dir / "stage2_kd" / "val_samples"
                run.image_points.update(
                    _collect_val_images([t_iters + s for s in k_val_ds.keys()], t_iters, syn_dir_fn=lambda s: ksd / f"step_{s:06d}")
                )
            if e_val_ds:
                esd = out_dir / "stage3_ema" / "val_samples"
                run.image_points.update(
                    _collect_val_images(
                        [t_iters + k_iters + s for s in e_val_ds.keys()],
                        t_iters + k_iters,
                        real_dir_fn=lambda s: esd / f"step_{s:06d}_real",
                    )
                )
        run.config = _compact_config(
            run_cfg,
            {"model": "04_2025_CoA", "synced_log_freq": log_freq, "synced_val_freq": val_freq, "source_dir": str(out_dir)},
        )
        _attach_final_eval(run, out_dir, "04_2025_CoA", PRIMARY_ARM_PRIORITY["04_2025_CoA"], override_arm)
        return [run]

    # Single-stage (`02_StarIR`, `05_MB-TaylorFormerV2`, future `06-10`) or `eval_only`
    inferred_model = model_str or run_name
    run = ReplayRun(
        name=run_name,
        layout=layout,
        source_dir=out_dir,
        is_done=is_done,
        tags=base_tags + ([model_str] if model_str else []),
    )
    if layout == "single_stage":
        tr_raw: Dict[int, Dict[str, float]] = {}
        for s, r in _read_csv_dedup(out_dir / "train" / "loss.csv", "step"):
            loss_val = r.get("loss_total") if r.get("loss_total") not in (None, "") else r.get("loss")
            l1_val = r.get("loss_l1") if r.get("loss_l1") not in (None, "") else r.get("l1")
            p = format_train_log(loss_val, r.get("lr"), loss_l1=l1_val)
            if p:
                tr_raw[s] = p
        va_raw = _load_paired_val_csv(out_dir / "train" / "val.csv")
        tr_ds, n1 = _downsample_train(tr_raw, log_freq, exact_stride)
        va_ds, n2 = _downsample_val(va_raw, val_freq, exact_stride)
        if n1:
            run.notes.append(n1)
        if n2:
            run.notes.append(n2)
        run.train_raw_count = len(tr_raw)
        run.val_raw_count = len(va_raw)
        run.train_points = tr_ds
        run.val_points = va_ds
        if upload_images and va_ds:
            sdir = out_dir / "train" / "val_samples"
            run.image_points.update(_collect_val_images(va_ds.keys(), 0, syn_dir_fn=lambda s: sdir / f"step_{s:06d}"))

    run.config = _compact_config(
        run_cfg,
        {"synced_log_freq": log_freq, "synced_val_freq": val_freq, "source_dir": str(out_dir)},
    )
    _attach_final_eval(run, out_dir, inferred_model, None, override_arm)
    return [run]


_BSR_TRAIN_RE = re.compile(
    r"iter:\s*([\d,]+),\s*lr:\(([^)]+)\)[^\]]*\]\s*(.+)$"
)
_BSR_LOSS_RE = re.compile(r"\b(l_[A-Za-z0-9_]+):\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")
_BSR_VAL_HDR_RE = re.compile(r"Validation\s+(\S+)")
_BSR_METRIC_RE = re.compile(r"#\s*(psnr|ssim):\s*([+-]?\d+(?:\.\d+)?)", re.IGNORECASE)
_BSR_BEST_RE = re.compile(r"Best:\s*([+-]?\d+(?:\.\d+)?)\s*@\s*([\d,]+)\s*iter", re.IGNORECASE)


def parse_basicsr_logs(
    log_patterns: Sequence[str],
    run_name: str,
    log_freq: int,
    val_freq: int,
    exact_stride: bool,
    l1_scale: float = 1.0,
    val_dataset_filter: str = "",
    summary_json: Optional[Path] = None,
    arm_override: Optional[str] = None,
) -> ReplayRun:
    """Parse one or more BasicSR `train_*.log` files into the unified SwanLab schema."""
    paths: List[Path] = []
    for pat in log_patterns:
        for chunk in pat.split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            matches = sorted(glob.glob(chunk))
            if matches:
                paths.extend(Path(m) for m in matches if Path(m).is_file())
            else:
                p = Path(chunk)
                if p.is_file():
                    paths.append(p)
    if not paths:
        raise FileNotFoundError(f"No BasicSR log files matched: {log_patterns}")

    tr_raw: Dict[int, Dict[str, float]] = {}
    va_raw_pairs: Dict[int, Dict[str, float]] = {}
    cur_iter = 0
    in_val_ds: Optional[str] = None
    cur_val_buf: Dict[str, float] = {}

    def _flush_val() -> None:
        nonlocal cur_val_buf
        if cur_iter > 0 and "psnr" in cur_val_buf:
            if not val_dataset_filter or (in_val_ds and val_dataset_filter in in_val_ds):
                va_raw_pairs[cur_iter] = dict(cur_val_buf)
        cur_val_buf = {}

    for lp in paths:
        in_val_ds = None
        cur_val_buf = {}
        with open(lp, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                mt = _BSR_TRAIN_RE.search(line)
                if mt:
                    _flush_val()
                    in_val_ds = None
                    cur_iter = int(mt.group(1).replace(",", ""))
                    lr_first = mt.group(2).split(",")[0].strip()
                    losses = {k: float(v) for k, v in _BSR_LOSS_RE.findall(mt.group(3))}
                    if losses:
                        l_total = losses.get("l_total")
                        if l_total is None:
                            l_total = sum(losses.values())
                        l_pix_raw = losses.get("l_pix", losses.get("l_l1"))
                        l1_val = (l_pix_raw / l1_scale) if (l_pix_raw is not None and l1_scale > 0) else None
                        p = format_train_log(l_total, lr_first, loss_l1=l1_val)
                        if p:
                            tr_raw[cur_iter] = p
                    continue

                mv = _BSR_VAL_HDR_RE.search(line)
                if mv:
                    _flush_val()
                    in_val_ds = mv.group(1).strip()
                    continue

                if in_val_ds is not None:
                    mm = _BSR_METRIC_RE.search(line)
                    if mm:
                        cur_val_buf[mm.group(1).lower()] = float(mm.group(2))
                        mb = _BSR_BEST_RE.search(line)
                        if mb:
                            cur_val_buf[f"best_{mm.group(1).lower()}"] = float(mb.group(1))
                        continue
                    if "Saving models" in line or "End of training" in line:
                        _flush_val()
                        in_val_ds = None
        _flush_val()

    va_raw: Dict[int, Dict[str, float]] = {}
    run_bp = -1.0
    run_bs = -1.0
    for s in sorted(va_raw_pairs.keys()):
        d = va_raw_pairs[s]
        p_v = d.get("psnr")
        s_v = d.get("ssim")
        if p_v is not None and p_v > run_bp:
            run_bp = p_v
        if s_v is not None and s_v > run_bs:
            run_bs = s_v
        va_raw[s] = format_val_log(
            p_v,
            s_v,
            best_psnr=(run_bp if run_bp > 0 else None),
            best_ssim=(run_bs if run_bs > 0 else None),
        )

    tr_ds, n1 = _downsample_train(tr_raw, log_freq, exact_stride)
    va_ds, n2 = _downsample_val(va_raw, val_freq, exact_stride)

    run = ReplayRun(
        name=run_name or paths[-1].parent.name,
        layout="BasicSR_log",
        source_dir=paths[-1].parent,
        is_done=True,
        train_raw_count=len(tr_raw),
        val_raw_count=len(va_raw),
        train_points=tr_ds,
        val_points=va_ds,
        tags=["DehazeBench", "BasicSR", "unified_schema", "MaritimeHazeV2"],
        config={
            "model": run_name or paths[-1].parent.name,
            "source_logs": [str(p) for p in paths],
            "basicsr_l1_scale": l1_scale,
            "synced_log_freq": log_freq,
            "synced_val_freq": val_freq,
        },
    )
    run.notes.append(f"parsed {len(paths)} log file(s)")
    if n1:
        run.notes.append(n1)
    if n2:
        run.notes.append(n2)

    if summary_json and summary_json.is_file():
        summ = _read_json(summary_json)
        chosen, metrics = format_final_eval(summ, arm_override=arm_override)
        run.final_arm = chosen
        run.final_metrics = metrics
        if chosen:
            run.config["primary_arm"] = chosen
    return run


def upload_run(
    run: ReplayRun,
    project: str,
    workspace: str,
    mode: str,
    log_dir: Path,
    description: str,
) -> Optional[str]:
    import swanlab

    init_kwargs: Dict[str, Any] = {
        "project": project,
        "experiment_name": run.name,
        "mode": mode,
        "config": run.config,
        "tags": [t for t in run.tags if t],
        "log_dir": str(log_dir / run.name),
    }
    if workspace.strip():
        init_kwargs["workspace"] = workspace.strip()
    if description.strip():
        init_kwargs["description"] = description.strip()

    sw_run = swanlab.init(**init_kwargs)
    rid = str(getattr(sw_run, "id", "") or getattr(getattr(sw_run, "public", None), "run_id", "") or "")

    merged = run.merged_steps()
    try:
        for step, scalars in merged:
            payload: Dict[str, Any] = dict(scalars)
            if step in run.image_points:
                for ikey, ipaths in run.image_points[step].items():
                    imgs = [swanlab.Image(str(p), caption=p.stem) for p in ipaths if p.is_file()]
                    if imgs:
                        payload[ikey] = imgs if len(imgs) > 1 else imgs[0]
            if payload:
                swanlab.log(payload, step=int(step))
        swanlab.finish(state="success")
    except Exception as e:
        try:
            swanlab.finish(state="crashed", error=str(e)[:500])
        except Exception:
            pass
        raise

    if run.source_dir and run.source_dir.is_dir() and rid:
        rec_path = run.source_dir / "swanlab_clean_run_ids.json"
        rec = _read_json(rec_path)
        rec[f"{project}/{run.name}"] = {
            "run_id": rid,
            "project": project,
            "mode": mode,
            "primary_arm": run.final_arm,
            "synced_at": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        rec_path.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    return rid


def parse_arm_overrides(items: Sequence[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--arm_override must be 'run_name=arm_name', got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def print_summary(runs: Sequence[ReplayRun], show_samples: bool = True) -> None:
    if not runs:
        print("No matching runs found.")
        return
    all_keys = set()
    print(f"\nDiscovered {len(runs)} replay run(s):")
    print("-" * 112)
    print(f"{'Run Name':<46} {'Layout':<16} {'Stat':<5} {'Train':<11} {'Val':<9} {'Final':<18}")
    print("-" * 112)
    for r in runs:
        st = "DONE" if r.is_done else "RUN"
        tr_s = f"{r.train_raw_count}->{len(r.train_points)}"
        va_s = f"{r.val_raw_count}->{len(r.val_points)}"
        fn_s = f"{r.final_arm} ({len(r.final_metrics)})" if r.final_metrics else "-"
        print(f"{r.name:<46} {r.layout:<16} {st:<5} {tr_s:<11} {va_s:<9} {fn_s:<18}")
        all_keys.update(r.all_scalar_keys())
        for note in r.notes:
            print(f"    note: {note}")
        if r.available_arms:
            print(f"    arms: {', '.join(r.available_arms)}")
        if show_samples:
            merged = r.merged_steps()
            if merged:
                s0, d0 = merged[0]
                s1, d1 = merged[-1]
                print(f"    first @{s0}: { {k: round(v, 5) for k, v in d0.items()} }")
                if s1 != s0:
                    print(f"    last  @{s1}: { {k: round(v, 5) for k, v in d1.items()} }")
            if r.image_points:
                n_img_steps = len(r.image_points)
                print(f"    images: {n_img_steps} step(s)")
    print("-" * 112)
    print(f"Total unique SwanLab scalar cards ({len(all_keys)}): {', '.join(sorted(all_keys))}\n")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Replay local DehazeBench & BasicSR runs into a clean unified SwanLab project."
    )
    ap.add_argument("--outputs_dir", type=str, default=str(REPO_ROOT / "outputs"))
    ap.add_argument("--runs", type=str, nargs="*", default=None,
                    help="Optional run directory names (or comma-separated substrings) to include")
    ap.add_argument("--project", type=str, default=CLEAN_SWANLAB_PROJECT,
                    help=f"Target SwanLab project name (default: {CLEAN_SWANLAB_PROJECT})")
    ap.add_argument("--workspace", type=str, default="")
    ap.add_argument("--description", type=str, default="Unified clean schema replay (log_freq=200, val_freq=5000)")
    ap.add_argument("--mode", choices=["dry_run", "online", "offline", "local"], default="dry_run",
                    help="Default is dry_run (safe preview without uploading)")
    ap.add_argument("--log_freq", type=int, default=UNIFIED_LOG_FREQ,
                    help=f"Target train logging stride; 0 disables downsampling (default: {UNIFIED_LOG_FREQ})")
    ap.add_argument("--val_freq", type=int, default=UNIFIED_VAL_FREQ,
                    help=f"Target val logging stride; 0 disables downsampling (default: {UNIFIED_VAL_FREQ})")
    ap.add_argument("--exact_stride", action="store_true", default=False,
                    help="Keep ONLY exact multiples of log_freq/val_freq (plus first/last); no nearest-tick fallback")
    ap.add_argument("--include_running", action="store_true", default=False,
                    help="Also include runs without DONE.json (default skips unfinished runs)")
    ap.add_argument("--upload_images", action="store_true", default=False,
                    help="Also upload up to 4 PNG strips per val step under vis/val_syn & vis/val_real")
    ap.add_argument("--split_coa_stages", action="store_true", default=False,
                    help="Emit 04_CoA as two runs (Teacher 0..100k & Student_KD_EMA 0..120k) for direct 0..100k overlay")
    ap.add_argument("--arm_override", action="append", default=[],
                    help="Override primary final_eval arm as 'run_name=arm_name' (repeatable)")
    ap.add_argument("--log_dir", type=str, default=str(REPO_ROOT / "outputs" / "_swanlog_clean"),
                    help="Local SwanLab spool directory for clean replays")

    # Optional BasicSR log ingestion (e.g. 020a MaritimeSFNetV2)
    ap.add_argument("--basicsr_log", type=str, nargs="*", default=None,
                    help="One or more BasicSR train_*.log paths/globs (or comma-separated)")
    ap.add_argument("--basicsr_name", type=str, default="020a_MaritimeSFNetV2_M6online")
    ap.add_argument("--basicsr_l1_scale", type=float, default=1.0,
                    help="Divide BasicSR l_pix by this weight if loss_weight != 1.0")
    ap.add_argument("--basicsr_val_filter", type=str, default="",
                    help="Optional substring filter on BasicSR 'Validation <dataset>' header")
    ap.add_argument("--basicsr_summary_json", type=str, default="",
                    help="Optional JSON file with syn_val/syn_test/real_val/real_test final metrics")
    ap.add_argument("--only_basicsr", action="store_true", default=False,
                    help="Skip scanning --outputs_dir and process only --basicsr_log")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    arm_overrides = parse_arm_overrides(args.arm_override)

    filters: List[str] = []
    if args.runs:
        for item in args.runs:
            filters.extend(x.strip() for x in item.split(",") if x.strip())

    runs: List[ReplayRun] = []
    if not args.only_basicsr:
        out_root = Path(args.outputs_dir)
        if out_root.is_dir():
            for child in sorted(out_root.iterdir()):
                if not child.is_dir() or child.name.startswith("_") or child.name.startswith("."):
                    continue
                if filters and not any(f == child.name or f in child.name for f in filters):
                    continue
                parsed = parse_output_dir(
                    child,
                    log_freq=args.log_freq,
                    val_freq=args.val_freq,
                    exact_stride=args.exact_stride,
                    upload_images=args.upload_images,
                    split_coa_stages=args.split_coa_stages,
                    arm_overrides=arm_overrides,
                )
                for r in parsed:
                    if not r.is_done and not args.include_running:
                        print(f"[skip running] {r.name} (no DONE.json; pass --include_running to include)")
                        continue
                    runs.append(r)
        elif not args.basicsr_log:
            print(f"ERROR: outputs_dir not found: {out_root}", file=sys.stderr)
            return 1

    if args.basicsr_log:
        bsr_run = parse_basicsr_logs(
            log_patterns=args.basicsr_log,
            run_name=args.basicsr_name,
            log_freq=args.log_freq,
            val_freq=args.val_freq,
            exact_stride=args.exact_stride,
            l1_scale=args.basicsr_l1_scale,
            val_dataset_filter=args.basicsr_val_filter,
            summary_json=(Path(args.basicsr_summary_json) if args.basicsr_summary_json else None),
            arm_override=arm_overrides.get(args.basicsr_name),
        )
        runs.append(bsr_run)

    print_summary(runs, show_samples=(args.mode == "dry_run"))

    if args.mode == "dry_run":
        print(
            f"[dry_run] Zero data uploaded. Re-run with `--project {args.project} --mode online` "
            "once your target experiments finish."
        )
        return 0

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    for idx, r in enumerate(runs, 1):
        merged = r.merged_steps()
        if not merged:
            print(f"[{idx}/{len(runs)}] Skipping empty run: {r.name}")
            continue
        print(f"[{idx}/{len(runs)}] Uploading {r.name} -> project={args.project} ({len(merged)} steps, mode={args.mode})...")
        rid = upload_run(
            r,
            project=args.project,
            workspace=args.workspace,
            mode=args.mode,
            log_dir=log_dir,
            description=args.description,
        )
        print(f"    done! run_id={rid or '(local)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
