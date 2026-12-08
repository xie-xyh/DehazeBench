#!/usr/bin/env python3
"""Unified, minimal SwanLab metric schema shared across all DehazeBench trainers and re-uploaders.

Why this exists:
  Each upstream-aligned trainer previously logged its own stage-prefixed keys, hardware
  telemetry, per-layer gate vectors, matplotlib curve PNGs, and flattened Cartesian products
  of every evaluation arm (`final_eval/{arm}/{split}_{metric}`), creating 200-300+ cards in
  SwanLab and making cross-model overlay charts impractical.

Design:
  - Local disk artifacts (full CSVs, TensorBoard events, `curves*.png`, `synth_sanity/`, and
    multi-arm `final_eval/final_summary.json`) remain 100% untouched and lossless.
  - SwanLab receives ONLY a compact, identical set of core comparison keys (~17-19 scalars
    + 2 image panels) at unified default frequencies (`log_freq=200`, `val_freq=5000`,
    matching BasicSR `020a`).

Unified scalar keys:
  Train (every `log_freq`, default 200):
    - `train/loss`       : active dehazing stage total loss
    - `train/loss_l1`    : unweighted pixel L1 loss in [0, 1] (omitted if stage has no L1)
    - `train/lr`         : active learning rate

  Validation (every `val_freq`, default 5000, on frozen `val_fast200`):
    - `val/psnr`         : primary PSNR (EMA if EMA >= raw else raw)
    - `val/ssim`         : SSIM matching the primary PSNR model
    - `val/best_psnr`    : monotonic running best validation PSNR (omitted if N/A)
    - `val/best_ssim`    : corresponding / running best validation SSIM (omitted if N/A)
    - `val/real_dl1`           : optional mean |out - in| on real_hazy/val
    - `val/real_delta_sky_br`  : optional sky color shift delta(B-R) on real_hazy/val

  Final evaluation (single primary recommended arm from `final_summary.json`):
    - `final/syn_val_psnr`, `final/syn_val_ssim`     (+ optional `lpips`, `de2000`)
    - `final/syn_test_psnr`, `final/syn_test_ssim`   (+ optional `lpips`, `de2000`)
    - `final/real_val_musiq`, `final/real_val_niqe`, `final/real_val_clipiqa`
    - `final/real_test_musiq`, `final/real_test_niqe`, `final/real_test_clipiqa`
    - `final/real_test_dl1`, `final/real_test_delta_sky_br`
    - Optional NR-IQA if present in summary: `fade`, `brisque`, `maniqa`, `pi`

  Images (optional, max 4 strips per step; no `curves.png` or `synth_sanity` uploads):
    - `vis/val_syn`
    - `vis/val_real`
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

UNIFIED_LOG_FREQ: int = 200
UNIFIED_VAL_FREQ: int = 5000
CLEAN_SWANLAB_PROJECT: str = "dehaze-bench"

VIS_VAL_SYN: str = "vis/val_syn"
VIS_VAL_REAL: str = "vis/val_real"

PRIMARY_ARM_PRIORITY: Dict[str, Tuple[str, ...]] = {
    "01_2026_BiLaLoRA": ("lora_best", "base_reparam", "lora_final", "lora_best_clip"),
    "02_2026_StarIR": ("starir_best", "best", "ema_best", "raw_best", "starir_final", "final", "ema_final"),
    "03_2026_MDST-Dehaze": ("sen_best_psnr", "sen_best_ssim", "sen_final"),
    "04_2025_CoA": ("ema_best_r", "student_kd_r", "teacher_best", "ema_final_r", "ema_best_clip_r"),
    "05_2025_MB-TaylorFormerV2": ("best", "final"),
}

DEFAULT_ARM_PRIORITY: Tuple[str, ...] = (
    "best",
    "starir_best",
    "ema_best",
    "lora_best",
    "ema_best_r",
    "sen_best_psnr",
    "student_kd_r",
    "base_reparam",
    "teacher_best",
    "sen_best_ssim",
    "raw_best",
    "final",
    "starir_final",
    "ema_final",
    "sen_final",
    "lora_final",
    "ema_final_r",
)

_SYN_CORE_METRICS: Tuple[str, ...] = ("psnr", "ssim", "lpips", "de2000")
_REAL_IQA_METRICS: Tuple[str, ...] = ("musiq", "niqe", "clipiqa", "fade", "brisque", "maniqa", "pi")


def _to_finite_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        val = s
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fv):
        return None
    return fv


def select_primary_val(
    psnr_raw: Any,
    ssim_raw: Any,
    psnr_ema: Any = None,
    ssim_ema: Any = None,
) -> Tuple[Optional[float], Optional[float]]:
    """Return `(psnr, ssim)` of the winning candidate (EMA preferred on tie)."""
    pr = _to_finite_float(psnr_raw)
    sr = _to_finite_float(ssim_raw)
    pe = _to_finite_float(psnr_ema)
    se = _to_finite_float(ssim_ema)
    if pe is not None and (pr is None or pe >= pr):
        return pe, (se if se is not None else sr)
    return pr, (sr if sr is not None else se)


def format_train_log(
    loss: Any,
    lr: Any,
    loss_l1: Any = None,
) -> Dict[str, float]:
    """Build unified `train/*` SwanLab payload."""
    out: Dict[str, float] = {}
    fv_loss = _to_finite_float(loss)
    if fv_loss is not None:
        out["train/loss"] = fv_loss
    fv_l1 = _to_finite_float(loss_l1)
    if fv_l1 is not None:
        out["train/loss_l1"] = fv_l1
    fv_lr = _to_finite_float(lr)
    if fv_lr is not None:
        out["train/lr"] = fv_lr
    return out


def format_val_log(
    psnr: Any,
    ssim: Any,
    best_psnr: Any = None,
    best_ssim: Any = None,
    real_dl1: Any = None,
    real_delta_sky_br: Any = None,
) -> Dict[str, float]:
    """Build unified `val/*` SwanLab payload."""
    out: Dict[str, float] = {}
    fv_p = _to_finite_float(psnr)
    if fv_p is not None:
        out["val/psnr"] = fv_p
    fv_s = _to_finite_float(ssim)
    if fv_s is not None:
        out["val/ssim"] = fv_s
    fv_bp = _to_finite_float(best_psnr)
    if fv_bp is not None and fv_bp > 0.0:
        out["val/best_psnr"] = fv_bp
    fv_bs = _to_finite_float(best_ssim)
    if fv_bs is not None and fv_bs > 0.0:
        out["val/best_ssim"] = fv_bs
    fv_dl1 = _to_finite_float(real_dl1)
    if fv_dl1 is not None:
        out["val/real_dl1"] = fv_dl1
    fv_sky = _to_finite_float(real_delta_sky_br)
    if fv_sky is not None:
        out["val/real_delta_sky_br"] = fv_sky
    return out


def pick_primary_arm(
    arms: Mapping[str, Any],
    model_key: Optional[str] = None,
    preferred_arms: Optional[Sequence[str]] = None,
    arm_override: Optional[str] = None,
) -> Optional[str]:
    """Select the single primary evaluation arm from `summary['arms']`."""
    valid = [k for k, v in arms.items() if isinstance(v, Mapping) and v]
    if not valid:
        return None
    if arm_override:
        if arm_override in arms and isinstance(arms[arm_override], Mapping):
            return arm_override
        raise KeyError(f"Requested arm_override={arm_override!r} not found in available arms {valid}")

    candidates: list[str] = []
    if preferred_arms:
        candidates.extend(preferred_arms)
    if model_key:
        if model_key in PRIMARY_ARM_PRIORITY:
            candidates.extend(PRIMARY_ARM_PRIORITY[model_key])
        else:
            mk_low = model_key.lower()
            for known_k, prio in PRIMARY_ARM_PRIORITY.items():
                if known_k.lower() in mk_low or mk_low in known_k.lower():
                    candidates.extend(prio)
                    break
    candidates.extend(DEFAULT_ARM_PRIORITY)

    for c in candidates:
        if c in valid:
            return c
    return valid[0]


def format_final_eval(
    summary: Mapping[str, Any],
    preferred_arms: Optional[Sequence[str]] = None,
    arm_override: Optional[str] = None,
    model_key: Optional[str] = None,
) -> Tuple[Optional[str], Dict[str, float]]:
    """Extract compact `final/*` metrics for the single primary arm of `final_summary.json`.

    Supports both nested `{"arms": {"best": {"syn_val": {...}, ...}}}` and flat
    single-arm `{"syn_val": {...}, "syn_test": {...}, ...}` dicts.
    """
    arms = summary.get("arms")
    if isinstance(arms, Mapping) and arms:
        mk = model_key or (str(summary.get("model")) if summary.get("model") else None)
        chosen_arm = pick_primary_arm(
            arms,
            model_key=mk,
            preferred_arms=preferred_arms,
            arm_override=arm_override,
        )
        if chosen_arm is None:
            return None, {}
        arm_dict = arms[chosen_arm]
    else:
        chosen_arm = arm_override or "default"
        arm_dict = summary

    if not isinstance(arm_dict, Mapping):
        return chosen_arm, {}

    out: Dict[str, float] = {}
    for sp in ("syn_val", "syn_test"):
        sp_dict = arm_dict.get(sp)
        if not isinstance(sp_dict, Mapping):
            continue
        for mk in _SYN_CORE_METRICS:
            fv = _to_finite_float(sp_dict.get(mk))
            if fv is not None:
                out[f"final/{sp}_{mk}"] = fv

    for sp in ("real_val", "real_test"):
        sp_dict = arm_dict.get(sp)
        if not isinstance(sp_dict, Mapping):
            continue
        for mk in _REAL_IQA_METRICS:
            fv = _to_finite_float(sp_dict.get(mk))
            if fv is not None:
                out[f"final/{sp}_{mk}"] = fv
        if sp == "real_test":
            fv_dl1 = _to_finite_float(
                sp_dict.get("mean_dl1") if "mean_dl1" in sp_dict else sp_dict.get("dl1")
            )
            if fv_dl1 is not None:
                out["final/real_test_dl1"] = fv_dl1
            fv_sky = _to_finite_float(sp_dict.get("delta_sky_br"))
            if fv_sky is not None:
                out["final/real_test_delta_sky_br"] = fv_sky

    return chosen_arm, out
