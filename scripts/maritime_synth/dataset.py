"""Framework-agnostic PyTorch datasets matching BasicSR maritime online haze synthesis.

Supports both:
  - Canonical ``m61`` protocol (BasicSR 020b): ``M6_1_maritime_clean_online`` +
    ``real_haze_priors_v4.json`` + symmetric clean ISP + ``lq_m61`` val/test +
    ``MaritimeRealHazy`` (1,060 balanced train / 132 val / 133 test).
  - Legacy ``m6`` protocol (BasicSR 020a): ``M6_maritime_wide_online`` +
    ``real_haze_priors.json`` (kept for backwards compatibility).
"""

from __future__ import annotations

import os
import random
from os import path as osp
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .maritime_haze_synth import MaritimeHazeSynthesizer

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_THIS_DIR = osp.dirname(osp.abspath(__file__))

# Legacy 020a preset (kept for backwards compatibility)
DEFAULT_020A_PRIORS_JSON = osp.join(_THIS_DIR, "real_haze_priors.json")
DEFAULT_020A_SYNTH_KWARGS: Dict[str, object] = {
    "regime_probs": [0.05, 0.20, 0.32, 0.25, 0.18],
    "identity_prob": 0.45,
    "dark_airlight_prob": 0.15,
    "neutral_airlight_prob": 0.20,
    "pre_gamma_prob": 0.35,
    "mtf_twoscale_prob": 0.45,
    "mtf_onescale_prob": 0.20,
    "max_noise_sigma": 0.022,
    "min_jpeg_q": 38,
}

# Canonical 020b M6.1 preset (exact byte-for-byte match with paper Stage-1 & Stage-2)
DEFAULT_M61_PRIORS_JSON = osp.join(_THIS_DIR, "real_haze_priors_v4.json")
DEFAULT_M61_SYNTH_METHOD = "M6_1_maritime_clean_online"
DEFAULT_M61_SYNTH_KWARGS: Dict[str, object] = {
    "regime_probs": [15, 17, 30, 22, 16],
    "identity_prob": 60,
    "dark_airlight_prob": 20,
    "neutral_airlight_prob": 20,
    "pre_gamma_prob": 35,
    "advection_prob": 50,
    "t_morph_prob": 25,
    "mtf_onescale_prob": 20,
    "pre_noise_prob": 25,
    "pre_noise_max_pm": 6,
    "post_noise_zero_prob": 60,
    "post_noise_mild_prob": 35,
    "post_noise_mild_pm": 2,
    "post_noise_mod_pm": 6,
    "jpeg_zero_prob": 70,
    "jpeg_hi_prob": 22,
    "min_jpeg_q": 55,
}


def get_synth_preset(protocol: str = "m61") -> Dict[str, object]:
    """Return canonical synthesis preset dict for ``'m61'`` (default) or ``'m6'``."""
    p = str(protocol).strip().lower()
    if p in ("m61", "m6.1", "020b"):
        return {
            "protocol": "m61",
            "synth_method": DEFAULT_M61_SYNTH_METHOD,
            "synth_kwargs": dict(DEFAULT_M61_SYNTH_KWARGS),
            "priors_json": DEFAULT_M61_PRIORS_JSON,
            "lq_subdir": "lq_m61",
        }
    if p in ("m6", "020a"):
        return {
            "protocol": "m6",
            "synth_method": "M6_maritime_wide_online",
            "synth_kwargs": dict(DEFAULT_020A_SYNTH_KWARGS),
            "priors_json": DEFAULT_020A_PRIORS_JSON,
            "lq_subdir": "lq",
        }
    raise ValueError(f"Unknown protocol={protocol!r}; expected 'm61' or 'm6'.")


def resolve_real_data_root(repo_root: str, real_data_root: Optional[str] = None, protocol: str = "m61") -> Tuple[str, Optional[str]]:
    """Resolve unpaired real maritime root and optional train_balanced manifest."""
    if real_data_root:
        r = str(real_data_root)
    elif str(protocol).strip().lower() in ("m61", "m6.1", "020b"):
        cand = osp.join(repo_root, "datasets", "MaritimeRealHazy")
        r = cand if osp.isdir(cand) else osp.join(repo_root, "datasets", "MaritimeHazeV2", "real_hazy")
    else:
        r = osp.join(repo_root, "datasets", "MaritimeHazeV2", "real_hazy")
    manifest = osp.join(r, "manifests", "train_balanced.txt")
    return r, (manifest if osp.isfile(manifest) else None)


def _resolve_norm_stats(
    input_norm: str,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    if input_norm == "none":
        return None, None
    if input_norm == "clip":
        mean = torch.tensor(CLIP_MEAN, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(CLIP_STD, dtype=torch.float32).view(3, 1, 1)
        return mean, std
    if input_norm == "imagenet":
        mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
        return mean, std
    raise ValueError(f"Unsupported input_norm={input_norm!r}; expected 'none'|'clip'|'imagenet'.")


def _hwc_f32_to_chw_tensor(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).float()


def _read_rgb_u8(path: str) -> np.ndarray:
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to decode RGB image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _read_disparity_01(path: str) -> np.ndarray:
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise RuntimeError(f"Failed to decode disparity map: {path}")
    if raw.ndim == 3:
        raw = raw[:, :, 0]
    if raw.dtype == np.uint16:
        return raw.astype(np.float32) / 65535.0
    return raw.astype(np.float32) / 255.0


def _paired_random_crop(
    gt: np.ndarray, lq: np.ndarray, crop_h: int, crop_w: int
) -> Tuple[np.ndarray, np.ndarray]:
    h, w = gt.shape[:2]
    if h < crop_h or w < crop_w:
        scale = max(crop_h / float(h), crop_w / float(w))
        nh = max(crop_h, int(round(h * scale)))
        nw = max(crop_w, int(round(w * scale)))
        gt = cv2.resize(gt, (nw, nh), interpolation=cv2.INTER_CUBIC)
        lq = cv2.resize(lq, (nw, nh), interpolation=cv2.INTER_CUBIC)
        h, w = nh, nw
    top = random.randint(0, h - crop_h)
    left = random.randint(0, w - crop_w)
    return gt[top : top + crop_h, left : left + crop_w], lq[top : top + crop_h, left : left + crop_w]


class OnlineMaritimeHazePairDataset(Dataset):
    """Online physics-grounded maritime haze synthesis dataset (M6.1 or legacy M6).

    Returns ``(lq_tensor, gt_tensor)`` where:
      - ``gt_tensor`` is always float32 RGB CHW in ``[0, 1]``.
      - ``lq_tensor`` is float32 RGB CHW in ``[0, 1]`` optionally normalized by ``input_norm``.
    """

    def __init__(
        self,
        dataroot_gt: str,
        dataroot_depth: str,
        meta_info_file: Optional[str] = None,
        priors_json: Optional[str] = DEFAULT_M61_PRIORS_JSON,
        synth_method: str = DEFAULT_M61_SYNTH_METHOD,
        synth_kwargs: Optional[Dict[str, object]] = None,
        resize_short_side_range: Optional[Tuple[int, int]] = (512, 768),
        max_synth_long_side: int = 1600,
        crop_size: Optional[int] = 512,
        use_hflip: bool = True,
        use_rot: bool = False,
        input_norm: str = "none",
        enlarge_ratio: int = 1,
        deterministic_eval: bool = False,
        eval_seed: int = 2026020,
    ) -> None:
        super().__init__()
        self.gt_folder = dataroot_gt
        self.depth_folder = dataroot_depth
        self.synth_method = synth_method
        if synth_kwargs is None:
            self.synth_kwargs = (
                dict(DEFAULT_M61_SYNTH_KWARGS)
                if synth_method == DEFAULT_M61_SYNTH_METHOD
                else dict(DEFAULT_020A_SYNTH_KWARGS)
            )
        else:
            self.synth_kwargs = dict(synth_kwargs)
        self.priors_json = priors_json if (priors_json and osp.isfile(priors_json)) else None
        self.resize_short_side_range = resize_short_side_range
        self.max_synth_long_side = int(max_synth_long_side)
        self.crop_size = crop_size
        self.use_hflip = bool(use_hflip)
        self.use_rot = bool(use_rot)
        self.enlarge_ratio = max(1, int(enlarge_ratio))
        self.deterministic_eval = bool(deterministic_eval)
        self.eval_seed = int(eval_seed)
        self.mean, self.std = _resolve_norm_stats(input_norm)

        if meta_info_file:
            with open(meta_info_file, "r", encoding="utf-8") as f:
                rels = [ln.strip() for ln in f if ln.strip()]
        else:
            rels = []
            for dp, _, fns in os.walk(self.gt_folder, followlinks=True):
                for fn in sorted(fns):
                    if osp.splitext(fn)[1].lower() in IMG_EXTS:
                        rels.append(osp.relpath(osp.join(dp, fn), self.gt_folder))
            rels.sort()

        self.items: List[Tuple[str, str, str]] = []
        missing_depth = 0
        for rel in rels:
            gt_p = osp.join(self.gt_folder, rel)
            stem = osp.splitext(rel)[0]
            dep_p = osp.join(self.depth_folder, f"{stem}.png")
            if not osp.exists(gt_p):
                raise FileNotFoundError(f"Missing GT image: {gt_p}")
            if not osp.exists(dep_p):
                missing_depth += 1
                continue
            self.items.append((rel, gt_p, dep_p))

        if missing_depth > 0:
            raise FileNotFoundError(
                f"{missing_depth}/{len(rels)} images missing depth PNG under {self.depth_folder}"
            )
        if not self.items:
            raise RuntimeError(f"Found 0 valid GT+depth pairs under {self.gt_folder}")

        self.synthesizer = MaritimeHazeSynthesizer(priors_json_path=self.priors_json)
        self._worker_init_done = False

    @property
    def num_unique(self) -> int:
        return len(self.items)

    def __len__(self) -> int:
        return len(self.items) * self.enlarge_ratio

    def _ensure_worker_setup(self) -> None:
        if not self._worker_init_done:
            cv2.setNumThreads(1)
            self._worker_init_done = True

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        self._ensure_worker_setup()
        real_idx = index % len(self.items)
        _, gt_path, dep_path = self.items[real_idx]

        gt_rgb = _read_rgb_u8(gt_path)
        disp_01 = _read_disparity_01(dep_path)
        h_gt, w_gt = gt_rgb.shape[:2]
        if disp_01.shape[:2] != (h_gt, w_gt):
            disp_01 = cv2.resize(disp_01, (w_gt, h_gt), interpolation=cv2.INTER_LINEAR)

        # Proportional short-side resize BEFORE full-frame synthesis (preserves sky->horizon->sea geometry)
        if not self.deterministic_eval and self.resize_short_side_range is not None:
            s_lo, s_hi = self.resize_short_side_range
            target_short = random.randint(s_lo, s_hi)
            short_gt = min(h_gt, w_gt)
            if short_gt != target_short:
                ratio = float(target_short) / float(short_gt)
                patch_min = int(self.crop_size) if self.crop_size is not None else 1
                new_h = max(patch_min, int(round(h_gt * ratio)))
                new_w = max(patch_min, int(round(w_gt * ratio)))
                if max(new_h, new_w) > self.max_synth_long_side and min(new_h, new_w) > patch_min:
                    cap_r = float(self.max_synth_long_side) / float(max(new_h, new_w))
                    ch_n = max(patch_min, int(round(new_h * cap_r)))
                    cw_n = max(patch_min, int(round(new_w * cap_r)))
                    new_h, new_w = ch_n, cw_n
                interp = cv2.INTER_AREA if ratio < 1.0 else cv2.INTER_CUBIC
                gt_rgb = cv2.resize(gt_rgb, (new_w, new_h), interpolation=interp)
                disp_01 = cv2.resize(disp_01, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        seed = (self.eval_seed + real_idx * 131 + 17) if self.deterministic_eval else random.randint(0, 2**31 - 1)
        lq_rgb_u8, _ = self.synthesizer.synthesize(
            gt_rgb,
            disp_01,
            method=self.synth_method,
            seed=seed,
            custom_cfg=self.synth_kwargs,
        )

        img_gt = gt_rgb.astype(np.float32) / 255.0
        img_lq = lq_rgb_u8.astype(np.float32) / 255.0

        if not self.deterministic_eval and self.crop_size is not None:
            img_gt, img_lq = _paired_random_crop(img_gt, img_lq, int(self.crop_size), int(self.crop_size))
            if self.use_hflip and random.random() < 0.5:
                img_gt = np.flip(img_gt, axis=1)
                img_lq = np.flip(img_lq, axis=1)
            if self.use_rot and random.random() < 0.5:
                img_gt = np.flip(img_gt, axis=0)
                img_lq = np.flip(img_lq, axis=0)

        t_lq = _hwc_f32_to_chw_tensor(img_lq)
        t_gt = _hwc_f32_to_chw_tensor(img_gt)
        if self.mean is not None and self.std is not None:
            t_lq = (t_lq - self.mean) / self.std
        return t_lq, t_gt


class PairedMaritimeEvalDataset(Dataset):
    """Deterministic full-frame paired evaluation dataset for frozen val/test splits."""

    def __init__(
        self,
        dataroot_lq: str,
        dataroot_gt: str,
        meta_info_file: Optional[str] = None,
        input_norm: str = "none",
        max_samples: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.dataroot_lq = dataroot_lq
        self.dataroot_gt = dataroot_gt
        self.mean, self.std = _resolve_norm_stats(input_norm)

        if meta_info_file:
            with open(meta_info_file, "r", encoding="utf-8") as f:
                rels = [ln.strip() for ln in f if ln.strip()]
        else:
            rels = sorted(
                fn for fn in os.listdir(dataroot_lq) if osp.splitext(fn)[1].lower() in IMG_EXTS
            )

        if max_samples is not None and max_samples > 0:
            rels = rels[:max_samples]

        self.items: List[Tuple[str, str, str]] = []
        for rel in rels:
            lq_p = osp.join(dataroot_lq, rel)
            gt_p = osp.join(dataroot_gt, rel)
            if not osp.exists(gt_p):
                stem = osp.splitext(rel)[0]
                matched = None
                for ext in (".png", ".jpg", ".jpeg", ".webp"):
                    cand = osp.join(dataroot_gt, stem + ext)
                    if osp.exists(cand):
                        matched = cand
                        break
                if matched is None:
                    raise FileNotFoundError(f"Missing GT pair for {lq_p}")
                gt_p = matched
            if not osp.exists(lq_p):
                # Fallback stem match on lq side too (e.g. .png vs .jpg in lq_m61)
                stem = osp.splitext(rel)[0]
                matched_lq = None
                for ext in (".png", ".jpg", ".jpeg", ".webp"):
                    cand = osp.join(dataroot_lq, stem + ext)
                    if osp.exists(cand):
                        matched_lq = cand
                        break
                if matched_lq is None:
                    raise FileNotFoundError(f"Missing LQ image: {lq_p}")
                lq_p = matched_lq
            self.items.append((rel, lq_p, gt_p))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        rel, lq_p, gt_p = self.items[index]
        lq = _read_rgb_u8(lq_p).astype(np.float32) / 255.0
        gt = _read_rgb_u8(gt_p).astype(np.float32) / 255.0
        t_lq = _hwc_f32_to_chw_tensor(lq)
        t_gt = _hwc_f32_to_chw_tensor(gt)
        if self.mean is not None and self.std is not None:
            t_lq = (t_lq - self.mean) / self.std
        return t_lq, t_gt, rel


class UnpairedRealHazyDataset(Dataset):
    """Recursively loads unpaired real hazy maritime images (supports sub-folders and balanced manifests)."""

    def __init__(
        self,
        root: str,
        file_list: Optional[Sequence[str]] = None,
        meta_info_file: Optional[str] = None,
        crop_size: Optional[int] = 256,
        train: bool = True,
        use_hflip: bool = True,
        input_norm: str = "clip",
        max_long_side: int = 1600,
        smart_crop_trials: int = 4,
    ) -> None:
        super().__init__()
        self.root = root
        self.crop_size = crop_size
        self.train = bool(train)
        self.use_hflip = bool(use_hflip)
        self.max_long_side = int(max_long_side)
        self.smart_crop_trials = max(1, int(smart_crop_trials))
        self.mean, self.std = _resolve_norm_stats(input_norm)

        if file_list is not None:
            self.paths = list(file_list)
        elif meta_info_file is not None and osp.isfile(meta_info_file):
            self.paths = []
            with open(meta_info_file, "r", encoding="utf-8") as f:
                for ln in f:
                    rel = ln.strip()
                    if not rel:
                        continue
                    p = rel if osp.isabs(rel) else osp.join(root, rel)
                    if osp.isfile(p):
                        self.paths.append(p)
        else:
            self.paths = []
            for dp, _, fns in os.walk(root, followlinks=True):
                for fn in sorted(fns):
                    if osp.splitext(fn)[1].lower() in IMG_EXTS:
                        self.paths.append(osp.join(dp, fn))
            self.paths.sort()
        if not self.paths:
            raise RuntimeError(f"Found 0 real hazy images under {root} (meta_info_file={meta_info_file})")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        p = self.paths[index]
        rgb = _read_rgb_u8(p)
        h, w = rgb.shape[:2]
        if self.train and self.crop_size is not None:
            cs = int(self.crop_size)
            if self.max_long_side > 0 and max(h, w) > self.max_long_side:
                s = float(self.max_long_side) / float(max(h, w))
                rgb = cv2.resize(rgb, (max(cs, int(round(w * s))), max(cs, int(round(h * s)))), interpolation=cv2.INTER_AREA)
                h, w = rgb.shape[:2]
            if min(h, w) < cs:
                scale = cs / float(min(h, w))
                rgb = cv2.resize(
                    rgb,
                    (max(cs, int(round(w * scale))), max(cs, int(round(h * scale)))),
                    interpolation=cv2.INTER_CUBIC,
                )
                h, w = rgb.shape[:2]
            # Smart crop: pick the highest-structure crop out of K trials so crops are not pure featureless sky
            best_crop = None
            best_score = -1.0
            for _ in range(self.smart_crop_trials):
                top = random.randint(0, h - cs)
                left = random.randint(0, w - cs)
                cand = rgb[top : top + cs, left : left + cs]
                if self.smart_crop_trials == 1:
                    best_crop = cand
                    break
                score = float(np.std(cand[::4, ::4]))
                if score > best_score:
                    best_score = score
                    best_crop = cand
            rgb = best_crop
            if self.use_hflip and random.random() < 0.5:
                rgb = np.flip(rgb, axis=1)

        img_f = rgb.astype(np.float32) / 255.0
        raw_t = _hwc_f32_to_chw_tensor(img_f)
        norm_t = (raw_t - self.mean) / self.std if (self.mean is not None and self.std is not None) else raw_t.clone()
        rel = osp.relpath(p, self.root)
        if self.train:
            return norm_t, raw_t
        return norm_t, raw_t, rel
