"""Framework-agnostic PyTorch datasets matching BasicSR 020a online maritime haze synthesis.

Synced with:
  - `/home/xieyuhang/Learn/BasicSR/basicsr/data/maritime_haze_synth.py`
  - `/home/xieyuhang/Learn/BasicSR/basicsr/data/online_maritime_haze_dataset.py`
  - `/home/xieyuhang/Learn/BasicSR/options/train/MaritimeSFNet/train_MaritimeSFNet_020a_M6online_CR_MHv2_100k_B8G2.yml`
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

DEFAULT_020A_PRIORS_JSON = osp.join(osp.dirname(osp.abspath(__file__)), "real_haze_priors.json")

# Exact M6_maritime_wide_online hyperparameters from BasicSR 020a config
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
    """Online wide-envelope maritime haze synthesis dataset (exact BasicSR 020a protocol).

    Returns ``(lq_tensor, gt_tensor)`` where:
      - ``gt_tensor`` is always float32 RGB CHW in ``[0, 1]``.
      - ``lq_tensor`` is float32 RGB CHW in ``[0, 1]`` optionally normalized by ``input_norm``.
    """

    def __init__(
        self,
        dataroot_gt: str,
        dataroot_depth: str,
        meta_info_file: Optional[str] = None,
        priors_json: Optional[str] = DEFAULT_020A_PRIORS_JSON,
        synth_method: str = "M6_maritime_wide_online",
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
        self.synth_kwargs = (
            dict(DEFAULT_020A_SYNTH_KWARGS) if synth_kwargs is None else dict(synth_kwargs)
        )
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
                    if ch_n >= patch_min and cw_n >= patch_min:
                        new_h, new_w = ch_n, cw_n
                interp = cv2.INTER_AREA if ratio < 1.0 else cv2.INTER_CUBIC
                gt_rgb = cv2.resize(gt_rgb, (new_w, new_h), interpolation=interp)
                disp_01 = cv2.resize(disp_01, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Fresh OS-entropy RNG during training so online haze never repeats across epochs/workers
        seed = (self.eval_seed + real_idx) if self.deterministic_eval else None
        lq_rgb, _ = self.synthesizer.synthesize(
            gt_rgb,
            disp_01,
            method=self.synth_method,
            seed=seed,
            defer_jpeg=False,
            custom_cfg=self.synth_kwargs if self.synth_kwargs else None,
        )

        img_gt = gt_rgb.astype(np.float32) / 255.0
        img_lq = lq_rgb.astype(np.float32) / 255.0

        if not self.deterministic_eval:
            if self.crop_size is not None:
                img_gt, img_lq = _paired_random_crop(img_gt, img_lq, self.crop_size, self.crop_size)
            if self.use_hflip and random.random() < 0.5:
                img_gt = np.flip(img_gt, axis=1)
                img_lq = np.flip(img_lq, axis=1)
            if self.use_rot:
                k = random.randint(0, 3)
                if k:
                    img_gt = np.rot90(img_gt, k)
                    img_lq = np.rot90(img_lq, k)

        t_lq = _hwc_f32_to_chw_tensor(img_lq)
        t_gt = _hwc_f32_to_chw_tensor(img_gt)
        if self.mean is not None and self.std is not None:
            t_lq = (t_lq - self.mean) / self.std
        return t_lq, t_gt


class PairedMaritimeEvalDataset(Dataset):
    """Deterministic full-resolution paired evaluation dataset for frozen MaritimeHazeV2 splits."""

    def __init__(
        self,
        dataroot_lq: str,
        dataroot_gt: str,
        meta_info_file: Optional[str] = None,
        input_norm: str = "none",
        max_samples: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.lq_folder = dataroot_lq
        self.gt_folder = dataroot_gt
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
                # Fallback: match same stem with different extension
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
                raise FileNotFoundError(f"Missing LQ image: {lq_p}")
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
    """Recursively loads unpaired real hazy maritime images (supports sub-folders by camera source)."""

    def __init__(
        self,
        root: str,
        file_list: Optional[Sequence[str]] = None,
        crop_size: Optional[int] = 256,
        train: bool = True,
        use_hflip: bool = True,
        input_norm: str = "clip",
    ) -> None:
        super().__init__()
        self.root = root
        self.crop_size = crop_size
        self.train = bool(train)
        self.use_hflip = bool(use_hflip)
        self.mean, self.std = _resolve_norm_stats(input_norm)

        if file_list is not None:
            self.paths = list(file_list)
        else:
            self.paths = []
            for dp, _, fns in os.walk(root, followlinks=True):
                for fn in sorted(fns):
                    if osp.splitext(fn)[1].lower() in IMG_EXTS:
                        self.paths.append(osp.join(dp, fn))
            self.paths.sort()
        if not self.paths:
            raise RuntimeError(f"Found 0 real hazy images under {root}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        p = self.paths[index]
        rgb = _read_rgb_u8(p)
        h, w = rgb.shape[:2]
        if self.train and self.crop_size is not None:
            cs = int(self.crop_size)
            # Keep scale realistic: random crop from min(cs, h, w) or resize short side >= cs
            if min(h, w) < cs:
                scale = cs / float(min(h, w))
                rgb = cv2.resize(
                    rgb,
                    (max(cs, int(round(w * scale))), max(cs, int(round(h * scale)))),
                    interpolation=cv2.INTER_CUBIC,
                )
                h, w = rgb.shape[:2]
            top = random.randint(0, h - cs)
            left = random.randint(0, w - cs)
            rgb = rgb[top : top + cs, left : left + cs]
            if self.use_hflip and random.random() < 0.5:
                rgb = np.flip(rgb, axis=1)

        img_f = rgb.astype(np.float32) / 255.0
        raw_t = _hwc_f32_to_chw_tensor(img_f)
        norm_t = (raw_t - self.mean) / self.std if (self.mean is not None and self.std is not None) else raw_t.clone()
        rel = osp.relpath(p, self.root)
        if self.train:
            return norm_t, raw_t
        return norm_t, raw_t, rel
