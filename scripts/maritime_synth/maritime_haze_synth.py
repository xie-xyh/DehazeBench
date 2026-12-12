"""Realistic Maritime Haze Synthesis Engine (Offline & Online Dual-Mode).

Implements physics-grounded maritime atmospheric scattering aligned with empirical
real-world sea-fog optical priors (airlight chromaticity manifold, wavelength-dependent
aerosol dispersion, hybrid perspective-exponential depth from Depth-Anything-V2-Large,
marine boundary-layer advection non-uniformity, two-scale forward-scattering MTF/PSF blur,
and physically calibrated post-scattering camera ISP chain).

Designed without the `_dataset.py` suffix so BasicSR auto-registry stays unaffected while
both offline prototype scripts and future online BasicSR datasets can directly import:
    from basicsr.data.maritime_haze_synth import MaritimeHazeSynthesizer
"""
import json
import os
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


def clean_depth_osd_glitches(disp_01: np.ndarray) -> np.ndarray:
    """Suppress isolated sharp text-OSD disparity glitches (e.g. CCTV timestamps and
    bottom camera labels) in top/bottom borders while keeping ship hulls/masts intact."""
    h, w = disp_01.shape[:2]
    out = disp_01.copy().astype(np.float32)

    # 1. Top 9% strip: dark CCTV timestamps over bright sky create sharp positive spikes
    bh_top = max(8, int(round(h * 0.09)))
    top = out[:bh_top, :]
    k_top = min(31, max(9, (bh_top // 2) | 1))
    top_med = cv2.medianBlur((np.clip(top, 0.0, 1.0) * 255.0).astype(np.uint8), k_top).astype(np.float32) / 255.0
    spike_top = (top - top_med) > 0.16
    if spike_top.any():
        spike_u8 = cv2.dilate(spike_top.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        top[spike_u8] = top_med[spike_u8]
        out[:bh_top, :] = top

    # 2. Bottom 7% corners (left 45% / right 45%): bright white OSD text over dark water
    # can cause isolated negative disparity dips; replace only sharp narrow dips
    bh_bot = max(8, int(round(h * 0.07)))
    bot = out[h - bh_bot:, :]
    k_bot = min(25, max(9, (bh_bot // 2) | 1))
    bot_med = cv2.medianBlur((np.clip(bot, 0.0, 1.0) * 255.0).astype(np.uint8), k_bot).astype(np.float32) / 255.0
    corner_mask = np.zeros_like(bot, dtype=bool)
    cw = int(round(w * 0.45))
    corner_mask[:, :cw] = True
    corner_mask[:, w - cw:] = True
    spike_bot = ((bot_med - bot) > 0.25) & corner_mask
    if spike_bot.any():
        spike_u8 = cv2.dilate(spike_bot.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        bot[spike_u8] = bot_med[spike_u8]
        out[h - bh_bot:, :] = bot

    return out


def disparity_to_perspective_depth(
    disp_01: np.ndarray,
    eps: float = 0.14,
    gamma: float = 1.10,
    sky_boost: bool = True,
) -> np.ndarray:
    """Map normalized relative disparity [0, 1] (1=near, 0=sky) to pinhole perspective
    distance d(x) in [0, 1] via z ~ 1 / (disp + eps)."""
    d = np.clip(disp_01.astype(np.float32), 0.0, 1.0)
    z = 1.0 / (d + float(eps))
    z_min = 1.0 / (1.0 + float(eps))
    z_max = 1.0 / float(eps)
    d_persp = np.clip((z - z_min) / (z_max - z_min + 1e-8), 0.0, 1.0)
    if gamma != 1.0:
        d_persp = np.power(d_persp, float(gamma))
    if sky_boost:
        sky_w = np.clip((0.04 - d) / 0.04, 0.0, 1.0)
        d_persp = d_persp * (1.0 - sky_w) + 1.0 * sky_w
    return d_persp.astype(np.float32)


def disparity_to_maritime_hybrid_depth(
    disp_01: np.ndarray,
    eps: float = 0.50,
    gamma_pow: float = 1.35,
    persp_weight: float = 0.60,
) -> np.ndarray:
    """Calibrated hybrid perspective-power depth for affine-invariant DAv2-Large disparity.

    Pure small-eps 1/(u+0.14) collapses mid-range ocean & ships (u=0.5 -> d=0.07),
    leaving 70% of the water un-hazed. Blending shift-calibrated perspective depth
    (eps in [0.32, 0.78]) with power-law depth (1-u)^gamma preserves:
      - Exact sky=1.0 equilibrium and horizon continuity (Spearman=0.99),
      - Crisp ship/mast/coastline depth boundaries,
      - Realistic mid-range ocean & vessel optical depth (u=0.5 -> d~0.32..0.44).
    """
    u = np.clip(disp_01.astype(np.float32), 0.0, 1.0)
    z = 1.0 / (u + float(eps))
    z_min = 1.0 / (1.0 + float(eps))
    z_max = 1.0 / float(eps)
    d_persp = np.clip((z - z_min) / (z_max - z_min + 1e-8), 0.0, 1.0)
    d_pow = np.power(np.clip(1.0 - u, 0.0, 1.0), float(gamma_pow))
    d = float(persp_weight) * d_persp + (1.0 - float(persp_weight)) * d_pow
    # Smooth sky boundary equilibrium (u < 0.04 -> d -> 1.0 without hard seam)
    sky_w = np.clip((0.04 - u) / 0.04, 0.0, 1.0)
    d = d * (1.0 - sky_w) + 1.0 * sky_w
    return np.clip(d, 0.0, 1.0).astype(np.float32)


def generate_anisotropic_fog_field(
    h: int,
    w: int,
    rng: np.random.Generator,
    horiz_stretch: float = 2.6,
    octaves: Tuple[Tuple[int, float], ...] = ((5, 0.55), (12, 0.30), (24, 0.15)),
) -> np.ndarray:
    """Generate smooth zero-mean unit-std 2D multi-octave horizontally-stretched sea-fog field."""
    acc = np.zeros((h, w), dtype=np.float32)
    for gh, weight in octaves:
        gw = max(3, int(round(gh * (w / max(1.0, float(h))) / horiz_stretch)))
        grid = rng.standard_normal((max(3, gh), gw)).astype(np.float32)
        up = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        acc += weight * up
    acc -= acc.mean()
    std = float(acc.std())
    if std > 1e-6:
        acc /= std
    return np.clip(acc, -2.2, 2.2)


def estimate_scene_sky_color(rgb_f: np.ndarray, disp_01: np.ndarray) -> np.ndarray:
    """Estimate natural upper-sky / bright atmospheric tone from the clean scene itself."""
    h, w = disp_01.shape[:2]
    sky_mask = disp_01 <= np.percentile(disp_01, 15)
    top_mask = np.zeros_like(sky_mask)
    top_mask[:max(8, int(h * 0.30)), :] = True
    mask = sky_mask & top_mask
    if mask.sum() < 50:
        mask = top_mask
    pixels = rgb_f[mask]
    luma = 0.299 * pixels[:, 0] + 0.587 * pixels[:, 1] + 0.114 * pixels[:, 2]
    lo, hi = np.percentile(luma, [45, 92])
    sel = (luma >= lo) & (luma <= hi)
    if sel.sum() > 20:
        col = pixels[sel].mean(axis=0)
    else:
        col = pixels.mean(axis=0)
    return np.clip(col.astype(np.float32), 0.45, 0.98)


class MaritimeHazeSynthesizer:
    """Dual-mode (offline batch & online dataloader) maritime haze synthesizer.

    Supported methods for controlled ablation & production synthesis:
      - 'M0_naive_asm': Classic uniform neutral-gray ASM baseline (continuous beta)
      - 'M0b_owh_paper_asm': Faithful Overwater-Haze (MDPI RS 2025) paper protocol on DAv2-Large depth:
          evenly stratified 1/3 Mist (beta in [0.02,0.04]), 1/3 Moderate ([0.05,0.07]),
          1/3 Dense ([0.08,0.10]), discrete neutral-gray A in {0.6,0.7,0.8,0.9,1.0}, pure ASM
      - 'M1_ridcp_std': Standard RIDCP (CVPR 2023) phenomenological pipeline
      - 'M2_maritime_phys': Stage-2 v1 prototype (kept for reproducible ablation)
      - 'M3_maritime_phys_ridcp': Stage-2 v1 + tone coupling (kept for ablation)
      - 'M4_maritime_phys_v2': Upgraded pure-physics maritime synthesizer:
          calibrated hybrid perspective-power depth + marine boundary-layer advection +
          real empirical airlight manifold + spectral dispersion + 2-scale forward-scattering
          MTF blur + calibrated low-noise camera ISP chain (zero pre-scattering gamma shift)
      - 'M5_maritime_phys_v2_ridcp': M4 + gentle regime-coupled overcast diffuse tone
          (soft specular/contrast compression under thicker sea fog without global gamma drift)
    """

    def __init__(self, priors_json_path: Optional[str] = None):
        self.airlight_bank = None
        if priors_json_path and os.path.isfile(priors_json_path):
            with open(priors_json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            bank = data.get('airlight_bank_rgb_fade_disp', [])
            if bank:
                self.airlight_bank = np.asarray(bank, dtype=np.float32)

    def _sample_real_airlight(
        self,
        rng: np.random.Generator,
        scene_sky: np.ndarray,
        sky_blend_range: Tuple[float, float] = (0.16, 0.36),
        target_fade_range: Optional[Tuple[float, float]] = None,
    ) -> Tuple[np.ndarray, float]:
        """Sample airlight RGB from real maritime empirical manifold (Real_Fit only)
        and softly harmonize with the scene's overcast sky."""
        if self.airlight_bank is not None and len(self.airlight_bank) > 20:
            bank = self.airlight_bank
            if target_fade_range is not None and bank.shape[1] >= 4:
                f_lo, f_hi = target_fade_range
                sub = bank[(bank[:, 3] >= f_lo) & (bank[:, 3] <= f_hi)]
                if len(sub) >= 30:
                    bank = sub
            idx = int(rng.integers(0, len(bank)))
            a_real = bank[idx, :3].copy()
            # Small smooth manifold perturbation along luminance and cool blue-red axis
            lum_jitter = float(rng.uniform(-0.035, 0.040))
            br_jitter = float(rng.uniform(-0.010, 0.016))
            a_real = np.clip(a_real + lum_jitter, 0.60, 0.97)
            a_real[2] = float(np.clip(a_real[2] + br_jitter, 0.60, 0.98))
            a_real[1] = float(np.clip(a_real[1] + 0.30 * br_jitter, 0.59, 0.98))
            a_real[0] = float(np.clip(a_real[0] - 0.40 * br_jitter, 0.56, 0.97))
        else:
            a_lum = float(rng.uniform(0.68, 0.94))
            br = float(np.clip(rng.normal(0.022, 0.024), -0.020, 0.085))
            a_real = np.array([
                np.clip(a_lum - 0.55 * br, 0.56, 0.97),
                np.clip(a_lum + 0.08 * br, 0.58, 0.97),
                np.clip(a_lum + 0.48 * br, 0.60, 0.98),
            ], dtype=np.float32)

        sky_norm = scene_sky.copy()
        sky_l = float(0.299 * sky_norm[0] + 0.587 * sky_norm[1] + 0.114 * sky_norm[2])
        if sky_l < 0.68:
            sky_norm = np.clip(sky_norm * (0.74 / max(sky_l, 0.2)), 0.56, 0.96)
        blend = float(rng.uniform(sky_blend_range[0], sky_blend_range[1]))
        a_rgb = (1.0 - blend) * a_real + blend * sky_norm
        a_rgb = np.clip(a_rgb, 0.62, 0.97).astype(np.float32)
        return a_rgb, blend

    def _apply_camera_chain(
        self,
        img_f: np.ndarray,
        rng: np.random.Generator,
        noise_range: Tuple[float, float] = (0.0004, 0.0022),
        isp_correlated_prob: float = 0.55,
        jpeg_prob: float = 0.55,
        jpeg_q_range: Tuple[int, int] = (78, 96),
        defer_jpeg: bool = False,
    ) -> Tuple[np.ndarray, float, int]:
        """Post-scattering camera sensor noise + realistic JPEG compression.

        When `defer_jpeg=True` (for offline `.jpg` output), returns the sampled `jpeg_q`
        without in-memory re-encoding so the caller writes the `.jpg` file ONCE at `jpeg_q`
        (preventing double-JPEG compression artifacts).
        """
        sigma = float(rng.uniform(noise_range[0], noise_range[1]))
        if sigma > 0:
            shot = np.sqrt(np.clip(img_f, 0.02, 1.0)) * (sigma * 0.65)
            read = sigma * 0.65
            raw_n = rng.standard_normal(img_f.shape).astype(np.float32)
            if isp_correlated_prob > 0 and rng.random() < isp_correlated_prob:
                # Real camera ISP demosaicing creates mildly spatially correlated grain
                raw_n = cv2.GaussianBlur(raw_n, (3, 3), 0.55) * 1.45
            noise = raw_n * np.sqrt(shot * shot + read * read)
            img_f = np.clip(img_f + noise, 0.0, 1.0)

        u8 = np.clip(np.round(img_f * 255.0), 0, 255).astype(np.uint8)
        jpeg_q = 100
        if rng.random() < jpeg_prob:
            jpeg_q = int(rng.integers(jpeg_q_range[0], jpeg_q_range[1] + 1))
            if not defer_jpeg:
                bgr = cv2.cvtColor(u8, cv2.COLOR_RGB2BGR)
                ok, enc = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
                if ok:
                    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
                    u8 = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
        return u8, sigma, jpeg_q

    def _synthesize_v1(
        self,
        img_f: np.ndarray,
        disp_clean: np.ndarray,
        method: str,
        rng: np.random.Generator,
        regime: Optional[str],
    ) -> Tuple[np.ndarray, Dict]:
        """Stage-2 v1 prototype (kept verbatim for controlled ablation comparison)."""
        h, w = img_f.shape[:2]
        if regime is None:
            u = float(rng.random())
            if u < 0.05:
                regime = 'near_clear_guard'
            elif u < 0.35:
                regime = 'light_mist'
            elif u < 0.80:
                regime = 'moderate_seafog'
            else:
                regime = 'dense_seafog'

        if regime == 'near_clear_guard':
            beta0, eps, gamma_d = float(rng.uniform(0.06, 0.26)), float(rng.uniform(0.12, 0.25)), float(rng.uniform(1.00, 1.35))
            veil_floor, nu_amp, psf_alpha = float(rng.uniform(0.0, 0.01)), float(rng.uniform(0.05, 0.14)), 0.0
        elif regime == 'light_mist':
            beta0, eps, gamma_d = float(rng.uniform(0.45, 1.15)), float(rng.uniform(0.10, 0.26)), float(rng.uniform(0.95, 1.35))
            veil_floor, nu_amp, psf_alpha = float(rng.uniform(0.00, 0.04)), float(rng.uniform(0.10, 0.22)), float(rng.uniform(0.05, 0.20))
        elif regime == 'moderate_seafog':
            beta0, eps, gamma_d = float(rng.uniform(1.15, 2.30)), float(rng.uniform(0.10, 0.30)), float(rng.uniform(0.85, 1.25))
            veil_floor, nu_amp, psf_alpha = float(rng.uniform(0.02, 0.09)), float(rng.uniform(0.14, 0.28)), float(rng.uniform(0.12, 0.32))
        else:
            beta0, eps, gamma_d = float(rng.uniform(2.30, 3.60)), float(rng.uniform(0.12, 0.34)), float(rng.uniform(0.75, 1.15))
            veil_floor, nu_amp, psf_alpha = float(rng.uniform(0.06, 0.16)), float(rng.uniform(0.14, 0.30)), float(rng.uniform(0.20, 0.45))

        d_persp = disparity_to_perspective_depth(disp_clean, eps=eps, gamma=gamma_d, sky_boost=True)
        fog_field = generate_anisotropic_fog_field(h, w, rng, horiz_stretch=float(rng.uniform(1.8, 3.0)))
        nu_mult = np.clip(1.0 + nu_amp * fog_field, 0.55, 1.55)
        horiz_boost_amp = float(rng.uniform(0.0, 0.22)) if regime != 'near_clear_guard' else 0.0
        horiz_bell = np.exp(-0.5 * ((d_persp - 0.68) / 0.20) ** 2).astype(np.float32)
        beta_map = beta0 * nu_mult * (1.0 + horiz_boost_amp * horiz_bell)

        delta_lam = float(np.clip(rng.normal(0.035, 0.045), -0.07, 0.13))
        beta_ch = np.array([1.0 + delta_lam, 1.0, 1.0 - 0.85 * delta_lam], dtype=np.float32)
        t_rgb = np.clip(np.exp(-beta_map[:, :, None] * d_persp[:, :, None] * beta_ch[None, None, :]) * (1.0 - veil_floor), 0.03, 1.0)

        scene_sky = estimate_scene_sky_color(img_f, disp_clean)
        a_rgb, sky_blend = self._sample_real_airlight(rng, scene_sky, sky_blend_range=(0.25, 0.48))
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        gx, gy = float(rng.uniform(-0.045, 0.045)), float(rng.uniform(-0.045, 0.015))
        a_spatial = np.clip(a_rgb[None, None, :] * (1.0 + gx * xx[:, :, None] + gy * yy[:, :, None]), 0.52, 0.99)

        j_work = img_f
        gamma_tone, alpha_tone = 1.0, 1.0
        if method == 'M3_maritime_phys_ridcp' and regime != 'near_clear_guard':
            gamma_tone = float(rng.uniform(0.94, 1.10))
            alpha_tone = float(rng.uniform(0.94, 1.04))
            j_work = np.clip(alpha_tone * np.power(np.clip(j_work, 1e-4, 1.0), gamma_tone), 0.0, 1.0)

        psf_sigma = 0.0
        if psf_alpha > 0.01:
            res_scale = max(0.75, min(2.0, max(h, w) / 960.0))
            psf_sigma = float(rng.uniform(0.75, 1.65)) * res_scale
            ksize = max(3, int(round(psf_sigma * 4.0)) | 1)
            j_blur = cv2.GaussianBlur(j_work, (ksize, ksize), psf_sigma)
            w_psf = np.clip(psf_alpha * np.power(1.0 - t_rgb.mean(axis=2, keepdims=True), 1.8), 0.0, 0.55)
            j_work = (1.0 - w_psf) * j_work + w_psf * j_blur

        hazy_f = np.clip(j_work * t_rgb + a_spatial * (1.0 - t_rgb), 0.0, 1.0)
        hazy_u8, sigma, jpeg_q = self._apply_camera_chain(
            hazy_f, rng,
            noise_range=(0.0, 0.003) if regime == 'near_clear_guard' else (0.0015, 0.0075),
            isp_correlated_prob=0.0,
            jpeg_prob=0.35 if regime == 'near_clear_guard' else 0.55,
            jpeg_q_range=(88, 98) if regime == 'near_clear_guard' else (78, 96),
        )
        return hazy_u8, {
            'method': method, 'regime': regime, 'beta0': round(beta0, 4), 'eps': round(eps, 4),
            'gamma_d': round(gamma_d, 4), 'veil_floor': round(veil_floor, 4), 'nu_amp': round(nu_amp, 4),
            'horiz_boost_amp': round(horiz_boost_amp, 4), 'delta_lam': round(delta_lam, 4),
            'A_rgb': [round(float(x), 4) for x in a_rgb], 'sky_blend': round(sky_blend, 4),
            'psf_alpha': round(psf_alpha, 4), 'psf_sigma': round(psf_sigma, 4),
            'gamma_tone': round(gamma_tone, 4), 'alpha_tone': round(alpha_tone, 4),
            't_mean': round(float(t_rgb.mean()), 4), 't_p10': round(float(np.percentile(t_rgb, 10)), 4),
            't_p90': round(float(np.percentile(t_rgb, 90)), 4), 'noise_sigma': round(sigma, 5), 'jpeg_q': jpeg_q,
        }

    def _synthesize_v2(
        self,
        img_f: np.ndarray,
        disp_clean: np.ndarray,
        method: str,
        rng: np.random.Generator,
        regime: Optional[str],
        defer_jpeg: bool = False,
    ) -> Tuple[np.ndarray, Dict]:
        """Upgraded v2 Maritime Atmospheric Scattering + Two-Scale Forward MTF + Calibrated ISP."""
        h, w = img_f.shape[:2]

        # Continuous regime sampling calibrated to real maritime visibility continuum
        # (3% near-clear identity guard, 27% light mist, 48% moderate sea fog, 22% dense sea fog)
        if regime is None:
            u = float(rng.random())
            if u < 0.03:
                regime = 'near_clear_guard'
            elif u < 0.30:
                regime = 'light_mist'
            elif u < 0.78:
                regime = 'moderate_seafog'
            else:
                regime = 'dense_seafog'

        if regime == 'near_clear_guard':
            beta0 = float(rng.uniform(0.10, 0.28))
            eps = float(rng.uniform(0.28, 0.62))
            gamma_pow = float(rng.uniform(1.30, 1.75))
            persp_w = float(rng.uniform(0.50, 0.75))
            tau_near = float(rng.uniform(0.00, 0.015))
            nu_amp = float(rng.uniform(0.05, 0.12))
            horiz_boost_amp = float(rng.uniform(0.00, 0.06))
            psf1_alpha = float(rng.uniform(0.05, 0.15))
            psf2_alpha = 0.0
            fade_hint = (1.2, 2.2)
        elif regime == 'light_mist':
            beta0 = float(rng.uniform(0.42, 0.92))
            eps = float(rng.uniform(0.28, 0.65))
            gamma_pow = float(rng.uniform(1.25, 1.75))
            persp_w = float(rng.uniform(0.48, 0.72))
            tau_near = float(rng.uniform(0.01, 0.045))
            nu_amp = float(rng.uniform(0.08, 0.17))
            horiz_boost_amp = float(rng.uniform(0.04, 0.15))
            psf1_alpha = float(rng.uniform(0.22, 0.42))
            psf2_alpha = float(rng.uniform(0.04, 0.12))
            fade_hint = (1.5, 2.8)
        elif regime == 'moderate_seafog':
            beta0 = float(rng.uniform(0.92, 1.65))
            eps = float(rng.uniform(0.30, 0.70))
            gamma_pow = float(rng.uniform(1.18, 1.65))
            persp_w = float(rng.uniform(0.45, 0.70))
            tau_near = float(rng.uniform(0.03, 0.095))
            nu_amp = float(rng.uniform(0.10, 0.21))
            horiz_boost_amp = float(rng.uniform(0.06, 0.20))
            psf1_alpha = float(rng.uniform(0.34, 0.56))
            psf2_alpha = float(rng.uniform(0.08, 0.20))
            fade_hint = (2.3, 4.3)
        else:  # dense_seafog
            beta0 = float(rng.uniform(1.65, 2.75))
            eps = float(rng.uniform(0.34, 0.75))
            gamma_pow = float(rng.uniform(1.05, 1.50))
            persp_w = float(rng.uniform(0.42, 0.68))
            tau_near = float(rng.uniform(0.08, 0.18))
            nu_amp = float(rng.uniform(0.11, 0.22))
            horiz_boost_amp = float(rng.uniform(0.08, 0.24))
            psf1_alpha = float(rng.uniform(0.44, 0.68))
            psf2_alpha = float(rng.uniform(0.14, 0.28))
            fade_hint = (3.4, 9.0)

        # 1. Calibrated hybrid maritime perspective depth d(x) in [0, 1]
        d_map = disparity_to_maritime_hybrid_depth(disp_clean, eps=eps, gamma_pow=gamma_pow, persp_weight=persp_w)

        # 2. Horizontally-stretched marine advection fog field + horizon boundary-layer belt
        fog_field = generate_anisotropic_fog_field(h, w, rng, horiz_stretch=float(rng.uniform(2.0, 3.6)))
        nu_mult = np.clip(1.0 + nu_amp * fog_field, 0.62, 1.45)
        horiz_bell = np.exp(-0.5 * ((d_map - 0.66) / 0.24) ** 2).astype(np.float32)
        beta_map = beta0 * nu_mult * (1.0 + horiz_boost_amp * horiz_bell)

        # 3. Wavelength-dependent marine aerosol extinction + near-field volumetric moisture veil
        delta_lam = float(np.clip(rng.normal(0.036, 0.042), -0.06, 0.13))
        beta_ch = np.array([1.0 + delta_lam, 1.0, 1.0 - 0.85 * delta_lam], dtype=np.float32)
        # Optical depth tau(x) = tau_near * (0.65 + 0.35*d) + beta(x) * d(x)
        # Volumetric near-field veil increases gently with distance so immediate foreground stays anchored
        tau_base = tau_near * (0.65 + 0.35 * d_map) + beta_map * d_map
        t_rgb = np.exp(-tau_base[:, :, None] * beta_ch[None, None, :])
        t_rgb = np.clip(t_rgb, 0.025, 1.0).astype(np.float32)

        # 4. Empirical Real_Fit maritime airlight manifold + gentle 2D diffuse cloud illumination
        scene_sky = estimate_scene_sky_color(img_f, disp_clean)
        a_rgb, sky_blend = self._sample_real_airlight(
            rng, scene_sky, sky_blend_range=(0.15, 0.36), target_fade_range=fade_hint
        )
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        gx = float(rng.uniform(-0.035, 0.035))
        gy = float(rng.uniform(-0.035, 0.012))  # slightly brighter skyward
        a_spatial = np.clip(a_rgb[None, None, :] * (1.0 + gx * xx[:, :, None] + gy * yy[:, :, None]), 0.54, 0.99)

        # 5. Optional gentle regime-coupled overcast diffuse tone (M5 ablation only)
        j_work = img_f
        gamma_tone, alpha_tone = 1.0, 1.0
        if method == 'M5_maritime_phys_v2_ridcp' and regime != 'near_clear_guard':
            # Very gentle diffuse light damping scaled slightly by haze thickness (safe vs 018b)
            if regime == 'light_mist':
                gamma_tone = float(rng.uniform(0.97, 1.04))
                alpha_tone = float(rng.uniform(0.96, 1.02))
            elif regime == 'moderate_seafog':
                gamma_tone = float(rng.uniform(0.95, 1.07))
                alpha_tone = float(rng.uniform(0.94, 1.02))
            else:
                gamma_tone = float(rng.uniform(0.94, 1.10))
                alpha_tone = float(rng.uniform(0.92, 1.01))
            j_work = np.clip(alpha_tone * np.power(np.clip(j_work, 1e-4, 1.0), gamma_tone), 0.0, 1.0)

        # 6. Two-scale atmospheric forward-scattering MTF / PSF blur (Narasimhan & Nayar)
        # Scale 1: softens fine water ripples & mid-range edges proportionally to (1 - t)
        # Scale 2: soft forward-scatter veiling glow at heavy optical depth (1 - t)^2
        res_scale = max(0.70, min(2.2, max(h, w) / 960.0))
        t_mean_map = t_rgb.mean(axis=2, keepdims=True)
        one_minus_t = np.clip(1.0 - t_mean_map, 0.0, 1.0)

        psf1_sigma = 0.0
        psf2_sigma = 0.0
        if psf1_alpha > 0.01:
            psf1_sigma = float(rng.uniform(0.90, 1.65)) * res_scale
            k1 = max(3, int(round(psf1_sigma * 4.0)) | 1)
            j_b1 = cv2.GaussianBlur(j_work, (k1, k1), psf1_sigma)
            w1 = np.clip(psf1_alpha * np.power(one_minus_t, 1.0), 0.0, 0.65)
            j_work = (1.0 - w1) * j_work + w1 * j_b1

        if psf2_alpha > 0.01:
            psf2_sigma = float(rng.uniform(2.8, 5.2)) * res_scale
            k2 = max(5, int(round(psf2_sigma * 3.5)) | 1)
            j_b2 = cv2.GaussianBlur(j_work, (k2, k2), psf2_sigma)
            w2 = np.clip(psf2_alpha * np.power(one_minus_t, 2.0), 0.0, 0.42)
            j_work = (1.0 - w2) * j_work + w2 * j_b2

        # 7. Atmospheric scattering composition
        hazy_f = np.clip(j_work * t_rgb + a_spatial * (1.0 - t_rgb), 0.0, 1.0)

        # 8. Physically calibrated post-scattering camera ISP chain (subtle correlated grain + JPEG)
        if regime == 'near_clear_guard':
            hazy_u8, sigma, jpeg_q = self._apply_camera_chain(
                hazy_f, rng, noise_range=(0.0, 0.0012), isp_correlated_prob=0.55,
                jpeg_prob=0.35, jpeg_q_range=(88, 98), defer_jpeg=defer_jpeg,
            )
        else:
            hazy_u8, sigma, jpeg_q = self._apply_camera_chain(
                hazy_f, rng, noise_range=(0.0006, 0.0028), isp_correlated_prob=0.55,
                jpeg_prob=0.55, jpeg_q_range=(78, 96), defer_jpeg=defer_jpeg,
            )

        return hazy_u8, {
            'method': method,
            'regime': regime,
            'beta0': round(beta0, 4),
            'eps': round(eps, 4),
            'gamma_pow': round(gamma_pow, 4),
            'persp_w': round(persp_w, 4),
            'tau_near': round(tau_near, 4),
            'nu_amp': round(nu_amp, 4),
            'horiz_boost_amp': round(horiz_boost_amp, 4),
            'delta_lam': round(delta_lam, 4),
            'A_rgb': [round(float(x), 4) for x in a_rgb],
            'sky_blend': round(sky_blend, 4),
            'psf1_alpha': round(psf1_alpha, 4),
            'psf1_sigma': round(psf1_sigma, 4),
            'psf2_alpha': round(psf2_alpha, 4),
            'psf2_sigma': round(psf2_sigma, 4),
            'gamma_tone': round(gamma_tone, 4),
            'alpha_tone': round(alpha_tone, 4),
            't_mean': round(float(t_rgb.mean()), 4),
            't_p10': round(float(np.percentile(t_rgb, 10)), 4),
            't_p90': round(float(np.percentile(t_rgb, 90)), 4),
            'noise_sigma': round(sigma, 5),
            'jpeg_q': jpeg_q,
        }


    def _fast_gaussian_blur(self, img_f: np.ndarray, sigma: float) -> np.ndarray:
        """Exact GaussianBlur for small sigma; 0.5x pyramid blur for large sigma (>=2.8) for ~4x speed."""
        if sigma <= 0.1:
            return img_f
        h, w = img_f.shape[:2]
        if sigma >= 2.8 and min(h, w) >= 128:
            small = cv2.resize(img_f, (max(16, w // 2), max(16, h // 2)), interpolation=cv2.INTER_AREA)
            s2 = sigma * 0.5
            k2 = max(3, int(round(s2 * 4.0)) | 1)
            small_b = cv2.GaussianBlur(small, (k2, k2), s2)
            return cv2.resize(small_b, (w, h), interpolation=cv2.INTER_LINEAR)
        k = max(3, int(round(sigma * 4.0)) | 1)
        return cv2.GaussianBlur(img_f, (k, k), sigma)

    def _synthesize_m6_wide(
        self,
        img_f: np.ndarray,
        disp_clean: np.ndarray,
        rng: np.random.Generator,
        regime: Optional[str],
        defer_jpeg: bool = False,
        custom_cfg: Optional[Dict] = None,
    ) -> Tuple[np.ndarray, Dict]:
        """M6_maritime_wide_online: Wide-Envelope Realistic Maritime Haze Synthesis (020a).

        Marries M4_maritime_phys_v2 authentic maritime optical priors (cool/silver empirical
        airlight manifold, wavelength dispersion, marine advection) with wide OOD generalization
        envelope (inspired by CORUN/RIDCP causal audit in DehazeBench research/01):
          1. 5-tier continuum incl. 18% `heavy_whiteout` (beta0 up to 4.8, tau_max~5.2, t_min=0.008)
             and 5% `near_clear_guard` (incl. true zero-haze identity).
          2. Wide airlight envelope: 65% Real_Fit maritime manifold, 20% neutral overcast,
             15% dark storm/harbor airlight (A down to 0.34).
          3. Depth mapping randomization: 75% M4 hybrid perspective-power + 25% pure power-law.
          4. Randomized MTF blur (45% 2-scale, 20% mild 1-scale, 35% ZERO blur) to eliminate
             the same-camera MTF fingerprint shortcut discovered in 019b.
          5. Strictly PRE-scattering mild Gamma `J^gamma * t + A*(1-t)` (p=0.35, airlight A pure!).
          6. Wide camera ISP chain: 25% CCTV/low-light noise up to 0.022 + 30% low-Q JPEG [38, 77].
        """
        cfg = custom_cfg or {}
        h, w = img_f.shape[:2]

        probs = cfg.get('regime_probs', (0.05, 0.20, 0.32, 0.25, 0.18))
        regimes = ('near_clear_guard', 'light_mist', 'moderate_seafog', 'dense_seafog', 'heavy_whiteout')
        if regime is None:
            u = float(rng.random())
            acc = 0.0
            regime = regimes[-1]
            for rname, pr in zip(regimes, probs):
                acc += float(pr)
                if u < acc:
                    regime = rname
                    break

        is_identity = False
        if regime == 'near_clear_guard':
            if rng.random() < float(cfg.get('identity_prob', 0.45)):
                is_identity = True
                beta0, tau_near = 0.0, 0.0
            else:
                beta0 = float(rng.uniform(0.05, 0.22))
                tau_near = float(rng.uniform(0.0, 0.010))
            eps = float(rng.uniform(0.28, 0.65))
            gamma_pow = float(rng.uniform(1.30, 1.80))
            persp_w = float(rng.uniform(0.45, 0.75))
            nu_amp = float(rng.uniform(0.0, 0.08))
            horiz_boost_amp = 0.0
            psf1_rng, psf2_rng = (0.0, 0.0), (0.0, 0.0)
            pre_g_rng = (1.0, 1.0)
            fade_hint = (1.2, 2.2)
        elif regime == 'light_mist':
            beta0 = float(rng.uniform(0.38, 0.90))
            eps = float(rng.uniform(0.26, 0.68))
            gamma_pow = float(rng.uniform(1.20, 1.75))
            persp_w = float(rng.uniform(0.42, 0.72))
            tau_near = float(rng.uniform(0.008, 0.045))
            nu_amp = float(rng.uniform(0.07, 0.18))
            horiz_boost_amp = float(rng.uniform(0.03, 0.16))
            psf1_rng, psf2_rng = (0.18, 0.38), (0.03, 0.11)
            pre_g_rng = (1.03, 1.35)
            fade_hint = (1.5, 2.8)
        elif regime == 'moderate_seafog':
            beta0 = float(rng.uniform(0.90, 1.75))
            eps = float(rng.uniform(0.28, 0.72))
            gamma_pow = float(rng.uniform(1.12, 1.65))
            persp_w = float(rng.uniform(0.40, 0.70))
            tau_near = float(rng.uniform(0.03, 0.10))
            nu_amp = float(rng.uniform(0.09, 0.22))
            horiz_boost_amp = float(rng.uniform(0.05, 0.22))
            psf1_rng, psf2_rng = (0.28, 0.52), (0.07, 0.18)
            pre_g_rng = (1.05, 1.55)
            fade_hint = (2.3, 4.4)
        elif regime == 'dense_seafog':
            beta0 = float(rng.uniform(1.75, 2.95))
            eps = float(rng.uniform(0.32, 0.78))
            gamma_pow = float(rng.uniform(0.98, 1.48))
            persp_w = float(rng.uniform(0.38, 0.68))
            tau_near = float(rng.uniform(0.08, 0.22))
            nu_amp = float(rng.uniform(0.10, 0.25))
            horiz_boost_amp = float(rng.uniform(0.08, 0.26))
            psf1_rng, psf2_rng = (0.38, 0.64), (0.12, 0.26)
            pre_g_rng = (1.10, 1.72)
            fade_hint = (3.5, 8.5)
        else:  # heavy_whiteout (extreme real sea fog tail, tau_max ~ 5.2, t_min = 0.008)
            beta0 = float(rng.uniform(2.95, 4.80))
            eps = float(rng.uniform(0.36, 0.85))
            gamma_pow = float(rng.uniform(0.85, 1.35))
            persp_w = float(rng.uniform(0.35, 0.65))
            tau_near = float(rng.uniform(0.16, 0.36))
            nu_amp = float(rng.uniform(0.10, 0.26))
            horiz_boost_amp = float(rng.uniform(0.08, 0.28))
            psf1_rng, psf2_rng = (0.42, 0.68), (0.14, 0.30)
            pre_g_rng = (1.12, 1.80)
            fade_hint = (4.5, 12.0)

        if is_identity:
            hazy_u8, sigma, jpeg_q = self._apply_camera_chain(
                img_f.copy(), rng,
                noise_range=(0.0, 0.0012) if rng.random() < 0.30 else (0.0, 0.0),
                isp_correlated_prob=0.55,
                jpeg_prob=0.35, jpeg_q_range=(84, 98), defer_jpeg=defer_jpeg,
            )
            return hazy_u8, {
                'method': 'M6_maritime_wide_online', 'regime': 'near_clear_guard',
                'is_identity': 1, 'beta0': 0.0, 't_mean': 1.0, 't_p10': 1.0,
                'airlight_mode': 'none', 'A_rgb': [0.0, 0.0, 0.0], 'mtf_mode': 'none',
                'gamma_pre': 1.0, 'noise_sigma': round(sigma, 5), 'jpeg_q': jpeg_q,
            }

        # 1. Depth mapping randomization (75% M4 hybrid, 25% pure power-law)
        if rng.random() < 0.75:
            depth_mode = 'hybrid'
            d_map = disparity_to_maritime_hybrid_depth(disp_clean, eps=eps, gamma_pow=gamma_pow, persp_weight=persp_w)
        else:
            depth_mode = 'power'
            gd = float(rng.uniform(0.85, 2.0))
            d_map = np.power(np.clip(1.0 - disp_clean, 0.0, 1.0), gd).astype(np.float32)
            sky_w = np.clip((0.04 - disp_clean) / 0.04, 0.0, 1.0)
            d_map = np.clip(d_map * (1.0 - sky_w) + sky_w, 0.0, 1.0)

        # 2. Advection non-uniformity (75% marine horizontal stretch, 25% near-uniform)
        if rng.random() < 0.75 and nu_amp > 0.01:
            adv_mode = 'advection'
            fog_field = generate_anisotropic_fog_field(h, w, rng, horiz_stretch=float(rng.uniform(1.8, 3.8)))
            nu_mult = np.clip(1.0 + nu_amp * fog_field, 0.58, 1.48)
            horiz_bell = np.exp(-0.5 * ((d_map - 0.66) / 0.24) ** 2).astype(np.float32)
            beta_map = beta0 * nu_mult * (1.0 + horiz_boost_amp * horiz_bell)
        else:
            adv_mode = 'uniform'
            nu_u = float(rng.uniform(0.0, 0.05))
            if nu_u > 0.01:
                fog_field = generate_anisotropic_fog_field(h, w, rng, horiz_stretch=2.0, octaves=((5, 0.7), (10, 0.3)))
                beta_map = beta0 * np.clip(1.0 + nu_u * fog_field, 0.88, 1.12)
            else:
                beta_map = np.full((h, w), beta0, dtype=np.float32)

        # 3. Wide airlight envelope (65% empirical maritime manifold, 20% neutral overcast, 15% dark harbor)
        ua = float(rng.random())
        p_dark = float(cfg.get('dark_airlight_prob', 0.15))
        p_neut = float(cfg.get('neutral_airlight_prob', 0.20))
        if ua < p_dark and regime != 'near_clear_guard':
            airlight_mode = 'dark_harbor'
            a_lum = float(rng.uniform(0.34, 0.62))
            jitter = rng.uniform(-0.025, 0.025, size=3).astype(np.float32)
            a_rgb = np.clip(a_lum + jitter, 0.32, 0.66).astype(np.float32)
            a_clip_lo = 0.28
            disp_scale = 0.5
        elif ua < p_dark + p_neut:
            airlight_mode = 'neutral'
            a_lum = float(rng.uniform(0.56, 0.98))
            jitter = rng.uniform(-0.022, 0.022, size=3).astype(np.float32)
            a_rgb = np.clip(a_lum + jitter, 0.52, 0.99).astype(np.float32)
            a_clip_lo = 0.48
            disp_scale = 0.35
        else:
            airlight_mode = 'real_manifold'
            scene_sky = estimate_scene_sky_color(img_f, disp_clean)
            a_rgb, _ = self._sample_real_airlight(
                rng, scene_sky, sky_blend_range=(0.12, 0.36), target_fade_range=fade_hint
            )
            # Slightly wider luminance excursion than M4
            a_rgb = np.clip(a_rgb + float(rng.uniform(-0.08, 0.04)), 0.44, 0.99).astype(np.float32)
            a_clip_lo = 0.40
            disp_scale = 1.0

        # Wavelength-dependent marine aerosol extinction
        delta_lam = float(np.clip(rng.normal(0.030, 0.045), -0.06, 0.13)) * disp_scale
        beta_ch = np.array([1.0 + delta_lam, 1.0, 1.0 - 0.85 * delta_lam], dtype=np.float32)
        tau_base = tau_near * (0.60 + 0.40 * d_map) + beta_map * d_map
        t_min = 0.008 if regime == 'heavy_whiteout' else 0.018
        t_rgb = np.clip(np.exp(-tau_base[:, :, None] * beta_ch[None, None, :]), t_min, 1.0).astype(np.float32)

        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        gx = float(rng.uniform(-0.045, 0.045))
        gy = float(rng.uniform(-0.045, 0.018))
        a_spatial = np.clip(a_rgb[None, None, :] * (1.0 + gx * xx[:, :, None] + gy * yy[:, :, None]), a_clip_lo, 0.995)

        # 4. Strictly PRE-scattering Gamma (J^gamma * t + A*(1-t), leaving airlight A physically pure!)
        j_work = img_f
        gamma_pre = 1.0
        p_gamma = float(cfg.get('pre_gamma_prob', 0.35))
        if regime != 'near_clear_guard' and rng.random() < p_gamma:
            gamma_pre = float(rng.uniform(pre_g_rng[0], pre_g_rng[1]))
            j_work = np.power(np.clip(j_work, 1e-4, 1.0), gamma_pre).astype(np.float32)

        # 5. Randomized MTF/PSF blur (breaks 019b same-camera Gaussian blur shortcut!)
        #    45% 2-scale MTF | 20% mild 1-scale | 35% ZERO blur
        psf1_alpha = psf2_alpha = psf1_sigma = psf2_sigma = 0.0
        mtf_mode = 'none'
        if regime != 'near_clear_guard':
            um = float(rng.random())
            res_scale = max(0.60, min(2.0, max(h, w) / 960.0))
            one_minus_t = np.clip(1.0 - t_rgb.mean(axis=2, keepdims=True), 0.0, 1.0)
            p_two = float(cfg.get('mtf_twoscale_prob', 0.45))
            p_one = float(cfg.get('mtf_onescale_prob', 0.20))
            if um < p_two:
                mtf_mode = 'two_scale'
                psf1_alpha = float(rng.uniform(*psf1_rng))
                psf2_alpha = float(rng.uniform(*psf2_rng))
                psf1_sigma = float(rng.uniform(0.80, 1.55)) * res_scale
                j_b1 = self._fast_gaussian_blur(j_work, psf1_sigma)
                w1 = np.clip(psf1_alpha * one_minus_t, 0.0, 0.62)
                j_work = (1.0 - w1) * j_work + w1 * j_b1
                if psf2_alpha > 0.01:
                    psf2_sigma = float(rng.uniform(2.5, 4.8)) * res_scale
                    j_b2 = self._fast_gaussian_blur(j_work, psf2_sigma)
                    w2 = np.clip(psf2_alpha * (one_minus_t * one_minus_t), 0.0, 0.38)
                    j_work = (1.0 - w2) * j_work + w2 * j_b2
            elif um < p_two + p_one:
                mtf_mode = 'one_scale_mild'
                psf1_alpha = float(rng.uniform(*psf1_rng)) * 0.5
                psf1_sigma = float(rng.uniform(0.65, 1.25)) * res_scale
                j_b1 = self._fast_gaussian_blur(j_work, psf1_sigma)
                w1 = np.clip(psf1_alpha * one_minus_t, 0.0, 0.40)
                j_work = (1.0 - w1) * j_work + w1 * j_b1

        # 6. Atmospheric scattering composition
        hazy_f = np.clip(j_work * t_rgb + a_spatial * (1.0 - t_rgb), 0.0, 1.0)

        # 7. Wide post-scattering camera ISP chain (sensor/CCTV noise + normal/low-bitrate JPEG)
        if regime == 'near_clear_guard':
            nr = (0.0002, 0.0020) if rng.random() < 0.30 else (0.0, 0.0)
            jp, jq = 0.35, (82, 98)
            corr_p = 0.55
        else:
            un = float(rng.random())
            if un < 0.20:
                nr, corr_p = (0.0, 0.0), 0.0
            elif un < 0.75:
                nr, corr_p = (0.0005, 0.0040), 0.60
            else:
                nr, corr_p = (0.0040, float(cfg.get('max_noise_sigma', 0.022))), 0.45
            uj = float(rng.random())
            if uj < 0.35:
                jp, jq = 0.0, (100, 100)
            elif uj < 0.70:
                jp, jq = 1.0, (78, 96)
            else:
                jp, jq = 1.0, (int(cfg.get('min_jpeg_q', 38)), 77)

        hazy_u8, sigma, jpeg_q = self._apply_camera_chain(
            hazy_f, rng, noise_range=nr, isp_correlated_prob=corr_p,
            jpeg_prob=jp, jpeg_q_range=jq, defer_jpeg=defer_jpeg,
        )
        return hazy_u8, {
            'method': 'M6_maritime_wide_online',
            'regime': regime,
            'is_identity': 0,
            'depth_mode': depth_mode,
            'adv_mode': adv_mode,
            'airlight_mode': airlight_mode,
            'mtf_mode': mtf_mode,
            'beta0': round(beta0, 4),
            'tau_near': round(tau_near, 4),
            'tau_p90': round(float(np.percentile(tau_base, 90)), 4),
            'delta_lam': round(delta_lam, 4),
            'A_rgb': [round(float(x), 4) for x in a_rgb],
            'gamma_pre': round(gamma_pre, 4),
            'psf1_alpha': round(psf1_alpha, 4),
            'psf2_alpha': round(psf2_alpha, 4),
            't_mean': round(float(t_rgb.mean()), 4),
            't_p10': round(float(np.percentile(t_rgb, 10)), 4),
            't_p90': round(float(np.percentile(t_rgb, 90)), 4),
            'noise_sigma': round(sigma, 5),
            'jpeg_q': jpeg_q,
        }


    @staticmethod
    def _as_prob(val, default: float) -> float:
        v = float(default if val is None else val)
        return v / 100.0 if v > 1.0 else v

    @staticmethod
    def _as_sigma(cfg: Dict, pm_key: str, flt_key: str, default: float) -> float:
        if pm_key in cfg and cfg[pm_key] is not None:
            return float(cfg[pm_key]) / 1000.0
        return float(cfg.get(flt_key, default))

    def _sample_m61_post_isp(self, rng: np.random.Generator, cfg: Dict):
        """Symmetric realistic camera ISP noise + JPEG (shared identically by hazy & near_clear!)."""
        p_n_zero = self._as_prob(cfg.get('post_noise_zero_prob'), 0.55)
        p_n_mild = self._as_prob(cfg.get('post_noise_mild_prob'), 0.40)
        max_mild = self._as_sigma(cfg, 'post_noise_mild_pm', 'post_noise_mild_max', 0.0028)
        max_mod = self._as_sigma(cfg, 'post_noise_mod_pm', 'post_noise_mod_max', 0.0075)
        un = float(rng.random())
        if un < p_n_zero:
            nr, corr_p = (0.0, 0.0), 0.0
        elif un < p_n_zero + p_n_mild:
            nr, corr_p = (0.0003, max_mild), 0.55
        else:
            nr, corr_p = (max_mild, max_mod), 0.45

        p_j_zero = self._as_prob(cfg.get('jpeg_zero_prob'), 0.65)
        p_j_hi = self._as_prob(cfg.get('jpeg_hi_prob'), 0.25)
        min_jq = int(cfg.get('min_jpeg_q', 52))
        uj = float(rng.random())
        if uj < p_j_zero:
            jp, jq = 0.0, (100, 100)
        elif uj < p_j_zero + p_j_hi:
            jp, jq = 1.0, (80, 96)
        else:
            jp, jq = 1.0, (min_jq, 79)
        return nr, corr_p, jp, jq

    def _synthesize_m6_1_clean(
        self,
        img_f: np.ndarray,
        disp_clean: np.ndarray,
        rng: np.random.Generator,
        regime: Optional[str],
        defer_jpeg: bool = False,
        custom_cfg: Optional[Dict] = None,
    ) -> Tuple[np.ndarray, Dict]:
        """M6_1_maritime_clean_online (022): Wide optical fog envelope + clean calibrated ISP.

        Fixes 3 root-cause issues verified in 020a (M6) audit:
          1. Fixes RGB Angstrom wavelength-dispersion sign bug: blue scatters >= green >= red
             (`beta_ch = [1 - 0.85*d, 1, 1 + d]` instead of inverted `[1 + d, 1, 1 - 0.85*d]`).
          2. Eliminates `near_clear_guard` ISP shortcut leak: exact SAME post-scattering noise
             and JPEG distribution applied to near-clear and hazy regimes; default 0% pure identity.
          3. Decouples destructive high-frequency corruption from optical haze: drops 4.8px 2-scale
             MTF blur (80% zero blur, 20% mild 1-scale) and moves heavier sensor noise pre-scattering
             (attenuated by t, RIDCP/CORUN style), keeping mild calibrated post-scattering floor so
             BASR inverse scattering (gain > 1) stays active without plastic over-smoothing.
        """
        h, w = img_f.shape[:2]
        cfg = custom_cfg or {}

        regimes = ('near_clear_guard', 'light_mist', 'moderate_haze', 'dense_seafog', 'heavy_whiteout')
        if regime is None:
            rprobs = np.asarray(cfg.get('regime_probs', [0.02, 0.21, 0.33, 0.26, 0.18]), dtype=np.float64)
            rprobs = np.maximum(rprobs, 0.0)
            rprobs = rprobs / rprobs.sum()
            regime = str(rng.choice(regimes, p=rprobs))

        is_identity = False
        if regime == 'near_clear_guard':
            if rng.random() < self._as_prob(cfg.get('identity_prob'), 0.0):
                is_identity = True
                beta0 = 0.0
                eps, gamma_pow, persp_w, tau_near = 0.5, 1.2, 0.5, 0.0
                nu_amp, horiz_boost_amp = 0.0, 0.0
                psf1_rng, pre_g_rng, fade_hint = (0.0, 0.0), (1.0, 1.0), (0.6, 1.4)
            else:
                beta0 = float(rng.uniform(0.06, 0.24))
                eps = float(rng.uniform(0.28, 0.62))
                gamma_pow = float(rng.uniform(1.15, 1.70))
                persp_w = float(rng.uniform(0.45, 0.72))
                tau_near = float(rng.uniform(0.0, 0.015))
                nu_amp = float(rng.uniform(0.0, 0.05))
                horiz_boost_amp = float(rng.uniform(0.0, 0.05))
                psf1_rng, pre_g_rng, fade_hint = (0.0, 0.0), (1.0, 1.0), (0.8, 1.8)
        elif regime == 'light_mist':
            beta0 = float(rng.uniform(0.45, 1.05))
            eps = float(rng.uniform(0.26, 0.65))
            gamma_pow = float(rng.uniform(1.10, 1.65))
            persp_w = float(rng.uniform(0.42, 0.72))
            tau_near = float(rng.uniform(0.005, 0.045))
            nu_amp = float(rng.uniform(0.04, 0.14))
            horiz_boost_amp = float(rng.uniform(0.02, 0.14))
            psf1_rng, pre_g_rng, fade_hint = (0.12, 0.28), (1.03, 1.32), (1.4, 2.7)
        elif regime == 'moderate_haze':
            beta0 = float(rng.uniform(1.05, 1.85))
            eps = float(rng.uniform(0.30, 0.72))
            gamma_pow = float(rng.uniform(1.02, 1.55))
            persp_w = float(rng.uniform(0.40, 0.70))
            tau_near = float(rng.uniform(0.03, 0.10))
            nu_amp = float(rng.uniform(0.06, 0.17))
            horiz_boost_amp = float(rng.uniform(0.04, 0.18))
            psf1_rng, pre_g_rng, fade_hint = (0.16, 0.34), (1.05, 1.52), (2.3, 4.4)
        elif regime == 'dense_seafog':
            beta0 = float(rng.uniform(1.85, 3.05))
            eps = float(rng.uniform(0.32, 0.78))
            gamma_pow = float(rng.uniform(0.95, 1.48))
            persp_w = float(rng.uniform(0.38, 0.68))
            tau_near = float(rng.uniform(0.08, 0.22))
            nu_amp = float(rng.uniform(0.07, 0.20))
            horiz_boost_amp = float(rng.uniform(0.05, 0.22))
            psf1_rng, pre_g_rng, fade_hint = (0.20, 0.40), (1.10, 1.72), (3.5, 8.5)
        else:  # heavy_whiteout (tau_max ~ 5.2, t_min = 0.008)
            beta0 = float(rng.uniform(3.05, 4.85))
            eps = float(rng.uniform(0.36, 0.85))
            gamma_pow = float(rng.uniform(0.85, 1.35))
            persp_w = float(rng.uniform(0.35, 0.65))
            tau_near = float(rng.uniform(0.16, 0.36))
            nu_amp = float(rng.uniform(0.07, 0.20))
            horiz_boost_amp = float(rng.uniform(0.06, 0.24))
            psf1_rng, pre_g_rng, fade_hint = (0.22, 0.42), (1.12, 1.80), (4.5, 12.0)

        # Sample symmetric post-ISP BEFORE branch so identity/near_clear match hazy identically!
        nr, corr_p, jp, jq = self._sample_m61_post_isp(rng, cfg)

        if is_identity:
            hazy_u8, sigma, jpeg_q = self._apply_camera_chain(
                img_f.copy(), rng, noise_range=nr, isp_correlated_prob=corr_p,
                jpeg_prob=jp, jpeg_q_range=jq, defer_jpeg=defer_jpeg,
            )
            return hazy_u8, {
                'method': 'M6_1_maritime_clean_online', 'regime': 'near_clear_guard',
                'is_identity': 1, 'beta0': 0.0, 't_mean': 1.0, 't_p10': 1.0,
                'airlight_mode': 'none', 'A_rgb': [0.0, 0.0, 0.0], 'mtf_mode': 'none',
                'gamma_pre': 1.0, 'noise_sigma': round(sigma, 5), 'jpeg_q': jpeg_q,
            }

        # 1. Depth mapping randomization (70% maritime hybrid, 30% power-law)
        if rng.random() < 0.70:
            depth_mode = 'hybrid'
            d_map = disparity_to_maritime_hybrid_depth(disp_clean, eps=eps, gamma_pow=gamma_pow, persp_weight=persp_w)
        else:
            depth_mode = 'power'
            gd = float(rng.uniform(0.85, 2.05))
            d_map = np.power(np.clip(1.0 - disp_clean, 0.0, 1.0), gd).astype(np.float32)
            sky_w = np.clip((0.04 - disp_clean) / 0.04, 0.0, 1.0)
            d_map = np.clip(d_map * (1.0 - sky_w) + sky_w, 0.0, 1.0)

        # 2. Balanced advection non-uniformity (50% soft horizontal stretch, 50% near-uniform)
        p_adv = self._as_prob(cfg.get('advection_prob'), 0.50)
        if rng.random() < p_adv and nu_amp > 0.01:
            adv_mode = 'advection'
            fog_field = generate_anisotropic_fog_field(h, w, rng, horiz_stretch=float(rng.uniform(1.6, 3.4)))
            nu_mult = np.clip(1.0 + nu_amp * fog_field, 0.66, 1.38)
            horiz_bell = np.exp(-0.5 * ((d_map - 0.66) / 0.25) ** 2).astype(np.float32)
            beta_map = beta0 * nu_mult * (1.0 + horiz_boost_amp * horiz_bell)
        else:
            adv_mode = 'uniform'
            nu_u = float(rng.uniform(0.0, 0.04))
            if nu_u > 0.01:
                fog_field = generate_anisotropic_fog_field(h, w, rng, horiz_stretch=2.0, octaves=((5, 0.7), (10, 0.3)))
                beta_map = beta0 * np.clip(1.0 + nu_u * fog_field, 0.90, 1.10)
            else:
                beta_map = np.full((h, w), beta0, dtype=np.float32)

        # 3. Wide airlight envelope (60% V4 real maritime manifold, 20% neutral, 20% dark harbor)
        ua = float(rng.random())
        p_dark = self._as_prob(cfg.get('dark_airlight_prob'), 0.20)
        p_neut = self._as_prob(cfg.get('neutral_airlight_prob'), 0.20)
        if ua < p_dark and regime != 'near_clear_guard':
            airlight_mode = 'dark_harbor'
            a_lum = float(rng.uniform(0.34, 0.62))
            jitter = rng.uniform(-0.022, 0.022, size=3).astype(np.float32)
            a_rgb = np.clip(a_lum + jitter, 0.32, 0.66).astype(np.float32)
            a_clip_lo, disp_scale = 0.28, 0.45
        elif ua < p_dark + p_neut:
            airlight_mode = 'neutral'
            a_lum = float(rng.uniform(0.56, 0.97))
            jitter = rng.uniform(-0.020, 0.020, size=3).astype(np.float32)
            a_rgb = np.clip(a_lum + jitter, 0.52, 0.98).astype(np.float32)
            a_clip_lo, disp_scale = 0.48, 0.35
        else:
            airlight_mode = 'real_manifold'
            scene_sky = estimate_scene_sky_color(img_f, disp_clean)
            a_rgb, _ = self._sample_real_airlight(
                rng, scene_sky, sky_blend_range=(0.12, 0.34), target_fade_range=fade_hint
            )
            a_rgb = np.clip(a_rgb + float(rng.uniform(-0.08, 0.03)), 0.42, 0.98).astype(np.float32)
            a_clip_lo, disp_scale = 0.38, 1.0

        # Physically CORRECT RGB Angstrom extinction: blue (ch 2) scatters >= green (ch 1) >= red (ch 0)
        delta_lam = float(np.clip(rng.normal(0.018, 0.032), -0.03, 0.09)) * disp_scale
        beta_ch = np.array([1.0 - 0.85 * delta_lam, 1.0, 1.0 + delta_lam], dtype=np.float32)
        tau_base = tau_near * (0.60 + 0.40 * d_map) + beta_map * d_map
        t_min = 0.008 if regime == 'heavy_whiteout' else 0.018
        t_rgb = np.clip(np.exp(-tau_base[:, :, None] * beta_ch[None, None, :]), t_min, 1.0).astype(np.float32)

        # Optional mild 1px morphological jitter on t (CORUN-style robustness against thin mast/crane depth halos)
        if regime != 'near_clear_guard' and rng.random() < self._as_prob(cfg.get('t_morph_prob'), 0.25):
            km = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            t_alt = cv2.erode(t_rgb, km, iterations=1) if rng.random() < 0.65 else cv2.dilate(t_rgb, km, iterations=1)
            bm = float(rng.uniform(0.30, 0.65))
            t_rgb = (1.0 - bm) * t_rgb + bm * t_alt

        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        gx = float(rng.uniform(-0.04, 0.04))
        gy = float(rng.uniform(-0.04, 0.018))
        a_spatial = np.clip(a_rgb[None, None, :] * (1.0 + gx * xx[:, :, None] + gy * yy[:, :, None]), a_clip_lo, 0.992)

        # 4. Pre-scattering Gamma (J^gamma * t + A*(1-t))
        j_work = img_f.copy()
        gamma_pre = 1.0
        if regime != 'near_clear_guard' and rng.random() < self._as_prob(cfg.get('pre_gamma_prob'), 0.35):
            gamma_pre = float(rng.uniform(pre_g_rng[0], pre_g_rng[1]))
            j_work = np.power(np.clip(j_work, 1e-4, 1.0), gamma_pre).astype(np.float32)

        # 5. Gentle single-scale MTF blur (80% ZERO blur, 20% mild sigma <= 1.05px; NO 4.8px blur!)
        psf1_alpha = 0.0
        mtf_mode = 'none'
        if regime != 'near_clear_guard' and rng.random() < self._as_prob(cfg.get('mtf_onescale_prob'), 0.20):
            mtf_mode = 'one_scale_mild'
            res_scale = max(0.60, min(1.6, max(h, w) / 960.0))
            one_minus_t = np.clip(1.0 - t_rgb.mean(axis=2, keepdims=True), 0.0, 1.0)
            psf1_alpha = float(rng.uniform(*psf1_rng))
            psf1_sigma = float(rng.uniform(0.45, 1.05)) * res_scale
            j_b1 = self._fast_gaussian_blur(j_work, psf1_sigma)
            w1 = np.clip(psf1_alpha * one_minus_t, 0.0, 0.35)
            j_work = (1.0 - w1) * j_work + w1 * j_b1

        # 6. Pre-scattering light sensor noise (attenuated by t -> keeps sky/dense fog naturally smooth!)
        pre_sigma = 0.0
        if rng.random() < self._as_prob(cfg.get('pre_noise_prob'), 0.25):
            pre_sigma = float(rng.uniform(0.0005, self._as_sigma(cfg, 'pre_noise_max_pm', 'pre_noise_max', 0.006)))
            j_work = np.clip(j_work + rng.normal(0.0, pre_sigma, size=j_work.shape).astype(np.float32), 0.0, 1.0)

        # 7. Atmospheric scattering composition + symmetric calibrated post-ISP
        hazy_f = np.clip(j_work * t_rgb + a_spatial * (1.0 - t_rgb), 0.0, 1.0)
        hazy_u8, sigma, jpeg_q = self._apply_camera_chain(
            hazy_f, rng, noise_range=nr, isp_correlated_prob=corr_p,
            jpeg_prob=jp, jpeg_q_range=jq, defer_jpeg=defer_jpeg,
        )
        return hazy_u8, {
            'method': 'M6_1_maritime_clean_online',
            'regime': regime, 'is_identity': 0,
            'depth_mode': depth_mode, 'adv_mode': adv_mode,
            'airlight_mode': airlight_mode, 'mtf_mode': mtf_mode,
            'beta0': round(beta0, 4), 'tau_near': round(tau_near, 4),
            'tau_p90': round(float(np.percentile(tau_base, 90)), 4),
            'delta_lam': round(delta_lam, 4),
            'A_rgb': [round(float(x), 4) for x in a_rgb],
            'gamma_pre': round(gamma_pre, 4), 'psf1_alpha': round(psf1_alpha, 4),
            't_mean': round(float(t_rgb.mean()), 4),
            't_p10': round(float(np.percentile(t_rgb, 10)), 4),
            'pre_noise_sigma': round(pre_sigma, 5),
            'noise_sigma': round(sigma, 5), 'jpeg_q': jpeg_q,
        }

    def synthesize(
        self,
        rgb_u8: np.ndarray,
        disp_01: np.ndarray,
        method: str = 'M4_maritime_phys_v2',
        seed: Optional[int] = None,
        regime: Optional[str] = None,
        defer_jpeg: bool = False,
        custom_cfg: Optional[Dict] = None,
    ) -> Tuple[np.ndarray, Dict]:
        """Synthesize a hazy maritime RGB uint8 image and return (hazy_rgb_u8, params_dict)."""
        rng = np.random.default_rng(seed)
        h, w = rgb_u8.shape[:2]
        if disp_01.shape[:2] != (h, w):
            disp_01 = cv2.resize(disp_01.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

        img_f = rgb_u8.astype(np.float32) / 255.0
        disp_clean = clean_depth_osd_glitches(disp_01)

        if method == 'M0_naive_asm':
            d = np.clip(1.0 - disp_clean, 0.0, 1.0)
            beta = float(rng.uniform(0.8, 3.0))
            a_val = float(rng.uniform(0.72, 0.92))
            t = np.exp(-beta * d)[:, :, None]
            hazy_f = np.clip(img_f * t + a_val * (1.0 - t), 0.0, 1.0)
            hazy_u8 = np.clip(np.round(hazy_f * 255.0), 0, 255).astype(np.uint8)
            return hazy_u8, {
                'method': method, 'regime': 'uniform', 'beta': round(beta, 4),
                'A_rgb': [round(a_val, 4)] * 3, 't_mean': round(float(t.mean()), 4),
            }

        if method == 'M0b_owh_paper_asm':
            # Faithful Overwater-Haze (MDPI Remote Sensing 2025) synthesis protocol on DAv2-Large depth:
            # Even 1:1:1 stratification across Mist [0.02,0.04], Moderate [0.05,0.07], Dense [0.08,0.10],
            # discrete neutral-gray A in {0.6, 0.7, 0.8, 0.9, 1.0}, pure ASM I = J*t + A*(1-t).
            # d_scale=36.0 aligns normalized DAv2-Large linear depth (1 - disp) to the empirical
            # median optical depth (-ln t / beta ~= 18) and Mist/Mod/Dense FADE of official datasets/OWH.
            d_scale = 36.0
            d_m = np.clip(1.0 - disp_clean, 0.0, 1.0) * d_scale
            if regime is None:
                tier = str(rng.choice(['mist', 'moderate', 'dense']))
            else:
                tier = str(regime).lower()
            if tier == 'mist':
                beta = float(rng.uniform(0.02, 0.04))
            elif tier == 'moderate':
                beta = float(rng.uniform(0.05, 0.07))
            elif tier == 'dense':
                beta = float(rng.uniform(0.08, 0.10))
            else:
                raise ValueError(f'Unknown OWH tier: {tier}')
            a_val = float(rng.choice([0.6, 0.7, 0.8, 0.9, 1.0]))
            t = np.exp(-beta * d_m)[:, :, None]
            hazy_f = np.clip(img_f * t + a_val * (1.0 - t), 0.0, 1.0)
            hazy_u8 = np.clip(np.round(hazy_f * 255.0), 0, 255).astype(np.uint8)
            return hazy_u8, {
                'method': method, 'regime': tier, 'beta': round(beta, 5), 'd_scale': d_scale,
                'A_rgb': [round(a_val, 4)] * 3, 't_mean': round(float(t.mean()), 4),
            }

        if method == 'M1_ridcp_std':
            d_lin = np.clip(1.0 - disp_clean, 0.0, 1.0)
            gamma_d = float(rng.uniform(1.5, 2.8))
            d = np.power(d_lin, gamma_d)
            beta = float(rng.uniform(0.6, 2.8))
            alpha_b = float(rng.uniform(0.82, 1.08))
            gamma_b = float(rng.uniform(0.85, 1.25))
            j_mod = np.clip(alpha_b * np.power(np.clip(img_f, 1e-4, 1.0), gamma_b), 0.0, 1.0)
            a_base = float(rng.uniform(0.68, 0.94))
            a_rgb = np.clip(a_base + rng.uniform(-0.04, 0.04, size=3), 0.58, 0.98).astype(np.float32)
            t = np.exp(-beta * d)[:, :, None]
            hazy_f = np.clip(j_mod * t + a_rgb[None, None, :] * (1.0 - t), 0.0, 1.0)
            hazy_u8, sigma, jpeg_q = self._apply_camera_chain(
                hazy_f, rng, noise_range=(0.002, 0.012), isp_correlated_prob=0.0,
                jpeg_prob=0.65, jpeg_q_range=(68, 95),
            )
            return hazy_u8, {
                'method': method, 'regime': 'ridcp_std', 'beta': round(beta, 4),
                'gamma_d': round(gamma_d, 4), 'alpha_b': round(alpha_b, 4), 'gamma_b': round(gamma_b, 4),
                'A_rgb': [round(float(x), 4) for x in a_rgb], 't_mean': round(float(t.mean()), 4),
                'noise_sigma': round(sigma, 5), 'jpeg_q': jpeg_q,
            }

        if method in ('M2_maritime_phys', 'M3_maritime_phys_ridcp'):
            return self._synthesize_v1(img_f, disp_clean, method, rng, regime)

        if method in ('M4_maritime_phys_v2', 'M5_maritime_phys_v2_ridcp'):
            return self._synthesize_v2(img_f, disp_clean, method, rng, regime, defer_jpeg=defer_jpeg)

        if method == 'M6_maritime_wide_online':
            return self._synthesize_m6_wide(img_f, disp_clean, rng, regime, defer_jpeg=defer_jpeg, custom_cfg=custom_cfg)

        if method == 'M6_1_maritime_clean_online':
            return self._synthesize_m6_1_clean(img_f, disp_clean, rng, regime, defer_jpeg=defer_jpeg, custom_cfg=custom_cfg)

        raise ValueError(f'Unknown synthesis method: {method}')
