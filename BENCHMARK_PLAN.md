# DehazeBench v2: Fair Paper Benchmark & Multi-Server Training Plan

> **Single Source of Truth** (Git-managed across `d533` & `hust`) for all paper SOTA comparison experiments.  
> **Anchor Method**: `MaritimeSFNet` (`base.pth`, 4.648M folded) + Minimal Mask-Free `MaritimeLoRANet` (`lora.pth`, +280K trainable, 4-loss mask-free formulation), finalized in `d533:/home/xieyuhang/Learn/dehazing`.

---

## 1. Benchmark Architecture (Three Reviewer-Proof Tracks)

To eliminate every *Unfair Comparison* or *Baseline Degradation* criticism from top-tier reviewers:

| Track | Paper Role | Included Models | Data & Protocol |
| :--- | :--- | :--- | :--- |
| **Track A (`zeroshot`)** | Official Pretrained Zero-Shot Generalization | All **10** DehazeBench SOTA (`01`–`10`) using official outdoor/real weights | Zero retraining; unified PNG inference + `eval_unified_png.py` on `syn_test_m61 (583)`, `real_test (133)`, `owh_real_test (500)` |
| **Track B (`retrained`)** | **Core Fair In-Domain Retrained Comparison** | **7** representative SOTA spanning all paradigms (4 paired backbones + 3 real-world domain-adaptation pipelines) | **100% identical data & exposure budget** (`M6.1` online synthesis `800k` seen images + `MaritimeRealHazy/train` 1,060 balanced real images), `seed=3407`, strict `val`-only checkpoint selection |
| **Track C (`efficiency`)** | Deployment & Complexity Audit | All 10 SOTA + `Ours_Base_Folded` + `Ours_LoRA_Merged` | Strict FP32 (`allow_tf32=False`), `512×512`, `Params (M)`, `Latency (ms)`, `FPS`, `Peak VRAM (MB)` |

---

## 2. Canonical Zero-Leakage Dataset & Split Specification

All datasets live under `DehazeBench/datasets/` via relative symlinks (identical on `d533` and `hust`):

| Split ID | Path (relative to `datasets/`) | Count | Paired | Purpose & Notes |
| :--- | :--- | ---: | :---: | :--- |
| `train_syn_m61` | `MaritimeHazeV2/synthetic/train/{gt,depth}` + `meta_info_train.txt` | 4,635 | Online | `M6_1_maritime_clean_online` + `real_haze_priors_v4.json`, symmetric ISP (`min_jpeg_q=55`), `use_hflip=True, use_rot=False` |
| `train_real_bal` | `MaritimeRealHazy/train` + `manifests/train_balanced.txt` | 1,060 uniq (2,203 bal) | Unpaired | Stage-2/3 real maritime domain adaptation for `BiLaLoRA`, `CoA`, `MDST`, and `Ours_LoRA` |
| `syn_val_m61` | `MaritimeHazeV2/synthetic/val/{lq_m61,gt}` | 584 | Yes | **Strict `val`-only Stage-1 checkpoint selection** (never touch `test` during training!) |
| `real_val` | `MaritimeRealHazy/val` | 132 | No | **Strict `val`-only Stage-2 checkpoint selection** |
| `syn_test_m61` | `MaritimeHazeV2/synthetic/test/{lq_m61,gt}` | **583** | Yes | Final paired paper benchmark (`PSNR`, `SSIM`, `LPIPS`, 5 regimes + `idPSNR` on `is_identity=1`, N=8) |
| `real_test` | `MaritimeRealHazy/test` | **133** | No | Final zero-leak real maritime benchmark (`FADE`, `NIQE`, `BRISQUE`, `@640w`, `MUSIQ`, `MANIQA`, `CLIPIQA`, `sky_dBR`, `sHF`, `dk%`) |
| `owh_real_test` | `OWH/real-test` | **500** | No | External real-world benchmark (MD5 overlap with `MaritimeRealHazy/train` verified = **0**) |
| `owh_paired_2711` | `OWH/{Mist,Moderate,Dense}/test/{hazy,clear}` | **2,711** | Yes | Official OWH paired benchmark (Mist 892 / Mod 914 / Dense 905) |

---

## 3. Fairness Rules (Training & Unified Evaluation)

1. **Identical Training Data (`--protocol m61`)**: Every Track B model uses the exact byte-for-byte `M6_1_maritime_clean_online` synthesizer in `scripts/maritime_synth/` (`real_haze_priors_v4.json`) and, for real-world adaptation models, the exact same `MaritimeRealHazy/train` (`train_balanced.txt`).
2. **Matched Stage-1 Sample Exposure (`Seen_Images = 800,000`)**: Anchored to our Stage-1 `base.pth` (`bs=8 × 100,000 iters = 800,000`). Models with larger batch sizes scale `total_iters` proportionally (`bs × grad_accum × iters = 800,000`).
3. **Preserve Each Method's Native Architecture, Optimizer & Loss**: We do **NOT** replace a competitor's official loss or optimizer with ours. Each competitor trains with its own paper's optimal loss, input normalization (`clip` for BiLaLoRA/CoA, `none` for others), and official Stage-2/3 adaptation schedule so no competitor is artificially weakened.
4. **Decoupled Single-Evaluator Policy**: Every model exports lossless RGB PNGs to `outputs/benchmark_v2/png/<track>/<arm>/<split>/`. **100% of paper metrics** are computed by the single script `scripts/benchmark_v2/eval_unified_png.py` (`pyiqa 0.1.16`, `pyfade 1.0.0`, RGB `crop_border=0`, `>3MP → 2.5MP INTER_AREA` cap for NR-IQA).
5. **Report Both Stage-1 & Full for Multi-Stage Competitors**: For `BiLaLoRA`, `CoA`, and `MDST`, we evaluate and report both their Stage-1 synthetic base AND their Stage-2/3 real-adapted full model to cleanly disentangle backbone strength vs. domain-adaptation gain.

---

## 4. Model-Specific Characteristics & Fair Training Matrix (Track B, 7 Core Models)

| Pri | Model (Year / Venue) | Paradigm | Params | Native Loss & Norm | Crop | `bs × accum` | Stage-1 Iters (`Seen`) | Stage-2/3 Real Adapt | Est. Time | Assigned Server |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :--- | :---: | :--- |
| **P0** | **`01_2026_BiLaLoRA`** (CVPR 2026) | Base + NAS-LoRA + CLIP | 3.76M | S1: L1 (CLIP norm)<br>S2: Bilevel LoRA + CLIP | 512 / 256 | `8 × 1` | `100,000` (800k) | 30 ep on `MRH/train` (1,060) | ~7h (4090) / ~12h (3090) | **`hust` GPU 1** |
| **P0** | **`04_2025_CoA`** (2025) | Teacher→Student KD + CLIP-LIT EMA | 1.69M (S) / 52.8M (T) | S1: Teacher + KD (CLIP norm)<br>S2: Prompt + Mean-Teacher EMA | 256 | `8 × 1` | T:`50k` + KD:`50k` (800k) | Prompt + EMA on `MRH/train` | ~8h (4090) / ~14h (3090) | **`hust` GPU 0** |
| **P0** | **`03_2026_MDST-Dehaze`** (2026) | Cycle Style Transfer + Domain Adapt | ~11.4M | C2H + C2C + H2C (RGB `[0,1]`) | 256 | `8 × 1` | Official 3-stage (hybrid M6.1) | Unpaired `MRH/train` style | ~10h (4090) / ~15h (3090) | **`hust` GPU 1 (W2)** |
| **P0** | **`02_2026_StarIR`** (TPAMI 2026) | Star-Conv Frequency Backbone | 3.55M | L1 + FFT (RGB `[0,1]`, `pad=32`) | 512 | `4 × 2` | `100,000` (800k) | Stage-1 only (paired SOTA) | ~12h (4090) / ~20h (3090) | **`d533` GPU 0 (W2)** |
| **P1** | **`08_2024_DEA-Net`** (TIP 2024) | Reparam DEConv + CGA CNN | 3.65M | L1 + 0.1·VGG19-CR (RGB `[0,1]`) | 512 | `8 × 1` | `100,000` (800k) | Stage-1 only (paired CNN) | ~9h (3090) | **`d533` GPU 0 (W1)** |
| **P1** | **`05_2025_MB-TaylorFormerV2`** (TPAMI 2025) | Linear Multi-Branch Transformer | ~2.7M (B) | Charbonnier + FFT (RGB `[0,1]`, `pad=8`) | 256 | `4 × 2` | `100,000` (800k) | Stage-1 only (paired Transf.) | ~12h (4090) | **`hust` GPU 0 (W2)** |
| **P1** | **`06_2025_WDMamba`** (TCSVT 2025) | Wavelet + Vision Mamba | 11.25M | L1 + 0.25·SSIM + 0.1·FFT + LL-DWT (`pad=8`) | 256 | `4 × 2` | `100,000` (800k) | Stage-1 only (paired Mamba) | ~11h (3090) | **`d533` GPU 0 (W3)** |

---

## 5. Server Safety & Hardware Constraints

### `d533` (2× RTX 3090 24GB, i9-14900K, 360 GB free)
- **MANDATORY CPU AFFINITY**: Always prefix Python/training commands with `taskset -c 0-7,12-21` to avoid degraded logical cores `8–11` (i9-14900K Vmin Shift).
- **Python**: `/home/xieyuhang/miniconda3/envs/dehazebench/bin/python`
- **GPU Policy**: Default to `CUDA_VISIBLE_DEVICES=0` (use GPU 1 only when verified idle).

### `hust` (2× RTX 4090 48GB, 32 vCPU, 60 GB RAM, 182 GB free on `/home`)
- **Python**: `/home/yxy/xyy/miniconda3/envs/basicsr/bin/python`
- **Co-Residency Safety**: Check `nvidia-smi` before launching. While Isaac Sim workers occupy ~12–16 GB VRAM on GPU 0/1, keep micro-batch VRAM `<= 18 GB` and `num_workers <= 4` (system RAM has ~22 GB available).
- **Shared Caches**: Sync lightweight pretrained CLIP (`ViT-B-32.pt`, `RN101.pt`) and Res2Net weights once to `hust:/home/yxy/xyy/Learn/DehazeBench/checkpoints/shared/` (gitignored).

---

## 6. Multi-Server Parallel Execution Schedule

### Wave 0 (`d533` GPU 0, ~2–3h total) — Track A (All 10 Official Zero-Shot + Track C Efficiency)
```bash
cd /home/xieyuhang/Learn/DehazeBench
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 taskset -c 0-7,12-21 \
  /home/xieyuhang/miniconda3/envs/dehazebench/bin/python scripts/benchmark_v2/infer_unified.py \
  --model ALL_ZEROSHOT --track zeroshot \
  --splits syn_test_m61 real_test owh_real_test \
  --profile_efficiency --skip_existing --cpu_workers 4
```

### Wave 1 (Parallel across `d533` + `hust`)
- **`d533` GPU 0** (queued right after Wave 0): **`08_2024_DEA-Net`** (`M6.1`, `bs=8, iters=100k, crop=512`)
  ```bash
  cd /home/xieyuhang/Learn/DehazeBench
  CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 taskset -c 0-7,12-21 \
    /home/xieyuhang/miniconda3/envs/dehazebench/bin/python repos/08_2024_DEA-Net/train_maritime_online.py \
    --protocol m61 --seed 3407 --total_iters 100000 --batch_size 8 --grad_accum 1 --crop_size 512 \
    --out_dir outputs/benchmark_v2/train/08_2024_DEA-Net_m61
  ```
- **`hust` GPU 1**: **`01_2026_BiLaLoRA`** (`M6.1 + MaritimeRealHazy`, Stage 1 `bs=8, 100k, crop=512` → Reparam → Stage 2 LoRA 30 ep)
  ```bash
  cd /home/yxy/xyy/Learn/DehazeBench
  CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 \
    /home/yxy/xyy/miniconda3/envs/basicsr/bin/python repos/01_2026_BiLaLoRA/train_maritime_online.py \
    --protocol m61 --stage all --seed 3407 --stage1_iters 100000 --batch_size 8 --crop_size 512 \
    --num_workers 4 --lora_batch_size 16 --lora_epochs 30 --resume auto \
    --out_dir outputs/benchmark_v2/train/01_2026_BiLaLoRA_m61
  ```
- **`hust` GPU 0**: **`04_2025_CoA`** (`M6.1 + MaritimeRealHazy`, Teacher + KD + Prompt + EMA)
  ```bash
  cd /home/yxy/xyy/Learn/DehazeBench
  CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 \
    /home/yxy/xyy/miniconda3/envs/basicsr/bin/python repos/04_2025_CoA/train_maritime_online.py \
    --protocol m61 --stage all --seed 3407 --batch_size 8 --crop_size 256 --num_workers 4 --resume auto \
    --out_dir outputs/benchmark_v2/train/04_2025_CoA_m61
  ```

### Wave 2 (Parallel after Wave 1 finishes)
- **`d533` GPU 0**: **`02_2026_StarIR`** (`--protocol m61 --seed 3407 --total_iters 100000 --batch_size 4 --grad_accum 2 --crop_size 512`)
- **`hust` GPU 1**: **`03_2026_MDST-Dehaze`** (`--protocol m61 --stage all --haze_source hybrid --seed 3407 --num_workers 4`)
- **`hust` GPU 0**: **`05_2025_MB-TaylorFormerV2`** (`--protocol m61 --arch_size B --seed 3407 --total_iters 100000 --batch_size 4 --grad_accum 2 --crop_size 256 --val_ema_only --num_workers 4`)

### Wave 3 (Final Slot)
- **`d533` GPU 0**: **`06_2025_WDMamba`** (`--protocol m61 --seed 3407 --total_iters 100000 --batch_size 4 --grad_accum 2 --crop_size 256`)

### Post-Training Unified Evaluation & Git Sync (Run Locally on Host Server!)
```bash
# Example: evaluating retrained 01_2026_BiLaLoRA (both Stage-1 Base and Full Base+LoRA!)
$PY scripts/benchmark_v2/infer_unified.py --model 01_2026_BiLaLoRA --arm 01_BiLaLoRA_m61_Base \
  --track retrained --ckpt outputs/benchmark_v2/train/01_2026_BiLaLoRA_m61/Base.pth --ckpt2 none \
  --splits syn_test_m61 real_test owh_real_test
$PY scripts/benchmark_v2/infer_unified.py --model 01_2026_BiLaLoRA --arm 01_BiLaLoRA_m61_Full \
  --track retrained --ckpt outputs/benchmark_v2/train/01_2026_BiLaLoRA_m61/Base.pth \
  --ckpt2 outputs/benchmark_v2/train/01_2026_BiLaLoRA_m61/LoRA_best.pth \
  --splits syn_test_m61 real_test owh_real_test

$PY scripts/benchmark_v2/aggregate_tables.py
git add benchmark_results/ && git commit -m "results(v2): add <model> M6.1 metrics" && git push
```

---

## 7. Git Management & Large-File Separation Policy

- **Tracked in Git (`origin: git@github.com:xie-xyh/DehazeBench.git`)**:
  - Planning & status docs: `BENCHMARK_PLAN.md`, `benchmark_results/STATUS.md`, `benchmark_results/TABLES.md`
  - Unified pipeline & trainers: `scripts/maritime_synth/`, `scripts/benchmark_v2/`, `repos/*/train_maritime_online.py`
  - Small JSON metrics (~1–3 KB each): `benchmark_results/{ours,zeroshot,retrained,efficiency}/*.json`
- **Kept Local on Each Server (`.gitignore`d, aggregated only after all runs finish)**:
  - Model weights (`outputs/benchmark_v2/train/**/*.pth`)
  - Exported lossless PNG predictions (`outputs/benchmark_v2/png/`) & per-image CSVs (`outputs/benchmark_v2/csv/`)
  - Final paper comparison plates will be assembled after all waves complete by transferring only the selected showcase PNGs (~20 MB total) to `d533`.
