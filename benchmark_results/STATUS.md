# DehazeBench v2 Live Execution Status Tracker

Last updated: 2026-12-16 12:05 (UTC+8) — **ALL SCHEDULED TRACKS 100% COMPLETED**

| Wave | Track | Model / Task | Server & GPU | Status | Artifacts |
| :---: | :---: | :--- | :--- | :---: | :--- |
| Pre | `ours` | `Ours_Base` + `Ours_LoRA` (`027b` minimal mask-free) synced to `dehazing/` & seeded | `d533` | **DONE** | `benchmark_results/ours/` + `efficiency/` |
| W0 | `zeroshot` | `ALL_ZEROSHOT` (10/10 official pretrained SOTA + 10/10 strict FP32 efficiency) | `d533` GPU 0/1 | **DONE** | `benchmark_results/zeroshot/` (30 JSON) + `efficiency/` (12 JSON) |
| W1 | `retrained` | `01_2026_BiLaLoRA` (`M6.1` 100k `bs=8, 512` + `MRH` LoRA 30ep) | `hust` GPU 1 | **DONE** | `01_BiLaLoRA_m61_{Base,Full,FullCLIP}__*.json` (9 JSON) |
| W1 | `retrained` | `05_2025_MB-TaylorFormerV2-B` (`M6.1` 100k `bs=2×4, 256`, strict FP32, 72.1h) | `hust` GPU 0/1 | **DONE** | `05_MBTaylorV2_m61__*.json` (3 JSON) |
| W1 | `retrained` | `08_2024_DEA-Net` (`M6.1` 100k `bs=8, 512`, L1+CR + DEConv fold) | `d533` GPU 1 | **DONE** | `08_DEANet_m61__*.json` (3 JSON) |
| W2 | `retrained` | `03_2026_MDST-Dehaze` (`M6.1` hybrid + `MRH`) | `hust` GPU 1 | **DONE** | `03_MDST_m61__*.json` (3 JSON) |
| W2 | `retrained` | `06_2025_WDMamba` (`M6.1` 100k `bs=4×2, 256`, DWT+L1+SSIM+FFT) | `d533` GPU 1 | **DONE** | `06_WDMamba_m61__*.json` (3 JSON) |
| W3 | `retrained` | `04_2025_CoA` (`M6.1` Teacher 50k×16 + KD 50k×16 + `MRH` Prompt/EMA 20k) | `hust` GPU 1 | **DONE** | `04_CoA_m61_{Student,Full,FullCLIP}__*.json` (9 JSON) |
| W4 | `retrained` | `02_2026_StarIR-base` (8.82M, `M6.1` 100k `bs=8×1, 256`, bf16+grad_ckpt) | `hust` GPU 1 | **DONE** | `02_StarIR_m61__*.json` (3 JSON) |
