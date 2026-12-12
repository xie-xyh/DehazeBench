# DehazeBench v2 Live Execution Status Tracker

Last updated: 2026-12-12 20:03 (UTC+8)

| Wave | Track | Model / Task | Server & GPU | Status | Log & PID |
| :---: | :---: | :--- | :--- | :---: | :--- |
| Pre | `ours` | `Ours_Base` + `Ours_LoRA` (`027b` minimal mask-free) synced to `dehazing/` & seeded | `d533` | **DONE** | `benchmark_results/ours/` + `efficiency/` |
| W0 | `zeroshot` | `ALL_ZEROSHOT` (10 official pretrained SOTA + FP32 efficiency) | `d533` GPU 0 | **RUNNING** | `outputs/benchmark_v2/logs/d533_gpu0.log` (PID `21796`) |
| W1 | `retrained` | `01_2026_BiLaLoRA` (`M6.1` 100k `bs=8, 512` + `MRH` LoRA 30ep) | `hust` GPU 1 | **RUNNING** | `outputs/benchmark_v2/logs/hust_gpu1.log` (PID `1663277`) |
| W1 | `retrained` | `05_2025_MB-TaylorFormerV2-B` (`M6.1` 100k `bs=2×4, 256`, strict FP32) | `hust` GPU 0 | **RUNNING** | `outputs/benchmark_v2/logs/hust_gpu0.log` (PID `1668135`) |
| W1 | `retrained` | `08_2024_DEA-Net` (`M6.1` 100k `bs=8, 512`, L1+CR + DEConv fold) | `d533` GPU 0 | **AUTO-CHAINED** | Runs right after W0 in `run_d533_gpu0.sh` |
| W2 | `retrained` | `02_2026_StarIR` (`M6.1` 100k `bs=4×2, 512`) | `d533` GPU 0 | **AUTO-CHAINED** | Runs right after `08_DEA-Net` in `run_d533_gpu0.sh` |
| W2 | `retrained` | `03_2026_MDST-Dehaze` (`M6.1` hybrid + `MRH`) | `hust` GPU 1 | **AUTO-CHAINED** | Runs right after `01_BiLaLoRA` in `run_hust_gpu1.sh` |
| W2 | `retrained` | `04_2025_CoA` (`M6.1` Teacher+KD + `MRH` EMA) | `hust` GPU 0 | **AUTO-CHAINED** | `res2net101` MD5 verified on `hust`; `run_hust_gpu0_wave2_coa.sh` auto-starts after PID `1668135` |
| W3 | `retrained` | `06_2025_WDMamba` (`M6.1` 100k `bs=4×2, 256`, DWT+L1+SSIM+FFT) | `d533` GPU 0 | **AUTO-CHAINED** | Runs right after `02_StarIR` in `run_d533_gpu0.sh` |
