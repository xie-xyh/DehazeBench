# DehazeBench v2 Live Execution Status Tracker

Last updated: 2026-12-12

| Wave | Track | Model / Task | Server & GPU | Status | Notes |
| :---: | :---: | :--- | :--- | :---: | :--- |
| Pre | `ours` | `Ours_Base` + `Ours_LoRA` (027b) migrated to `dehazing/` & seeded | `d533` | **DONE** | All 3 splits + efficiency seeded |
| W0 | `zeroshot` | `ALL_ZEROSHOT` (10 official pretrained SOTA + FP32 efficiency) | `d533` GPU 0 | **IN_PROGRESS** | `syn_test_m61` + `real_test` + `owh_real_test` |
| W1 | `retrained` | `01_2026_BiLaLoRA` (`M6.1` 100k + `MRH/train` LoRA) | `hust` GPU 1 | **IN_PROGRESS** | Parallel on hust RTX 4090 |
| W1 | `retrained` | `04_2025_CoA` (`M6.1` Teacher+KD + `MRH/train` EMA) | `hust` GPU 0 | **QUEUED** | Needs Res2Net/CLIP synced to hust |
| W1 | `retrained` | `08_2024_DEA-Net` (`M6.1` 100k, `bs=8, crop=512`) | `d533` GPU 0 | **QUEUED** | Auto-chains right after Wave 0 |
| W2 | `retrained` | `02_2026_StarIR` (`M6.1` 100k, `bs=4×2, crop=512`) | `d533` GPU 0 | **PENDING** | After `08_DEA-Net` |
| W2 | `retrained` | `03_2026_MDST-Dehaze` (`M6.1` hybrid + `MRH/train`) | `hust` GPU 1 | **PENDING** | After `01_BiLaLoRA` |
| W2 | `retrained` | `05_2025_MB-TaylorFormerV2` (`M6.1` 100k, `bs=4×2, crop=256`) | `hust` GPU 0 | **PENDING** | After `04_CoA` |
| W3 | `retrained` | `06_2025_WDMamba` (`M6.1` 100k, `bs=4×2, crop=256`) | `d533` GPU 0 | **PENDING** | Uses `d533` `pytorch_wavelets` |
