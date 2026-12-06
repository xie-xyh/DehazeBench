# DehazeBench 零样本海事去雾全量基准评测报告（未专有微调前）

> [!NOTE]
> **评测范围与完整性验证**：全部 **10 个 2024–2026 主流去雾模型**（均采用其官方室外合成 / 真实世界预训练权重，避免用室内 ITS 权重造成不公平失分）+ **原始有雾输入基线（`00_Hazy_Input`）**，在 **OWH**（`Mist`、`Moderate`、`Dense`、`real-test`）与 **MaritimeHaze**（`test`、`real_test`）共计 **6 个官方测试划分、6,811 张图像** 上完成了 **100% 全量零样本测试**。
> - **推理产物**：`60/60` 子任务零报错通过，保存 **68,110 / 68,110** 张无损 PNG（占用 `74G`），FP16 安全回退次数 `0`。
> - **指标计算**：`66/66` 子任务零报错通过（累计 **74,921** 图像次全量评估），**无任何缺失/NaN 样本**；双卡 RTX 3090 总墙钟耗时 **687.1 分钟（11h 27m）**（推理 384.5m + 指标 302.1m + 图表图板 0.5m）。
> - **协议一致性校验**：严格 RGB 口径，与 `BasicSR/research/019_maritime_haze`（`eval_019b`）独立评测结果精确对齐到小数点后 3–4 位（例如 `OWH real-test` `Hazy`：`FADE 4.372 vs 4.3716`、`NIQE 5.988 vs 5.9879`、`BRISQUE 47.57 vs 47.5702`、`MUSIQ 53.24 vs 53.239`；`MH real_test` `Hazy`：`FADE 4.023 vs 4.0233`、`NIQE 6.118 vs 6.1180`、`BRISQUE 44.53 vs 44.5267`），可直接与域内微调模型 `015e` / `019b` 横向对比。

> **延伸分析**：10 个代码库训练源码/数据/配置逐行审计、现场因果消融与 `MaritimeHaze` 合成/真实效果根因剖析及 P0–P3 路线图，见同目录 [`training_gap_analysis.md`](training_gap_analysis.md)。

---

## 1. 核心结论速览

1. **显著的海事域差距（Domain Gap）**：在 `MaritimeHaze/test`（1,600 对）上，最优零样本模型 `WDMamba` 仅达 **19.61 dB / 0.8858**，相较于经海事专有训练的参考模型 `019b MaritimeSFNetV2`（**28.08 dB / 0.9545**）存在 **−8.47 dB / −0.0687 SSIM** 的巨大差距；在 `OWH-Dense` 上，室外合成模型平均仅 **13.63 dB**（仅比有雾原图 `11.44 dB` 高 2.19 dB）。
2. **随雾浓度呈现教科书级“X 型交叉”**：
   - **近无雾 / 轻雾场景**（`near_clear_guard`、`light_mist`、`OWH-Mist`）：**室外合成预训练模型全面领先**（`ConvIR` 在近无雾达 **34.30 dB**，`WDMamba` 在 `OWH-Mist`/`light_mist` 达 **21.13 / 23.84 dB**，`DEA-Net` 保持最优 `LPIPS = 0.1107 / 0.1886`）；而**真实世界预训练模型出现严重过度去雾**，在 `near_clear_guard` 上较原图 `28.92 dB` 暴跌 **−6.27 ~ −10.66 dB**（`CoA 18.26 dB`、`BiLaLoRA 19.00 dB`、`CORUN 20.64 dB`）。
   - **中雾 / 浓海雾场景**（`OWH-Moderate`、`OWH-Dense`、`dense_seafog`）：**排名彻底反转**，室外合成模型严重去雾不足且常将灰白天空气光错误压暗成黑雾，**真实世界模型接管榜首**（`OWH-Dense`：`BiLaLoRA 16.48 dB`、`CoA 16.03 dB`、`CORUN 15.58 dB`；`MH dense_seafog`：`CORUN 17.09 dB`、`CoA 16.10 dB`、`BiLaLoRA 15.67 dB`）。
3. **真实海雾测试集（`OWH real-test` 500 + `MH real_test` 2,000）的冰火两重天**：
   - 6 个 **Outdoor-Synth** 模型对真实海雾几乎“无动于衷”（`FADE` 仅从 `4.37 / 4.02` 微降至 `2.89–3.70 / 2.34–3.37`，`dL1` 仅 `0.034–0.072`），但天空色度保持中性（`Sky Δ(B-R) ≤ 0.018`）。
   - 4 个 **Real-World** 模型可将 `FADE` 骤降 **62%–80%**（`BiLaLoRA 0.855 / 0.971`、`CORUN 1.144 / 1.307`、`CoA 1.168 / 1.380`、`MDST 1.643 / 1.528`），其中 **`CORUN`** 横扫 `MUSIQ`（**63.88 / 64.07**）、`MANIQA`（**0.3925 / 0.4125**）、`CLIP-IQA`（**0.5911 / 0.5655**）与 `BRISQUE`（**11.79 / 14.15**），但每个真实模型均伴随典型的域外伪影（蓝天偏色、光晕、噪点锐化或画面过暗）。
4. **评测过程中发现并修复的两个关键代码库特性**：
   - **`10_2024_CORUN-Colabator` 通道顺序修复**：其官方 `simple_test.py` 存在 `cv2.imread` 未转 RGB 的 bug，而训练与 `test_dataset.py` 均为 `bgr2rgb=True`（RGB）。改用正确 RGB 推理后，SOTS-Outdoor 样图 PSNR 由 `24.34 dB` 跃升至 **`28.89 dB`（+4.55 dB）**。
   - **`05_2025_MB-TaylorFormerV2` 数值精度与尺度敏感性**：其 Taylor 线性注意力在 `N = H×W` 达百万像素时对尾数精度极度敏感，**开启 FP16 会产生 NaN，甚至开启 Ampere TF32 都会导致 PSNR 骤降 4.9–11.4 dB**；本次全程对其强制关闭 TF32（`strict_fp32`）。同时证实其在 1080p 原生全图下仍存在源于 `gt_size=256` 训练尺度的细密网格伪影。

---

## 2. 评测配置与数据集清单

### 2.1 测试集划分（总计 6,811 张 / 模型）

| 划分 ID | 路径（`d533`） | 类型 | 样本数 | 总像素（1080p 等效） | >2.2MP 图像数 | 指标口径 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `OWH_Mist_test` | `datasets/OWH/Mist/test/{hazy,clear}` | 合成配对 | 892 | 392.3 MP (189.2) | 0 | 全量 FR + 6 项 NR + 物理诊断 |
| `OWH_Moderate_test` | `datasets/OWH/Moderate/test/{hazy,clear}` | 合成配对 | 914 | 397.9 MP (191.9) | 0 | 全量 FR + 6 项 NR + 物理诊断 |
| `OWH_Dense_test` | `datasets/OWH/Dense/test/{hazy,clear}` | 合成配对 | 905 | 395.7 MP (190.8) | 0 | 全量 FR + 6 项 NR + 物理诊断 |
| `MaritimeHaze_test` | `/home/xieyuhang/Learn/BasicSR/datasets/MaritimeHaze/test/{lq,gt}` | 合成配对 | 1,600 | 2,141.0 MP (1,032.5) | 10 | 全量 FR + 6 项 NR + 物理诊断（含 4 雾态/9 来源分组） |
| `OWH_real-test` | `datasets/OWH/real-test` | 真实无配对 | 500 | 717.5 MP (346.0) | 17 | 6 项 NR + 物理诊断 |
| `MaritimeHaze_real_test` | `/home/xieyuhang/Learn/BasicSR/datasets/MaritimeHaze/real_test` | 真实无配对 | 2,000 | 3,492.2 MP (1,684.1) | 58 | 6 项 NR + 物理诊断（含 10 来源分组） |

### 2.2 评测模型与预训练权重

- **Real-World / 无配对预训练（4 个）**：`01_2026_BiLaLoRA`（CVPR 2026, `Base+LoRA r=8, alpha=16, top_k=3`）、`03_2026_MDST-Dehaze`（PR 2026, `outdoor/{Sen,Tde}`）、`04_2025_CoA`（CVPR 2025, `EMA_r / Student_x`）、`10_2024_CORUN-Colabator`（NeurIPS 2024, `CORUN.pth params_ema, RGB`）。
- **Outdoor-Synth 室外合成预训练（6 个）**：`02_2026_StarIR`（TPAMI 2026, `StarIR-RESIDE-6K`）、`05_2025_MB-TaylorFormerV2`（TPAMI 2025, `OTS-B`, 严格 FP32）、`06_2025_WDMamba`（TCSVT 2025, `reside6k_32.15`）、`07_2025_ASTv2`（TPAMI 2025, `synHaze_ASTv2`）、`08_2024_DEA-Net`（TIP 2024, `OTS PSNR3659`）、`09_2024_ConvIR`（TPAMI 2024, `ots-base`）。
- **分块与显存策略**：超大图采用线性羽化重叠分块（轻量模型 `>3.5MP` 启用 `1536/pad=128`；重型模型 `StarIR`/`MB-TaylorV2`/`ASTv2` `>2.2MP` 启用 `1024/pad=64`）。NR-IQA 沿用 `eval_019b` 规则：仅对 `>3MP` 超大图 `INTER_AREA` 缩至 `2.5MP` 计算；FR 指标全部在**原生全分辨率**下计算。

---

## 3. 全量定量评测结果

### 3.1 配对测试集：全参考（FR）指标总表

*格式：`PSNR (dB) ↑ / SSIM ↑ / LPIPS (VGG) ↓ / CIEDE2000 (ΔE00) ↓`，全部为严格 RGB、无裁边（`crop_border=0`）。*

| 模型 | 类别 | 官方权重 | OWH-Mist (892) | OWH-Mod (914) | OWH-Dense (905) | **OWH-Macro 平均** | **MaritimeHaze-test (1,600)** |
| --- | --- | --- | :---: | :---: | :---: | :---: | :---: |
| `Hazy Input` | Baseline | 原始有雾图 | 15.90 / 0.8370 / 0.1585 / 12.63 | 12.54 / 0.7246 / 0.3000 / 18.51 | 11.44 / 0.6662 / 0.3994 / 21.22 | **13.29 / 0.7426 / 0.2860 / 17.45** | **15.96 / 0.8282 / 0.2123 / 12.81** |
| **BiLaLoRA (26)** | Real-World | `Base+LoRA (r=8)` | 19.01 / 0.8521 / 0.2158 / 9.71 | **17.74** / 0.8256 / 0.2667 / 10.92 | **16.48** / 0.7880 / **0.3262** / **12.65** | **17.75** / 0.8219 / 0.2696 / 11.09 | 16.95 / 0.8160 / 0.3186 / 13.40 |
| **StarIR (26)** | Outdoor-Synth | `StarIR-RESIDE-6K` | 20.89 / 0.9275 / 0.1361 / 7.03 | 15.95 / 0.8412 / 0.2539 / 12.14 | 13.78 / 0.7698 / 0.3492 / 15.97 | 16.87 / 0.8462 / 0.2464 / 11.71 | 18.97 / 0.8775 / 0.2013 / 9.76 |
| **MDST (26)** | Real-World | `outdoor/{Sen,Tde}` | 18.93 / 0.8998 / 0.1695 / 9.14 | 14.66 / 0.7987 / 0.2946 / 14.45 | 13.15 / 0.7246 / 0.3958 / 17.52 | 15.58 / 0.8077 / 0.2866 / 13.70 | 17.66 / 0.8490 / 0.2431 / 11.15 |
| **CoA (25)** | Real-World | `EMA_r (Student_x)` | 19.49 / 0.8840 / 0.2451 / 9.70 | 17.47 / 0.8401 / 0.3241 / 12.06 | 16.03 / **0.7952** / 0.3948 / 14.02 | 17.66 / 0.8398 / 0.3213 / 11.93 | 17.21 / 0.8551 / 0.3249 / 12.82 |
| **MB-TaylorV2 (25)** | Outdoor-Synth | `OTS-B (strict FP32)` | 20.07 / 0.9130 / 0.1254 / 7.79 | 15.91 / 0.8275 / 0.2472 / 12.51 | 13.74 / 0.7460 / 0.3649 / 16.65 | 16.57 / 0.8288 / 0.2458 / 12.32 | 16.76 / 0.8078 / 0.3136 / 14.14 |
| **WDMamba (25)** | Outdoor-Synth | `reside6k_32.15` | **21.13** / 0.9288 / 0.1350 / 6.83 | 16.22 / 0.8354 / 0.2580 / 11.91 | 14.13 / 0.7579 / 0.3601 / 15.72 | 17.16 / 0.8407 / 0.2510 / 11.48 | **19.61** / **0.8858** / 0.1997 / **9.30** |
| **ASTv2 (25)** | Outdoor-Synth | `synHaze_ASTv2` | 20.17 / 0.9152 / 0.1242 / 7.62 | 15.41 / 0.8144 / 0.2531 / 13.14 | 13.49 / 0.7347 / 0.3572 / 16.80 | 16.35 / 0.8214 / 0.2448 / 12.52 | 17.91 / 0.8587 / 0.1982 / 10.69 |
| **DEA-Net (24)** | Outdoor-Synth | `OTS (PSNR3659)` | 21.10 / **0.9336** / **0.1107** / **6.78** | 16.24 / **0.8510** / **0.2288** / 11.71 | 13.79 / 0.7753 / 0.3302 / 15.93 | 17.04 / **0.8533** / **0.2232** / 11.48 | 18.87 / 0.8769 / **0.1886** / 9.91 |
| **ConvIR (24)** | Outdoor-Synth | `ots-base` | 20.25 / 0.9176 / 0.1230 / 7.55 | 15.17 / 0.8193 / 0.2511 / 13.50 | 12.83 / 0.7391 / 0.3567 / 17.99 | 16.08 / 0.8253 / 0.2436 / 13.01 | 18.53 / 0.8661 / 0.1956 / 10.19 |
| **CORUN (24)** | Real-World | `CORUN (EMA, RGB)` | 20.43 / 0.8590 / 0.2510 / 8.14 | 17.57 / 0.8199 / 0.3105 / **10.60** | 15.58 / 0.7821 / 0.3708 / 12.82 | **17.86** / 0.8203 / 0.3108 / **10.52** | 18.88 / 0.8258 / 0.3607 / 10.16 |
| *参考：015e (OWH 训练)* | *域内参考* | `MaritimeSFNetV2` | — | — | — | — | *21.81 / 0.9155 / — / —* |
| *参考：019b (MH 训练)* | *域内参考* | `MaritimeSFNetV2` | — | — | — | — | ***28.08 / 0.9545*** / — / — |

![Paired FR Overview](figures/01_paired_fr_overview.png)

---

### 3.2 真实无配对测试集：6 项无参考（NR-IQA）与物理/偏色诊断

#### A. `OWH real-test`（N = 500）

| 模型 | 类别 | FADE ↓ | NIQE ↓ | BRISQUE ↓ | MUSIQ ↑ | MANIQA ↑ | CLIP-IQA ↑ | dL1 | DCP-Drop ↑ | dY | Sky Δ(B-R) | Dark% | SmoothHF |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Hazy Input` | Baseline | 4.372 | 5.988 | 47.57 | 53.24 | 0.3898 | 0.4865 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.06 | 0.95 |
| **BiLaLoRA (26)** | Real-World | **0.855** | 5.914 | 25.53 | 60.99 | 0.3629 | 0.5413 | 0.1504 | **0.2035** | -0.0688 | +0.2476 | 0.04 | 3.69 |
| **StarIR (26)** | Outdoor-Synth | 2.886 | 5.739 | 45.56 | 54.46 | 0.3874 | 0.5111 | 0.0723 | 0.0883 | -0.0722 | +0.0174 | 0.20 | 0.98 |
| **MDST (26)** | Real-World | 1.643 | 5.230 | 35.17 | 53.91 | 0.3662 | 0.3700 | 0.1347 | 0.1665 | -0.1342 | +0.0314 | 0.68 | 2.75 |
| **CoA (25)** | Real-World | 1.168 | **4.705** | 33.79 | 52.52 | 0.2640 | 0.3755 | 0.1741 | 0.1521 | -0.0713 | +0.0617 | 0.22 | 2.99 |
| **MB-TaylorV2 (25)** | Outdoor-Synth | 2.927 | 5.369 | 38.73 | 50.57 | 0.3572 | 0.4022 | 0.0915 | 0.0817 | -0.0502 | -0.0112 | 1.46 | 2.01 |
| **WDMamba (25)** | Outdoor-Synth | 3.085 | 5.772 | 44.77 | 55.16 | 0.3900 | 0.5102 | 0.0631 | 0.0788 | -0.0628 | +0.0179 | 0.13 | 1.05 |
| **ASTv2 (25)** | Outdoor-Synth | 3.657 | 5.445 | 40.94 | 53.65 | 0.3803 | 0.4308 | 0.0356 | 0.0447 | -0.0359 | +0.0075 | 0.08 | 1.22 |
| **DEA-Net (24)** | Outdoor-Synth | 3.267 | 5.414 | 39.16 | 53.61 | 0.3828 | 0.4403 | 0.0555 | 0.0687 | -0.0551 | +0.0126 | 0.13 | 1.26 |
| **ConvIR (24)** | Outdoor-Synth | 3.695 | 5.729 | 44.77 | 53.60 | 0.3880 | 0.4925 | 0.0336 | 0.0398 | -0.0325 | +0.0085 | 0.11 | 1.03 |
| **CORUN (24)** | Real-World | 1.144 | 6.215 | **11.79** | **63.88** | **0.3925** | **0.5911** | 0.1312 | 0.1112 | -0.0246 | +0.0408 | 0.04 | 4.75 |
| *参考：015e (OWH 训练)* | *域内参考* | *2.519* | *5.263* | *41.07* | *54.40* | *0.3702* | *0.4333* | *0.0869* | *0.1143* | *-0.0832* | *+0.0644* | *0.36* | *1.44* |
| *参考：019b (MH 训练)* | *域内参考* | *2.882* | *5.295* | *40.73* | *55.33* | *0.3760* | *0.4355* | *0.0627* | *0.0770* | *-0.0581* | *+0.0093* | *0.15* | *1.29* |

#### B. `MaritimeHaze real_test`（N = 2,000）

| 模型 | 类别 | FADE ↓ | NIQE ↓ | BRISQUE ↓ | MUSIQ ↑ | MANIQA ↑ | CLIP-IQA ↑ | dL1 | DCP-Drop ↑ | dY | Sky Δ(B-R) | Dark% | SmoothHF |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Hazy Input` | Baseline | 4.023 | 6.118 | 44.53 | 47.70 | 0.3724 | 0.4509 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.11 | 0.95 |
| **BiLaLoRA (26)** | Real-World | **0.971** | 6.499 | 26.80 | 58.03 | 0.3736 | 0.4915 | 0.1637 | **0.1786** | -0.0524 | +0.2421 | 0.05 | 3.74 |
| **StarIR (26)** | Outdoor-Synth | 2.933 | 6.011 | 44.40 | 49.91 | 0.3702 | 0.4732 | 0.0704 | 0.0803 | -0.0695 | +0.0082 | 0.32 | 0.88 |
| **MDST (26)** | Real-World | 1.528 | 5.407 | 35.60 | 48.75 | 0.3404 | 0.3436 | 0.1423 | 0.1675 | -0.1377 | +0.0175 | 1.22 | 2.78 |
| **CoA (25)** | Real-World | 1.380 | **5.111** | 35.16 | 49.89 | 0.2960 | 0.3951 | 0.1543 | 0.1018 | -0.0161 | +0.1144 | 0.11 | 2.41 |
| **MB-TaylorV2 (25)** | Outdoor-Synth | 2.337 | 5.170 | 35.72 | 46.28 | 0.3322 | 0.3534 | 0.1291 | 0.0791 | -0.0339 | -0.0302 | 1.47 | 2.32 |
| **WDMamba (25)** | Outdoor-Synth | 3.042 | 6.002 | 43.37 | 49.87 | 0.3673 | 0.4750 | 0.0612 | 0.0710 | -0.0604 | +0.0087 | 0.18 | 0.94 |
| **ASTv2 (25)** | Outdoor-Synth | 3.373 | 5.745 | 39.53 | 48.28 | 0.3617 | 0.4050 | 0.0361 | 0.0436 | -0.0357 | +0.0048 | 0.12 | 1.20 |
| **DEA-Net (24)** | Outdoor-Synth | 3.172 | 5.695 | 38.69 | 48.38 | 0.3622 | 0.4166 | 0.0504 | 0.0589 | -0.0491 | +0.0055 | 0.20 | 1.20 |
| **ConvIR (24)** | Outdoor-Synth | 3.358 | 5.925 | 42.33 | 48.50 | 0.3668 | 0.4533 | 0.0397 | 0.0455 | -0.0387 | +0.0053 | 0.17 | 1.00 |
| **CORUN (24)** | Real-World | 1.307 | 6.350 | **14.15** | **64.07** | **0.4125** | **0.5655** | 0.1481 | 0.0818 | +0.0010 | +0.0280 | 0.05 | 4.15 |
| *参考：015e (OWH 训练)* | *域内参考* | *2.417* | *5.505* | *39.17* | *48.61* | *0.3427* | *0.4049* | *0.0833* | *0.1021* | *-0.0772* | *+0.0312* | *0.40* | *1.38* |
| *参考：019b (MH 训练)* | *域内参考* | *3.264* | *5.796* | *41.34* | *48.95* | *0.3612* | *0.4298* | *0.0352* | *0.0431* | *-0.0337* | *+0.0047* | *0.16* | *1.08* |

![Real-World NR-IQA Overview](figures/02_real_nr_overview.png)

---

### 3.3 配对测试集：全量无参考（NR-IQA）指标总表

| 模型 | OWH-Mist FADE↓/NIQE↓/MUSIQ↑ | OWH-Mod FADE↓/NIQE↓/MUSIQ↑ | OWH-Dense FADE↓/NIQE↓/MUSIQ↑ | MH-Test FADE↓/NIQE↓/BRISQ↓/MUSIQ↑/MANIQA↑/CLIP↑ |
| --- | :---: | :---: | :---: | :---: |
| `Hazy Input` | 2.924 / 4.133 / 64.44 | 4.428 / 4.886 / 59.26 | 5.756 / 6.318 / 52.71 | 3.738 / 5.107 / 40.54 / 52.09 / 0.3673 / 0.4480 |
| **BiLaLoRA (26)** | **0.616** / 4.043 / 72.37 | **0.735** / 4.178 / 71.79 | 0.928 / 4.489 / 70.72 | **0.670** / 5.152 / 27.30 / 62.89 / 0.3639 / **0.5637** |
| **StarIR (26)** | 1.616 / 4.271 / 68.43 | 2.305 / 4.817 / 66.63 | 3.106 / 5.558 / 62.78 | 2.446 / 5.169 / 41.85 / 53.98 / 0.3684 / 0.4866 |
| **MDST (26)** | 1.307 / 3.936 / 67.46 | 2.076 / 4.468 / 64.20 | 2.793 / 5.888 / 59.39 | 1.594 / 4.718 / 30.00 / 53.89 / 0.3533 / 0.3798 |
| **CoA (25)** | 0.755 / 4.136 / 67.17 | 0.825 / 4.294 / 66.16 | **0.922** / **4.455** / 63.30 | 0.883 / 4.632 / 35.12 / 54.09 / 0.2862 / 0.4176 |
| **MB-TaylorV2 (25)** | 1.913 / 3.922 / 66.64 | 2.736 / 4.280 / 64.13 | 3.805 / 4.941 / 58.46 | 2.314 / **4.555** / 32.79 / 51.04 / 0.3425 / 0.3980 |
| **WDMamba (25)** | 1.651 / 4.250 / 68.72 | 2.519 / 4.775 / 66.64 | 3.558 / 5.457 / 62.13 | 2.270 / 5.121 / 40.57 / 54.63 / 0.3653 / 0.4891 |
| **ASTv2 (25)** | 1.837 / 3.783 / 66.44 | 2.994 / 4.120 / 63.12 | 4.604 / 4.688 / 57.61 | 2.966 / 4.776 / 36.06 / 52.46 / 0.3613 / 0.4198 |
| **DEA-Net (24)** | 1.552 / **3.781** / 67.17 | 2.289 / **4.048** / 64.59 | 3.327 / 4.509 / 59.81 | 2.373 / 4.694 / 34.79 / 53.09 / 0.3634 / 0.4317 |
| **ConvIR (24)** | 1.878 / 3.904 / 66.66 | 2.839 / 4.308 / 63.75 | 3.807 / 4.938 / 58.49 | 2.850 / 4.896 / 38.32 / 52.84 / 0.3673 / 0.4679 |
| **CORUN (24)** | 0.701 / 4.560 / **73.42** | 0.803 / 4.607 / **72.72** | 0.940 / 4.712 / **71.46** | 0.778 / 4.803 / **13.51** / **66.41** / **0.3936** / 0.5488 |

*(完整 6 项 NR + 物理诊断展开表见 `d533:/home/xieyuhang/Learn/DehazeBench/outputs/zeroshot_benchmark/summary/tables/02_paired_nr_summary.{md,csv}`)*

---

### 3.4 `MaritimeHaze` 分雾态与分数据来源拆解

| 模型 | 类别 | `near_clear` (46) | `light_mist` (415) | `moderate` (777) | `dense_seafog` (362) | **Overall (1,600)** |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| `Hazy Input` | Baseline | 28.92 / 0.9752 | 19.07 / 0.9065 | 15.05 / 0.8194 | 12.69 / 0.7385 | 15.96 / 0.8282 |
| **BiLaLoRA (26)** | Real-World | 19.00 / 0.8545 | 18.20 / 0.8368 | 16.75 / 0.8148 | 15.67 / 0.7897 | 16.95 / 0.8160 |
| **StarIR (26)** | Outdoor-Synth | 29.44 / 0.9805 | 23.25 / 0.9470 | 18.21 / 0.8780 | 14.38 / 0.7837 | 18.97 / 0.8775 |
| **MDST (26)** | Real-World | 22.65 / 0.9201 | 20.96 / 0.9157 | 17.21 / 0.8490 | 14.21 / 0.7636 | 17.66 / 0.8490 |
| **CoA (25)** | Real-World | 18.26 / 0.8745 | 18.25 / 0.8804 | 17.11 / 0.8576 | 16.10 / **0.8184** | 17.21 / 0.8551 |
| **MB-TaylorV2 (25)** | Outdoor-Synth | 30.52 / 0.9560 | 20.48 / 0.8906 | 15.89 / 0.8057 | 12.63 / 0.6985 | 16.76 / 0.8078 |
| **WDMamba (25)** | Outdoor-Synth | 29.70 / 0.9759 | **23.84** / **0.9519** | **18.92** / **0.8882** | 14.96 / 0.7937 | **19.61 / 0.8858** |
| **ASTv2 (25)** | Outdoor-Synth | 32.37 / 0.9840 | 21.83 / 0.9341 | 16.87 / 0.8543 | 13.79 / 0.7657 | 17.91 / 0.8587 |
| **DEA-Net (24)** | Outdoor-Synth | 33.24 / **0.9876** | 22.81 / 0.9448 | 18.00 / 0.8761 | 14.37 / 0.7867 | 18.87 / 0.8769 |
| **ConvIR (24)** | Outdoor-Synth | **34.30** / 0.9874 | 22.83 / 0.9406 | 17.43 / 0.8632 | 13.92 / 0.7716 | 18.53 / 0.8661 |
| **CORUN (24)** | Real-World | 20.64 / 0.8369 | 20.29 / 0.8384 | 18.87 / 0.8305 | **17.09** / 0.7998 | 18.88 / 0.8258 |

- **最难来源（`MaritimeHaze_test` PSNR）**：`shore_livecams`（N=29, Hazy `12.84`, 最优 `StarIR 15.41`）与 `waterscenes_mini`（N=125, Hazy `14.69`, 最优 `StarIR 17.36`，而 `BiLaLoRA` 反而跌至 `12.74`）。
- **最重真实海雾来源（`MaritimeHaze_real_test` FADE / MUSIQ）**：`foggy_shipinsseg_realfog`（N=205, Hazy `6.18 / 49.1` → `BiLaLoRA 1.08 / 62.5`、`CORUN 1.46 / 64.7`、`WDMamba 4.16 / 54.9`）与 `waterscenes_mini`（N=299, Hazy `5.38 / 27.0` → `CORUN 0.98 / 60.2`、`BiLaLoRA 0.82 / 43.9`）。

![Fog Density Degradation Curves](figures/03_fog_density_degradation.png)

---

### 3.5 全局综合热力图与权衡诊断

![Tradeoff and Artifacts Diagnostics](figures/04_tradeoff_and_artifacts.png)

![Full Metric Heatmap](figures/05_full_metric_heatmap.png)

---

### 3.6 推理效率、显存与参数量画像（单卡 RTX 3090 24GB）

| 模型 | 年份/会议期刊 | 精度模式 | 参数量 (M) | OWH-Mod (ms) | MH-Test (ms) | MH-Real (ms) | 峰值显存 (MB) | 触发分块图数 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **CoA** | CVPR 2025 | `strict_fp32` | **1.69** | **26.8** | **62.0** | **134.9** | **1,179** | 58 |
| **MDST-Dehaze** | PR 2026 | `strict_fp32` | 1.72 | 38.9 | 119.6 | 217.9 | 18,794 | 58 |
| **DEA-Net** | IEEE TIP 2024 | `strict_fp32` | 3.65 | 76.8 | 207.8 | 264.8 | 3,314 | 58 |
| **BiLaLoRA** | CVPR 2026 | `strict_fp32` | 3.76 | 54.1 | 255.4 | 380.9 | 3,376 | 58 |
| **ConvIR** | IEEE TPAMI 2024 | `strict_fp32` | 8.63 | 115.8 | 297.8 | 363.6 | 4,943 | 58 |
| **WDMamba** | IEEE TCSVT 2025 | `strict_fp32` | 11.25 | 113.6 | 316.1 | 589.0 | 2,784 | 58 |
| **CORUN** | NeurIPS 2024 | `fp16_safe` | 18.67 | 244.9 | 891.4 | 1,018.3 | 2,834 | 58 |
| **ASTv2** | IEEE TPAMI 2025 | `fp16_safe` | 13.25 | 282.9 | 890.2 | 1,410.8 | 10,312 | 85 |
| **StarIR** | IEEE TPAMI 2026 | `tf32` | 8.82 | 330.4 | 1,205.0 | 1,643.2 | 11,221 | 85 |
| **MB-TaylorFormerV2** | IEEE TPAMI 2025 | `strict_fp32` | 2.63 | 1,109.2 | 3,843.3 | 4,863.9 | 15,359 | 85 |

---

## 4. 多模型可视化对比与典型失效审计

*注：以下精选图板展示全部 6 个测试划分的代表性场景（每张图板为 `3×4` 网格：`Hazy Input` + 10 个模型 + `GT` 或单图 NR 排名卡；绿色标头=Real-World，蓝色标头=Outdoor-Synth）。完整 **52 张**高清对比图板与细节放大图均保存在 `d533:/home/xieyuhang/Learn/DehazeBench/outputs/zeroshot_benchmark/visuals/plates/`。*

### 4.1 配对测试集对比（OWH Mist / Moderate / Dense & MaritimeHaze-test）

````carousel
![OWH Dense — Offshore Drilling Rig (Real-World models recover bright cloudy sky & red hull; all 6 Outdoor-Synth darken the overcast sky into smog)](plates/OWH_Dense_test/03_realworld_wins__05273.png)
<!-- slide -->
![MaritimeHaze Dense Sea-Fog — 1080p Surveillance Scene (CoA 18.39 / CORUN 18.33 / BiLaLoRA 17.05 recover skyline & ship; Outdoor-Synth stays fog-veiled; MB-TaylorV2 exhibits green banding)](plates/MaritimeHaze_test/02_dense_seafog_median__wsodd__192_168_0_64_01_20200720110950983.png)
<!-- slide -->
![MaritimeHaze Light Mist — Kayak & Shoreline (Regime reversal: WDMamba 23.80 / StarIR 22.90 / DEA-Net 21.57 preserve natural tone & LPIPS~0.09; MB-TaylorV2 shows pinkish HF noise)](plates/MaritimeHaze_test/06_light_mist_median__lars_v1__train__images__inhouse_seq_51_00100.png)
<!-- slide -->
![OWH Mist — Median Scene](plates/OWH_Mist_test/05_median_scene__02335.png)
<!-- slide -->
![OWH Moderate — Median Scene](plates/OWH_Moderate_test/05_median_scene__07742.png)
````

### 4.2 真实海雾测试集对比（OWH real-test & MaritimeHaze real_test + 局部细节放大）

````carousel
![OWH Real-Test 446.jpeg — Vessel, Distant Skyline & Bridge (BiLaLoRA FADE 0.98 / CORUN 1.02 / CoA 1.21 reveal hidden skyline & bridge; all Outdoor-Synth leave fog opaque)](plates/OWH_real-test/02_dense_moderate_fog__446.png)
<!-- slide -->
![MaritimeHaze Real-Test fog-188 — Extreme Whiteout Stress Test (Hazy FADE=9.93! Real-world models expose vessel & rescue boat, revealing CoA banding, BiLaLoRA blue patches, and CORUN haloing)](plates/MaritimeHaze_real_test/04_max_fade_divergence__foggy_shipinsseg_realfog__train__fog-188.png)
<!-- slide -->
![MaritimeHaze Real-Test fog-DSC_0793 — Heavy Port Sea-Fog](plates/MaritimeHaze_real_test/01_heavy_real_fog__foggy_shipinsseg_realfog__train__fog-DSC_0793.png)
<!-- slide -->
![MaritimeHaze Real-Test 3x Detail Zoom Audit — Harbor Cranes & Ships (Pixel-scale micro-checkerboard in BiLaLoRA, amber seam halos in CoA, sharp neutral hulls in CORUN)](plates/MaritimeHaze_real_test/01_zoom_heavy_real_fog__foggy_shipinsseg_realfog__train__fog-DSC_0793.png)
<!-- slide -->
![MaritimeHaze Real-Test wsodd — Coastal Surveillance Fog](plates/MaritimeHaze_real_test/02_dense_moderate_fog__wsodd__192_168_0_64_01_20200725102722523.png)
````

### 4.3 五类典型零样本失效模式总结

| 失效模式 | 主要受影响模型 | 定量证据 | 视觉成因与海事微调启示 |
| --- | --- | --- | --- |
| **1. 浓雾严重欠去雾 & 天空误压暗** | `StarIR`, `WDMamba`, `ASTv2`, `DEA-Net`, `ConvIR` | Real `FADE = 2.89–3.70`；`dL1 = 0.034–0.072`；OWH-Dense 仅 `12.83–14.13 dB` | OTS / RESIDE-6K 合成雾偏薄且大气光固定偏亮，面对海面大片灰白阴天直接误判为雾并全局压暗 |
| **2. 近无雾场景剧烈过增强** | `CoA`, `BiLaLoRA`, `CORUN`, `MDST` | `near_clear_guard` PSNR 较原图 `28.92 dB` 暴跌至 `18.26–22.65 dB`（−6.3 ~ −10.7 dB） | 真实去雾模型缺乏雾浓度门控/恒等保护，微调时需保留 `near_clear_guard` 样本与恒等约束 |
| **3. 人工蓝天偏色 & 斑块幻觉** | `BiLaLoRA`, `CoA` | `BiLaLoRA` `Sky Δ(B-R) = +0.248 / +0.242`；`CoA` `MANIQA = 0.264 / 0.296` | RTTS/CLIP 文本先验偏向“晴朗蓝天”，强行将海事阴天改色为高饱和宝蓝色或产生褐色/几何斑块 |
| **4. 高频锐化噪点 & 边缘光晕** | `CORUN`, `BiLaLoRA` | `SmoothHF = 4.75 / 4.15`（原图 `0.95`）；`CORUN` 配对 `LPIPS = 0.3607`、`NIQE = 6.22 / 6.35` | 感知/对抗损失推动高 `MUSIQ`/`BRISQUE`，但在低对比度海面平滑区引入颗粒感与目标亮边 |
| **5. 高分辨率网格伪影 & 数值敏感** | `MB-TaylorFormerV2` | `MH-Test SSIM = 0.8078`, `LPIPS = 0.3136`（1080p 下 `HF` 暴涨） | `gt_size=256` 训练的全局 Taylor 注意力外推至 1080p+ 失效；海事微调需采用多尺度大裁剪（`512+`） |

---

## 5. 产物目录与复现命令（`d533`）

- **全量评测产物根目录**：`/home/xieyuhang/Learn/DehazeBench/outputs/zeroshot_benchmark/`（总计 `74G`，已由 `.gitignore` 排除出 Git）
  - `images/<model_id>/<split_id>/<stem>.png`：全部 **68,110 张**无损 PNG 去雾图；
  - `metrics_csv/` & `metrics_json/`：全部 **66 份**逐图 CSV 与汇总 JSON（含均值/标准差/P10/P50/P90 及 `per_regime` / `per_source`）；
  - `summary/benchmark_summary.json` & `summary/tables/01–05_*.{md,csv}`：5 张结构化汇总表与总 JSON；
  - `visuals/plates/<split_id>/`：**52 张**高分辨率多模型对比图板与 3× 细节放大审计图；
  - `visuals/charts/01–05_*.png`：**5 张**定量分析图表。
- **可复用评测脚本**（已纳入 `DehazeBench` Git 仓库）：`/home/xieyuhang/Learn/DehazeBench/scripts/zeroshot_eval/`
  ```bash
  conda activate dehazebench
  cd /home/xieyuhang/Learn/DehazeBench
  taskset -c 0-7,12-31 python scripts/zeroshot_eval/run_benchmark.py \
    --stage all --gpus 0,1 --metrics-workers-per-gpu 2 --cpu-per-worker 6
  ```
