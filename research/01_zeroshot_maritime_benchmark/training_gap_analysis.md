# DehazeBench 训练源码深度审计与 `MaritimeHaze` 合成/真实效果根因分析

> **对应实验目录**：`d533:/home/xieyuhang/Learn/DehazeBench/research/01_zeroshot_maritime_benchmark/`
> **审计对象**：`DehazeBench` 全部 10 个代码库（源码、训练配置 YAML/option 与 README） vs `BasicSR` 海事专有训练管线（`015e`、`019a`、`019b`、`017_maritime_lora`、`018_photometric_pt` 与 `M4_maritime_phys_v2` 合成引擎）。

---

## 1. 一句话核心结论

> **你以为“真实模型强是因为网络结构或 CLIP LoRA 厉害”；源码审计与现场因果消融证实：76%–88% 的真实浓雾去除力在 Stage 1/2 就已经由“宽域重退化在线合成（`τ_max=5.6`、暗大气光 `A∈[0.25,1.0]`、前散射 Gamma、强噪声与低码率 JPEG）+ 感知对比/DA-CLIP 损失 + ImageNet 预训练先验”决定；而你的 `019b` 虽然用了物理上最逼真的 `M4` 数据，却在训练范式上完全落入了与 6 个 `Outdoor-Synth` 模型相同的“离线固定 1:1 + 中位数保守雾度 + 纯 `L1+FFT` 像素回归 + 无真实半监督”阵营，因而呈现出几乎一致的真实海雾保守性（`FADE 2.88/3.26` vs `StarIR/WDMamba/DEA-Net 2.89–3.27`）。**

---

## 2. 现场因果消融：究竟是什么决定了真实海雾去雾强度？

为彻底剥离**网络结构**、**Stage 1 预训练数据**与 **Stage 2/3 真实域适配（LoRA/EMA）**三者的贡献，我们在 `d533` 上直接加载了各模型的中间阶段官方权重，在同一批高难度海事样本上做控制变量实测：

### 2.1 同一 `DEA-Net`（~3.7M）主干的五组权重对照

| 模型 / 阶段（完全相同的 `DEANet` 架构） | 真实重雾 `OWH 446.jpeg` FADE↓ (原图 `5.72`) | `446` 天空 `B−R` (原图 `+0.026`) | 极端白化 `MH fog-188` FADE↓ (原图 `9.93`) | 合成浓雾 `OWH-Dense 05273` PSNR↑ (原图 `10.79`) |
| --- | ---: | ---: | ---: | ---: |
| `DEA-Net` (`ITS` 室内) | 4.06 | — | 9.81 | 7.36 dB |
| `DEA-Net` (`OTS` 室外) | 4.44 | — | 8.68 | 9.32 dB |
| `DEA-Net` (`Haze4K`) | 4.39 | — | 8.96 | 13.55 dB |
| **`BiLaLoRA Base.pth`（零 LoRA！纯 Stage 1）** | **2.11**（−63%） | `+0.111` | **2.42**（−76%） | **20.89 dB（+11.57 dB）** |
| `BiLaLoRA Base+LoRA`（+Stage 2 CLIP LoRA, `r=8, top_k=3`） | **0.98**（−83%） | **`+0.367`（3.3×）** | **1.20**（−88%） | 17.36 dB（**−3.53 dB**） |

### 2.2 `CoA` 与 `ConvIR` 的阶段/数据对照

| 模型 / 阶段 | `OWH 446.jpeg` FADE↓ | `446` 天空 `B−R` | `MH fog-188` FADE↓ | `OWH-Dense 05273` PSNR↑ |
| --- | ---: | ---: | ---: | ---: |
| `CoA Student.pth`（**Stage 2 蒸馏，零 CLIP EMA**） | **1.75**（−69%） | `+0.122` | **1.62**（−84%） | **16.44 dB** |
| `CoA EMA_r.pth`（+Stage 3 CLIP-LIT EMA） | **1.21**（−79%） | **`+0.230`（1.9×）** | **1.11**（−89%） | 16.14 dB（−0.30 dB） |
| `ConvIR-base` (`OTS`, `β∈[0.04,0.20]`) | 5.30 | — | 9.25 | 7.26 dB |
| `ConvIR-base` (`Haze4K`, `β∈[0.5,2.0]`) | **2.27** | — | 6.93 | **14.94 dB（+7.68 dB）** |
| `ConvIR-base` (`O-HAZE` 真实浓烟) | 4.18 | — | **4.40** | 11.92 dB |

> [!IMPORTANT]
> **铁证结论**：
> 1. `BiLaLoRA Base.pth` 与 `08_2024_DEA-Net OTS` **架构完全相同（~3.7M `DEANet`）**，仅换 Stage 1 预训练权重就在 **零 LoRA、零 CLIP** 条件下把 `fog-188` 的 FADE 从 `8.68` 打到 **`2.42`**，把 `OWH-Dense 05273` 从 `9.32 dB` 拉到 **`20.89 dB`（+11.57 dB）**！
> 2. `BiLaLoRA` 的 **76%** 与 `CoA` 的 **86%–88%** 真实浓雾去除力都来自 **Stage 1/2 底座**；Stage 2/3 的无约束 CLIP 微调只是“猛踩油门”把 `FADE` 从 `1.75–2.11` 再压到 `0.98–1.21`，同时直接制造了 **2–3.3 倍蓝天偏色**、合成 PSNR 掉点与近无雾崩坏。

---

## 3. 10 个代码库 vs `MaritimeSFNet` 训练源码全景对照表

| 模型（年份） | 阵营 | Stage 1 合成数据与方式 | 有效雾度 / 大气光 / 退化 | 真实无配对数据 | 训练裁剪 / 批量 / 总步数 | 核心损失函数（源码实查） |
| --- | --- | --- | --- | --- | --- | --- |
| **`CORUN`** (24) | Real | `RIDCP500`（500 图+深度）**在线每步重合成** | **`τ=2β∈[0.4, 5.6]`**，`A∈[0.25,1.0]±0.025`，50% **前散射** `J^γ(1.5–3.0)`，50% 高斯噪 `σ∈[2,25]/255`，50% JPEG `Q∈[30,95]` | `URHI` 去重 **3,728 张**（每步与合成联合训练） | `288×288`（S2 开启 `resize_crop`）；S1 `30k` (8卡) + S2 `5k` | S1: `L1 + 0.01·L_asm + DA-CLIP(hazy) + 0.2·VGG19_ContrastPercep`<br>S2: `5·(L1_syn + 2·mask·L1_real) + 0.01·L_asm + DA-CLIP + VGG19_ContrastPercep`（**`mask` 由 `DA-CLIP + MUSIQ` 32×32 分块 + `MemoryBank` 生成**） |
| **`BiLaLoRA`** (26) | Real | README 含 `RIDCP/Haze4K/RESIDE`（脚本示例 `Haze4K`，官方发布 `Base.pth` 具重退化宽域能力） | `Base_Train.py` 纯 `L1`；CLIP 均值方差归一化 | `Real_Data`（500 张真实雾图，50/50 拆 train/val 双层搜索） | S1 `256`, `bs=16`, `10k`<br>S2 `224`, `bs=24`, 30ep（5ep 搜索 + 25ep 微调） | S1: `1.0·L1`<br>S2: **纯 `directional_clip_loss`**（`"a photo with haze" → "a clear photo"`，**无 L1 锚定、无色偏护栏**），仅训 `level3_block1/7/8` (`r=8, α=16`) |
| **`CoA`** (25) | Real | `THaze`（`Teacher` 为 **ImageNet 预训练 `Res2Net-101`** → 蒸馏至 `1.69M Student`） | 重雾合成 + CLIP 均值方差归一化 | `REAL_FOGGY`（+ `haze_prompt.pth` 预训自 **4,000 `URHI` + 2,000 `RESIDE-Outdoor` 晴朗图**） | S1/S2 `256`, `bs=24`, `100k`<br>S3 `256`, `bs=24`, `20k` (`lr=1e-7`) | S1: `0.8·L1 + 0.2·SSIM + 0.05·VGG_Contrast`<br>S2: `+ 1.0·FA(特征亲和蒸馏)`<br>S3: `1.0·L1(student, EMA_teacher α=0.95) + 0.5·L_clip(haze_prompt)` |
| **`MDST`** (26) | Real | 无配对 **C2H 傅里叶+GAN 雾风格迁移** 生成目标域伪雾库（绕开 ASM 公式） | 直接学习目标真实雾的振幅/风格分布（保持相位不变） | 目标域 `train/haze`（无配对） | 全图/无裁切，200 ep, `lr=1e-4` | C2H: `style + content + 50·id_p + 10·id_pha + 5·GAN_p + 0.5·GAN_f`<br>H2C: `10·L1 + 1.0·SelfPercep + 1.0·VGG_Percep + 0.1·Contrast` |
| **`StarIR`** (26) | Synth | `RESIDE-6K`（3k ITS + 3k OTS），**离线固定** | 轻雾 `OTS β∈[0.04,0.20]`、`A∈[0.7,1.0]` 中性灰 | 无 | `256`, `bs=32 (8×4)`, **`300k`**（9.6M patches） | `1.0·L1 + 0.1·FFTLoss` |
| **`WDMamba`** (25) | Synth | `RESIDE-6K`，**离线固定** | 同上 | 无 | `256`, `bs=12/gpu`, **`500k`** | `1.0·L1 + 0.25·Wave/Edge + 0.1·FFTLoss`（`LPIPS=0, GAN=0`） |
| **`MB-TaylorV2`** (25) | Synth | `OTS`（72,135 图，每底图 **35 种雾**），**离线固定** | `OTS β∈[0.04,0.20]`、`A∈[0.7,1.0]` 中性灰 | 无 | `256`, `bs=32 (4×8)`, **`500k`**（16M patches） | `1.0·L1 + 0.1·FFTLoss` |
| **`ASTv2`** (25) | Synth | 室外合成雾，**离线固定** | 常规合成雾 | 无 | 渐进 `128→256→384`, **`300k`** | `L1` / `Charbonnier` |
| **`DEA-Net`** (24) | Synth | `OTS`（72,135 图），**离线固定** | `OTS` 轻雾 | 无 | `256`, `bs=16`, 长周期 | `L1 + ContrastLoss` |
| **`ConvIR`** (24) | Synth | `OTS`（72,135 图），**离线固定** | `OTS` 轻雾 | 无 | `256`, 多尺度输出 | `L1(3尺度) + 0.1·FFT(3尺度)` |
| **`019b` (你的)** | **Synth** | `MaritimeHaze`（12,800 对，每底图 **仅 1 种雾**），**离线固定** | `M4`: `β_max=2.75`（`dense` 仅 22%），`A∈[0.54,0.99]`，`3% near_clear`，**双尺度高斯 MTF 模糊**，`σ≤0.0022`，JPEG `78–96`，**无 Gamma** | **无**（`019b` 未做真实域微调） | `512` (`r[512,768]`), `bs=16`, **`100k`**（1.6M patches） | **`1.0·L1 + 1.0·BandBalancedFFT + 0.2·GradientLoss`**（无感知/对比、无 DA-CLIP、无半监督） |
| `017o` (旧 `015e`+LoRA) | Hybrid | 基座 `015e`（旧 OWH 离线 `100k`） | 旧 OWH `FADE p50=4.27` 均匀灰雾 | `OWI/train` (1,858) | `2,400 iter`, `93.4k` 低频参数 | `016d-CoOp3 (RN101)` + `CLIPRN101 cosine` 锁 + 消色差 `ResidualVeilCalibrator` |

### 关键源码机制亮点（为何 `CORUN` 最强且偏色极小？）

1. **`CORUN` 的 `DA-CLIP`（`dehazing_options/train_corun_*.yml:8-15`）vs `BiLaLoRA/CoA` 的通用 CLIP**：
   - `BiLaLoRA`（`BiLaLoRA_Train.py:914`）用 `"a photo with haze" → "a clear photo"`，`CoA` 用 `4,000 URHI` vs `2,000 RESIDE-Outdoor`（多为晴朗蓝天）训练 `haze_prompt.pth` → **两者在 CLIP 空间里都把“clear”与“蔚蓝晴天”强绑定**，导致 `Sky Δ(B−R)` 飙升至 **`+0.248 / +0.114`**！
   - `CORUN` 用的是 **退化感知 `daclip_ViT-B-32`**（在 10 类退化 `[motion-blurry, hazy, jpeg, low-light, noisy, raindrop, rainy, shadowed, snowy, uncompleted]` 上专门解耦内容与退化，仅压低 `class 1: hazy` 概率！）→ **内容/阴天天空色调被解耦保留**，因此 `CORUN` 在 `MH real_test` 上将 `FADE` 从 `4.02` 压到 **`1.31`** 的同时，`Sky Δ(B−R)` 仅 **`+0.028`**（比 `BiLaLoRA` 小 **8.6 倍**！）。
2. **`CORUN` Stage 2 的“在线合成 + 真实半监督协同”（`colabator_by_depth_model.py:294-357`）**：
   - 每一步同时前向**在线重雾化样本 `self.lq`（有真值 `gt` 锚定）** + **真实 `URHI` 弱增广 `self.real`（EMA 教师生成伪标签）** + **真实 `URHI` 强增广 `self.real_strong`（学生去雾）**；
   - 用 `DA-CLIP + MUSIQ` 对 EMA 伪标签做 **32×32 分块置信度加权**（`labal_selection`）并维护历史最优 `MemoryBank`，只从“比历史更好、雾更少、画质更高”的局部块学习！
   - 这同时解释了为什么 `CORUN` 横扫 **`MUSIQ`（63.88 / 64.07）与 `BRISQUE`（11.79 / 14.15）**，但也因为 `1.0·VGG19_ContrastPercep + MUSIQ 筛选` 而引入过度锐化颗粒（`SmoothHF = 4.75 / 4.15`，配对 `LPIPS = 0.3607`）。

---

## 4. 为什么 `MaritimeHaze` 在**真实场景**上效果一般？（5 大根因）

### 根因 1：训练损失范式仍属于“纯像素回归”，遇到 OOD 真实浓雾必然保守
- `019b` 的损失是 `L1(1.0) + BandBalancedFFT(1.0) + Grad(0.2)`，与 6 个 `Outdoor-Synth` 模型（`L1 + 0.1·FFT`）本质相同。
- 在病态逆问题中，L1 回归对分布外重雾的**贝叶斯最优解是条件中位数**——宁可少去雾（保持接近原图灰白），也绝不冒像素错猜风险。因此 `019b`（`FADE 2.88 / 3.26`, `dL1 = 0.063 / 0.035`）与 `StarIR (2.89 / 2.93)`、`WDMamba (3.09 / 3.04)`、`DEA-Net (3.27 / 3.17)` 行为高度趋同。

### 根因 2：【最大反直觉洞察】“最像真实雾（最小 $W_1$）” ≠ “训出最强泛化去雾器”
在 `research/data_maritime_haze_synthesis` 消融中，`M4` 的 9 维光学 $W_1$ 远胜 `RIDCP`（`0.4893` vs `0.7085`，闭合 83.1% 域差），但基于 `RIDCP` 训练的 `CORUN` 在真实海雾上的 `FADE` 却远胜 `019b`（`1.31` vs `3.26`）。**逐行对比参数即可一目了然**：

| 合成维度 | `CORUN / RIDCP` (`haze_online_dataset.py`) | `MaritimeHaze M4` (`maritime_haze_synth.py`) | 差异倍数 / 后果 |
| --- | --- | --- | --- |
| **合成模式** | **在线每步重新随机合成**（无限变体） | **离线固定 1:1 写盘**（12.8k 固定对） | `019b` 100k 步把每张雾图重复看 **~125 遍**，极易记忆固定指纹 |
| **最大光学深度 $\tau_{\max}$** | **`2.0 × 2.8 = 5.6`**（`t_min = 0.0037`） | **`2.75`**（`dense` 仅占 22%，`t_p50 = 0.475`） | **差 2.0×！** `CORUN` 50% 样本是白化浓雾，`M4` 刻意贴合中位数导致极浓尾部严重欠覆盖 |
| **大气光亮度 $A$** | **`[0.25, 1.0]`**（含极暗阴天/阴影雾） | **`[0.54, 0.99]`**（仅采样亮海空） | 暗阴天、船舷背光、昏暗港池实拍落在 `M4` 支撑集之外 |
| **传感噪声 $\sigma$** | `50%` 概率 **`[2, 25]/255`（最高 `0.098`）** | `[0.0004, 0.0022]` | **差 44×！** `CORUN` 强迫网络免疫真实相机本底噪点与 ISP 差异 |
| **JPEG 压缩质量 $Q$** | `50%` 概率 **`[30, 95]`** | `55%` 概率 **`[78, 96]`** | `M4` 无法覆盖 `mvtd/wsodd/wutdet` 低码率 CCTV 压缩块（`Q≈45–70`） |
| **光照 Gamma** | `50%` 概率 **前散射 `J^γ (γ∈[1.5, 3.0])`** | **关闭（`1.0`）** | 见根因 4：前散射 Gamma 教网络从浓雾暗部拉回物体曝光 |

> 换句话说：统计分布匹配（$W_1$）刻画的是**平均真实感**，而神经网络跨域泛化需要的是**宽包络域随机化（Domain Randomization Envelope）**——让真实海雾的极端尾部（`FADE 6–13`、低码率视频、暗阴天）完全落在训练分布的**内部（内插）**而非**外部（外推）**。

### 根因 3：同源相机 ISP + `M4` 双尺度高斯 MTF 模糊指纹捷径
- `M4`（`maritime_haze_synth.py:468-480`）对合成雾图稳定施加了两尺度高斯核模糊（`σ1 ∈ [0.90, 1.65]`, `σ2 ∈ [2.8, 5.2]`）与水平拉伸雾纹；
- 同时 `MaritimeHaze/train` 的 GT 与 `real_test` 中 ~80% 的实拍图（`wutdet`/`wsodd`/`waterscenes`/`lars_v1`）来自**同一批海事相机**，且训练集含 `3% near_clear_guard`；
- 离线 125 轮重复训练使 `019b` 学会了一条偷懒判别器：**“有熟悉相机 ISP 且无双尺度高斯模糊指纹 → 当作 `near_clear_guard` 跳过！”**
- 实证吻合（`research/019_maritime_haze/README.md §6.3B`）：在**完全未见相机** `foggy_shipinsseg` 上，`019b` 去雾幅度 `dL1 = 0.083`（反超 `015e` 的 `0.081`）；但在**同源相机** `wsodd / wutdet / waterscenes` 上，`dL1` 骤降至 **`0.023–0.036`**（仅为 `015e` 的 **28%–43%**）！

### 根因 4：`018b` Gamma 失败的物理方程误区 & `019b` 尚未挂载真实域协同适配
- 你在 `018b` 否定 Gamma 增强是合理的，但要注意 **`018b` 与 `CORUN/RIDCP` 作用在散射方程的不同位置**：
  - `018b`（`photometric_opt`）是**后散射 Gamma**：$I' = (J t + A(1-t))^\gamma$（且 $\gamma \in [0.75, 2.0]$ 含提亮），直接扭曲了已合成雾图的大气光 $A \to A^\gamma$，破坏了物理线性混合；
  - `CORUN / RIDCP`（`haze_online_dataset.py:141-151`）是**前散射 Gamma**：$I' = J^\gamma \cdot t + A(1-t)$（仅暗化场景反射 $J$，大气光 $A$ 保持物理纯净！），准确模拟阴雾天缺少直射阳光导致的船体/海面欠曝。
- 此外，`019b` 至今是**纯合成零样本模型**，从未经过任何真实海雾微调；此前的 `017o` 只跑在旧 `015e` 上（`FADE 2.52→1.78`），而 `018d/e` 用 `BiLaLoRA Base` 伪标签时加了过重 `syn_replay=2.0` + 内容锁且仅训 `2k` 步，不足以撬动去雾分布。

### 根因 5：主观视觉与 NR-IQA 的“高对比/高饱和/锐化偏置”
- `BiLaLoRA`、`CoA`、`CORUN` 第一眼“惊艳通透”，部分是以**牺牲真实保真度**换来的：
  - `BiLaLoRA` 把灰白阴天涂成宝蓝色（`Sky Δ = +0.248`），`CoA` 产生几何/色斑幻觉（`fog-188`）；
  - `CORUN` 强锐化平滑区（`SmoothHF = 4.75`，原图 `0.95`），在 `MaritimeHaze/test` 上 **`LPIPS = 0.3607`（反而比没去雾的原图 `0.2123` 差了 70%！）**；
  - 三者在 `near_clear_guard` 近清晰海图上全部暴跌 **−8.3 ~ −10.7 dB**！
- 相比之下，`019b` 处于**极致保真、零偏色（`+0.0047`）、零颗粒（`sHF=1.08`）、近清无损（`35.74 dB`）**的一端，视觉上自然显得“太克制、不够刺激”。

---

## 5. 为什么合成场景也感觉“效果一般”？（4 大根因 + 客观纠偏）

1. **先做客观纠偏（非模型差，而是物理上界不同）**：
   - `019b` 在 `MaritimeHaze/test`（1,600 对）上的 **`28.08 dB / 0.9545`**，已经比全部 10 个零样本 SOTA 中最强的 `WDMamba`（`19.61 dB / 0.8858`）高出 **`+8.47 dB / +0.0687 SSIM`**！
   - 之所以绝对分数不如 SOTS（38–42 dB）或旧 OWH（30–33 dB），是因为 SOTS/旧 OWH 是**纯均匀无模糊无噪 ASM**（$I=Jt+A(1-t)$，给定 $A,t$ 几乎可精确求逆）；而 `MaritimeHaze M4` 注入了**随机平流雾场 + 波长色散 + 宽核高斯 MTF 模糊（`σ2` 高达 `5.2 px`）+ 传感噪声 + JPEG**，属于**带不可逆信息损失的复合退化**，理论 PSNR 天花板天然低 `6–10 dB`。
2. **数据变体数与训练总预算显著偏少**：
   - `OTS` 每张清晰图配 **35 种** `(A, β)`（72,135 对）；`StarIR` 训 **300k iter / `bs=32`（9.6M patches，6×）**，`MB-TaylorV2` 训 **500k iter / `bs=32`（16M patches，10×）**；
   - `019b` 每张清晰图仅离线配 **1 种**雾（12,800 对），总预算 **`100k iter / bs=16`（1.6M patches）**，仅为主流 TPAMI 基准的 **10%–17%**。
3. **跨合成集 `019b → OWH` 仅 `21.46 dB` 的四重分布错位**：
   - 相比 `015e → OWH`（`29.75 dB`），`Old OWH` 具有：**雾更浓**（`Dense p50 FADE=5.92` vs `M4 4.85`）、**中性灰大气光**（`A_B−R≈0` vs `M4 +0.014~0.04`）、**无 MTF 模糊**（触发 `019b` 模糊指纹欠去雾）、**大船贴脸占比 `61.8%`**（`MaritimeHaze` 主动剔除了 `ship_max_ratio > 0.38`）。
4. **模型容量与预训练语义先验差距**：
   - `MaritimeSFNet-V2`（折叠 `4.65M`，随机初始化）面对 `shore_livecams`（`19.16 dB`，强曝光偏移）或极浓白化雾时，缺乏类似 `CoA Teacher`（**ImageNet 预训练 `Res2Net-101`**）的高层语义先验与 `CORUN`（**`18.67M` 深度展开 + 显式透射率 `t` 重建分支**）的强归纳偏置。

---

## 6. 优先级升级路线图（直接落地 `BasicSR` + `DehazeBench`）

| 优先级 | 方案名称 | 核心改动（精准对症） | 预期收益 | 算力成本（2×3090/4090） |
| :---: | --- | --- | --- | --- |
| **P0** | **`019b` + 海事版 `Colabator` 真实半监督适配** | 以 `019b`（零偏色/高保真底座）初始化，直接复刻 `CORUN` Stage 2 核心思想但消除其弊病：<br>① 用 **`DA-CLIP`（`class 1: hazy`）替代通用蓝天 CLIP**；<br>② 真实池用 **`OWI/train` (1,858) + `OWH/Unpaired/hazy` (2,090)** 做强弱增广 EMA 协同 + 32×32 分块置信度加权（`DA-CLIP` + 轻量 `MUSIQ` + 天空 `Δ(B−R)` 护栏）；<br>③ 每步与 `MaritimeHaze`（含 `near_clear_guard`）联合回放防遗忘！ | **同时保住近清 `>33 dB`、零蓝天偏色（`Δ<0.02`），把真实 `FADE` 从 `2.88/3.26` 压降至 `~1.3–1.7`、`MUSIQ` 提升至 `58–61`！** | **极低（5k–10k iter，约 2–4 小时）** |
| **P1** | **合成引擎升级 `M4 → M6_online`（治本）** | 复用已有 `depth_cache_dav2_large` 16-bit 视差缓存，改为 **在线随机重合成**：<br>① 增设 `15% heavy_whiteout` 档位（`β∈[2.6, 4.6]`，`t_min=0.008`），`A` 拓宽至 **`[0.35, 1.0]`**（兼容中性灰 + 青蓝流形）；<br>② **打破 MTF 指纹捷径**：双尺度 MTF 模糊改为 `p=0.45` 随机施加（并引入 `p=0.2` 清晰雾/无模糊雾分支）；<br>③ 15%–25% 强 JPEG（`Q∈[35, 90]`）+ 轻量高斯/传感噪（`σ≤0.025`）；<br>④ 35% 温和**前散射 Gamma**（`J^γ, γ∈[1.0, 1.65]`，**严禁后散射**！）。 | 彻底根治同源相机保守捷径（`wsodd/wutdet/waterscenes` `dL1` 恢复 2.5×），显著提升极浓白化雾与 `OWH` 跨合成泛化（预计 `+3~5 dB`） | 仅改 Dataset（在线 `~170ms/图` 可被多 worker 隐藏） |
| **P2** | **合成阶段引入轻量感知对比 + 扩容训练** | 在 `L1 + BandBalancedFFT + Grad` 上叠加 **轻量 `VGG19 ContrastPerceptualLoss (w=0.05–0.10)`**（远低于 `CORUN` 的 `1.0`，避免沙砾噪点），配合 `M6_online` 将预算从 `100k` 扩至 **`200k–300k`**；可选蒸馏 `CoA`/`BiLaLoRA Base` 在浓雾上的结构特征。 | 打破纯 L1 回归导致的灰白保守与模糊，同步改善 `LPIPS` 与真实观感 | 中（双 4090 ~30–40h） |
| **P3** | **`DehazeBench` 同数据公平横评** | 挑选 4 个代表架构（**`CORUN`、`WDMamba`、`StarIR`、`DEA-Net/BiLaLoRA`**）与 **`MaritimeSFNet-V2`** 在**完全相同的 `MaritimeHaze` (+ `OWI`)** 上统一训练评测。 | 科学剥离“数据/损失红利”与“网络结构红利”，直接产出论文主表 SOTA 对比 | 中（按需分批跑） |
