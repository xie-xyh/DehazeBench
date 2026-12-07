# DehazeBench 开发与使用指南（d533）

本文档维护 `/home/xieyuhang/Learn/DehazeBench` 的整体结构、统一 Git 管理规范、统一 Conda 环境、10 个 2024–2026 前沿去雾代码库、预训练权重、全量去雾基准数据集、端到端验证流程，以及本机 `d533` 的硬件/网络/百度网盘 CLI 工具说明。

---

## 1. 仓库定位与文件结构

`DehazeBench` 基于前期调研文件 `dehazing_literature_survey_2024_2026.html`（收录 2024–2026 共 127 篇文献、88 个开源仓库）搭建，面向 **2× RTX 3090 / 4090（24GB 显存/卡）** 算力条件，筛选出 **10 个覆盖 2026 / 2025 / 2024 年份与全部五大技术范式**的代表性去雾代码库，统一构建在 `dehazebench` Conda 环境和单一 Git 仓库下。

```text
/home/xieyuhang/Learn/DehazeBench/
├── .git/                                     # 统一 Git 仓库（main 分支；各子仓库原 .git 历史已清除）
├── .gitignore                                # 排除 datasets/、checkpoints/、outputs/、权重二进制与软链接
├── agent.md                                  # 本指南（仓库核心维护文档）
├── dehazing_literature_survey_2024_2026.html # 2024–2026 去雾前沿文献深度综述
├── pip_constraints.txt                       # 锁定 torch/torchvision/torchaudio/triton/numpy 版本约束
├── repos/                                    # 10 个官方开源代码库（已移除各自 .git，保留完整源码）
│   ├── 01_2026_BiLaLoRA/                     # CVPR 2026 | 双层定位 LoRA 真实去雾
│   ├── 02_2026_StarIR/                       # IEEE TPAMI 2026 | 空频融合纯卷积
│   ├── 03_2026_MDST-Dehaze/                  # Pattern Recognition 2026 | 傅里叶多域雾风格迁移
│   ├── 04_2025_CoA/                          # CVPR 2025 | 压缩-自适应轻量真实去雾
│   ├── 05_2025_MB-TaylorFormerV2/            # IEEE TPAMI 2025 | 线性复杂度泰勒 Transformer
│   ├── 06_2025_WDMamba/                      # IEEE TCSVT 2025 | 小波退化先验 + Vision Mamba
│   ├── 07_2025_ASTv2/                        # IEEE TPAMI 2025 | 自适应稀疏 Transformer
│   ├── 08_2024_DEA-Net/                      # IEEE TIP 2024 | 细节增强卷积 + 内容引导注意力
│   ├── 09_2024_ConvIR/                       # IEEE TPAMI 2024 | 隐式频域调制纯卷积
│   └── 10_2024_CORUN-Colabator/              # NeurIPS 2024 Spotlight | 协同物理深度展开 + 一致性伪标签
├── checkpoints/                              # 统一预训练权重库（56 份权重；已软链接至各 repo 默认路径）
│   ├── 01_2026_BiLaLoRA/ ... 10_2024_CORUN-Colabator/
│   └── shared/                               # 共享多模态先验（CLIP RN101/ViT-B-32、DA-CLIP ViT-B-32）
├── datasets/                                 # 全量 22 组去雾训练与评测基准（含 3 组本地海事软链接）
│   ├── ITS-Train/                            # RESIDE ITS 室内训练集
│   ├── OTS-Train/                            # RESIDE OTS_BETA 室外训练集
│   ├── SOTS-Test/                            # RESIDE SOTS 室内 + 室外评测集
│   ├── RESIDE-6K/                            # RESIDE-6K 训练 + 测试集
│   ├── Haze4K/                               # Haze4K 训练 + 测试集（含透射率）
│   ├── Dense-Haze/                           # NTIRE Dense-Haze 真实浓雾
│   ├── NH-HAZE/                              # NTIRE NH-HAZE 真实非均匀雾
│   ├── O-HAZE/                               # NTIRE O-HAZE 室外真实雾（ETH 官方）
│   ├── I-HAZE/                               # NTIRE I-HAZE 室内真实雾（ETH 官方）
│   ├── SateHaze1k/                           # SateHaze1k（Thin / Moderate / Thick）
│   ├── BeDDE/                                # BeDDE 真实多城市配对雾图与掩码
│   ├── NHR/                                  # NHR 夜间雾霾合成基准（3R）
│   ├── RTTS/                                 # RESIDE RTTS 真实雾天目标与去雾评测集
│   ├── URHI/                                 # 去重版 URHI 真实无标注雾图训练集
│   ├── RIDCP500/                             # 500 清晰图 + RA-Depth 深度图（在线合雾）
│   ├── Real_500_Foggy/                       # 真实雾天评测集（BiLaLoRA / CoA 基准）
│   ├── Fattal/                               # Fattal 经典真实雾图集
│   ├── HSTS/                                 # RESIDE HSTS 真实雾图集
│   ├── MDST_Samples -> ../checkpoints/03_2026_MDST-Dehaze/extracted/datasets
│   ├── OWH -> /home/xieyuhang/Learn/BasicSR/datasets/OWH
│   ├── OWI -> /home/xieyuhang/Learn/BasicSR/datasets/OWI
│   └── MaritimeHaze -> /home/xieyuhang/Learn/BasicSR/datasets/MaritimeHaze
├── scripts/
│   ├── link_checkpoints.sh                   # 一键重建全部 10 个仓库内预训练权重软链接
│   └── verify_all_models.py                  # 10 模型统一端到端 GPU 校验脚本（子进程隔离 PYTHONPATH）
└── outputs/
    └── verify_samples/                       # 校验输出去雾样图与 verify_report.json
```

### 1.1 统一 Git 管理说明

- 已删除 `repos/` 下 10 个子仓库原本各自的 `.git` 目录，并在 `/home/xieyuhang/Learn/DehazeBench` 根目录初始化单一 Git 仓库（默认分支 `main`）；每个子仓库的原始上游 URL 与拉取 commit hash 保留在第 3 节表格中以便溯源。
- `.gitignore` 已排除 `/datasets/`、`/checkpoints/`、`/outputs/`、`experiments/`、`tb_logger/`、`swanlog/`、全部权重/压缩包/缓存文件，以及 17 处机器路径相关的权重软链接。
- 跨机克隆本仓库并同步 `checkpoints/` 后，运行 `bash scripts/link_checkpoints.sh` 即可一键恢复所有子仓库内部权重软链接。

---

## 2. 统一 Conda 环境（`dehazebench`）

- **环境路径**：`/home/xieyuhang/miniconda3/envs/dehazebench`
- **构建方式**：从本机 `basicsr` Conda 环境克隆迁移，复用了已验证的 PyTorch + CUDA 11.8 + `mamba_ssm` / `causal_conv1d` 编译产物，并补齐了全部 10 个仓库所需的轻量级依赖。
- **核心版本**：
  - `Python 3.10.20`
  - `torch 2.1.1+cu118` / `torchvision 0.16.1+cu118` / `torchaudio 2.1.1+cu118` / `triton 2.1.0`
  - `numpy 1.26.4`（兼容 `MDST-Dehaze` 等要求 `numpy<=1.26` 的仓库）
  - `mamba_ssm 1.0.1`、`causal_conv1d 1.0.0`（支持 `WDMamba`）
  - `timm 1.0.30`、`einops 0.8.2`、`clip 1.0`、`open_clip_torch 2.26.1`、`pyiqa 0.1.16`、`lpips 0.1.4`
  - `PyWavelets 1.6.0`、`pytorch_wavelets 1.3.0`、`pytorch-msssim 1.0.0`、`torchmetrics 1.4.3`、`kornia 0.7.3`、`albumentations 1.4.11`、`omegaconf 2.4.0`、`mat73 0.65`、`warmup_scheduler 0.3`、`natsort`、`yacs`、`thop`、`h5py`、`gdown`、`ipython`

### 环境维护关键约束（重要）

1. **禁止升级核心底层包**：后续向 `dehazebench` 安装新包时，务必使用 `-c /home/xieyuhang/Learn/DehazeBench/pip_constraints.txt` 或 `--no-deps`，禁止 `pip` 自动升级 `torch`、`torchvision`、`torchaudio`、`triton`、`numpy`，否则会破坏 `mamba_ssm` 与 `causal_conv1d` 的 cu118 扩展。
   ```bash
   conda activate dehazebench
   pip install -c /home/xieyuhang/Learn/DehazeBench/pip_constraints.txt <pkg> -i https://pypi.tuna.tsinghua.edu.cn/simple
   ```
2. **禁止在全局 `site-packages` 安装任意子仓库自带的 `basicsr`**：`StarIR`、`MB-TaylorFormerV2`、`WDMamba`、`ASTv2`、`CORUN-Colabator` 各自包含不同魔改版本的 `basicsr/`。本环境已卸载全局 editable `basicsr`，并为缺少自动生成版本文件的子仓库生成了本地 `basicsr/version.py`。运行任意子仓库时，只需进入该仓库目录并设置对应的 `PYTHONPATH`（见第 3 节）即可彻底避免模块冲突。

---

## 3. 精选 10 个代码库清单与使用速查

全部 10 个模型均在单卡 RTX 3090（24GB）上通过真实 SOTS 非正方形图像端到端 GPU 验证（参数量 **1.69M–18.67M**，单图推理显存 **187.9MB–2.15GB**），在双卡 3090/4090 上训练与推理资源开销完全可控。

| 编号 | 模型目录 | 年份 / 会议期刊 | 综述编号 | 技术范式 | 上游仓库 (`commit`) | 参数量 | SOTS 实测耗时 / 峰值显存 | 校验样本 PSNR / SSIM | 涵盖训练/测试基准 |
| --- | --- | --- | :---: | --- | --- | ---: | ---: | --- | --- |
| 01 | `01_2026_BiLaLoRA` | **2026** / CVPR | #001 | LoRA + CLIP 真实域自适应 | `YanZhang-zy/BiLaLoRA` (`94810c3`) | 3.76M | 27.7 ms / 322.6 MB | 22.39 dB / 0.9428 (Outdoor) | ITS/OTS/SOTS, Haze4K, RIDCP500, Real_500_Foggy, RTTS, URHI, Fattal |
| 02 | `02_2026_StarIR` | **2026** / IEEE TPAMI | #066 | 纯卷积空频融合（Star 运算） | `c-yn/StarIR` (`fc5f368`) | 3.55M | 124.8 ms / 1068.8 MB | 38.57 dB / 0.9942 (Indoor) | ITS, OTS, SOTS, RESIDE-6K, Haze4K, Dense-Haze, NH-HAZE, SateHaze1k |
| 03 | `03_2026_MDST-Dehaze` | **2026** / PR | #078 | 傅里叶多域雾风格迁移（弱监督） | `CunchuanHuang/MDST-Dehaze` (`0b4ca5e`) | 1.72M | 18.5 ms / 406.7 MB | 19.71 dB / 0.9219 (Outdoor) | OTS/SOTS, I-HAZE, O-HAZE, BeDDE, NHR, RTTS, MDST_Samples |
| 04 | `04_2025_CoA` | **2025** / CVPR | #004 | 蒸馏压缩 + 真实域 EMA 自适应 | `YanZhang-zy/CoA` (`96dba6f`) | 1.69M (`Student_x`) | 8.6 ms / 187.9 MB | 24.38 dB / 0.9481 (Outdoor) | OTS/SOTS, Haze4K, URHI, Real_500_Foggy, RTTS, Fattal |
| 05 | `05_2025_MB-TaylorFormerV2` | **2025** / IEEE TPAMI | #086 | 线性复杂度多分支泰勒 Transformer | `FVL2020/MB-TaylorFormerV2` (`1179060`) | 2.63M (`B`) | 756.3 ms / 2099.6 MB | 37.24 dB / 0.9882 (Indoor) | ITS, OTS, SOTS, Haze4K, Dense-Haze, NH-HAZE, O-HAZE |
| 06 | `06_2025_WDMamba` | **2025** / IEEE TCSVT | #041 | 小波低频先验 + Vision Mamba | `SunJ000/WDMamba` (`f3b1395`) | 11.25M | 70.6 ms / 335.4 MB | 27.73 dB / 0.9462 (Indoor) | RESIDE-6K, Haze4K, Dense-Haze, NH-HAZE, O-HAZE |
| 07 | `07_2025_ASTv2` | **2025** / IEEE TPAMI | #088 | 自适应稀疏 Transformer | `joshyZhou/ASTv2` (`62f56aa`) | 13.25M | 553.1 ms / 2145.8 MB | 34.33 dB / 0.9896 (Outdoor) | OTS, SOTS, Dense-Haze |
| 08 | `08_2024_DEA-Net` | **2024** / IEEE TIP | #056 | 细节增强重参数卷积 + CGA | `cecret3350/DEA-Net` (`599d4d5`) | 3.65M | 31.9 ms / 418.6 MB | 39.97 dB / 0.9917 (Indoor) | ITS, OTS, SOTS, Haze4K |
| 09 | `09_2024_ConvIR` | **2024** / IEEE TPAMI | #054 | 纯卷积隐式频域调制 U-Net | `c-yn/ConvIR` (`05dcbff`) | 8.63M (`base`) | 64.5 ms / 529.0 MB | 42.13 dB / 0.9936 (Indoor) | ITS, OTS, SOTS, Haze4K, Dense-Haze, NH-HAZE, O-HAZE, I-HAZE, SateHaze1k, NHR |
| 10 | `10_2024_CORUN-Colabator` | **2024** / NeurIPS Spotlight | #106 | 协同物理深度展开 + 一致性伪标签 | `cnyvfang/CORUN-Colabator` (`3c63f88`) | 18.67M | 265.7 ms / 504.1 MB | 24.34 dB / 0.9486 (Outdoor) | RIDCP500, URHI (cleaned), RTTS, Fattal, ITS/OTS |

### 各模型运行要点与接口差异说明

1. **`01_2026_BiLaLoRA`**（`PYTHONPATH=.`）：
   - 输入需经 CLIP 均值/方差归一化：`mean=(0.48145466, 0.4578275, 0.40821073)`、`std=(0.26862954, 0.26130258, 0.27577711)`；尺寸对齐 `16` 的倍数。
   - 推理先加载 `weight/Base.pth`，再调用 `inject_lora_to_layers` 注入 `weight/LoRA.pth` 中的 `nas_lora_config` 与 `lora_state_dict`。
   - 入口：`python BiLaLoRA_Test.py` / `python BiLaLoRA_Train.py`（已软链接 `weight/` 与 `clip_model/`）。
2. **`02_2026_StarIR`**（`PYTHONPATH=.`）：
   - 内部含 4× 下采样 + 8×8 频域分块，**输入高宽必须填充至 `32` 的倍数**（`pad_mult=32`），否则 `einops` 报维度整除错误。
   - 入口：`python demo.py --task Dehazing ...` 或 `cd Dehazing && PYTHONPATH=.. python evaluation_from_data.py --data ITS`；训练：`CONFIG=Dehazing/Options/ITS.yml python train_StarIR.py`。
3. **`03_2026_MDST-Dehaze`**（`PYTHONPATH=.`）：
   - 两阶段结构：雾生成（`C2H.pth`）与去雾（`DSNet.Encoder` 加载 `Sen.pth` + `DSNet.Decoder` 加载 `Tde.pth`），对齐 `16` 的倍数。
   - 入口：`cd scripts && python inference_H2C.py` / `bash run.sh`（配置位于 `configs/configs_*.py`）。
4. **`04_2025_CoA`**（`PYTHONPATH=.`）：
   - 同 `BiLaLoRA` 使用 CLIP 均值/方差归一化、对齐 `16` 倍数；模型前向返回 tuple，取 `[0]`。
   - 重参数化推理模型 `Student_x` 加载 `model/EMA_model/EMA_r.pth`（1.69M，单图仅 8.6ms）；蒸馏训练还包含 `Teacher.pth`（52.83M）与 `imagenet_model/res2net101_v1b_26w_4s-0812c246.pth`。
   - 入口：`python Eval.py` / `python KD.py` / `python EMA.py`。
5. **`05_2025_MB-TaylorFormerV2`**（`PYTHONPATH=.`）：
   - 权重键为 `checkpoint["params"]`，加载时须遵循官方 `strict=False`（仅缺少 22 个固定常量 buffer `*.one_M`，无额外键），对齐 `8` 的倍数。
   - 入口：`cd Dehazing && PYTHONPATH=.. python test.py --size B --weights pretrained_models/ITS-B.pth ...`。
6. **`06_2025_WDMamba`**（`PYTHONPATH=.`）：
   - 依赖 CUDA `mamba_ssm` + `causal_conv1d` + `pytorch_wavelets`；测试前向调用 `EnhanceNet.restoration_network(x)`，权重键 `params`，对齐 `8` 的倍数。
   - 入口：`PYTHONPATH=. python inference.py -i <in> -g <gt> -w pretrained_models/reside6k_32.15.pth -o <out>`；训练脚本 `train_haze4k.sh` / `train_reside_6k.sh`。
7. **`07_2025_ASTv2`**（`PYTHONPATH=.`）：
   - 官方 `Dehaze/test_Haze_SOTS.py` 在 SOTS-Outdoor 上采用 `256×256` 滑窗（overlap=200）或整图 `16` 倍数填充推理，权重键 `params`。
   - 入口：`cd Dehaze && PYTHONPATH=.. python test_Haze_SOTS.py ...`；训练：`./train.sh Dehaze/Options/RealDehazing_ASTv2_syn.yml`。
8. **`08_2024_DEA-Net`**（`cd code && PYTHONPATH=.`）：
   - 推理使用重参数化版 `model.Backbone`，权重直接为 `state_dict`，对齐 `4` 的倍数；训练使用 `code/train.py`（DEConv 多分支训练后再经 `code/reparam.py` 合并）。
9. **`09_2024_ConvIR`**（`cd Dehazing/ITS && PYTHONPATH=.` 或 `Dehazing/OTS`）：
   - `build_net(version, data)` 中 `version` 为 `small`/`base`/`large`，模型输出 3 尺度列表，取最终尺度 `[2]`；权重键 `state_dict['model']`，对齐 `32` 的倍数。
10. **`10_2024_CORUN-Colabator`**（**必须设置 `PYTHONPATH=.:basicsr_modified:corun_colabator`**）：
    - 官方 `corun_colabator/simple_test.py` 直接读取 OpenCV **BGR** 图像送入 `CORUN(depth=4)`，输出列表取 `[0]`，权重键 `params_ema`，对齐 `16` 的倍数。
    - 阶段 2 Colabator 伪标签微调所需的 `daclip_ViT-B-32.pt` 已就位并软链接至 `pretrained_weights/daclip_ViT-B-32.pt`。

---

## 4. 预训练权重清单与目录映射（`checkpoints/`）

所有官方权重统一保存在 `/home/xieyuhang/Learn/DehazeBench/checkpoints/`（共 56 个权重文件，约 3.3GB），并已通过 `scripts/link_checkpoints.sh` 软链接接入各仓库默认预期路径：

| 模型 | 统一存储目录 | 已下载权重文件 | 仓库内软链接映射 |
| --- | --- | --- | --- |
| `01_2026_BiLaLoRA` | `checkpoints/01_2026_BiLaLoRA/extracted/weight/` | `Base.pth`, `LoRA.pth` | `repos/01_2026_BiLaLoRA/weight` (+ `clip_model -> shared/clip`) |
| `02_2026_StarIR` | `checkpoints/02_2026_StarIR/Dehazing/` | `StarIR-{ITS,Haze4k,Dense-Haze,NH-HAZE,RESIDE-6K,SateHaze1k-Thin/Moderate/Thick}.pth`（8 个） | `repos/02_2026_StarIR/Dehazing/pretrained_models` |
| `03_2026_MDST-Dehaze` | `checkpoints/03_2026_MDST-Dehaze/extracted/checkpoints/` | `outdoor/`, `NHR/`, `example/` 各含 `C2H.pth`, `Sen.pth`, `Tde.pth`（9 个） | `repos/03_2026_MDST-Dehaze/results/checkpoints` |
| `04_2025_CoA` | `checkpoints/04_2025_CoA/extracted/model/` | `EMA_model/{EMA,EMA_r}.pth`, `Student_model/Student.pth`, `Teacher_model/Teacher.pth`, `imagenet_model/res2net101_v1b_26w_4s-0812c246.pth` | `repos/04_2025_CoA/model/{EMA_model,Student_model,Teacher_model,imagenet_model}` (+ `clip_model -> shared/clip`) |
| `05_2025_MB-TaylorFormerV2` | `checkpoints/05_2025_MB-TaylorFormerV2/` | `ITS-{B,L}.pth`, `OTS-{B,L}.pth`, `HAZE4K-{B,L}.pth`, `Densehaze-B-1695.pth`（7 个） | `repos/05_2025_MB-TaylorFormerV2/Dehazing/pretrained_models` |
| `06_2025_WDMamba` | `checkpoints/06_2025_WDMamba/extracted/WDMamba_ckpts/` | `reside6k_32.15.pth`, `haze4k_35.88.pth`, `Dense_17.52.pth`, `NH_20.83.pth`, `Ohaze_1200_1600_27.22.pth`（5 个） | `repos/06_2025_WDMamba/pretrained_models` |
| `07_2025_ASTv2` | `checkpoints/07_2025_ASTv2/` | `synHaze_ASTv2.pth` | `repos/07_2025_ASTv2/Dehaze/preTrained` |
| `08_2024_DEA-Net` | `checkpoints/08_2024_DEA-Net/trained_models/` | `ITS/PSNR4131_SSIM9945.pth`, `OTS/PSNR3659_SSIM9897.pth`, `HAZE4K/PSNR3426_SSIM9885.pth`（3 个） | `repos/08_2024_DEA-Net/trained_models` |
| `09_2024_ConvIR` | `checkpoints/09_2024_ConvIR/` | `{its,ots,haze4k,densehaze,nhhaze,ohaze}-{small,base}.pkl`（12 个） | `repos/09_2024_ConvIR/Dehazing/{ITS,OTS}/pretrained_models` |
| `10_2024_CORUN-Colabator` | `checkpoints/10_2024_CORUN-Colabator/` | `CORUN.pth` | `repos/10_2024_CORUN-Colabator/pretrained_weights/CORUN.pth` |
| 共享视觉先验 | `checkpoints/shared/` | `clip/RN101.pt`, `clip/ViT-B-32.pt`, `daclip_ViT-B-32.pt` | 已链接至 `BiLaLoRA`、`CoA`、`CORUN-Colabator` |

---

## 5. 全量数据集位置与组织清单（`datasets/`）

所有数据统一位于 `/home/xieyuhang/Learn/DehazeBench/datasets/`（共 **22 组数据集**，完整覆盖 10 个代码库在代码、README、Options 配置与论文中涉及的全部合成、真实浓雾/非均匀雾、遥感、夜间、无标注真实域、在线合雾与海事水面基准）：

### 5.1 合成配对与遥感/夜间基准

| 数据集目录 | 子目录结构与样本量 | 典型适用模型 |
| --- | --- | --- |
| `ITS-Train/` | `haze/`（13,990 张）、`clear_images/`（1,399 张） | StarIR, MB-TaylorFormerV2, DEA-Net, ConvIR, BiLaLoRA |
| `OTS-Train/` | `haze/`（72,135 张，已合并 `part1–4`）、`clear/`（2,061 张） | StarIR, MB-TaylorFormerV2, ASTv2, DEA-Net, ConvIR, CoA |
| `SOTS-Test/` | `valid_indoor/{input: 500, gt: 50}`、`valid_outdoor/{input: 500, gt: 492}` | 全部 10 模型通用合成基准评测 |
| `RESIDE-6K/` | `train/{hazy, gt}`（6,000 对）、`test/{hazy, gt}`（1,000 对） | StarIR, WDMamba, ConvIR |
| `Haze4K/` | `train/{haze, gt, trans}`（3,000 对）、`test/{haze, gt, trans}`（1,000 对） | BiLaLoRA, StarIR, CoA, MB-TaylorFormerV2, WDMamba, DEA-Net, ConvIR |
| `SateHaze1k/` | `SateHaze1k-{Thin, Moderate, Thick}/{train, test}/{hazy, gt}`（共 2,186 张） | StarIR, ConvIR |
| `NHR/` | `ChallengeData-II-RESIDE/{clear_images, nighttimeHazy}`（共 26,910 张）+ `train.json` / `val.json` | MDST-Dehaze, ConvIR（夜间去雾） |

### 5.2 真实配对与浓雾/非均匀雾基准

| 数据集目录 | 子目录结构与样本量 | 典型适用模型 |
| --- | --- | --- |
| `Dense-Haze/` | `train_dense/{haze: 50, clear_images: 50}`、`valid_dense/{input: 5, gt: 5}` | StarIR, MB-TaylorFormerV2, WDMamba, ASTv2, ConvIR |
| `NH-HAZE/` | `train_NH/{haze: 50, clear_images: 50}`、`valid_NH/{input: 5, gt: 5}` | StarIR, MB-TaylorFormerV2, WDMamba, ConvIR |
| `O-HAZE/` | `GT/`（45 张）与 `hazy/`（45 张，已软链接指向 `# O-HAZY NTIRE 2018/{GT,hazy}`） | MB-TaylorFormerV2, WDMamba, ConvIR, MDST-Dehaze |
| `I-HAZE/` | `GT/`（30 张）与 `hazy/`（30 张，已软链接指向 `# I-HAZY NTIRE 2018/{GT,hazy}`） | ConvIR, MDST-Dehaze |
| `BeDDE/` | `BeDDE/<23_cities>/{fog, gt, mask}`（231 张真实多城市雾图、清晰图与评估掩码） | MDST-Dehaze（VI/RI 真实评测） |

### 5.3 真实无参考域适配与在线合雾基准

| 数据集目录 | 子目录结构与样本量 | 典型适用模型 |
| --- | --- | --- |
| `RTTS/` | `JPEGImages/`（4,322 张真实雾图）+ VOC `Annotations/`、`ImageSets/` | CORUN-Colabator, BiLaLoRA, CoA, MDST-Dehaze |
| `URHI/` | `UnannotatedHazyImages-cleaned/`（3,728 张已去除 RTTS 重复项的真实雾图） | CORUN-Colabator, CoA, BiLaLoRA |
| `RIDCP500/` | `rgb_500/`（500 张高清无雾图）+ `depth_500/`（500 个 RA-Depth `.npy` 深度图） | CORUN-Colabator, BiLaLoRA（在线物理合雾训练） |
| `Real_500_Foggy/` | `500_foggy/`（500 张真实雾图，无 GT） | BiLaLoRA, CoA 真实评测基准 |
| `Fattal/` | 37 张经典 Fattal 真实雾图 | CORUN-Colabator, BiLaLoRA, CoA |
| `HSTS/` | 10 张 RESIDE HSTS 真实雾图 | 真实去雾定性对比 |
| `MDST_Samples/` | 软链接 -> `checkpoints/03_2026_MDST-Dehaze/extracted/datasets`（`NHR`/`outdoor`/`example`） | MDST-Dehaze 快速冒烟测试 |

### 5.4 本地海事与水面去雾数据集（软链接复用）

| 数据集目录 | 指向源路径 | 规模摘要 |
| --- | --- | --- |
| `OWH/` | `/home/xieyuhang/Learn/BasicSR/datasets/OWH` | `Mixed`（train 24,381 / test 2,711）、`Mist`、`Moderate`、`Dense`、`Unpaired`、`real-test`（500） |
| `OWI/` | `/home/xieyuhang/Learn/BasicSR/datasets/OWI` | `train`（1,858）、`val`、`pseudo_bila_base`（水面真实域适配池） |
| `MaritimeHaze/` | `/home/xieyuhang/Learn/BasicSR/datasets/MaritimeHaze` | `train`（12,800）、`val`（1,600）、`test`（1,600）、`real_test`（2,000） |
| `MaritimeHazeV2/` | `/home/xieyuhang/Learn/BasicSR/datasets/MaritimeHazeV2` | `synthetic/train`（4,635 GT+16bit 深度，用于在线合雾）、`val_fast200`（200）、`val`（584）、`test`（583）；`real_hazy`（train 356 / val 47 / test 47）；跨机去重打包见百度网盘 `/DehazeBench_datasets/MaritimeHazeV2_pack/`（5.81 GiB，24,852 逻辑文件，0 断链） |

> 注意：请勿覆盖或改动软链接指向 `/home/xieyuhang/Learn/BasicSR/datasets/` 的源数据目录。

---

## 6. d533 硬件运行规范与端到端验证

- **机器配置**：`d533` 配备 **2× NVIDIA GeForce RTX 3090（24GB × 2）**。
- **CPU 绑定与双卡 NCCL 规范（与 BasicSR 保持一致）**：
  - 手动启动训练或评估前先检查 `nvidia-smi`。
  - 在 `d533` 上手动启动任务时，使用 `taskset -c 0-7,12-31` 包住整条命令。
  - 双卡分布式（DDP）任务同时设置 `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1`。
- **一键校验全部 10 个模型**：
  ```bash
  conda activate dehazebench
  cd /home/xieyuhang/Learn/DehazeBench
  CUDA_VISIBLE_DEVICES=0 taskset -c 0-7,12-31 python scripts/verify_all_models.py
  ```
  脚本会在隔离的 `PYTHONPATH` 子进程中依次加载 10 个模型的官方预训练权重，对真实非正方形 SOTS 图像执行推理并将结果图保存至 `outputs/verify_samples/`，同时生成结构化报告 `outputs/verify_samples/verify_report.json`。

---

## 7. 本机工具与网络说明（同步自 `/home/xieyuhang/Learn/BasicSR/AGENTS.md`）

### 7.1 百度网盘 CLI（`baidupcs`）

- `baidupcs` 已安装在 `~/.local/bin/baidupcs`，该目录已加入 `PATH`；可直接运行 `baidupcs --help`。
- 源码位于 `~/src/BaiduPCS-Go`，Go 工具链位于 `~/.local/opt/go1.27.4`，`go` 和 `gofmt` 也可直接从 `PATH` 调用。
- 默认下载目录为 `~/Downloads/BaiduPCS`；下载到指定目录可使用 `baidupcs download <网盘路径> --saveto <本地目录>`。
- 操作网盘前先运行 `baidupcs who` 检查登录状态；常用命令包括 `baidupcs ls /`、`baidupcs download <网盘路径>` 和 `baidupcs transfer <分享链接> <提取码>`（若出现文件重复报错，可加 `--collect` 转存至当前工作目录）。
- 未登录时，让用户在终端交互完成 `baidupcs login`；不要在文件、命令参数或回复中记录、回显密码、Cookie、BDUSS 或 STOKEN。
- 2026-12-02 已验证账号 `xie_xyh` 登录、配额查询和分享转存功能。登录会话由 BaiduPCS-Go 用户配置保存，其他 agent 直接调用 CLI 即可，不要读取或输出配置中的认证信息；会话失效时请用户重新登录。
- 转存功能测试文件位于网盘 `/BaiduPCS-Go/weight.rar`，除非用户明确要求，不要重复转存或删除该文件。
- 已按项目 SVIP 建议设置 `max_parallel=10`、`max_download_load=2`、`cache_size=256KB`，下载不限速；普通 `baidupcs download` 会自动使用这些配置。2026-12-02 同一测试文件的下载耗时由约 28 秒降至约 3.6 秒。
- 本次 `DehazeBench` 搭建已在网盘中整理保存以下目录以便复现或跨机同步：
  - `/DehazeBench_weights/`（含 `01_BiLaLoRA`、`02_StarIR`、`05_MBTaylorFormerV2`、`06_WDMamba`、`07_ASTv2`、`08_DEANet`、`09_ConvIR` 官方分享转存）
  - `/DehazeBench_datasets/`（含 `StarIR_Dehazing`、`Haze4K`、`Real_Data`、`OTS`、`RTTS`、`URHI`、`RIDCP500`、`BeDDE`、`NHR_3R`、`IHAZE`、`MaritimeHazeV2_pack`）
  - `/数据集/`（含原有 `SOTS-Test.zip`、`Dense-Haze.zip`、`NH-HAZE.zip`、`ITS-Train/`、`RESIDE.zip`）

### 7.2 d533 网络与镜像使用说明

- **GitHub 克隆**：`d533` 上直连 `https://github.com` 易超时，但 SSH（`git@github.com:<owner>/<repo>.git`）可直接连通且已配置认证，新增或更新仓库优先使用 SSH URL。
- **HuggingFace 权重与数据集**：拉取时设置 `export HF_ENDPOINT=https://hf-mirror.com`（例如 `daclip_ViT-B-32.pt`、`Fattal`、`HSTS` 均由 `hf-mirror.com` 直接高速下载）。
- **ETH Zurich 官方数据**：`https://data.vision.ee.ethz.ch/cvl/ntire18/{o-haze/O-HAZE.zip,i-haze/I-HAZE.zip}` 可从 `d533` 直接 `curl` 下载。
- **PyPI 依赖**：使用清华镜像 `-i https://pypi.tuna.tsinghua.edu.cn/simple`，并配合 `-c /home/xieyuhang/Learn/DehazeBench/pip_constraints.txt`。

---

## 8. 零样本海事基准评测（未专有微调基线）

已完成全部 10 个模型（官方室外合成 / 真实世界预训练权重）+ 原始有雾基线在 **OWH**（`Mist`/`Moderate`/`Dense`/`real-test`）与 **MaritimeHaze**（`test`/`real_test`）共 **6 个测试划分、6,811 张图像** 上的全量零样本评测（2026-12-06）。

### 8.1 评测脚本与一键复现

脚本位于 `scripts/zeroshot_eval/`：
- `common.py`：6 个测试划分、11 个评测臂、精度模式与平滑分块配置注册表；
- `infer_worker.py`：隔离 `PYTHONPATH` 单任务推理器（支持断点续跑、超大图线性羽化分块、FP16 自动回退 FP32、无损 PNG 保存）；
- `eval_metrics.py`：严格 RGB 口径全量指标评估器（GPU 加速 `PSNR`/`SSIM`/`LPIPS`/`NIQE`/`BRISQUE`/`MUSIQ`/`MANIQA`/`CLIP-IQA` + 多进程 CPU `FADE`/`CIEDE2000`/物理偏色诊断，与 `BasicSR` `eval_019b` 精度对齐至 4 位有效数字）；
- `run_benchmark.py`：双卡 LPT 动态调度总控脚本；
- `build_visuals_and_report.py`：汇总表、多模型 `3×4` 对比图板、3× 细节放大审计图与 5 张统计图表生成器。

```bash
conda activate dehazebench
cd /home/xieyuhang/Learn/DehazeBench
taskset -c 0-7,12-31 python scripts/zeroshot_eval/run_benchmark.py \
  --stage all --gpus 0,1 --metrics-workers-per-gpu 2 --cpu-per-worker 6
```

### 8.2 产物位置（`outputs/zeroshot_benchmark/`，约 `74G`，已 `.gitignore`）

- `images/<model_id>/<split_id>/<stem>.png`：**68,110** 张无损 PNG 输出；
- `metrics_csv/` & `metrics_json/`：**66** 份逐图 CSV 与汇总 JSON（含 `MaritimeHaze` `per_regime`/`per_tier`/`per_source`）；
- `summary/benchmark_summary.json` & `summary/tables/01–05_*.{md,csv}`：5 张结构化汇总表；
- `visuals/plates/<split_id>/`：**52** 张多模型对比图板与细节放大审计图；
- `visuals/charts/01–05_*.png`：**5** 张定量分析图。

### 8.3 关键基线摘要与已验证模型注意点

- **核心注意点**：
  - `10_2024_CORUN-Colabator`：官方 `simple_test.py` 未做 BGR→RGB 转换，而其训练/测试数据加载器均为 `bgr2rgb=True`（**RGB**）；使用正确 RGB 推理在 SOTS-Outdoor 样图上 PSNR 提升 **+4.55 dB**（`24.34 → 28.89 dB`）。
  - `05_2025_MB-TaylorFormerV2`：线性 Taylor 注意力在百万像素下对低精度极其敏感，**必须关闭 TF32 与 FP16（`matmul.allow_tf32=False`）**，否则出现 NaN 或 PSNR 暴跌 5–11 dB；此外 1080p 原生全图存在源于 `gt_size=256` 训练尺度的细密网格伪影。
- **核心基线指标速查**：
  - `OWH-Macro (Mist/Mod/Dense)`：`Hazy 13.29 dB` | 最优 PSNR：`CORUN 17.86`、`BiLaLoRA 17.75`、`CoA 17.66` | 最优 SSIM/LPIPS：`DEA-Net 0.8533 / 0.2232`。
  - `MaritimeHaze-test (1,600)`：`Hazy 15.96 dB` | 最优 PSNR/SSIM：`WDMamba 19.61 / 0.8858`、`StarIR 18.97 / 0.8775`、`CORUN 18.88`、`DEA-Net 18.87`（域内参考 `019b = 28.08 / 0.9545`）。
  - `OWH real-test (500)`：`Hazy FADE 4.372 / MUSIQ 53.24` | `BiLaLoRA 0.855 / 60.99`、`CORUN 1.144 / 63.88`、`CoA 1.168 / 52.52 (NIQE 4.705)`。
  - `MaritimeHaze real_test (2,000)`：`Hazy FADE 4.023 / MUSIQ 47.70` | `BiLaLoRA 0.971 / 58.03`、`CORUN 1.307 / 64.07 (MANIQA 0.4125, CLIP-IQA 0.5655)`、`CoA 1.380 / 49.89 (NIQE 5.111)`。

### 8.4 研究目录归档（`research/`）

参照 `BasicSR` 的 `research/<编号>_<主题>/` 约定，本仓库自 `01` 起沉淀可版本化的实验报告、分析与轻量图表：
- `research/01_zeroshot_maritime_benchmark/`：
  - `README.md`：全 10 模型 × 6 划分（6,811 图）零样本海事基准完整研究报告；
  - `training_gap_analysis.md`：10 个代码库训练源码/数据/配置深度对比、现场因果消融（`BiLaLoRA Base` vs `+LoRA`、`CoA Student` vs `EMA_r`、`DEA-Net/ConvIR` 跨权重）及 `MaritimeHaze` 合成/真实效果根因分析与 P0–P3 路线图；
  - `tables/`：5 套完整汇总表（`.md` / `.csv`）；
  - `figures/`：5 张核心定量分析图（`.png`）；
  - `plates` → `../../outputs/zeroshot_benchmark/visuals/plates`（相对软链接，指向全部 52 张高清对比图板，已 `.gitignore`）。

---

## 9. MaritimeHazeV2 在线合雾复训与 Colab A↔B 流水线

为与 `BasicSR` 实验 `020a`（`train_MaritimeSFNet_020a_M6online_CR_MHv2_100k_B8G2.yml`）在 **完全一致的数据分布** 下做公平对比，已将 `020a` 的零依赖在线合雾引擎抽离为全仓库共享模块，并构建了「账户 A（Colab GPU 算力）↔ 账户 B（Google Drive 存储）」自动化训练流水线。

### 9.1 共享在线合雾模块（`scripts/maritime_synth/`）

- `maritime_haze_synth.py`：完整同步自 `BasicSR/basicsr/data/maritime_haze_synth.py`（仅依赖 `cv2`/`numpy`，零 BasicSR 依赖）；
- `real_haze_priors.json`（88 KB）：同步自 `BasicSR/research/data_maritime_haze_synthesis/real_haze_priors.json`（1,045 条真实海雾大气光经验先验）；
- `dataset.py`：提供全仓库通用的 `OnlineMaritimeHazePairDataset`（严格复刻 `M6_maritime_wide_online` 与 `DEFAULT_020A_SYNTH_KWARGS`：`regime_probs=[0.05,0.20,0.32,0.25,0.18]`、`identity_prob=0.45`、`dark_airlight=0.15`、`neutral_airlight=0.20`、`pre_gamma=0.35`、`mtf_twoscale=0.45`、`mtf_onescale=0.20`、`max_noise_sigma=0.022`、`min_jpeg_q=38`、`resize_short=[512,768]`、`max_synth_long_side=1600`、`use_hflip=True`、`use_rot=False`）、`PairedMaritimeEvalDataset`（全图确定性评测）与 `UnpairedRealHazyDataset`（递归加载 `real_hazy/{train,val,test}`）。

### 9.2 `01_2026_BiLaLoRA` 在线合雾训练脚本（A100 调优，不改动原脚本）

新增脚本：`repos/01_2026_BiLaLoRA/train_maritime_online.py`（支持 `--stage all|base|reparam|lora|eval` 与 `--resume auto`）。

- **完整三阶段流程（忠实于 CVPR 2026 BiLaLoRA 原方法）**：
  1. **Stage 1 (`base`)**：从零训练 `DEANet(base_dim=32)`，保持官方 CLIP 输入归一化与 `L1Loss`，接入 `M6_maritime_wide_online` 在线合雾；
  2. **Reparam (`reparam`)**：设备无关的多分支 `DEConv → 单 Conv2d` 重参数化（修复原 `Reparam.py` 的 `torch.cuda.FloatTensor` 硬编码，自动校验 `DEANet` 与 `Backbonecs` 数值等价性）；
  3. **Stage 2 (`lora`)**：在 `MaritimeHazeV2/real_hazy/train`（356 张，50/50 拆分双层搜索）上执行 `r=8, lora_alpha=16, top_k=3` 双层架构搜索与定向 CLIP 微调（修复原 `BiLaLoRA_Train.py` 参数名过滤 `'alpha' not in str(p)` 的 Bug 并移除未使用的 `RN101` 加载）；
  4. **Final Eval (`eval`)**：自动在 `synthetic/val`（584）、`synthetic/test`（583）、`real_hazy/val`（47）、`real_hazy/test`（47）上评测 `Base.pth`、`Base+LoRA_best.pth`、`Base+LoRA_final.pth`，生成逐图 CSV、`final_summary.json`、loss/PSNR 曲线图与对比样图。
- **A100 预调超参（与 `020a` 对齐）**：
  - Stage 1：`crop_size=512`、`batch_size=16`、`stage1_iters=60000`（可设 `100000` 完全对齐 `020a`）、`Adam(lr=2e-4 -> 1e-6, warmup=500, cosine)`、`EMA=0.999`、`grad_clip=1.0`、`AMP bf16 + TF32`、全图反射填充/羽化分块验证（修复原 `TestDataset` 随机 `224` 裁切评测问题）；
  - Stage 2：`lora_epochs=30`（5 ep 双层搜索 + 25 ep Top-3 微调）、`lora_batch_size=24`、`lora_crop_size=256`、`lora_lr=2e-5 -> 5e-6`、`alpha_lr=3e-4`；
  - 权重兼容：同时写入 `lora_config` 与 `nas_lora_config` 两个键，可直接被 `BiLaLoRA_Eval.py`、`BiLaLoRA_Test.py` 与 `scripts/zeroshot_eval/infer_worker.py` 加载。
- **中间续训产物自动清理**：训练期间滚动保存 `resume/{stage1,stage2}_resume_latest.pth` 支持断连自动续训（续训自动裁剪 CSV 中 `> start_step` 的冗余尾部行保持单调）；加 `--cleanup_resume_on_finish` 后，全流程正常结束（生成 `DONE.json`）会自动删除 `resume/` 与冗余多分支中间权重，仅保留最终 `Base.pth`、`LoRA_best.pth`、`LoRA_final.pth` 以及日志、loss CSV、验证数据、曲线与样图。
- **SwanLab 实验追踪（可选）**：加 `--swanlab`（默认 `--swanlab_project dehaze`、`--swanlab_mode online`，与 `BasicSR` `020a` 同项目便于叠加对比；本地 protobuf 存于 `<out_dir>/swanlog/`，并记录 `swanlab_run_id.txt` 支持 `resume="must"` 续传），跨机首次接续时自动按步回填历史 `loss_stage1.csv` / `val_stage1.csv` 形成完整 `step 1 → 60k` 曲线，并同步记录 Stage 1/2 标量、验证对比样图、曲线图、LoRA 门控权重与 `final_eval` 全量指标。

### 9.3 `02_2026_StarIR` 在线合雾训练脚本（不改动原脚本）

新增脚本：`repos/02_2026_StarIR/train_maritime_online.py`（支持 `--stage all|train|eval`、`--resume auto`、`--benchmark_steps N`）。

- **架构预设**：`--arch_preset small`（默认，官方 `OTS`/`ITS`/`Dense-Haze`/`NH-HAZE`/`SateHaze1k` 配置 `dim=32, num_blocks=[2,3,6], num_refinement_blocks=4, ffn_expansion_factor=3, bias=False`，**3.55M**，与 `BiLaLoRA` 3.76M / `020a` 4.65M 规模齐平）与 `base`（官方 `RESIDE-6K`/`Haze4k` `dim=48, [3,3,7]`，**8.82M**）；支持无侵入式 `--grad_checkpoint`（保持 `state_dict` 键 100% 严格兼容）。
- **在线合雾与启动审计**：复用 `scripts/maritime_synth.OnlineMaritimeHazePairDataset`（`M6_maritime_wide_online` + `DEFAULT_020A_SYNTH_KWARGS` + 1,045 条先验，`input_norm="none"` 原始 RGB `[0,1]`，每 worker 独立 OS 熵种子）；启动时自动校验同图两次无种子在线合成差异（`repeat_idx0_diff > 0`），导出 `train/synth_sanity.json` 与 8 张 `LQ_online | GT` 样图（并同步 SwanLab）。
- **忠实原论文损失与优化**：在 FP32 中计算 `1.0·L1 + 0.1·FFTLoss`（`torch.fft.fft2` 非归一化实虚部 L1），`AdamW(lr=1e-3 -> 1e-7, betas=(0.9,0.9), wd=1e-3, warmup=500, cosine)`，官方 `grad_clip=0.01`，`EMA=0.999`，含 NaN/Inf 跳过与连续 10 步熔断保护；默认 `crop_size=512`（严格 32 倍数）、有效 `batch_size=16`（`batch_size × grad_accum` 按 GPU 显存调优）。
- **验证、权重与日志**：全图 `pad_mult=32` 反射填充 + 羽化分块（`max_pixels_full=2_200_000, tile=1024, overlap=64`，对齐 `zeroshot_eval/common.py`）评测 `val_fast200`（raw/ema）；权重格式 `{"params": sd, "network_g": cfg, "meta": ...}` 严格兼容官方与 `infer_worker.py`，每次刷新最优即同步写入 `final_weights/StarIR_best.pth`；完整记录 `train.log`、`run_config.json`、`train/{loss,val}.csv`（续训自动单调裁剪）、TensorBoard、`train/curves.png`、`val_samples/`、`final_eval/` 与可选 `--swanlab`（online 失败自动降级 offline 防崩溃，支持 `swanlab_run_id.txt` 续传与 CSV 回填）。

### 9.4 `03_2026_MDST-Dehaze` 三阶段在线风格迁移训练脚本（不改动原脚本）

新增脚本：`repos/03_2026_MDST-Dehaze/train_maritime_online.py`（支持 `--stage all|c2h|bank|c2c|h2c|eval`、`--haze_source c2h|m6|hybrid` 与 `--resume auto`）。

- **忠实 PR 2026 原方法三阶段流程**：`Stage 1 (c2h)` 无配对傅里叶雾风格迁移 `clear (4,635) ↔ real_hazy/train (356)`（`MDSTNet + D_P + D_F`，精确复刻官方权重 `1·c + 1·s + 50·id_p + 1·id_f + 10·id_pha + 5·gan_p + 0.5·gan_f`，于 `75%–95%` 步保存 5 份课程快照）→ `Bank` 生成 `5 × bank_size` 轻量负样本库 → `Stage 2 (c2c)` 教师自编码器 `Ten + Tde`（`1·L1 + 0.1·VGG19_Percep`）→ `Stage 3 (h2c)` 冻结 `Ten/Tde` 与 `C2H`，在线执行 `C2H(clear, random real_haze)` 合成（`10·L1 + 1·SelfPercep + 1·VGG19_Percep + 0.1·CurriculumContrastLoss`）→ `Stage 4 (eval)` 全量严格 FP32 评测（`pad_mult=16`）。
- **修复上游 5 处工程缺陷**：解除非配对 `haze_names == clear_names` 断言、修复 `train_C2C.py` 跨步保留计算图导致的显存泄漏、修复 `train_H2C.py` 验证后遗漏 `encoder.train()`、以无奇点复数归一化内积实现 `cos(Δφ)` 相位损失、共享单份冻结 `VGG19` 并跳过推理态 `c_c/s_s` 冗余分支。
- **日志、权重与清理**：全程 `strict_fp32`（规避 `FreBlock`/`SkipConnection` `rfft2` 低精度异常），输出纯 `state_dict` 权重 `final_weights/{C2H,Ten,Tde,Sen,Sen_best_psnr,Sen_best_ssim,Sen_final}.pth`（严格兼容 `inference_H2C.py` 与 `infer_worker.py`），完整记录分阶段 CSV（续训单调裁剪）、TensorBoard、曲线图、样图与 SwanLab 在线追踪（单调递增全局 step）。

### 9.5 Colab 账户 A ↔ Drive 账户 B 自动化流水线（`colab/`）

- `colab/setup_env.sh`：自动检测 GPU 架构（T4/L4/A100/H100 默认 `modern_cu124` `torch==2.5.1+cu124`，通过临时 constraints 锁定 `torch`/`torchvision`/`numpy==1.26.4` 防止下游 `pyiqa==0.1.16` 重复下载覆盖；Blackwell `G4` 自动切 `cu128+`；可选 `TORCH_PROFILE=legacy_cu118` 对齐 `d533`），已补齐上游 `loralib` 隐藏依赖 `ipython` 及 `pandas`，在本地 SSD 创建 Python 3.10 `uv` 虚拟环境（~1.5 min）；
- `colab/sync_drive_b.sh`：通过账户 B 的 `rclone.conf`（配额 100% 计入账户 B）执行：
  - `pull-dataset`（拉取 `datasets_pack/*.tar` → SHA256 校验 → 解压 → `readable_files=24852, broken_symlinks=0` 验证，Colab 内网 ~2.5 min）；
  - `pull-resume`（断点续训恢复）；
  - `push-output-fast`（训练中后台轻量同步：日志/CSV/曲线/权重/滚动 `resume/`，跳过海量散装样图 PNG 并加 `--tpslimit 8` 避免 Drive API 限流）；
  - `push-output`（结束兜底全量同步：将 `val_samples/`、`samples/` 打包为单文件 `.tar` 后推送至 `gdrive_b:DehazeBench/output/<run_name>/`）；
  - `cleanup-remote-resume`（训练正常完成生成 `DONE.json` 后自动清除 Drive 端 `resume/` 与冗余多分支中间权重）；
  - `push-code`（打包单文件 `DehazeBench_code_latest.tar.gz` + `VERSION.txt` 上传至 `gdrive_b:DehazeBench/code/`，约 5s；另保留 `push-code-loose`）；
- `scripts/train_common.py`：全仓库共享训练基建（`SwanLabTracker`、CSV 单调裁剪、`run_online_synth_sanity`、`forward_padded_or_tiled`、GPU RGB PSNR/SSIM、`evaluate_paired_generic`、`atomic_torch_save`、`write_done_json`），后续 `03`–`10` 接入只需写 ~150 行模型/损失逻辑；
- `colab/colab_train_runner.py`：Colab 远端通用总控器（支持任意 `repos/<model>/train_maritime_online.py` + 未知参数透传、`--auto-vram-batch` 自动显存分批、启动 60s 首次同步 + 定时 `push-output-fast`、`--swanlab` 透传与 `/tmp/swanlab_netrc` 自动安装）；退出 `finally` 时先终止在途后台同步避免竞争，再执行完整 `push-output`（含 `train/{val_samples,synth_sanity}.tar`）及 `cleanup-remote-resume`；
- `colab/dcolab` + `colab/a100_daemon.py`：纯本地 Mac 单入口 CLI 与零 token `launchd` 10 分钟守护进程（零依赖 `d533`/`hust`；支持 `sync`/`smoke`/`enqueue`/`queue`/`status`/`watch start|stop|dry-run|logs`/`pause`/`resume`/`stop`/`secrets`，含 `flock` 防并发重开、先回收 `IDLE`/`DONE.json` 会话、合盖安全同步 `BUSY` 内核执行、基于 `DONE.json` 的 12–24h 自动续跑与 3 次快崩自动暂停熔断；详见 `colab/README.md`）；
- `colab/DehazeBench_Universal_Colab.ipynb`（以及 `BiLaLoRA_Colab_A100.ipynb` / `StarIR_Colab_A100.ipynb`）：Web UI 通用一键 Notebook，支持 **Colab Secrets**（`RCLONE_CONF_B64`、`SWANLAB_API_KEY`）、`REQUIRE_MIN_GPU="A100"` 防静默降级、后台执行与 `AUTO_STOP_RUNTIME=True` 自动 `runtime.unassign()`；
- `colab/run_local_a100.sh`：Mac 端轻量单次 CLI 启动器（保留兼容）。

- **端到端验证记录（2026-12-07）**：已在 Colab `Tesla T4`（`torch=2.5.1+cu124, numpy=1.26.4, cv2=4.11.0`）完整跑通 4 阶段冒烟测试（`exit 0`）：`push-code`（5s）、`pull-dataset` SHA256 全部 `OK`（24,852 文件 / 0 断链）、Stage 1 在线合雾训练（`l1: 0.558→0.411`）、Reparam 数值等价（**`max_abs_diff=2.086e-06`**）、Stage 2 双层 LoRA 搜索 + Top-3 微调（`LoRA_{best,final}.pth` 双键 `nas_lora_config==lora_config`）、3 组权重 `final_eval`、Drive B 同步与远端 `resume/` 自动清理以及 `colab stop` 自动释放（累计仅消耗 `0.95 CU`）。

```bash
# 快速冒烟测试
./colab/run_local_a100.sh smoke_bilalora \
  --stage1-iters 20 --val-freq 20 --val-max-samples 4 \
  --lora-epochs 2 --lora-search-epochs 1 --eval-max-samples 4 --no-eval-pyiqa

# 正式 A100 训练（产物自动同步至 gdrive_b:DehazeBench/output/<run_name>/）
./colab/run_local_a100.sh 01_2026_BiLaLoRA_MHv2_M6online_A100 \
  --stage1-iters 60000 --batch-size 16 --crop-size 512

# 02 StarIR 正式训练（优先 A100，不可用时自动降级 L4 -> T4，开启 SwanLab 在线追踪）
COLAB_SESSION=dehaze-starir COLAB_GPU=auto ./colab/run_local_a100.sh \
  02_2026_StarIR_MHv2_M6online \
  --model 02_2026_StarIR --arch-preset small --total-iters 60000 --crop-size 512 --swanlab
```
