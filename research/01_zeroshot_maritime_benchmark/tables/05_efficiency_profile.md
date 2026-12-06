# Runtime, VRAM, and Parameter Efficiency Profile (RTX 3090 24GB)

| Model | Year/Venue | Precision | Params (M) | OWH-Mod ms/img | MH-Test ms/img | MH-Real ms/img | Peak VRAM (MB) | Tiled Imgs (all 6 splits) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BiLaLoRA (26) | CVPR 2026 | `strict_fp32` | 3.76 | 54.1 | 255.4 | 380.9 | 3376 | 58 |
| StarIR (26) | TPAMI 2026 | `tf32` | 8.82 | 330.4 | 1205.0 | 1643.2 | 11221 | 85 |
| MDST (26) | PR 2026 | `strict_fp32` | 1.72 | 38.9 | 119.6 | 217.9 | 18794 | 58 |
| CoA (25) | CVPR 2025 | `strict_fp32` | 1.69 | 26.8 | 62.0 | 134.9 | 1179 | 58 |
| MB-TaylorV2 (25) | TPAMI 2025 | `strict_fp32` | 2.63 | 1109.2 | 3843.3 | 4863.9 | 15359 | 85 |
| WDMamba (25) | TCSVT 2025 | `strict_fp32` | 11.25 | 113.6 | 316.1 | 589.0 | 2784 | 58 |
| ASTv2 (25) | TPAMI 2025 | `fp16_safe` | 13.25 | 282.9 | 890.2 | 1410.8 | 10312 | 85 |
| DEA-Net (24) | TIP 2024 | `strict_fp32` | 3.65 | 76.8 | 207.8 | 264.8 | 3314 | 58 |
| ConvIR (24) | TPAMI 2024 | `strict_fp32` | 8.63 | 115.8 | 297.8 | 363.6 | 4943 | 58 |
| CORUN (24) | NeurIPS 2024 | `fp16_safe` | 18.67 | 244.9 | 891.4 | 1018.3 | 2834 | 58 |
