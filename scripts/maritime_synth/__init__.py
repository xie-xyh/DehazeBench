"""Shared physics-grounded online maritime haze synthesis toolkit for DehazeBench.

Directly mirrors BasicSR experiment 020a (`M6_maritime_wide_online` + `real_haze_priors.json`)
without any BasicSR runtime dependency so all 10 repos in DehazeBench can share an identical,
reproducible online training data distribution on MaritimeHazeV2.
"""

from .dataset import (
    CLIP_MEAN,
    CLIP_STD,
    DEFAULT_020A_PRIORS_JSON,
    DEFAULT_020A_SYNTH_KWARGS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    OnlineMaritimeHazePairDataset,
    PairedMaritimeEvalDataset,
    UnpairedRealHazyDataset,
)
from .maritime_haze_synth import MaritimeHazeSynthesizer

__all__ = [
    "CLIP_MEAN",
    "CLIP_STD",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "DEFAULT_020A_PRIORS_JSON",
    "DEFAULT_020A_SYNTH_KWARGS",
    "MaritimeHazeSynthesizer",
    "OnlineMaritimeHazePairDataset",
    "PairedMaritimeEvalDataset",
    "UnpairedRealHazyDataset",
]
