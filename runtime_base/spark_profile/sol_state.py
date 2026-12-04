"""Process-local Sol observers with lazily constructed native CUDA events."""

from typing import Final, Literal

import torch

from spark_profile.cuda_interval import CudaInterval
from spark_profile.nvtx_backend import NvtxBackend
from spark_profile.observing import Observer

StageName = Literal["qwen", "stage1", "stage2"]
STAGES: Final[tuple[StageName, ...]] = ("qwen", "stage1", "stage2")

# Imported by model workers only, never by the CPU pipeline controller. Merely
# importing the module constructs no CUDA event and initializes no CUDA context.
PROFILES: Final[dict[StageName, Observer]] = {
    stage: Observer(
        NvtxBackend(),
        lambda: CudaInterval(
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        ),
    )
    for stage in STAGES
}
