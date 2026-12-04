"""Construct one temporally coherent LTX input from the decoded H3 and its actual face track."""
from __future__ import annotations

import hashlib
from functools import cache
from pathlib import Path

import numpy as np
import torch

from runtime.stage2_ops.models import public_refiner_modules

def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()

def build_masks(track: dict, height: int = 42, width: int = 24) -> tuple[torch.Tensor,torch.Tensor,list[dict]]:
    assert track["size"] == [384,672] and len(track["frames"]) == 260
    yy,xx = np.meshgrid((np.arange(height)+0.5)/height,(np.arange(width)+0.5)/width,indexing="ij")
    core=np.zeros((34,height,width),dtype=bool)
    halo=np.zeros_like(core)
    stats=[]
    for t in range(34):
        start=max(0,8*t-7)
        stop=min(260,8*t+1)
        frames=track["frames"][start:stop]
        valid=[f for f in frames if f["trusted"]]
        if t not in (0,33):
            for frame in valid:
                x1,y1,x2,y2=frame["xyxy_normalized"]
                cx=(x1+x2)/2
                cy=(y1+y2)/2
                d=((xx-cx)/((x2-x1)*.5))**2 + ((yy-cy)/((y2-y1)*.5))**2
                core[t] |= d<=1.
                halo[t] |= d<=1.30**2
            halo[t] &= ~core[t]
        stats.append({"latent_t":t,"visible_frames_half_open":[start,stop],"tracks":len(valid),
                      "core_tokens":int(core[t].sum()),"halo_tokens":int(halo[t].sum())})
    assert core[1:-1].sum()>500 and not (core&halo).any()
    return torch.from_numpy(core)[None],torch.from_numpy(halo)[None],stats

@cache
def cached_encoder(root:Path):
    base,compat=public_refiner_modules(root/"upstream/ltx2")
    weights=root/"assets/LTX-2.5/vae/ltx-2.5-video-vae-conv-bf16.safetensors"
    dtype=torch.bfloat16
    device=torch.device("cuda",0)
    img=compat.ImageConditioner(str(weights),dtype,device,registry=base.ModelRegistry(),
                                alloc_trim_strategy=base.AllocatorTrimStrategy.DEFER)
    enc=img._encoder_builder.build(device=device,dtype=dtype).eval().requires_grad_(False)
    return img,enc,compat,weights,dtype,device
