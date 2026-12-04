"""Encode the actual demo PNG once with the pinned LTX 2.5 image VAE."""
import hashlib
import json
from pathlib import Path
import sys

import torch

from runtime.stage2_ops.models import public_refiner_modules

def main() -> None:
    root, output = map(Path, sys.argv[1:3])
    base, compat = public_refiner_modules(root/"upstream/ltx2")
    from ltx_pipelines.utils.media_io import load_image_and_preprocess

    vae = root/"assets/LTX-2.5/vae/ltx-2.5-video-vae-conv-bf16.safetensors"
    image = Path(sys.argv[3]) if len(sys.argv) > 3 else root/"inputs/demo-girl.png"
    dtype, device = torch.bfloat16, torch.device("cuda",0)
    conditioner = compat.ImageConditioner(str(vae),dtype,device,registry=base.ModelRegistry(),
                    alloc_trim_strategy=base.AllocatorTrimStrategy.DEFER)
    encoder = conditioner._encoder_builder.build(device=device,dtype=dtype).eval().requires_grad_(False)
    with torch.inference_mode():
        pixels = load_image_and_preprocess(str(image),1344,768,dtype,device,crf=conditioner.default_image_crf)
        latent = encoder(pixels).contiguous().cpu()
    if latent.shape != (1,128,1,42,24) or not torch.isfinite(latent).all():
        raise ValueError(f"Invalid reference latent: {latent.shape}")
    output.mkdir(exist_ok=True,parents=True)
    torch.save(latent,output/"reference.pt")
    (output/"reference.json").write_text(json.dumps({
        "png_sha256":hashlib.sha256(image.read_bytes()).hexdigest(),
        "weights":vae.name,"encoder":type(encoder).__name__,"image_crf":conditioner.default_image_crf,
        "dimensions":[768,1344],"latent_shape":list(latent.shape),"dtype":str(latent.dtype),
        "latent_sha256":hashlib.sha256(latent.view(torch.uint8).numpy().tobytes()).hexdigest()
    },indent=2)+"\n")
    print((output/"reference.json").read_text(),flush=True)

if __name__=="__main__":
    main()
