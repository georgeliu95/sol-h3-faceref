"""Cache prompt-independent visual features; run the Qwen joint transformer for every prompt."""
from pathlib import Path
import hashlib
import torch
from runtime import qwen

def install(session):
    transformer=session.owner.transformer
    visual=transformer.preprocess_embed
    prepare=qwen.prepare_inputs
    prepared={}
    images={}
    calls={"prepare_calls":0,"vision_calls":0,"vision_hits":0,"text_forwards":0}

    def prep(case, torch_module, **geometry):
        path=Path(case["first_frame"])
        assert path.samefile(case["last_frame"])
        key=(str(path),hashlib.sha256(path.read_bytes()).hexdigest(),tuple(sorted(geometry.items())))
        if key not in prepared:
            assert not prepared
            prepared[key]=prepare(case,torch_module,**geometry)
            calls["prepare_calls"]+=1
        kwargs,facts=prepared[key]
        return {"images":list(kwargs["images"])},[dict(f) for f in facts]

    def visual_only(embed,device):
        if embed["type"]!="image":return visual(embed,device)
        x=embed["data"]
        key=(tuple(x.shape),str(x.dtype),str(device),bool(embed.get("minimax_video_block")),hashlib.sha256(x.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest())
        if key not in images:
            images[key]=visual(embed,device)
            calls["vision_calls"]+=1
        else:
            calls["vision_hits"]+=1
        merged,extra=images[key]
        return merged,dict(extra)

    def count_forward(module,args):
        calls["text_forwards"]+=1
    transformer.register_forward_pre_hook(count_forward)
    transformer.preprocess_embed=visual_only
    qwen.prepare_inputs=prep
    return calls
