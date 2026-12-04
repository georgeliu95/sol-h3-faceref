"""Consume same-request H3 latents and PCM with the Spark LTX SP8 refiner."""
import json
import os
from pathlib import Path

rank = int(os.environ["LOCAL_RANK"])
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[rank]
os.environ["LOCAL_RANK"] = "0"

from runtime.config import read_cases
from runtime.stage2 import Session


def main() -> None:
    root = Path.cwd()
    assets = root / "assets"
    ltx = assets / "LTX-2.5"
    upscaler_candidates = (
        root / "upstream/h3-upscaler/nodes/minimax_h3_latent_upscaler_3d.py",
        assets / "nodes/minimax_h3_latent_upscaler_3d.py",
    )
    upscaler_source = Path(os.environ.get("H3_UPSCALER_SOURCE") or next((p for p in upscaler_candidates if p.exists()), upscaler_candidates[0]))
    paths = {
        "transformer":Path(os.environ.get("LTX_TRANSFORMER", ltx / "diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors")),
        "refiner_lora":ltx / "loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors",
        "output_video_vae":ltx / "vae/ltx-2.5-video-vae-conv-bf16.safetensors",
        "audio_vae":ltx / "vae/ltx-2.5-audio-vae-bf16.safetensors",
        "adapter_dir":assets / "H3-to-LTX-Latent-Adapter",
        "h3_upscaler_source":upscaler_source,
        "h3_upscaler_checkpoint":assets / "H3-upscaler/minimax_h3_latent_upscaler_3d_bf16.safetensors",
        "prompt_cache":assets / "offline/fixed-prompt.pt", "ltx_root":root / "upstream/ltx2",
    }
    work = root / "out" / f"ltx-rank{rank}"
    if rank == 0:
        print("Loading the LTX joint audio/video refiner on eight H20 GPUs", flush=True)
    session = Session({k:str(v) for k,v in paths.items()}, str(work), {"compile":False})
    try:
        for case in read_cases(root / "inputs/cases.jsonl"):
            name = case["case_id"]
            capture = root / "out/h3-rank0" / name
            published = work / name
            if (root / "out/ltx-rank0" / name / "stage2_result.json").is_file():
                continue
            output = work / "attempts" / os.environ["TORCHELASTIC_RUN_ID"] / name
            if rank == 0:
                print(f"Starting LTX refinement for {name}", flush=True)
            session.prepare(name,output)
            receipt = session.run(capture,output,name)
            if rank == 0:
                if receipt.get("status") != "PASS":
                    raise RuntimeError("LTX did not complete successfully")
                published.symlink_to(output, target_is_directory=True)
                print(f"LTX PASS {name} {receipt['output_sha256']}",flush=True)
            session.dist.barrier()
    finally:
        session.close()


if __name__ == "__main__":
    main()
