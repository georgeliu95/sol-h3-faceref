"""Run the Spark H3 stage on eight local GPUs, one visible GPU per rank."""
import os
from pathlib import Path

rank = int(os.environ["LOCAL_RANK"])
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[rank]
os.environ["LOCAL_RANK"] = "0"

import dataclasses
import functools
import json
import time

import torch
import torch.distributed as dist

import cp2_executor
from runtime.config import read_cases
from runtime.latent_transfer import load_latent_capture
from runtime.stage1 import Session, arm_worker, finish_worker_request
from runtime.stage1_ops.tasks import native_inputs


def main() -> None:
    root = Path.cwd()
    work = root / "out" / f"h3-rank{rank}"
    cp2_executor.install()
    model = Path(os.environ.get("H3_MODEL", root / "assets/MiniMax-H3"))
    vsa_candidates = (
        root / "assets/FastH3-VSA/vsa-datafree/adapter_model.safetensors",
        root / "assets/vsa-datafree/adapter_model.safetensors",
    )
    vsa_lora = Path(os.environ.get("VSA_LORA") or next((p for p in vsa_candidates if p.exists()), vsa_candidates[0]))
    paths = {"h3_model":model, "fastvideo_root":root / "upstream/fastvideo",
             "vsa_lora":vsa_lora}
    cfg = {"stage1":{"task":"fl2va","height":672,"width":384,"frames":260}}
    session = Session({k:str(v) for k,v in paths.items()}, str(work), cfg)
    completed = 0
    attempt = os.environ['TORCHELASTIC_RUN_ID']
    try:
        for index,case in enumerate(read_cases(root / "inputs/cases.jsonl")):
            case["source_index"] = index
            published = work / case["case_id"]
            prior = False
            if rank == 0 and published.exists():
                row = load_latent_capture(published, request_id=case["case_id"])
                if row["seed"] != case["seed"] or row["prompt"] != case["prompt"]:
                    raise RuntimeError("stored H3 request identity differs")
                prior = True
            if cp2_executor.broadcast(prior):
                continue
            directory = work / "attempts" / attempt / case["case_id"]
            directory.mkdir(parents=True,exist_ok=False)
            receipt = root / "out/conditioning" / case["case_id"] / "conditioning.json"
            deadline = time.monotonic() + 1800
            while not receipt.exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError(str(receipt))
                time.sleep(5)
            session.rpc(functools.partial(arm_worker, case=case, conditioning_path=str(receipt),
                                          outputdir=str(directory)))
            session.profile.prompt = case["prompt"]
            request = session.basic.build_request(session.profile, directory / "unused.mp4", case["seed"])
            request = dataclasses.replace(request, inputs=native_inputs(case), output=dataclasses.replace(
                request.output, save_video=False, return_frames=False))
            session.generator.generate(request)
            result = session.rpc(finish_worker_request)[0]
            completed += 1
            if result["transformer_forwards"] != completed*4:
                raise RuntimeError("incorrect number of H3 denoising updates")
            dist.barrier()
            if rank == 0:
                capture = load_latent_capture(directory, request_id=case["case_id"])
                published.symlink_to(directory, target_is_directory=True)
                print(case["case_id"],capture["status"],capture["h3_normalized"]["shape"],flush=True)
    finally:
        session.close()


if __name__ == "__main__":
    main()
