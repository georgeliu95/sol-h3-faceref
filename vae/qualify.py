"""Isolate wrapping, NCCL gather and numerical equivalence before timing a new service."""
import os,sys
from pathlib import Path
physical=int(os.environ["LOCAL_RANK"])
os.environ["CUDA_VISIBLE_DEVICES"]=os.environ["CUDA_VISIBLE_DEVICES"].split(",")[physical]
os.environ["LOCAL_RANK"]="0"
import json,torch
import torch.distributed as dist
from types import SimpleNamespace
from fastvideo.distributed.parallel_state import init_distributed_environment,initialize_model_parallel
from native import cached_vae
from vae_stage import audit
from bus import write
init_distributed_environment(world_size=8,rank=physical,local_rank=0,distributed_init_method="env://")
initialize_model_parallel(tensor_model_parallel_size=1,sequence_model_parallel_size=8)
_,_,_,vae,_,_=cached_vae()
vae.prepare_for_compile()
vae.decoder.forward=torch.compile(vae.decoder.forward)
old=vae.decoder.forward
worker=SimpleNamespace(pipeline=SimpleNamespace(modules={"vae":SimpleNamespace(_lazy_module=vae)}))
capture=Path(sys.argv[1])
case_id=sys.argv[3] if len(sys.argv)>3 else "demo_case_2"
result=audit(worker,str(capture),case_id)
assert vae._tile_helpers_compiled and vae.decoder.forward is old
if physical==0:
    write(Path(sys.argv[2]),result)
    assert result["nonidentical_fp32"]==0 and result["serial_rgb_sha256"]==result["parallel_rgb_sha256"],result
    print("PARITY PASS",result,flush=True)
dist.barrier()
dist.destroy_process_group()
