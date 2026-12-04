import os
from pathlib import Path
rank=int(os.environ["LOCAL_RANK"])
os.environ["CUDA_VISIBLE_DEVICES"]=os.environ["CUDA_VISIBLE_DEVICES"].split(",")[rank]
os.environ["LOCAL_RANK"]="0"
import dataclasses,functools,time
import torch.distributed as dist
import cp2_executor
from runtime.stage1 import Session,arm_worker,finish_worker_request
from runtime.stage1_ops.tasks import native_inputs
from runtime.latent_transfer import load_latent_capture
from bus import RUN,requests,done,write

root=Path(os.environ["SOL_ROOT"])
cp2_executor.install()
start=time.monotonic_ns()
model=Path(os.environ.get("H3_MODEL",root/"assets/MiniMax-H3"))
vsa_candidates=(root/"assets/FastH3-VSA/vsa-datafree/adapter_model.safetensors",root/"assets/vsa-datafree/adapter_model.safetensors")
vsa_lora=os.environ.get("VSA_LORA") or str(next((p for p in vsa_candidates if p.exists()),vsa_candidates[0]))
s=Session({"h3_model":str(model),"fastvideo_root":str(root/"upstream/fastvideo"),"vsa_lora":vsa_lora},str(RUN/f"h3-worker-{rank}"),{"stage1":{"task":"fl2va","height":672,"width":384,"frames":260}})
from h3_cache import install, stats
s.rpc(install)
prepared_input=None
reference_key=None
world=os.environ.get("SPARK_CP_WORLD","8")
bound_vae=os.environ.get("H3_VAE_RANKS") in ("1",world) and os.environ.get("FACEREF_MODE","faceref")!="png_only"
vae_tickets=requests("h3_vae")
ready=time.monotonic_ns()
try:
    for i,req,case,index in requests("h3"):
        case["source_index"]=index-1
        out=req/"out"/f"h3-rank{rank}"/case["case_id"]
        out.mkdir(parents=True,exist_ok=False)
        s.rpc(functools.partial(arm_worker,case=case,conditioning_path=str(req/"condition/conditioning.json"),outputdir=str(out)))
        s.profile.prompt=case["prompt"]
        request=s.basic.build_request(s.profile,out/"unused.mp4",case["seed"])
        key=(case["first_frame"],case["last_frame"],__import__("json").loads((req/"entry.json").read_text())["png_sha256"])
        if prepared_input is None:
            reference_key=key
            prepared_input=native_inputs(case)
        assert key==reference_key
        request=dataclasses.replace(request,inputs=prepared_input,output=dataclasses.replace(request.output,save_video=False,return_frames=False))
        t=time.monotonic_ns()
        s.generator.generate(request)
        finished=time.monotonic_ns()
        r=s.rpc(finish_worker_request)[0]
        assert r["transformer_forwards"]==(i+1)*4
        cache=s.rpc(stats)[0]
        write(out/"reference-cache.json",cache)
        assert cache["requests"]==i+1 and cache["prepare_misses"]==1 and cache["keyframe_vae_encodes"] in (1,2)
        dist.barrier()
        if rank==0:
            capture=load_latent_capture(out,request_id=case["case_id"])
            assert capture["prompt"]==case["prompt"] and capture["seed"]==case["seed"]
            write(out/"worker.json",r)
            done("h3",i,construct_started_ns=start,ready_ns=ready,generate_started_ns=t,generate_finished_ns=finished,forward_count=4,cache=cache)
        if bound_vae:
            from vae_stage import serve
            ordinal,dest,ticket,index_=next(vae_tickets)
            assert (ordinal,dest,index_)==(i,req,index) and ticket["case_id"]==case["case_id"]
            result=s.rpc(functools.partial(serve,request=str(req),case=case["case_id"],ordinal=i))[0]
            if rank==0:done("h3_vae",i,rank0=result)
    if os.environ.get("CHECK_H3_VAE_AFTER_MUX")=="1":
        from vae_stage import audit
        ordinal,req,ticket,_=next(requests("vae_audit"))
        evidence=s.rpc(functools.partial(audit,request=str(req),case=ticket["case_id"]))[0]
        dist.barrier()
        if rank==0:done("vae_audit",ordinal,evidence=evidence)
finally:s.close()
