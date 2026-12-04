"""Test LTX regional preservation over the same H3 capture and original F/L conditioning."""
from __future__ import annotations

import hashlib
import time
import nvtx
import json
import os
from pathlib import Path
import sys
from types import MethodType
from dataclasses import replace

rank=int(os.environ["LOCAL_RANK"])
os.environ["CUDA_VISIBLE_DEVICES"]=os.environ["CUDA_VISIBLE_DEVICES"].split(",")[rank]
os.environ["LOCAL_RANK"]="0"

import torch
from runtime.stage2 import Session
from runtime.config import read_cases
from runtime.latent_transfer import sha256
from verify_video import verify
from bus import RUN,requests,done
from fixed_tools import CachedTools

def main() -> None:
    root=Path(os.environ["SOL_ROOT"])
    work=Path(os.environ["LTX_WORK"])
    assets=root/"assets"
    ltx=assets/"LTX-2.5"
    upscaler_candidates=(root/"upstream/h3-upscaler/nodes/minimax_h3_latent_upscaler_3d.py",assets/"nodes/minimax_h3_latent_upscaler_3d.py")
    upscaler_source=Path(os.environ.get("H3_UPSCALER_SOURCE") or next((p for p in upscaler_candidates if p.exists()),upscaler_candidates[0]))
    paths={
        "transformer":Path(os.environ.get("LTX_TRANSFORMER",ltx/"diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors")),
        "refiner_lora":ltx/"loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors",
        "output_video_vae":ltx/"vae/ltx-2.5-video-vae-conv-bf16.safetensors",
        "audio_vae":ltx/"vae/ltx-2.5-audio-vae-bf16.safetensors",
        "adapter_dir":assets/"H3-to-LTX-Latent-Adapter",
        "h3_upscaler_source":upscaler_source,
        "h3_upscaler_checkpoint":assets/"H3-upscaler/minimax_h3_latent_upscaler_3d_bf16.safetensors",
        "prompt_cache":assets/"offline/fixed-prompt.pt","ltx_root":root/"upstream/ltx2"}
    load_started=time.perf_counter()
    session=Session({k:str(v) for k,v in paths.items()},str(work/f"rank{rank}"),{"compile":False})
    try:
        from ltx_core.conditioning.types.latent_cond import VideoConditionByLatentIndex
        from ltx_core.conditioning.types.mask_cond import VideoConditionByMask
        from ltx_core.conditioning.types.reference_video_cond import VideoConditionByReferenceLatent
        m=session.models
        model=m
        tools=m.video_tools
        original=m.denoise_multimodal
        original_prepare=m.prepare_multimodal_states
        load_time=time.perf_counter()-load_started
        ref=None
        for ordinal,req,case,index in requests("ltx"):
            label=f"case{index}"
            name=case["case_id"]
            capture=req/"out/h3-rank0"/name
            png_hash=json.loads((req/"entry.json").read_text())["png_sha256"]
            hit=ref is not None
            if not hit:
                ref_dir=RUN/"fixed-reference"/png_hash
                ref_info=json.loads((ref_dir/"reference.json").read_text())
                ref=torch.load(ref_dir/"reference.pt",weights_only=True).to(m.device)
                assert tuple(ref.shape)==(1,128,1,42,24)
                roi=ref[:,:,:,7:15,8:16].contiguous()
                cached_tools=CachedTools(tools,[ref,roi])
                face_hash=cached_tools.hash(roi)
                endpoints=[VideoConditionByLatentIndex(ref,1.,i) for i in (0,33)]
                for endpoint in endpoints:
                    original_apply=endpoint.apply_to
                    endpoint.apply_to=lambda latent_state,latent_tools,apply=original_apply:apply(latent_state,cached_tools)
                item=VideoConditionByReferenceLatent(roi,strength=.35)
            assert ref_info["png_sha256"]==png_hash
            arm=req.name.rsplit("-",1)[1]
            anchor_dir=req/"anchor"/label
            anchor_meta=json.loads((anchor_dir/"anchor.json").read_text())
            assert anchor_meta["h3_bridge_payload_sha256"]==json.loads((capture/"capture.json").read_text())["payload_sha256"]
            anchor=torch.load(anchor_dir/"h3-tracked.pt",map_location="cpu",weights_only=True)
            core=anchor["core"].to(m.device)
            halo=anchor["halo"].to(m.device)
            av_latent=anchor["latent"].to(m.device)
            region_conditions=[VideoConditionByMask(av_latent,core,.40),VideoConditionByMask(av_latent,halo,.20)]
            out=(req/"final" if rank==0 else req/"other-ranks"/f"rank{rank}")
            record={"reference_sha256":ref_info["latent_sha256"],"png_sha256":png_hash,
                    "source_face_tokens_sha256":face_hash,"static_tensor_cache_hit":hit,
                    "endpoint_latent_indices":[0,33],"endpoint_strength":1.,"target_tokens":34272,
                    "seed":case["seed"],"ltx_sigmas":list(m.stage2_sigmas)}
            def conditions(_model,image_path):
                assert image_path is None
                return endpoints+region_conditions
            m.encode_highres_first_frame=MethodType(conditions,m)
            def checked_prepare(_model,video_input,audio_input,condition,seed):
                v,a,g=original_prepare(video_input,audio_input,condition,seed)
                masks=v.denoise_mask.reshape(1,34,42,24)
                expected=torch.ones_like(masks)
                expected[:,[0,33]]=0
                expected[core]=torch.tensor(.60,dtype=v.latent.dtype).item()
                expected[halo]=torch.tensor(.80,dtype=v.latent.dtype).item()
                assert torch.equal(masks,expected)
                record["dynamic"]={"core_strength":.40,"halo_strength":.20,"core_tokens":int(core.sum()),
                                   "halo_tokens":int(halo.sum()),"latent_sha256":anchor_meta["ltx_latent_sha256"],
                                   "trusted_frames":anchor_meta["trusted_frames"],"transport":arm}
                return v,a,g
            m.prepare_multimodal_states=MethodType(checked_prepare,m)
            def denoise_with_reference(_model,video,audio,vt,at):
                n=video.latent.shape[1]
                strength=0.35
                extended=item.apply_to(video,cached_tools)
                world=int(os.environ.get("SPARK_CP_WORLD","8"))
                assert extended.latent.shape[1]==n+64 and (n+64)%world==0
                positions=extended.positions.clone()
                positions[:,1,n:]+=7*tools.scale_factors.height
                positions[:,2,n:]+=8*tools.scale_factors.width
                # Only the new auxiliary slots draw noise, with an independent fixed
                # seed. The original video/audio noise remains exactly as in endpoints.
                aux_rng=torch.Generator(device=model.device).manual_seed(case["seed"])
                aux=extended.latent[:,n:]
                noise=torch.randn(aux.shape,device=model.device,dtype=aux.dtype,generator=aux_rng)
                aux_noisy=torch.lerp(aux.float(),noise.float(),model.stage2_sigmas[0])
                aux=torch.lerp(extended.clean_latent[:,n:].float(),aux_noisy,
                               extended.denoise_mask[:,n:].float()).to(aux.dtype)
                extended=replace(extended,positions=positions,latent=torch.cat((video.latent,aux),dim=1))
                assert torch.equal(extended.latent[:,:n],video.latent)
                assert torch.equal(extended.positions[:,:,:n,:],video.positions)
                record["face_reference"]={
                    "conditioning_type":type(item).__name__,"source_latent_crop_xyxy":[8,7,16,15],
                    "source_pixel_bounds_xyxy":[256,224,512,480],"reference_frame_index":0,
                    "target_tokens":n,"extra_tokens":64,"per_rank_tokens":(n+64)//world,
                    "reference_latent_strength":strength,
                    "measured_aux_denoise_mask":extended.denoise_mask[:,n:].float().unique().tolist(),
                    "original_video_latent_unchanged":True,"audio_unchanged":True,
                    "trained_identity_adapter":False,
                    "initial_reference_noise":"independent seed 9301, original target RNG unchanged",
                    "attention":"ungated self-attention over video and appended face tokens",
                }
                video=extended
                with nvtx.annotate("Sol/LTX/three_step_dit"):
                    return original(video,audio,vt,at)
            m.denoise_multimodal=MethodType(denoise_with_reference,m)
            if rank==0: print("Starting",arm,face_hash,flush=True)
            with nvtx.annotate("Sol/LTX/request_prepare"):
                session.prepare(name,out)
            profile=rank==0 and os.environ.get("SOL_PROFILE")=="1"
            if profile:
                torch.cuda.cudart().cudaProfilerStart()
            with nvtx.annotate("Sol/LTX/fixed_reference_request"):
                receipt=session.run(capture,out,name)
            if profile:
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStop()
            assert receipt["status"]=="PASS"
            if rank==0:
                receipt["result"]["highres_first_frame"]=str(case["first_frame"])
                receipt["fixed_reference_conditioning"]=record
                receipt["session_startup_wall_s"]=load_time
                (out/"stage2_result.json").write_text(json.dumps(receipt,indent=2)+"\n")
                verify(out,case)
                done("ltx",ordinal,mux_ns=receipt["final_mp4_complete_monotonic_ns"],startup_s=load_time,request_s=receipt["stage2_request_s"],sha256=receipt["output_sha256"])
                print(f"MEDIA PASS {arm} {out}",flush=True)
            session.dist.barrier()
    finally:
        session.close()

if __name__=="__main__":
    main()
