"""Use the H3 workers' already-loaded FL2VA VAE and upstream eager chunk gather."""
from __future__ import annotations
from contextlib import contextmanager
from pathlib import Path
import hashlib,json,os,time
import torch
import torch.distributed as dist
from fastvideo.models.vaes import minimax_h3_parallel as parallel
from fastvideo.configs.models.vaes.minimax_h3_video import MiniMaxH3VideoVAEConfig
from fastvideo.distributed import get_sp_group
from vae_handoff import publish

FIELDS=("use_tiling","tile_sample_min_height","tile_sample_min_width","tile_sample_min_overlap_height","tile_sample_min_overlap_width")

@contextmanager
def exact_layout(worker):
    vae=object.__getattribute__(worker.pipeline.modules["vae"],"_lazy_module")
    assert vae is not None
    assert not hasattr(vae.decoder,"_orig_mod")
    assert next(vae.parameters()).dtype==torch.float32
    # The source pipeline compiles the decoder.forward and the two tile helpers
    # independently. Keep input/keyframe encoding untouched outside this decode.
    functions=[(vae,"_stitch_tiles"),(vae,"_project_decoder_tile"),(vae.decoder,"forward")]
    bindings=[(owner,name,getattr(owner,name)) for owner,name in functions]
    compiled_flag=vae._tile_helpers_compiled
    saved={name:getattr(vae,name) for name in FIELDS}
    default=MiniMaxH3VideoVAEConfig()
    wanted=(True,256,256,default.tile_sample_min_overlap_height,default.tile_sample_min_overlap_width)
    vae.to("cuda:0")
    try:
        for owner,name,bound in bindings:
            original=getattr(bound,"_torchdynamo_orig_callable",None)
            if original is not None:setattr(owner,name,original)
            assert not hasattr(getattr(owner,name),"_torchdynamo_orig_callable"),name
        vae._tile_helpers_compiled=False
        for name,value in zip(FIELDS,wanted):setattr(vae,name,value)
        yield vae,{name:getattr(vae,name) for name in FIELDS},saved
    finally:
        for owner,name,previous in bindings:setattr(owner,name,previous)
        vae._tile_helpers_compiled=compiled_flag
        for name,value in saved.items():setattr(vae,name,value)

def input_latent(req,case):
    cap=json.loads((req/"out/h3-rank0"/case/"capture.json").read_text())
    native_path=Path(cap["native_normalized_path"])
    assert native_path.resolve().is_relative_to(req.resolve())
    z=torch.load(native_path,weights_only=True,map_location="cpu")["h3_normalized"]
    assert tuple(z.shape)==(1,24,77,42,24) and z.dtype==torch.float32
    return cap,z.cuda()

def decode(vae,z,active):
    rank=dist.get_rank()
    group=get_sp_group()
    world=group.world_size
    assert world in (1,2,4,8) and group.rank_in_group==rank
    shape=vae.decoded_pixel_shape(z.shape)
    out=torch.empty(shape,device="cpu",dtype=torch.float32) if rank==0 else None
    z=vae.denormalize_latents(z)
    pad,chunks,output_frames=vae._temporal_decode_plan(z.shape[2])
    calls=[]
    original=parallel._decode_segment
    original_clip=vae._decode_clip
    def observed_segment(vae_,latent,chunk_index):
        calls.append(int(chunk_index))
        return original(vae_,latent,chunk_index)
    def serial_clip(latent):
        calls.append(len(calls))
        return original_clip(latent)
    use_parallel=active>1
    if use_parallel:parallel._decode_segment=observed_segment
    else:vae._decode_clip=serial_clip
    torch.cuda.synchronize()
    dist.barrier()
    start=time.monotonic_ns()
    try:
        with torch.autocast(device_type="cuda",dtype=torch.float16):
            if use_parallel:parallel.decode_to_pixels_parallel(vae,z,out,group,strategy="gather")
            elif rank==0:vae.decode_to_pixels(z,out)
    finally:
        parallel._decode_segment=original
        if not use_parallel:vae._decode_clip=original_clip
    torch.cuda.synchronize()
    dist.barrier()
    stop=time.monotonic_ns()
    expected=list(range(rank,chunks,world)) if use_parallel else (list(range(chunks)) if rank==0 else [])
    assert calls==expected,(rank,calls,expected)
    return out,{"rank":rank,"actual_chunk_indices":calls,"chunks":chunks,"pad_tokens":pad,"output_frames":output_frames,
                "model_object_id":id(vae),"weight_address":next(vae.decoder.parameters()).data_ptr(),
                "start_ns":start,"end_ns":stop,"decode_gather_join_s":(stop-start)/1e9,
                "device":str(torch.cuda.get_device_properties(0).uuid),"peak_allocated":torch.cuda.max_memory_allocated()}

def get_active(i):
    world=dist.get_world_size()
    schedule=os.environ.get("H3_VAE_SCHEDULE")
    active=int(schedule.split(",")[i] if schedule else os.environ["H3_VAE_RANKS"])
    assert active in (1,world),(active,world)
    return active

def rgb(out):
    return out[0,:,:260].permute(1,2,3,0).mul(255).round().byte().contiguous().numpy()

@torch.inference_mode()
def serve(worker,request,case,ordinal):
    req=Path(request); rank=dist.get_rank(); active=get_active(ordinal)
    start=time.monotonic_ns()
    cap,z=input_latent(req,case)
    loaded=time.monotonic_ns()
    torch.cuda.reset_peak_memory_stats()
    with exact_layout(worker) as (vae,layout,previous):
        output,receipt=decode(vae,z,active)
        receipt.update(layout=layout,restore_layout=previous,checkpoint_dtype="float32",autocast="float16",compile=False,
                       spatial_tiles_per_chunk=[len(vae._split_tiles(int(s),256,getattr(vae,f"tile_sample_min_overlap_{axis}"))[0]) for s,axis in [(672,"height"),(384,"width")]],
                       decoder_class=type(vae.decoder).__name__,source="worker.pipeline.modules['vae']._lazy_module")
    if rank==0:
        converted=time.monotonic_ns()
        frames=rgb(output)
        publish(req,frames)
        handed=time.monotonic_ns()
        record={"case":case,"seed":cap["seed"],"capture_sha256":cap["native_normalized_sha256"],
                "bridge_payload_sha256":cap["payload_sha256"],"frames":260,"size":[384,672],"fps":24,
                "source_rgb_sha256":hashlib.sha256(frames).hexdigest(),"active_ranks":active,
                "transport":"single-use POSIX shared memory; consumer unlinks immediately",
                "shared_rgb_bytes":frames.nbytes,"tile_settings":layout,
                "input_seconds":(loaded-start)/1e9,"load_and_bind_seconds":(receipt["start_ns"]-loaded)/1e9,
                "vae_decode_seconds":receipt["decode_gather_join_s"],"quantize_and_publish_s":(handed-converted)/1e9,
                "source_file":parallel.__file__,"source_sha256":hashlib.sha256(Path(parallel.__file__).read_bytes()).hexdigest()}
        from bus import write
        write(req/"native-vae.json",record)
    from bus import write
    write(req/f"native-vae-rank{rank}.json",receipt)
    dist.barrier()
    return receipt

@torch.inference_mode()
def audit(worker,request,case):
    req=Path(request);rank=dist.get_rank()
    cap,z=input_latent(req,case)
    with exact_layout(worker) as (vae,_,__):
        serial,_=decode(vae,z,1)
        parallel_output,_=decode(vae,z,dist.get_world_size())
        if rank==0:
            maximum=0.;total_error=0.;different=0
            for t in range(0,serial.shape[2],8):
                delta=(serial[:,:,t:t+8]-parallel_output[:,:,t:t+8]).abs()
                maximum=max(maximum,float(delta.max()));total_error+=float(delta.sum(dtype=torch.float64));different+=int(delta.count_nonzero())
            serial_rgb=rgb(serial);parallel_rgb=rgb(parallel_output)
            import numpy as np
            return {"case":case,"model_capture_sha256":cap["native_normalized_sha256"],"compared_fp32_values":serial.numel(),
                    "max_abs_fp32":maximum,"mean_abs_fp32":total_error/serial.numel(),"nonidentical_fp32":different,
                    "serial_fp32_sha256":hashlib.sha256(serial.numpy()).hexdigest(),"parallel_fp32_sha256":hashlib.sha256(parallel_output.numpy()).hexdigest(),
                    "max_abs_rgb_u8":int(np.max(np.abs(serial_rgb.astype(np.int16)-parallel_rgb.astype(np.int16)))),
                    "nonidentical_rgb_u8":int(np.count_nonzero(serial_rgb!=parallel_rgb)),
                    "serial_rgb_sha256":hashlib.sha256(serial_rgb).hexdigest(),"parallel_rgb_sha256":hashlib.sha256(parallel_rgb).hexdigest()}
    return {}
