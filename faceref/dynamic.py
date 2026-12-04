"""Feed native H3 frames into the face tracker and LTX video VAE in a single resident worker."""
import sys, os, time, json, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from functools import cache
import numpy as np

tracker_dir=Path(os.environ.get("TRACKER_DIR",Path(__file__).resolve().parents[1]/"tracker"))
tracker_runtime=tracker_dir/"runtime"
if tracker_runtime.is_dir():
    sys.path.insert(0,str(tracker_runtime))
    import cv2
    sys.path.pop(0)
else:
    import cv2
sys.path.append(str(tracker_dir))
import evaluate
import av
import torch
from PIL import Image
from bus import RUN,requests,done,write
from native import decode_native,write_mp4
from resize import fill_planes
from anchor import build_masks,cached_encoder,digest

assert cv2.__version__=="4.12.0"
cv2.ocl.setUseOpenCL(False)
cv2.setNumThreads(1)

@cache
def face_models(png):
    detector=cv2.FaceDetectorYN.create(str(tracker_dir/"models/yunet.onnx"),"",evaluate.SIZE,.60,.30,5000)
    recognizer=cv2.FaceRecognizerSF.create(str(tracker_dir/"models/sface.onnx"),"")
    ref=cv2.imread(png)
    rh,rw=ref.shape[:2]
    h=round(rw*evaluate.H/evaluate.W)
    top=(rh-h)//2
    row,vec=evaluate.measure(ref[top:top+h],detector,recognizer)
    assert row["trusted"]
    return detector,recognizer,vec

def track_faces(source,movie,png):
    start=time.monotonic_ns()
    detector,recognizer,ref=face_models(png)
    records=[]
    if movie is not None:
        reader=cv2.VideoCapture(str(movie))
        assert reader.isOpened()
        def images():
            while True:
                ok,image=reader.read()
                if not ok:return
                yield image
        stream=images()
    else:
        stream=(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR) for rgb in source)
    for i,bgr in enumerate(stream):
        row,vec=evaluate.measure(bgr,detector,recognizer)
        records.append(dict(row,frame=i,ref_cosine=None if vec is None else float(vec @ ref)))
    if movie is not None:reader.release()
    assert len(records)==260
    return {"frames":records,"fps":24,"size":[384,672],"cv2":cv2.__version__,
            "tracker_cache":face_models.cache_info()._asdict()},start,time.monotonic_ns()

def vae_input(source,movie,dtype,workers):
    if movie is not None:
        container=av.open(str(movie))
        frames=(f.to_image().convert("RGB") for f in container.decode(video=0))
    else:
        frames=(Image.fromarray(f) for f in source)
    pixels=torch.empty((1,3,265,1344,768),dtype=dtype,device="cpu")
    # LUT uses exactly the float32 rounding sequence of the original preprocessing.
    values=torch.arange(256,dtype=torch.float32).div(127.5).sub(1.).to(dtype)
    lut=values.view(torch.uint16).numpy()
    dst=pixels.view(torch.uint16).numpy()[0]
    pixel_hash=hashlib.sha256()
    def measured_images():
        for image in frames:
            pixel_hash.update(np.asarray(image).tobytes())
            yield image
    fill_planes(measured_images(),dst[:,:260],lut,workers)
    if movie is not None:container.close()
    pixels[:,:,260:]=pixels[:,:,259:260].expand(-1,-1,5,-1,-1)
    return pixels,pixel_hash.hexdigest()

root=Path(os.environ["SOL_ROOT"])
with ThreadPoolExecutor(max_workers=1) as cpu:
    for i,req,case,index in requests("dynamic"):
        arm=req.name.rsplit("-",1)[1]
        assert arm in ("mp4","rgb")
        folder=req/"input"/f"case{index}"
        folder.mkdir(parents=True)
        begin=time.monotonic_ns()
        if os.environ.get("H3_VAE_RANKS") in ("1",os.environ.get("SPARK_CP_WORLD","8")):
            from vae_handoff import consume
            frames,pcm,native=consume(req,case["case_id"],arm=="mp4")
        else:
            frames,pcm,native=decode_native(req,folder,case["case_id"])
        decoded=time.monotonic_ns()
        movie=write_mp4(folder,frames,pcm) if arm=="mp4" else None
        transported=time.monotonic_ns()
        track_future=cpu.submit(track_faces,frames,movie,case["first_frame"])
        _,encoder,compat,weights,dtype,device=cached_encoder(root)
        loaded=time.monotonic_ns()
        configured=os.environ.get("FACE_RESIZE_SCHEDULE")
        workers=int(configured.split(",")[i]) if configured else int(os.environ.get("FACE_RESIZE_WORKERS","1"))
        assert 1<=workers<=32
        pixels,pixel_hash=vae_input(frames,movie,dtype,workers)
        qualification=None
        if i==0 and workers>1 and os.environ.get("VERIFY_RESIZE_FIRST")=="1":
            serial,check_hash=vae_input(frames,movie,dtype,1)
            assert pixel_hash==check_hash and torch.equal(pixels,serial)
            count=pixels.numel()*pixels.element_size()
            qualification={"source_rgb_sha256":pixel_hash,"shape":list(pixels.shape),"dtype":str(pixels.dtype),
                           "parallel_workers":workers,"serial_workers":1,"bytes_equal":count,
                           "full_input_sha256":hashlib.sha256(serial.view(torch.uint16).numpy()).hexdigest()}
            del serial
        prepared=time.monotonic_ns()
        tile=compat.TileSizeConfig(frames=compat.DimensionSizeConfig(tile_size=72,overlap=24),
                height=compat.DimensionSizeConfig(tile_size=704,overlap=96),width=compat.DimensionSizeConfig(tile_size=768,overlap=64))
        with torch.inference_mode():
            latent=encoder.tiled_encode(pixels,tile).cpu().contiguous()
        encoded=time.monotonic_ns()
        del pixels,frames
        assert latent.shape==(1,128,34,42,24) and torch.isfinite(latent).all()
        track,track_start,track_end=track_future.result()
        core,halo,slots=build_masks(track)
        target=req/"anchor"/f"case{index}"
        target.mkdir(parents=True)
        track.update(transport=arm,latent_source_pixel_sha256=pixel_hash)
        write(folder/"track.json",track)
        torch.save(dict(latent=latent,core=core,halo=halo),target/"h3-tracked.pt")
        record={"case_id":case["case_id"],"seed":case["seed"],"transport":arm,
                "h3_bridge_payload_sha256":native["bridge_payload_sha256"],
                "source_native_latent_sha256":native["capture_sha256"],
                "ltx_latent_sha256":hashlib.sha256(latent.view(torch.uint8).numpy()).hexdigest(),
                "ltx_vae_input_native_size_rgb_sha256":pixel_hash,"native_raw_rgb_sha256":native["source_rgb_sha256"],
                "core_sha256":hashlib.sha256(core.numpy()).hexdigest(),"halo_sha256":hashlib.sha256(halo.numpy()).hexdigest(),
                "core_tokens":int(core.sum()),"halo_tokens":int(halo.sum()),"slots":slots,"native_decode":native,
                "trusted_frames":sum(f["trusted"] for f in track["frames"]),
                "intermediate_mp4_bytes":movie.stat().st_size if movie else 0,
                "intermediate_mp4_sha256":digest(movie) if movie else None,"torch_version":str(torch.__version__),"resize_workers":workers,"resize_qualification":qualification,
                "cv2_version":cv2.__version__,"numpy_version":np.__version__,
                "track_model_sha256":{key:digest(tracker_dir/"models"/f"{key}.onnx") for key in ("yunet","sface")} if i==0 else "same resident models",
                "ticks":{"start":begin,"native_frames":decoded,"transport_ready":transported,"encoder_loaded":loaded,
                         "pixels_ready":prepared,"encoded":encoded,"track_start":track_start,"track_end":track_end}}
        assert arm!="rgb" or native["source_rgb_sha256"]==pixel_hash
        record["ticks"]["bundle_saved"]=time.monotonic_ns()
        write(target/"anchor.json",record)
        done("dynamic",i,transport=arm,trusted_frames=record["trusted_frames"],ticks=record["ticks"],
             intermediate_mp4_bytes=record["intermediate_mp4_bytes"])
