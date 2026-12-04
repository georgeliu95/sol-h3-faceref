"""Single fixed-reference H3 cache. Noise augmentation is freshly drawn for every clip."""
import hashlib
import torch
from fastvideo.pipelines.basic.minimax_h3.stages import minimax_h3_input_preparation as inp
from fastvideo.pipelines.basic.minimax_h3.stages import minimax_h3_latent_preparation as lat

def stats(worker):
    return dict(worker._fixed_image_stats)

def install(worker):
    counters = {"requests":0,"prepare_misses":0,"keyframe_vae_encodes":0,"keyframe_noise_draws":0}
    worker._fixed_image_stats = counters
    prepare = inp.MiniMaxH3InputPreparationStage
    original = prepare._prepare_fl2va
    geom = ("height","width","num_frames","height_latents","width_latents","raw_latent_shape")
    condition = (inp.MINIMAX_H3_KEYFRAMES_KEY, inp.MINIMAX_H3_KEYFRAME_ANCHORS_KEY)
    prepared = {}
    rows = {}

    def prepare_frames(self, batch):
        # The controller pins the content hash and both image roles before every H3 request.
        key = (str(batch.image_path),batch.height,batch.width,batch.num_frames)
        if not prepared:
            original(self,batch)
            prepared[key] = ([getattr(batch,k) for k in geom], [batch.extra[k] for k in condition],batch.pil_image)
            counters["prepare_misses"] += 1
        else:
            geometry, items, batch.pil_image = prepared[key]
            for field,value in zip(geom,geometry): setattr(batch,field,value)
            batch.extra.update(zip(condition,items))
        counters["requests"] += 1

    def encode_frames(self,batch,fastvideo_args,device):
        images = batch.extra[inp.MINIMAX_H3_KEYFRAMES_KEY]
        patch = lat.h3_dit_patch_size(fastvideo_args)
        if not rows:
            vae_device = lat.get_local_torch_device()
            self.vae.to(vae_device)
            try:
                for image in images:
                    row=lat.patchify_video_latents(self._encode_keyframe_latents(image,vae_device),patch)
                    rows[id(image)]=row.to(device)
                    counters["keyframe_vae_encodes"] += 1
            finally:
                if fastvideo_args.vae_cpu_offload: self.vae.to("cpu")
            counters["prepared_pixel_sha256"]=[hashlib.sha256(x.tobytes()).hexdigest() for x in images]
            counters["clean_row_sha256"]=[hashlib.sha256(rows[id(x)].contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest() for x in images]
        _,_,h,w = lat._video_geometry(batch)
        noise = lat.keyframe_condition_noise(((1,h,w),)*len(images),patch,lat._video_latent_channels(fastvideo_args),
                                             generator=batch.generator,device=device)
        counters["keyframe_noise_draws"] += 1
        return self.scheduler.scale_noise(torch.cat([rows[id(x)] for x in images]),lat.MINIMAX_H3_KEYFRAME_NOISE_AUG,noise),None

    prepare._prepare_fl2va=prepare_frames
    lat.MiniMaxH3LatentPreparationStage._encode_fl2va_conditions=encode_frames
    return True
