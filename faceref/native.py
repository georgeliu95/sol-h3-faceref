"""Decode same-request native H3 latents; only the MP4 comparison arm calls write_mp4."""

from __future__ import annotations

import dataclasses
from functools import cache
import hashlib
import json
import subprocess
import time
from pathlib import Path

import imageio_ffmpeg
import torch
from safetensors.torch import load_file
from fastvideo.configs.models.vaes.minimax_h3_video import (
    MiniMaxH3VideoVAEArchConfig,
    MiniMaxH3VideoVAEConfig,
)
from fastvideo.models.vaes.minimax_h3_video import AutoencoderKLMiniMaxH3


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@cache
def cached_vae():
    import os
    vae_dir=Path(os.environ.get("H3_MODEL",Path(os.environ.get("SOL_ROOT","."))/"assets/MiniMax-H3"))/"vae"
    config = json.loads((vae_dir / "config.json").read_text())
    arch_keys = {
        i.name for i in dataclasses.fields(MiniMaxH3VideoVAEArchConfig) if i.init
    }
    arch = MiniMaxH3VideoVAEArchConfig(
        **{k: v for k, v in config.items() if k in arch_keys}
    )
    cfg = MiniMaxH3VideoVAEConfig(arch_config=arch)
    cfg.use_tiling = True
    cfg.tile_sample_min_height = cfg.tile_sample_min_width = 256
    vae = AutoencoderKLMiniMaxH3(cfg).eval()
    index_file = vae_dir / "diffusion_pytorch_model.safetensors.index.json"
    files = sorted(set(json.loads(index_file.read_text())["weight_map"].values()))
    weights = {}
    for file in files:
        weights.update(load_file(str(vae_dir / file)))
    vae.load_state_dict(weights, strict=True, assign=True)
    del weights
    vae.to("cuda:0")
    return vae_dir,config,cfg,vae,index_file,files

@torch.inference_mode()
def decode_native(root: Path, output: Path, case: str):
    output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    receipt = json.loads((root / "out/h3-rank0" / case / "capture.json").read_text())
    native = Path(receipt["native_normalized_path"])
    payload = Path(receipt["payload_path"])
    assert (
        sha(native) == receipt["native_normalized_sha256"]
        and sha(payload) == receipt["payload_sha256"]
    )
    z = torch.load(native, map_location="cpu", weights_only=True)["h3_normalized"]
    handed = torch.load(payload, map_location="cpu", weights_only=True)
    assert (
        z.shape == (1, 24, 77, 42, 24)
        and z.dtype == torch.float32
        and torch.equal(z.bfloat16(), handed["h3_normalized"])
    )
    t_inputs = time.perf_counter()
    vae_dir,config,cfg,vae,index_file,files=cached_vae()
    true_latent = vae.denormalize_latents(z.cuda())
    expected = z.cuda() * torch.tensor(config["latents_std"], device="cuda").view(
        1, 24, 1, 1, 1
    ) + torch.tensor(config["latents_mean"], device="cuda").view(1, 24, 1, 1, 1)
    torch.testing.assert_close(true_latent, expected)
    shape = vae.decoded_pixel_shape(true_latent.shape)
    print(f"Native decode output {shape}", flush=True)
    assert shape[0:2] == (1, 3) and shape[-2:] == (672, 384) and shape[2] >= 260
    torch.cuda.synchronize()
    t_loaded = time.perf_counter()
    out = torch.empty(shape, device="cpu", dtype=torch.float32)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        vae.decode_to_pixels(true_latent, out)
    torch.cuda.synchronize()
    t_decoded = time.perf_counter()
    del vae, true_latent
    torch.cuda.empty_cache()
    assert (
        bool(torch.isfinite(out).all())
        and float(out.min()) >= 0
        and float(out.max()) <= 1
    )
    frames = (
        out[0, :, :260].permute(1, 2, 3, 0).mul(255).round().byte().contiguous().numpy()
    )
    pcm = handed["audio"][0].transpose(0, 1).contiguous().numpy().astype("<f4")
    record={"case":case,"seed":receipt["seed"],"capture_sha256":receipt["native_normalized_sha256"],
            "bridge_payload_sha256":receipt["payload_sha256"],
            "frames":260,"size":[384,672],"fps":24,"source_rgb_sha256":hashlib.sha256(frames).hexdigest(),
            "input_seconds":t_inputs-start,"load_denormalize_seconds":t_loaded-t_inputs,
            "vae_decode_seconds":t_decoded-t_loaded,"frame_quantization_and_validation_seconds":time.perf_counter()-t_decoded}
    return frames,pcm,record

def write_mp4(output:Path, frames, pcm):
    pcm_path = output / "native.raw"

    assert pcm.shape == (346400, 2)
    pcm.tofile(pcm_path)
    movie = output / "native-h3.mp4"
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "384x672",
            "-r",
            "24",
            "-i",
            "pipe:0",
            "-f",
            "f32le",
            "-ar",
            "32000",
            "-ac",
            "2",
            "-i",
            str(pcm_path),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-movflags",
            "+faststart",
            str(movie),
        ],
        input=frames.tobytes(),
        check=True,
    )
    pcm_path.unlink()
    return movie
