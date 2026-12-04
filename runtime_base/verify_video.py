"""Decode completed Sol-H3 media, check timing, and sample frames for the report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

from runtime.config import read_cases
from runtime.latent_transfer import sha256


def verify(directory: Path, case: dict[str, object]) -> None:
    manifest = json.loads((directory / "stage2_result.json").read_text())
    path = directory / "refined_768x1344_260f.mp4"
    if not (manifest["status"] == "PASS" and manifest["request_id"] == case["case_id"]
            and manifest["capture"]["prompt"] == case["prompt"]
            and manifest["capture"]["seed"] == case["seed"]
            and manifest["output_sha256"] == sha256(path)):
        raise ValueError("media does not match its request and stage manifest")
    selected = {0,24,48,72,96,120,144,168,192,216,240,259}
    grid = Image.new("RGB",(6*144,2*272),"white")
    draw = ImageDraw.Draw(grid)
    timestamps: list[float] = []
    variances: list[float] = []
    with av.open(str(path)) as stream:
        video, = stream.streams.video
        codec = video.codec_context.name
        rate = float(video.average_rate)
        if (video.width,video.height,rate) != (768,1344,24):
            raise ValueError("unexpected video dimensions or frame rate")
        for i,frame in enumerate(stream.decode(video)):
            timestamps.append(float(frame.pts*frame.time_base))
            if i in selected:
                thumb=frame.to_image().convert("RGB").resize((144,252), Image.Resampling.LANCZOS)
                j=len(variances)
                x,y=(j%6)*144,(j//6)*272
                grid.paste(thumb,(x,y))
                draw.text((x+4,y+253), f"{timestamps[-1]:.2f} s", fill="black")
                variances.append(float(np.asarray(thumb).std()))
    if (len(timestamps)!=260 or not np.allclose(np.diff(timestamps),1/24,atol=0.001)
            or len(variances)!=len(selected)):
        raise ValueError("video frame count or timestamps differ from the 260-frame request")
    with av.open(str(path)) as stream:
        audio, = stream.streams.audio
        sampling_rate=audio.codec_context.sample_rate
        audio_seconds=sum(frame.samples for frame in stream.decode(audio))/sampling_rate
        if abs(audio_seconds-len(timestamps)/rate)>0.1:
            raise ValueError("audio and video durations differ by over 100 ms")
    grid.save(directory/"preview.jpg",quality=91)
    details={"case_id":case["case_id"],"verified":True,"sha256":manifest["output_sha256"],
             "width":768,"height":1344,"fps":rate,"decoded_frames":len(timestamps),
             "video_seconds":len(timestamps)/rate,"audio_seconds":audio_seconds,
             "audio_sample_rate":sampling_rate,"video_codec":codec,
             "preview_frame_rgb_std":variances}
    (directory/"media-verification.json").write_text(json.dumps(details,indent=2)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("index",type=int,choices=range(4))
    args=parser.parse_args()
    case=read_cases("inputs/cases.jsonl")[args.index]
    verify(Path("out/ltx-rank0")/case["case_id"],case)
    print(f"MEDIA PASS {case['case_id']}",flush=True)
