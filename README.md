# Sol-H3-FaceRef

Training-free face identity preservation and multi-GPU SP inference stack built on **Sol-H3** ([MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) + [FastH3 4-step VSA DataFree LoRA](https://huggingface.co/FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA) with native FL2VA conditioning + [LTX-2.5 22B](https://huggingface.co/Lightricks/LTX-2.5) joint audio-video refiner), generating **768 × 1344, 260-frame, 24 FPS** portrait videos with synchronized 32 kHz stereo audio from a single reference PNG (`inputs/demo-girl.png`) and action prompt.

## Overview

In the base Sol-H3 pipeline, Stage 2 (LTX-2.5 3-step refiner) runs purely latent-to-latent over upscaled H3 latents without RGB endpoint or face conditioning. **Sol-H3-FaceRef** injects three training-free conditioning signals into Stage 2 using native `ltx_core` conditioning primitives, plus a resident multi-stage serving layout for low per-clip latency:

1. **First/Last-Frame Anchoring (`VideoConditionByLatentIndex`)**
   - Encodes the fixed reference PNG once via the LTX-2.5 Video VAE to `(1, 128, 1, 42, 24)` and pins latent time slots `0` and `33` (`strength = 1.0`, `denoise_mask = 0`).
2. **Per-Frame Tracked Face Preservation (`VideoConditionByMask`)**
   - Decodes the same-request native H3 video latent across all 8 GPUs using the already-resident H3 VAE (`vae/vae_stage.py`, bit-exact with serial decoding) and hands off 260 RGB frames (`384 × 672`) via single-use POSIX shared memory (`/dev/shm`, `vae/vae_handoff.py`).
   - Runs two concurrent branches in `faceref/dynamic.py`:
     - **CPU Face Tracker (`tracker/evaluate.py`)**: OpenCV YuNet + SFace with quality/pose gating (single detection, score ≥ 0.85, inside frame, eye distance ≥ 12 px, `|roll| ≤ 35°`, nose offset ≤ 0.65) builds elliptical spatiotemporal masks over the `34 × 42 × 24` latent grid (`faceref/anchor.py`): inner `core` (`r ≤ 1.0`, `strength = 0.40`, `denoise_mask = 0.60`) and outer `halo` (`1.0 < r ≤ 1.30`, `strength = 0.20`, `denoise_mask = 0.80`), excluding slots `0` and `33`.
     - **GPU LTX Video VAE Encoder (`faceref/resize.py` + `faceref/dynamic.py`)**: 8-thread PIL BICUBIC + precomputed BF16 LUT resize to `768 × 1344` (padded from 260 to 265 frames) followed by tiled LTX Video VAE encoding into `(1, 128, 34, 42, 24)`.
3. **Global Face Reference Tokens (`VideoConditionByReferenceLatent`)**
   - Crops an `8 × 8` (64-token) face ROI from the reference PNG latent (`ref[:, :, :, 7:15, 8:16]`, pixel bounds `[256, 224, 512, 480]`) and appends it to the video sequence (`34272 → 34336` tokens, divisible by 8 for SP8: `4292` tokens/rank) with translated spatial coordinates and `strength = 0.35` (`denoise_mask ≈ 0.65`).
   - Uses an independent fixed RNG for the 64 auxiliary tokens so the target video/audio noise stream is unchanged; LTX `clear_conditioning` strips the 64 tokens before VAE decoding.

A **PNG-only ablation mode** (`--mode png-only`, `faceref/ltx_png_only.py`) keeps (1) and (3) while skipping H3 VAE decoding, face tracking, and LTX Video VAE encoding.

## Pipeline Layout

```
qwen (GPU 7) ─▶ h3 (8×GPU SP8) ─▶ fixed_reference (GPU 2) ─▶ h3_vae (8×GPU, resident H3 VAE)
                                                                      │ /dev/shm RGB
                                                                      ▼
                                                    dynamic (GPU 2 LTX VAE || CPU YuNet/SFace)
                                                                      │ h3-tracked.pt
                                                                      ▼
                                                              ltx (8×GPU SP8 + mux)
```

Fixed-reference caches (`qwen_cache.py`, `h3_cache.py`, `fixed_reference.py`, `fixed_tools.py`) cache prompt-independent image preprocessing, Qwen vision features, H3 clean keyframe latents (fresh keyframe noise augmentation is still drawn per clip), and LTX reference patchified tokens across requests in a serving session.

## Repository Structure

```
.
├── run.sh                       # Main CLI entry point
├── faceref/                     # Resident worker orchestrator & FaceRef conditioning pipeline
│   ├── generate.sh              # Environment setup and launcher (--mode faceref | png-only)
│   ├── entry.py                 # Single-host serial multi-worker controller
│   ├── bus.py                   # Atomic file-bus IPC
│   ├── qwen.py / qwen_cache.py  # Resident NVFP4 Qwen3-VL worker + vision cache
│   ├── h3.py / h3_cache.py      # 8-GPU SP8 MiniMax-H3 worker + keyframe latent cache
│   ├── fixed_reference.py       # One-time reference PNG latent materialization
│   ├── reference.py             # LTX image VAE reference encoder
│   ├── fixed_tools.py           # Memoized patchifier for static reference & 64-token face ROI
│   ├── dynamic.py               # Concurrent CPU face tracking + GPU LTX video VAE encode
│   ├── anchor.py                # 34×42×24 spatiotemporal elliptical core/halo mask builder
│   ├── native.py                # Fallback standalone H3 VAE decoder & optional MP4 writer
│   ├── resize.py                # 8-thread bit-identical PIL BICUBIC + BF16 LUT resize
│   ├── ltx.py                   # 8-GPU SP8 LTX Stage 2 refiner (full FaceRef)
│   └── ltx_png_only.py          # 8-GPU SP8 LTX Stage 2 refiner (PNG-only ablation)
├── vae/                         # 8-rank parallel H3 VAE decoding & POSIX shm handoff
│   ├── vae_stage.py             # Reuses resident H3 VAE with 8-rank chunk gather
│   ├── vae_handoff.py           # Single-use /dev/shm RGB handoff
│   ├── qualify.py               # 1-rank vs 8-rank FP32/uint8 parity test
│   └── memory_monitor.py        # Optional NVML GPU memory sampler
├── tracker/                     # CPU YuNet + SFace face tracker
│   ├── evaluate.py              # Face detection, alignment, pose/quality gating, SFace features
│   └── track.py                 # Standalone video tracking CLI
├── runtime_base/                # Self-contained Sol-H3 8×GPU SP8 runtime
│   ├── runtime/                 # Stage 1 (H3), Stage 2 (LTX), Qwen, offline prompt cache builder
│   ├── refiner/                 # Official-compat LTX refiner & Sol-Attn wrapper
│   ├── techniques/              # Sol-Attn Triton / Cutlass sparse attention backends
│   ├── ulysses_head_pipeline/   # SP8 head-group all-to-all collective pipeline
│   ├── spark_profile/           # Lightweight CUDA-event / NVTX span observer
│   ├── cp2_executor.py          # SPMD torchrun executor for FastVideo
│   ├── resident_weights.py      # Rank-0 weight broadcast helper
│   └── verify_video.py          # Post-mux frame/audio/checksum verifier
├── inputs/
│   ├── demo-girl.png            # Demo first/last reference portrait
│   └── cases.jsonl              # 4 demo FL2VA action prompts (demo_case_1..4)
├── configs/                     # Pinned checkpoint & upstream dependency manifests
├── patches/                     # FastVideo Spark loader patch
└── scripts/                     # Setup & download helpers
```

## Quick Start (1 / 2 / 4 / 8 × GPU Node)

`SPARK_CP_WORLD` and `H3_VAE_RANKS` automatically follow the GPU count in `CUDA_VISIBLE_DEVICES` (`1`, `2`, `4`, or `8` GPUs; default `0,1,2,3,4,5,6,7`). On 141 GB H20-3e / H200 GPUs all resident workers fit comfortably per card.

### 1. Clone Pinned Upstreams & Install Python Dependencies

**Requirements**: **Python 3.12+** (required by PEP 695 syntax in `runtime_base/runtime/profiling.py`), CUDA with PyTorch + Triton, and at least **512 MiB** of `/dev/shm` (e.g., Docker `--shm-size=1g`, or override `SOL_SHM_DIR`) for the ~201 MiB RGB shared-memory handoff.

```bash
bash scripts/setup_upstreams.sh
```

Install the Python dependencies into your Python 3.12+ environment (PyTorch + Triton + `safetensors`, `av`, `imageio-ffmpeg`, `openimageio`, `pillow`, `numpy`, `nvtx`, `cloudpickle`, `einops`, `pydantic`, `diffusers`, `huggingface-hub`, `comfy-kitchen`, `comfy-aimdo`, plus **FlashAttention 2 (`flash-attn`)** for Stage 1 H3 — `generate.sh` sets `FASTVIDEO_FA4=0` and `SOL_ATTN_BACKEND=triton` by default so Hopper nodes use FA2 + Triton cleanly):

```bash
pip install -e upstream/fastvideo
pip install -e upstream/fastvideo/fastvideo-kernel
pip install -e upstream/ltx2/packages/ltx-core \
            -e upstream/ltx2/packages/ltx-pipelines \
            -e upstream/ltx2/packages/ltx-kernels
pip install flash-attn --no-build-isolation
pip install opencv-python-headless==4.12.0.88
```

### 2. Download Checkpoints & Tracker ONNX Models

Accept the gated LTX-2.5 license on Hugging Face and log in with `hf auth login`, then run:

```bash
# Download MiniMax-H3 (FL2VA), FastH3 VSA LoRA, NVFP4 Qwen3-VL, H3 upscaler,
# H3-to-LTX adapter, and LTX-2.5 checkpoints into ./assets/
python scripts/download_checkpoints.py --task fl2va --output-dir assets --include-offline

# Download OpenCV Zoo YuNet & SFace weights into ./tracker/models/ (SHA-256 verified)
bash scripts/download_tracker_models.sh
```

### 3. Build the Offline Generic Refinement Prompt Cache (Once)

Stage 2 uses a single constant generic refinement prompt (`"4K, refined, high quality, cinematic detail, clean textures, natural motion."`) pre-encoded once with INT8 Gemma + INT8 dev connector so Gemma does not need to stay resident during inference:

```bash
mkdir -p assets/offline
# Create a paths manifest pointing to your downloaded offline_gemma, offline_connector,
# and upstream/ltx2, then run:
PYTHONPATH="runtime_base:upstream/ltx2/packages/ltx-core/src:upstream/ltx2/packages/ltx-pipelines/src" \
  python -m runtime.cache_builder --paths /path/to/offline-paths.json --output assets/offline/fixed-prompt.pt
```

### 4. Run the Demo

Run one or more cases from `inputs/cases.jsonl` (1-based indices `1`–`4`). Workers stay resident across all cases passed in one invocation (the first request is cold; subsequent requests reuse resident models and fixed-reference caches):

```bash
# Full Sol-H3-FaceRef (8-rank H3 VAE + /dev/shm RGB + 8-thread resize + YuNet/SFace tracking)
bash run.sh 2 1 3 4

# PNG-only ablation (skips H3 VAE decode, face tracking, and LTX video VAE encode)
bash run.sh --mode png-only 2 1 3 4

# Optional: compare against intermediate MP4 transport or 1-rank H3 VAE
H3_VAE_RANKS=1 bash run.sh --transport mp4 2
```

Outputs are written under `outputs/<run-name>/`:
- `<idx>-<cold|warm>-case<N>-<rgb|mp4>/final/refined_768x1344_260f.mp4` — final muxed video + audio
- `<idx>-<cold|warm>-case<N>-<rgb|mp4>/final/preview.jpg` — 12-frame contact sheet
- `<idx>-<cold|warm>-case<N>-<rgb|mp4>/e2e.json` & `final/stage2_result.json` — timing and conditioning receipts

## Face Identity Experiments

Detailed stage-by-stage error attribution, 11-arm face identity ablation (YuNet+SFace, independent dlib, sharpness/motion trade-offs, and visual face crops), plus frame-transport / parallel-VAE parity results are documented in [`docs/face-identity-experiments.md`](docs/face-identity-experiments.md).

## Reference Performance (8×NVIDIA H20, Resident Warm Requests)

Measured on a single 8×H20 node with resident models across the 4 demo cases (`inputs/demo-girl.png`, 768 × 1344, 260 frames, 24 FPS):

| Mode | Avg Warm E2E | Qwen | H3 Draft | H3 VAE + Shm | Face Track ‖ LTX VAE | LTX Refiner + Mux |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Sol-H3-FaceRef** (8-rank H3 VAE, RGB shm) | **~41.3 s** | ~3.3 s | ~5.9 s | ~3.2 s | ~12.0 s | ~16.9 s |
| **PNG-only ablation** | **~25.8 s** | ~3.3 s | ~5.9 s | — | — | ~16.6 s |

## Known Scope & Constraints

- **Fixed Demo Geometry**: Configured for 260-frame portrait FL2VA (`384 × 672` Stage 1 → `768 × 1344` Stage 2, `34 × 42 × 24` LTX latent grid).
- **Fixed Reference ROI**: The 64-token face ROI crop (`ref[:, :, :, 7:15, 8:16]`) is tailored to `inputs/demo-girl.png`, and the serving caches assert a single reference image per session. To generalize to arbitrary portraits, compute the latent ROI dynamically from YuNet detections on the input image and key caches by `png_sha256`.
- **Single-Request Serial Execution**: `faceref/entry.py` executes one request at a time so single-GPU workers (`qwen` on GPU 7, `fixed_reference`/`dynamic` on GPU 2) cleanly time-share memory with the 8-GPU `h3` and `ltx` workers.

## License & Notices

See `THIRD_PARTY_NOTICES.md` and `licenses/FastVideo.txt` for upstream repository and model license terms.
