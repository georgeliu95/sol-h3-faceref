# Third-Party Notices and Model Terms

This repository does not redistribute model weights, ONNX binaries, or upstream
runtime installations. Exact source revisions and SHA-256 digests are pinned in
`configs/dependencies.json`, `configs/checkpoints.json`, and
`scripts/download_tracker_models.sh`.

| Component | Source & License / Terms |
| --- | --- |
| FastVideo & `fastvideo-kernel` | [hao-ai-lab/FastVideo](https://github.com/hao-ai-lab/FastVideo/tree/3d8ac9d14bd697a89ede8f170cbfbca012a9edcc) — Apache-2.0 |
| ComfyUI | [Comfy-Org/ComfyUI v0.30.0](https://github.com/Comfy-Org/ComfyUI/tree/b1693ecba9f5b65f8c80ab36b195ab963ec92413) — GPL-3.0 (cloned externally; not copied into this repo) |
| LTX-2 source | [Lightricks/LTX-2](https://github.com/Lightricks/LTX-2/blob/d151147788a9284cca791edc6ce898007e727fe6/LICENSE.md) — LTX Community License |
| MiniMax-H3, NVFP4 Qwen, FastH3 VSA LoRA | MiniMax-H3 Community License Agreement (see respective Hugging Face model cards) |
| LTX-2.5 weights | [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5/tree/5e6e71018ee1756ed329b697a7b4aedc934dfce9) — gated access, LTX-2.x Community License Agreement |
| H3-to-LTX Latent Adapter | [Efficient-Large-Model/H3-to-LTX-Latent-Adapter](https://huggingface.co/Efficient-Large-Model/H3-to-LTX-Latent-Adapter/tree/cfcd8a7cc36c135142287584728f7fe362df0867) |
| H3 3D Latent Upscaler | [LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler/tree/d7c01b9011f2e8439493f6c02c29995a27df276f) and [checkpoint](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/tree/13ccf95d85d120bdbc92c05b1247a6e147bf54bf) (no explicit license declared at pinned revision) |
| OpenCV Zoo YuNet & SFace | [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo) (`face_detection_yunet_2023mar.onnx`, MIT; `face_recognition_sface_2021dec.onnx`, Apache-2.0) |

`patches/fastvideo-spark-loader.patch` modifies three Apache-2.0 FastVideo loader
files to support resident constructor-merged LoRA loading.

`runtime_base/runtime/qwen_ops/media.py` contains adapted CPU geometry and
keyframe helpers derived from Apache-2.0 FastVideo; the pinned license text is
included in `licenses/FastVideo.txt`.

`runtime_base/techniques/sparse_backends/sol_attn/THIRD_PARTY_NOTICES.md` records
notices for the vendored Sol-Attn / FlashAttention components.
