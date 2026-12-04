#!/usr/bin/env bash
# Clone pinned open-source upstream repositories and apply the FastVideo Spark loader patch.
set -euo pipefail

repo_root=$(cd "$(dirname "$0")/.." && pwd)
upstream="${1:-$repo_root/upstream}"
mkdir -p "$upstream"

clone_pinned() {
    local name="$1" url="$2" rev="$3"
    local dir="$upstream/$name"
    if [[ ! -d "$dir/.git" ]]; then
        git clone "$url" "$dir"
    fi
    git -C "$dir" fetch --depth 1 origin "$rev" || git -C "$dir" fetch origin
    git -C "$dir" checkout --detach "$rev"
}

clone_pinned "fastvideo"    "https://github.com/hao-ai-lab/FastVideo.git"                           "3d8ac9d14bd697a89ede8f170cbfbca012a9edcc"
clone_pinned "ltx2"         "https://github.com/Lightricks/LTX-2.git"                               "d151147788a9284cca791edc6ce898007e727fe6"
clone_pinned "ComfyUI"      "https://github.com/Comfy-Org/ComfyUI.git"                              "b1693ecba9f5b65f8c80ab36b195ab963ec92413"
clone_pinned "h3-upscaler"  "https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler.git"  "d7c01b9011f2e8439493f6c02c29995a27df276f"

patch_file="$repo_root/patches/fastvideo-spark-loader.patch"
if git -C "$upstream/fastvideo" apply --check "$patch_file" 2>/dev/null; then
    git -C "$upstream/fastvideo" apply "$patch_file"
    echo "Applied patches/fastvideo-spark-loader.patch to $upstream/fastvideo"
elif git -C "$upstream/fastvideo" apply --reverse --check "$patch_file" 2>/dev/null; then
    echo "FastVideo patch already applied; skipping patch step."
else
    echo "ERROR: patches/fastvideo-spark-loader.patch failed to apply cleanly to $upstream/fastvideo." >&2
    exit 1
fi

echo "Upstream repositories ready in $upstream"
echo "Next: install Python packages (fastvideo-kernel, ltx-core/pipelines/kernels, opencv-python-headless==4.12.0.88) per README.md."
