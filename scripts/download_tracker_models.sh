#!/usr/bin/env bash
# Download official OpenCV Zoo YuNet and SFace ONNX weights and verify SHA-256 checksums.
set -euo pipefail

repo_root=$(cd "$(dirname "$0")/.." && pwd)
dest="${1:-$repo_root/tracker/models}"
mkdir -p "$dest"

YUNET_URL="https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
YUNET_SHA="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"

SFACE_URL="https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
SFACE_SHA="0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"

fetch() {
    local url="$1" target="$2" expected="$3"
    if [[ -f "$target" ]]; then
        echo "$expected  $target" | sha256sum -c - && return 0
        echo "Existing $target checksum mismatch; re-downloading..." >&2
    fi
    curl -fsSL "$url" -o "$target.tmp"
    echo "$expected  $target.tmp" | sha256sum -c -
    mv "$target.tmp" "$target"
}

fetch "$YUNET_URL" "$dest/yunet.onnx" "$YUNET_SHA"
fetch "$SFACE_URL" "$dest/sface.onnx" "$SFACE_SHA"
echo "Tracker ONNX weights ready in $dest"
