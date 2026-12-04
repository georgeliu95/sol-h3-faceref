"""CPU YuNet + SFace, with one common working raster for all arms. Run from repo root."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path("outputs/face-eval")
SIZE = (384, 672)
W, H = SIZE
REF = Path("inputs/demo-girl.png")


def hash_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def measure(
    image: np.ndarray, detect: cv2.FaceDetectorYN, recognize: cv2.FaceRecognizerSF
) -> tuple[dict, np.ndarray | None]:
    h, w = image.shape[:2]
    bgr = cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)
    _, boxes = detect.detect(bgr)
    if boxes is None:
        return {
            "n_detections": 0,
            "xyxy": None,
            "xyxy_normalized": None,
            "landmarks": None,
            "trusted": False,
            "quality": "no_detection",
        }, None
    face = max(boxes, key=lambda row: row[14])
    x, y, dx, dy = face[:4].astype(float)
    points = face[4:14].reshape(5, 2).astype(float)
    right, left, nose = points[:3]
    eye_vector = left - right
    eye_dist = float(np.linalg.norm(eye_vector))
    ratio = float((nose - (left + right) / 2) @ eye_vector / max(1.0, eye_dist**2))
    roll = float(np.degrees(np.arctan2(eye_vector[1], eye_vector[0])))
    score = float(face[14])
    box = np.array([x, y, x + dx, y + dy])
    inside = bool(np.all(box[:2] >= 0) and np.all(box[2:] <= SIZE))
    reliable = (
        len(boxes) == 1
        and score >= 0.85
        and inside
        and eye_dist >= 12
        and abs(roll) <= 35
        and abs(ratio) <= 0.65
    )
    pose = "frontal" if abs(ratio) <= 0.25 and abs(roll) <= 20 else "oblique"
    aligned = recognize.alignCrop(bgr, face)
    gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    yy, xx = np.ogrid[:112, :112]
    oval = ((xx - 56) / 28) ** 2 + ((yy - 65) / 37) ** 2 <= 1
    laplacian_variance = float(cv2.Laplacian(gray, cv2.CV_32F)[oval].var())
    vec = recognize.feature(aligned).ravel().astype(float)
    vec /= np.linalg.norm(vec)
    normalized = box / [W, H, W, H]
    scale = np.array([w / W, h / H])
    rawbox = normalized * [w, h, w, h]
    return {
        "n_detections": len(boxes),
        "xyxy": rawbox.tolist(),
        "xyxy_normalized": normalized.tolist(),
        "landmarks": (points * scale).tolist(),
        "laplacian_variance": laplacian_variance,
        "score": score,
        "working_eye_px": eye_dist,
        "roll_deg": roll,
        "nose_offset_interocular": ratio,
        "inside_frame": inside,
        "pose": pose,
        "trusted": reliable,
        "quality": pose if reliable else "low_quality",
    }, vec


def main(label: str, path: Path) -> None:
    cv2.setNumThreads(1)
    detector = cv2.FaceDetectorYN.create(
        str(HERE / "models/yunet.onnx"), "", SIZE, 0.60, 0.3, 5000
    )
    model = cv2.FaceRecognizerSF.create(str(HERE / "models/sface.onnx"), "")
    ref = cv2.imread(str(REF))
    rh, rw = ref.shape[:2]
    # Same center-fill crop as the generation geometry, then measure at the common raster.
    crop_h = round(rw * H / W)
    top = (rh - crop_h) // 2
    ref_row, ref_vec = measure(ref[top : top + crop_h], detector, model)
    assert ref_row["trusted"] and ref_vec is not None
    record = {
        "label": label,
        "video": str(path),
        "video_sha256": hash_file(path),
        "opencv": cv2.__version__,
        "reference": str(REF),
        "reference_sha256": hash_file(REF),
        "ref_crop_xyxy": [0, top, rw, top + crop_h],
        "ref_in_crop": ref_row,
        "models": {
            k: hash_file(HERE / "models" / f"{k}.onnx") for k in ("yunet", "sface")
        },
        "working_size": SIZE,
        "keypoint_order": [
            "right_eye",
            "left_eye",
            "nose",
            "right_mouth",
            "left_mouth",
        ],
        "frames": [],
    }
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened(), path
    record["size"] = [
        round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    ]
    record["fps"] = cap.get(cv2.CAP_PROP_FPS)
    features = []
    while True:
        ok, image = cap.read()
        if not ok:
            break
        row, vec = measure(image, detector, model)
        row["frame"] = len(features)
        row["ref_cosine"] = None if vec is None else float(vec @ ref_vec)
        record["frames"].append(row)
        features.append(np.full(ref_vec.shape, np.nan) if vec is None else vec)
    cap.release()
    assert len(features) == 260 and record["fps"] == 24, (len(features), record["fps"])
    dest = OUT / label
    dest.mkdir(exist_ok=True)
    (dest / "track.json").write_text(
        json.dumps(record, ensure_ascii=False, allow_nan=False)
    )
    np.save(
        dest / "embeddings.npy", np.array(features, dtype="float32"), allow_pickle=False
    )
    print(label, sum(r["trusted"] for r in record["frames"]), len(features), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
