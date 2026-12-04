"""Measure a fresh native video using the study's pinned, single-thread CPU evaluator."""
import sys
from pathlib import Path
import cv2
import numpy as np
import evaluate

video, reference = (Path(x).resolve(strict=True) for x in sys.argv[1:3])
dest = Path(sys.argv[3]).resolve(strict=False)
dest.mkdir(parents=True, exist_ok=True)
assert (cv2.__version__,np.__version__)==('4.12.0','2.2.6')
cv2.ocl.setUseOpenCL(False)
evaluate.OUT=dest.parent
evaluate.REF=reference
evaluate.main(dest.name,video)
