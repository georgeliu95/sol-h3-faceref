"""Bit-identical PIL BICUBIC expansion into disjoint preallocated BF16 frame planes."""
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import numpy as np

def fill_planes(images, target, lut, workers):
    count=target.shape[1]
    def frame_worker(index_image):
        index,image=index_image
        rgb=np.asarray(image.resize((target.shape[3],target.shape[2]),Image.Resampling.BICUBIC))
        target[:,index]=np.moveaxis(lut[rgb],-1,0)
        return index
    if workers==1:
        received=list(map(frame_worker,enumerate(images)))
    else:
        if not 1<workers<=32: raise ValueError("FACE_RESIZE_WORKERS must be 1 through 32")
        with ThreadPoolExecutor(max_workers=workers,thread_name_prefix="resize-h3-rgb") as pool:
            received=list(pool.map(frame_worker,enumerate(images)))
    if received!=list(range(count)):raise ValueError("Native frame count changed")
