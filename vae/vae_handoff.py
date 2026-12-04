"""Single-use POSIX shared-memory transport from an H3 rank to the tracking worker."""
from __future__ import annotations
import hashlib,json,os
from pathlib import Path

def shm_name(request:Path)->Path:
    key=hashlib.sha256(os.fsencode(request.resolve())).hexdigest()
    shm_root=Path(os.environ.get("SOL_SHM_DIR","/dev/shm"))
    if not shm_root.is_absolute():
        raise ValueError(f"SOL_SHM_DIR must be an absolute path, got {shm_root}")
    return shm_root/f"sol-h3-frame-{os.getuid()}-{key}"

def publish(request:Path,frames)->None:
    import numpy as np
    path=shm_name(request)
    path.parent.mkdir(parents=True,exist_ok=True)
    f=path.open("xb")
    try:
        with f:
            os.fchmod(f.fileno(),0o600)
            if hasattr(os,"posix_fallocate"):
                try:
                    os.posix_fallocate(f.fileno(),0,frames.nbytes)
                except OSError as exc:
                    raise OSError(
                        exc.errno,
                        f"Failed to reserve {frames.nbytes} bytes in {path.parent} for RGB handoff "
                        f"({exc.strerror}). Increase /dev/shm (e.g. --shm-size=1g) or set SOL_SHM_DIR.",
                    ) from exc
            else:
                f.truncate(frames.nbytes)
        memory=np.memmap(path,mode="r+",dtype=np.uint8,shape=frames.shape)
        memory[:]=frames
        del memory
    except BaseException:
        path.unlink(missing_ok=True)
        raise

def consume(request:Path,case:str,with_audio:bool):
    import numpy as np
    meta=json.loads((request/"native-vae.json").read_text())
    assert meta["case"]==case
    path=shm_name(request)
    assert path.stat().st_size==260*672*384*3
    frames=np.memmap(path,mode="r",dtype=np.uint8,shape=(260,672,384,3))
    path.unlink()
    audio=None
    if with_audio:
        import torch
        cap=json.loads((request/"out/h3-rank0"/case/"capture.json").read_text())
        audio=torch.load(cap["payload_path"],weights_only=True,map_location="cpu")["audio"][0].T.contiguous().numpy().astype("<f4")
    return frames,audio,meta
