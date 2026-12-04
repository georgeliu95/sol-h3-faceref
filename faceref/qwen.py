import os,time
from pathlib import Path
from bus import requests,done
from runtime.qwen import Session

root=Path(os.environ["SOL_ROOT"]); start=time.monotonic_ns()
def _pick(env_key, *candidates):
    if os.environ.get(env_key):
        return os.environ[env_key]
    for path in candidates:
        if path.exists():
            return str(path)
    return str(candidates[0])
qwen_ckpt=_pick("QWEN_CHECKPOINT",root/"assets/Comfy-MiniMax-H3/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",root/"assets/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
comfy_root=_pick("COMFY_ROOT",root/"upstream/ComfyUI",root/"assets/ComfyUI")
s=Session({"qwen_checkpoint":qwen_ckpt,"comfy_root":comfy_root},str(Path(os.environ["E2E_RUN"])/"qwen-worker"),{"stage1":{"task":"fl2va","height":672,"width":384,"frames":260}})
from qwen_cache import install
cache=install(s)
ready=time.monotonic_ns()
try:
    for i,req,case,_ in requests("qwen"):
        r=s.run(case,req/"condition")
        done("qwen",i,construct_started_ns=start,ready_ns=ready,internal_request_wall_s=r["request_wall_s"],shape=r["shape"],model_load_count=r["model_load_count"],cache=dict(cache))
finally: s.close()
