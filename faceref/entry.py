"""Exactly one raw request in flight at a time on one physical host."""
from pathlib import Path
import hashlib,json,os,socket,signal,subprocess,sys,time
from runtime.config import read_cases
from bus import RUN,write

root=Path(os.environ["SOL_ROOT"]); code=Path(__file__).resolve().parent
py=os.environ.get("PYTHON_BIN") or (str(root/"venv/bin/python") if (root/"venv/bin/python").is_file() else sys.executable)
dist_cmd=[os.environ["TORCHRUN_BIN"]] if os.environ.get("TORCHRUN_BIN") else [py,"-m","torch.distributed.run"]
visible=[d.strip() for d in os.environ.get("CUDA_VISIBLE_DEVICES","0,1,2,3,4,5,6,7").split(",") if d.strip()]
world=int(os.environ.get("SPARK_CP_WORLD",str(len(visible))))
if world not in (1,2,4,8) or len(visible)!=world:
    raise RuntimeError(f"Expected SPARK_CP_WORLD in (1,2,4,8) matching CUDA_VISIBLE_DEVICES, got world={world}, visible={visible!r}")
mode_name=os.environ.get("FACEREF_MODE","faceref")
assert mode_name in ("faceref","png_only")
processes={}; logs=[]
def launch(stage):
    key="h3" if stage in ("h3_vae","vae_audit") else stage
    if key in processes:return
    assert key in {"qwen","h3","fixed_reference","dynamic","ltx"}
    env=dict(os.environ)
    all_gpus=",".join(visible)
    qwen_gpu=visible[min(7,world-1)]
    aux_gpu=visible[min(2,world-1)]
    env["CUDA_VISIBLE_DEVICES"]={"qwen":qwen_gpu,"fixed_reference":aux_gpu,"dynamic":aux_gpu,"h3":all_gpus,"ltx":all_gpus}[key]
    cmd=[*dist_cmd,"--standalone",f"--nproc-per-node={world}"] if key in {"h3","ltx"} else [py]
    script="ltx_png_only.py" if (key=="ltx" and mode_name=="png_only") else f"{key}.py"
    log=(RUN/(key+".log")).open("w"); logs.append(log)
    processes[key]=subprocess.Popen(cmd+[str(code/script)],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
def run_stage(stage,i,req,case,index):
    start=time.monotonic_ns()
    launch(stage)
    write(RUN/"bus"/f"{stage}-{i}.json",{"root":str(req),"case":case,"index":index})
    result=RUN/"bus"/f"{stage}-{i}.done"
    worker=processes["h3" if stage in ("h3_vae","vae_audit") else stage]
    deadline=time.monotonic()+3600
    while not result.is_file():
        if worker.poll() is not None:raise RuntimeError(f"{stage} worker exited {worker.returncode}, see logs")
        if time.monotonic()>deadline:raise TimeoutError(stage)
        time.sleep(.02)
    r=json.loads(result.read_text())
    return {"stage":stage,"start_ns":start,"end_ns":time.monotonic_ns(),"worker":r}
def main():
    (RUN/"bus").mkdir(parents=True,exist_ok=False)
    for i,arg in enumerate(sys.argv[1:]):
        raw,arm=arg.split("-")
        index=int(raw)
        assert arm in ("mp4","rgb")
        mode="cold" if i==0 else "warm"
        req=RUN/f"{i}-{mode}-case{index}-{arm}"
        start=time.monotonic_ns()
        case=read_cases(Path(os.environ.get("CASES_FILE",root/"inputs/cases.jsonl")))[index-1]
        req.mkdir()
        png=Path(case["first_frame"])
        assert png.samefile(case["last_frame"])
        identity={"case_id":case["case_id"],"seed":case["seed"],"prompt_sha256":hashlib.sha256(case["prompt"].encode()).hexdigest(),"png_sha256":hashlib.sha256(png.read_bytes()).hexdigest(),"mode":mode,"faceref_mode":mode_name,"transport":arm,"request_start_ns":start,"raw_prompt":case["prompt"],"first_frame":str(png),"last_frame":str(png)}
        write(req/"entry.json",identity)
        stages=[]
        bound_vae=os.environ.get("H3_VAE_RANKS") in ("1",str(world)) and mode_name!="png_only"
        phases=["qwen","h3","fixed_reference"]
        if mode_name!="png_only":
            if bound_vae:phases.append("h3_vae")
            phases.append("dynamic")
        phases.append("ltx")
        if i==0:first=(req,case,index)
        for stage in phases:
            print(f"{req.name} {stage} started",flush=True)
            step=run_stage(stage,i,req,case,index)
            stages.append(step)
            write(req/"progress.json",{"stages":stages})
            print(f"{req.name} {stage} complete {(step['end_ns']-step['start_ns'])/1e9:.3f}s",flush=True)
        final=stages[-1]["worker"]
        end=final["mux_ns"]
        assert start<end<=stages[-1]["end_ns"]
        assert (req/"final/media-verification.json").exists()
        info={**identity,"host":socket.gethostname(),"clock":"time.monotonic_ns (Linux CLOCK_MONOTONIC; controller and mux worker on the same host)","mux_committed_ns":end,"e2e_s":(end-start)/1e9,"verification_return_ns":stages[-1]["end_ns"],"stages":stages,"output_sha256":final["sha256"]}
        write(req/"e2e.json",info)
        print("E2E PASS",req.name,info["e2e_s"],flush=True)
    if os.environ.get("CHECK_H3_VAE_AFTER_MUX")=="1":
        assert bound_vae
        audit=run_stage("vae_audit",0,*first)["worker"]["evidence"]
        write(RUN/"fp32-parity.json",audit)
        print("FP32 AUDIT",audit,flush=True)
if __name__=="__main__":
    def _terminate(signum, _frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, _terminate)
    signal.signal(signal.SIGINT, _terminate)
    try:main()
    finally:
        for p in processes.values():
            if p.poll() is None:
                try:os.killpg(p.pid,signal.SIGTERM)
                except ProcessLookupError:pass
        for key,p in processes.items():
            # Allow torchrun its full 30s escalation window to reap child rank sessions before SIGKILL.
            grace=45 if key in {"h3","ltx"} else 10
            try:p.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                try:os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                try:p.wait(timeout=5)
                except subprocess.TimeoutExpired:pass
        for f in logs:f.close()
        if os.environ.get("H3_VAE_RANKS") in ("1",str(world)):
            from vae_handoff import shm_name
            for request_dir in RUN.glob("*-case*-*"):shm_name(request_dir).unlink(missing_ok=True)
