"""Lightweight host-wide GPU telemetry keyed to the same monotonic clock as the requests."""
import json,os,subprocess,sys,time
from pathlib import Path

root=Path(sys.argv[1]);controller=int(sys.argv[2])
with (root/"gpu-system.jsonl").open("x",buffering=1) as stream:
    while (Path("/proc")/str(controller)).exists() and not (root/"fp32-parity.json").exists():
        t=time.monotonic_ns()
        data=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu",
                                     "--format=csv,noheader,nounits"],text=True)
        gpu=[]
        for row in data.splitlines():
            i,uid,used,total,util=[v.strip() for v in row.split(",")]
            gpu.append({"index":int(i),"uuid":uid,"used_MiB":int(used),"total_MiB":int(total),"util_percent":int(util)})
        stream.write(json.dumps({"start_ns":t,"end_ns":time.monotonic_ns(),"gpu":gpu})+"\n")
        time.sleep(1)
