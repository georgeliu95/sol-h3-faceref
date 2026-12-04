from pathlib import Path
import json
import os
import time

RUN=Path(os.environ["E2E_RUN"])
def write(path:Path,value:dict)->None:
    tmp=path.with_suffix(".pending")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str)+"\n")
    tmp.replace(path)

def requests(stage:str):
    for i in range(int(os.environ["E2E_N"])):
        ticket=RUN/"bus"/f"{stage}-{i}.json"
        while not ticket.is_file(): time.sleep(.02)
        row=json.loads(ticket.read_text())
        yield i,Path(row["root"]),row["case"],row["index"]

def done(stage:str,index:int,**details)->None:
    write(RUN/"bus"/f"{stage}-{index}.done",{"pid":os.getpid(),"completed_ns":time.monotonic_ns(),**details})
