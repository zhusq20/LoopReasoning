"""Queue independent model sweeps behind existing GPU locks and retain affinity."""

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback

from latency_protocol import OUT, prepare
from serving_peak_protocol import read, write


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=OUT)
    ap.add_argument("--gpus",default="4,5,6,7")
    ap.add_argument("--models",help="Comma-separated subset for additional available GPUs")
    ap.add_argument("--status-file",default="run_status.json")
    ap.add_argument("--weights",type=Path,default=Path("/tmp/lr-supp/models"))
    a = ap.parse_args()
    a.out = a.out.resolve()
    protocol = prepare(a.out)
    root = Path(__file__).resolve().parent.parent
    logs = a.out/"logs"
    logs.mkdir(parents=True,exist_ok=True)
    cards = {}
    for line in subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid","--format=csv,noheader"],text=True).splitlines():
        index,uuid = line.split(", ")
        cards[index] = uuid.removeprefix("GPU-")
    pending = ["tml-d24-varloop-research","huginn-0125","inkling-2-mini","ouro-2.6b",
               "dory1.0-4b-bf16","ouro-1.4b","parcae-770m"]
    if a.models:
        requested=a.models.split(",")
        assert len(set(requested))==len(requested) and set(requested)<=set(pending)
        pending=requested
    pending = [m for m in pending if not (a.out/"measurements"/m/"done.json").exists()]
    errors=[]
    mutex=threading.Lock()

    def worker(gpu):
        try:
            while True:
                with mutex:
                    if not pending:
                        return
                with open(f"/tmp/lr-formal/card-{gpu}.lock","a") as lock:
                    try:
                        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        time.sleep(5)
                        continue
                    used = int(subprocess.check_output(["nvidia-smi","-i",gpu,"--query-gpu=memory.used","--format=csv,noheader,nounits"]))
                    if used>30:
                        time.sleep(5)
                        continue
                    model=None
                    with mutex:
                        for m in pending:
                            directory=a.out/"measurements"/m
                            path=directory/"environment.json"
                            if path.exists() and read(path)["gpu"] != cards[gpu]:
                                continue
                            if not path.exists():
                                write(path,dict(gpu=cards[gpu],status="device reserved"))
                            model=m
                            pending.remove(m)
                            break
                    if model is None:
                        time.sleep(5)
                        continue
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS="1",
                             OPENBLAS_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false",
                             PYTHONPATH=f"{a.out/'source'}:{root/'vllm-rlt'}:/tmp/lr-supp/par")
                    command=[sys.executable,"-u",str(a.out/"source/bench_latency_serving.py"),model,
                             "--weights",str(a.weights),"--out",str(a.out)]
                    status=0
                    for smoke in (True,False):
                        if smoke and (a.out/"smoke"/model/"done.json").exists():
                            continue
                        tag="smoke" if smoke else "sweep"
                        print(time.time(),"start",gpu,model,tag,flush=True)
                        with (logs/f"{model}-{tag}.log").open("a") as log:
                            status=subprocess.call(command+(["--smoke"] if smoke else []),
                                                   cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
                        print(time.time(),"end",gpu,model,tag,status,flush=True)
                        if status:
                            break
                    if status == 75:
                        with mutex:
                            pending.insert(0,model)
                        continue
                    if status:
                        errors.append(dict(model=model,status=status))
        except BaseException:
            errors.append(dict(gpu=gpu,error=traceback.format_exc()))
            traceback.print_exc()

    threads=[threading.Thread(target=worker,args=(g,)) for g in a.gpus.split(",")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    write(a.out/a.status_file,dict(complete=not errors,errors=errors))
    if errors:
        raise RuntimeError(errors)
    print("All assigned four-method load sweeps completed.",flush=True)


if __name__ == "__main__":
    main()
