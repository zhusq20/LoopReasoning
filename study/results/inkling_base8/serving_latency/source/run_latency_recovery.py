"""Reserve a GPU after its current job and run one amended model sweep."""

import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from serving_peak_protocol import read, write


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--gpu",default="5")
    ap.add_argument("--model",default="inkling-2-mini")
    ap.add_argument("--weights",type=Path,default=Path("/tmp/lr-supp/models"))
    a=ap.parse_args()
    a.out=a.out.resolve()
    root=Path(__file__).resolve().parent.parent
    protocol=read(a.out/"protocol.json")
    check=a.out/"checks/check_inkling_pack_offsets.py"
    assert hashlib.sha256(check.read_bytes()).hexdigest()==protocol["amendment"]["validation_source_sha256"]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
             TOKENIZERS_PARALLELISM="false",
             PYTHONPATH=f"{a.out/'source'}:{root/'vllm-rlt'}:/tmp/lr-supp/par")
    logs=a.out/"logs"
    logs.mkdir(exist_ok=True)
    write(a.out/"recovery_status.json",dict(status="waiting for GPU lock",gpu=a.gpu))
    # Waiting on the lock preserves the current experiment's ownership and
    # gives the failed model a place in the queue when that experiment finishes.
    with open(f"/tmp/lr-formal/card-{a.gpu}.lock","a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        while True:
            used=int(subprocess.check_output(["nvidia-smi","-i",a.gpu,"--query-gpu=memory.used",
                                             "--format=csv,noheader,nounits"]))
            if used<=30:
                break
            time.sleep(5)
        write(a.out/"recovery_status.json",dict(status="validating large offsets",gpu=a.gpu))
        command=[sys.executable,str(check),"--original",protocol["amendment"]["original_module"],
                 "--corrected",str(a.out/"source/continuous_kv_decode.py"),"--gpu",
                 "--output",str(a.out/"gpu_validation.json")]
        while True:
            with (logs/"validation.log").open("a") as log:
                status=subprocess.call(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
            if status==0:
                break
            if status!=75:
                raise RuntimeError(f"GPU validation exited {status}")
            time.sleep(5)
        command=[sys.executable,"-u",str(a.out/"source/bench_latency_serving.py"),a.model,
                 "--weights",str(a.weights),"--out",str(a.out)]
        for smoke in (True,False):
            tag="smoke" if smoke else "sweep"
            while True:
                write(a.out/"recovery_status.json",dict(status=tag,gpu=a.gpu,started_unix=time.time()))
                print(time.time(),"start",a.gpu,a.model,tag,flush=True)
                with (logs/f"{a.model}-{tag}.log").open("a") as log:
                    status=subprocess.call(command+(["--smoke"] if smoke else []),cwd=root,env=env,
                                           stdout=log,stderr=subprocess.STDOUT)
                print(time.time(),"end",a.gpu,a.model,tag,status,flush=True)
                if status==0:
                    break
                if status!=75:
                    raise RuntimeError(f"{tag} exited {status}")
                while int(subprocess.check_output(["nvidia-smi","-i",a.gpu,"--query-gpu=memory.used",
                                                   "--format=csv,noheader,nounits"]))>30:
                    time.sleep(5)
        write(a.out/"recovery_status.json",dict(status="complete",gpu=a.gpu,completed_unix=time.time()))


if __name__=="__main__":
    try:
        main()
    except BaseException:
        if "--out" in sys.argv:
            out=Path(sys.argv[sys.argv.index("--out")+1])
            write(out/"recovery_status.json",dict(status="failed",error=traceback.format_exc()))
        traceback.print_exc()
        raise
