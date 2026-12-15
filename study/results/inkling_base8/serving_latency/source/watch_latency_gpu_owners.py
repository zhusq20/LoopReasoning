"""Identify short-lived GPU contenders through NVML without a CUDA context."""

import ctypes
import json
import re
import time
from pathlib import Path

from gpu_activity import ProcessInfo
from latency_protocol import OUT


def identity(pid):
    result=[]
    for _ in range(4):
        path=Path("/proc")/str(pid)
        try:
            args=(path/"cmdline").read_bytes().decode(errors="replace").split("\0")
            parent=int(next(x.split()[1] for x in (path/"status").read_text().splitlines() if x.startswith("PPid:")))
            scripts=[Path(s).name for s in args if s.endswith(".py")]
            modules=[args[i+1] for i,x in enumerate(args[:-1]) if x=="-m" and re.fullmatch(r"[A-Za-z_][\w.]*",args[i+1])]
            # Record executable/module identities, never arbitrary argv text.
            result.append(dict(pid=pid,parent=parent,executable=Path(args[0]).name,
                               scripts=scripts,modules=modules))
            if parent<=1:
                break
            pid=parent
        except (FileNotFoundError,PermissionError,StopIteration):
            break
    return result


def main():
    lib=ctypes.CDLL("libnvidia-ml.so.1")
    assert lib.nvmlInit_v2()==0
    handles={}
    for gpu in range(4,8):
        handle=ctypes.c_void_p()
        assert lib.nvmlDeviceGetHandleByIndex_v2(gpu,ctypes.byref(handle))==0
        handles[gpu]=handle
    seen={}
    with (OUT/"gpu_process_events.jsonl").open("a",buffering=1) as log:
        while not (OUT/"report_complete.json").exists():
            live=set()
            for gpu,handle in handles.items():
                count=ctypes.c_uint(64)
                entries=(ProcessInfo*64)()
                assert lib.nvmlDeviceGetComputeRunningProcesses_v3(handle,ctypes.byref(count),entries)==0
                for p in entries[:count.value]:
                    key=(gpu,p.pid)
                    live.add(key)
                    if key not in seen:
                        info=identity(p.pid)
                        seen[key]=info
                        log.write(json.dumps(dict(unix=time.time(),gpu=gpu,pid=p.pid,event="appeared",identity=info))+"\n")
            for key in set(seen)-live:
                log.write(json.dumps(dict(unix=time.time(),gpu=key[0],pid=key[1],event="disappeared"))+"\n")
                del seen[key]
            time.sleep(.2)


if __name__ == "__main__":
    main()
