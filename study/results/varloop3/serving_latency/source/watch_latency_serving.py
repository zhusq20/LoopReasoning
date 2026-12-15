"""Record sweep progress and generate the audited report when all jobs finish."""

import os
from pathlib import Path
import subprocess
import sys
import time

from latency_protocol import OUT
from serving_peak_protocol import MODELS, read, write


def main():
    cache={}
    while True:
        models=[]
        for model in MODELS:
            d=OUT/"measurements"/model
            points=[]
            for p in d.glob("point-*.json"):
                if p not in cache:
                    r=read(p)
                    cache[p]=dict(feasible=r["feasible"],answers=len(r.get("answers",[])))
                points.append(cache[p])
            grid=read(d/"grid.json") if (d/"grid.json").exists() else {}
            models.append(dict(model=model,complete=(d/"done.json").exists(),
                measured_points=sum(p["feasible"] for p in points),
                infeasible_points=sum(not p["feasible"] for p in points),
                planned_points=sum(map(len,grid.values())),
                latency_requests=sum(p["answers"] for p in points if p["feasible"]),
                interference_exclusions=len(list((d/"interference").glob("*.json")))))
        status=dict(updated_unix=time.time(),models=models,
                    complete_models=sum(m["complete"] for m in models),
                    measured_points=sum(m["measured_points"] for m in models))
        write(OUT/"progress.json",status)
        if all(m["complete"] for m in models):
            command=[sys.executable,str(Path(__file__).with_name("score_latency_serving.py"))]
            subprocess.check_call(command)
            write(OUT/"report_complete.json",dict(completed_unix=time.time(),audit=read(OUT/"audit.json")))
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
