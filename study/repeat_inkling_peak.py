"""Repeat independently selected direct-attention concurrency settings, never retune on held-out data."""

import argparse
import subprocess
import sys
import time
from pathlib import Path
from serving_peak_protocol import ARMS, ROOT, read


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("budget", type=int)
    p.add_argument("--cap", type=int, default=256, choices=(256, 512))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    relative = Path(a.weights.name) / f"{a.budget}GiB"
    if a.cap != 256:
        relative /= f"cap{a.cap}"
    root = a.out / relative
    files = [root / f"selection-{arm}.json" for arm in ARMS]
    if a.wait:
        while not all(f.is_file() for f in files):
            time.sleep(15)
    winners = {}
    for arm, path in zip(ARMS, files, strict=True):
        r = read(path)
        assert r["arm"] == arm and r["status"] == "selected"
        assert r["budget_gib"] == a.budget and r["cap"] == a.cap
        winners[arm] = r["batch"]
    print("Fixed settings", winners, flush=True)
    for rep, arms in [(1, ARMS[::-1]), (2, ("shared", "joint"))]:
        points = [f"direct-{arm}-{winners[arm]}" for arm in arms]
        points = [
            name
            for name in points
            if not (a.out / "replicates" / relative / f"{name}-{rep}.json").exists()
        ]
        if points:
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(ROOT / "bench_inkling_direct.py"),
                    str(a.weights),
                    str(a.budget),
                    *points,
                    "--strict-batch",
                    "--cap",
                    str(a.cap),
                    "--repeat",
                    str(rep),
                    "--out",
                    str(a.out / "replicates"),
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
