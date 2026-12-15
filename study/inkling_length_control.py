"""Run both lengths on one GPU, with independently selected 59 GiB settings."""

import argparse
import subprocess
import sys
from pathlib import Path

from serving_peak_protocol import ARMS, ROOT, read


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    target = a.out / "length_control"
    # Place short runs on both sides. Start the long run with the joint method
    # to match the memory allocation order in the reverse-order replication.
    for cap, arms in [(256, ARMS[:2]), (512, ARMS[::-1]), (256, ARMS[2:])]:
        relative = Path(a.weights.name) / "59GiB"
        if cap == 512:
            relative /= "cap512"
        points = []
        for arm in arms:
            selection = read(a.out / relative / f"selection-{arm}.json")
            assert selection["status"] == "selected" and selection["cap"] == cap
            name = f"direct-{arm}-{selection['batch']}"
            if not (target / relative / f"{name}-2.json").exists():
                points.append(name)
        if points:
            subprocess.run(
                [sys.executable, "-u", str(ROOT / "bench_inkling_direct.py"),
                 str(a.weights), "59", *points, "--strict-batch", "--cap", str(cap),
                 "--repeat", "2", "--out", str(target)], check=True,
            )


if __name__ == "__main__":
    main()
