"""Snapshot the three-pass SQLite checkpoints and score only complete pairs."""

import argparse
import json
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from paper_depths import VAR, VAR_LOOPS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/varloop3/grid"
ARCHIVE = ROOT.parents[1] / "experiment-runs/section5-layer-loop-grid-varloop3"
EXPECTED = {"forward": 20965, "skip": 3072}


def checkpoint(work, mode, previous):
    src = work / mode / f"{VAR}.db"
    target = ARCHIVE / mode / src.name
    target.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(src.as_uri() + "?mode=ro", uri=True, timeout=120) as db:
        meta = json.loads(db.execute("SELECT payload FROM metadata").fetchone()[0])
        assert meta["model"] == VAR and meta["mode"] == mode
        assert max(x[1] for x in meta["grid"] if x[0] == "loop") == VAR_LOOPS
        n = db.execute("SELECT count(*) FROM records").fetchone()[0]
        assert 0 <= n <= EXPECTED[mode]
        if (
            previous is None
            or (n == EXPECTED[mode] and n != previous)
            or n - previous >= EXPECTED[mode] // 20
        ):
            # Keep SQLite locks on local storage while taking the consistent snapshot.
            tmp = src.with_suffix(".snapshot")
            with sqlite3.connect(tmp) as dest:
                db.backup(dest)
                assert dest.execute("PRAGMA quick_check").fetchone()[0] == "ok"
                previous = dest.execute("SELECT count(*) FROM records").fetchone()[0]
            staged = target.with_suffix(".partial")
            shutil.copyfile(tmp, staged)
            assert tmp.stat().st_size == staged.stat().st_size
            staged.replace(target)
            n = previous
    return n, previous


def run(work, wait):
    snapshots = {}
    OUT.mkdir(exist_ok=True, parents=True)
    status = OUT / "status.json"
    while True:
        counts = {}
        for mode in EXPECTED:
            counts[mode], snapshots[mode] = checkpoint(work, mode, snapshots.get(mode))
        state = dict(
            model=VAR,
            loops=VAR_LOOPS,
            expected=EXPECTED,
            completed=counts,
            archived=snapshots,
            updated=time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            scored=False,
        )
        status.with_suffix(".tmp").write_text(json.dumps(state, indent=2) + "\n")
        status.with_suffix(".tmp").replace(status)
        print(state["updated"], counts, flush=True)
        if counts == EXPECTED:
            break
        if not wait:
            return
        time.sleep(90)
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "section5_grid_summary.py"),
            str(work / f"forward/{VAR}.db"),
            "--skip",
            str(work / f"skip/{VAR}.db"),
            "--out",
            str(OUT),
        ],
        check=True,
    )
    state.update(scored=True, updated=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    status.write_text(json.dumps(state, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--wait", action="store_true")
    a = parser.parse_args()
    run(a.work.resolve(), a.wait)
