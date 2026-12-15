"""Compute matched and full-cohort grid comparisons without replacing archived summaries."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
import time

import pandas as pd
import section5_grid_matched_roles as matched
from paper_depths import BASE, VAR
from score_base8 import RESULTS, OUT

FIXED = "inkling-2-mini"
ARCHIVE = RESULTS.parents[2] / "experiment-runs"
OLD = ARCHIVE / "section5-layer-loop-grid/skip"
NEW = {BASE: "base8", VAR: "varloop3"}
SUM = {BASE: OUT / "grid", VAR: RESULTS / "varloop3/grid"}


def loader(root, name, stack, corpus_sha):
    # Stage immutable archives sequentially. Interleaving thousands of SQLite
    # reads across remote files otherwise makes the matched calculation very slow.
    local = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="base8-")))
    path = local / (name + ".db")
    if name not in NEW:
        for file in (path, local / (path.name + ".sha256")):
            shutil.copyfile(root / file.name, file)
        return matched.open_completed(local, name, stack, corpus_sha)
    status = json.loads((SUM[name] / "status.json").read_text())
    assert (
        status["scored"]
        and status["completed"] == status["archived"] == status["expected"]
    )
    assert status["model"] == name and status["loops"] == 3
    source = ARCHIVE / f"section5-layer-loop-grid-{NEW[name]}" / "skip" / path.name
    shutil.copyfile(source, path)
    assert source.stat().st_size == path.stat().st_size
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    (OUT / "grid" / (name + ".sha256")).write_text(f"{sha}  {path.name}\n")
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    stack.callback(db.close)
    assert db.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    meta = json.loads(db.execute("SELECT payload FROM metadata").fetchone()[0])
    assert (
        meta["model"] == name
        and meta["mode"] == "skip"
        and meta["corpus"] == corpus_sha
    )
    assert not any(
        meta.get(k) for k in ("pilot", "fp32", "alternate", "delta", "audit_texts")
    )
    frac, split = (1.0, 0.5) if name == BASE else (0.5, 0.25)
    assert (meta["skip_fraction"], meta["split_fraction"]) == (frac, split)
    assert [c[1] for c in meta["grid"] if c[0] == "loop"] == [
        k for k in (1, 2, 3) for _ in range(12)
    ]
    keys = set(db.execute("SELECT dataset,idx FROM records"))
    assert keys == {
        (s, i) for s, n in matched.SOURCE_LIMIT.items() for i in range(int(n * frac))
    }
    return db, meta, keys


def run(wait):
    for name in [BASE, VAR]:
        while not json.loads((SUM[name] / "status.json").read_text())["scored"]:
            if not wait:
                raise RuntimeError(f"Not ready: {name}")
            time.sleep(120)
        if name == BASE:
            matched.run(
                OLD,
                OUT / "grid/fixed_pair",
                names=(BASE, FIXED),
                references=(FIXED,),
                loader=loader,
                write_notes=False,
            )
    matched.run(OLD, OUT / "grid/matched", loader=loader, write_notes=False)
    for table in ("cells", "shares", "columns"):
        df = pd.read_csv(RESULTS / f"section5_grid/summary/{table}.csv")
        parts = [df[df.model.isin(set(matched.MODELS) - {VAR, BASE})]]
        for name in (BASE, VAR):
            part = pd.read_csv(SUM[name] / (table + ".csv"))
            assert set(part.model) == {name}
            parts.append(part)
        full = pd.concat(parts, ignore_index=True)
        assert set(full.model) == set(matched.MODELS)
        full.to_csv(OUT / f"grid/all_{table}.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wait", action="store_true")
    run(p.parse_args().wait)
