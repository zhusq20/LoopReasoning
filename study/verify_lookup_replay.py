"""Check TML's chart, local release files, or recorded native-forward checks."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from build_lookup_replay import ROOT, OUT

SOURCE = "https://thinkingmachines.ai/news/inkling-2-mini/"
FIG = "mini-multi-hop-lookup"


def check_chart(html):
    if html:
        source = html.read_bytes()
    else:
        response = requests.get(SOURCE, timeout=60)
        response.raise_for_status()
        source = response.content
    chart = (
        BeautifulSoup(source, "html.parser")
        .find(id=FIG)
        .find(attrs={"aria-label": True})["aria-label"]
    )
    assert "TML-d24-varloop-research" in chart
    pieces = re.split(r"\b(\d+) pass(?:es)?\. ", chart)
    points = {}
    for d, body in zip(pieces[1::2], pieces[2::2], strict=True):
        for h, a, lo, hi in re.findall(
            r"Hop (\d+): ([\d.]+)%, interval ([\d.]+)% to ([\d.]+)%", body
        ):
            points[int(d), int(h)] = tuple(map(float, [a, lo, hi]))
    with (ROOT / "results/khop/official_varloop.csv").open() as f:
        local = {
            (int(r["passes"]), int(r["k"])): tuple(
                float(r[k]) for k in ["percent", "lo", "hi"]
            )
            for r in csv.DictReader(f)
        }
    assert len(points) == 50 and points == local, (
        points.keys(),
        points.keys() ^ local.keys(),
    )
    print("Verified all 50 estimates and their displayed bounds", SOURCE + "#" + FIG)


def check_release(path):
    manifest = json.loads((ROOT / "results/inkling_moe/weights.json").read_text())[
        "variable"
    ]
    for fn, expected in manifest["files_sha256"].items():
        sha = hashlib.sha256()
        with (path / fn).open("rb") as f:
            while block := f.read(8 * 1024 * 1024):
                sha.update(block)
        assert sha.hexdigest() == expected, fn
    print("Verified", manifest["repo"], manifest["revision"])


def check_logs(path):
    records = []
    for suite in ["fresh", "sensitivity", "sanity", "twelve"]:
        dest = OUT / suite
        settings = json.loads((dest / "run_00.json").read_text())
        for idx in range(settings["shards"]):
            log = (path / f"{suite}_{idx}.log").read_text().splitlines()
            prefix = f"verified logits and decoded strings {settings['depths']} "
            (line,) = (x for x in log if x.startswith(prefix))
            result = log[-1].split()
            assert result[0] == result[1] and len(result) == 7
            n = int(line.removeprefix(prefix))
            records.append(
                dict(
                    suite=suite,
                    shard=idx,
                    completed=int(result[0]),
                    first_batch=n,
                    depths=settings["depths"],
                    reference_comparisons=n * len(settings["depths"]),
                    check=line,
                )
            )
    (OUT / "verification.json").write_text(json.dumps(records, indent=2) + "\n")
    print(
        "Verified",
        sum(x["reference_comparisons"] for x in records),
        "example-depth pairs",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path)
    p.add_argument("--html", type=Path)
    p.add_argument("--logs", type=Path)
    p.add_argument("--chart", action="store_true")
    a = p.parse_args()
    if a.chart or a.html:
        check_chart(a.html)
    if a.weights:
        check_release(a.weights)
    if a.logs:
        check_logs(a.logs)
