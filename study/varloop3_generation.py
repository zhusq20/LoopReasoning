"""Fresh generations for Figures 3a, 5 and 11a at the manuscript endpoint."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import latent_positions
import loop_steer2
import token_positions
from loop_roles import DEST
from review2_pass_c import load_engine
from run_varloop3 import OUT, VAR, R, verify


def main(args):
    verify(args.weights)
    e = load_engine(VAR, args.weights)
    assert e.R == token_positions.DEPTH[VAR] == R
    model = e.model, e.tk
    if args.position_checks:
        from token_rollout import run as rollout
        from token_suffix_check import run as suffix

        suffix(VAR, args.weights, 4, loaded=model)
        rollout(VAR, args.weights, 4, loaded=model)
        return
    if args.source:
        info = json.loads((OUT.parent / "provenance.json").read_text())["mquake_source"]
        assert hashlib.sha256(args.source.read_bytes()).hexdigest() == info["sha256"]
        archive = DEST / VAR / "steer2_twohop.jsonl.gz"
        with gzip.open(archive, "rt") as f:
            cases = [r for r in map(json.loads, f) if r["direction"] == "none"]
        rows = {r["key"]: r for r in loop_steer2.twohop_items(e, args.source)}
        assert len(cases) == len({r["key"] for r in cases}) == 150
        for case in cases:
            r = rows[case["key"]]
            donor = rows[r["donor"]]
            for field in ("final", "bridge"):
                assert (
                    r[field] == case[field] and donor[field] == case["donor_" + field]
                )
        loop_steer2.run_span(
            e, SimpleNamespace(batch=8), OUT, source=args.source, cohort=archive
        )
    if not args.span_only:
        token_positions.run(
            VAR, args.weights, 4, loaded=model, out=OUT / "token_positions"
        )
        config = SimpleNamespace(model=VAR, weights=args.weights, batch=8, phase="both")
        latent_positions.run(config, loaded=model, out=OUT / "natural_profile")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--span-only", action="store_true")
    p.add_argument("--position-checks", action="store_true")
    main(p.parse_args())
