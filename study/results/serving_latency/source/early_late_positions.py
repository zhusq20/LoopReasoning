"""Compare the early and late changes at every real prompt position, excluding an added BOS."""

import argparse
from pathlib import Path

import torch

from early_late_families import load_family
from early_late_ifm import OUT, Runner, array, encode, json_dump, norm, records
from early_late_inputs import prompt
from score_early_late import getrow


@torch.inference_mode()
def main(a):
    torch.set_num_threads(1)
    basic = a.model in ("ouro", "d112", "d28")
    m = Runner(a.path) if basic else load_family(a.model, a.path)
    skip = int(basic or m.bos)
    folder = OUT / "eval" / a.model / "text_positions"
    folder.mkdir(parents=True, exist_ok=True)
    probs = torch.tensor([0, 0.1, 0.25, 0.5, 0.75, 0.9, 1], device="cuda")
    for i, r in enumerate(records("eval")):
        if i % a.shards != a.shard or (a.micro_only and not r["micro"]):
            continue
        file = folder / (r["id"] + ".json.gz")
        if file.exists() and (not r["micro"] or "direction_cosine" in getrow(file)):
            continue
        if basic:
            ids, _ = encode(m.tk, r, "normal")
            states = []

            def boundary(d, p, h):
                if d % m.span == 0:
                    states.append(h[0, skip:].float())

            m.forward(array(ids), observe=boundary)
        else:
            ids = m.encode(prompt(r))
            h = m.begin(ids, r["id"])
            states = []
            for k in range(1, m.R + 1):
                h = m.step(h, k)
                states.append(m.view(h)[skip:].float().clone())
        assert len(states[0]) == len(ids) - skip
        steps = [norm(b - a) for a, b in zip(states, states[1:])]
        item = dict(
            id=r["id"],
            dataset=r["dataset"],
            group=r["group"],
            real_text_positions=len(steps[0]),
            excluded_bos=bool(skip),
            step_quantiles=[torch.quantile(s, probs).tolist() for s in steps],
            prompt_endpoint_steps=[float(s[-1]) for s in steps],
            positions_late_shorter=int((steps[-1] < steps[0]).sum())
            if len(steps) > 1
            else None,
        )
        if r["micro"]:
            early = states[1][-1] - states[0][-1]
            late = states[-1][-1] - states[-2][-1]
            denom = float(norm(early) * norm(late))
            item["direction_cosine"] = (
                float(torch.dot(early, late) / denom)
                if len(steps) > 1 and denom
                else None
            )
            item["edited_position"] = len(ids) - 1
        json_dump(file, item)
        if i // a.shards % 256 == 0:
            print(a.model, i, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("path", type=Path)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--micro-only", action="store_true")
    main(p.parse_args())
