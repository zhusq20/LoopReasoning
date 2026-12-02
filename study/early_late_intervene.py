"""Branch from the native prefix at one depth and score the final, unprompted short answer."""

import argparse
import gzip
import json
import time

import torch

from early_late_ifm import (
    OUT,
    Runner,
    array,
    encode,
    first_read,
    json_dump,
    norm,
    records,
)
from early_late_loop_data import rank
from pathlib import Path


def perturbations(ends, span, last, peer_min):
    early = 2 * span
    delta = {
        d: ends[d][0, -1].float() - ends[d - span][0, -1].float()
        for d in (early, last - span, last)
    }
    lengths = {d: float(norm(v)) for d, v in delta.items()}
    h1 = float(norm(ends[span][0, -1]))
    eta = min(lengths[early], lengths[last]) * 0.5
    if peer_min is not None:
        eta = 0.5 * min(2 * eta / h1, peer_min) * h1 if h1 else None
    arms = {
        "normal": (early, delta[early] * 0),
        "zero_E": (early, delta[early] * 0),
        "zero_L": (last, delta[last] * 0),
    }
    for k, d, other in (("E", early, last), ("L", last, early)):
        arms["half_" + k] = (d, delta[d] * 0.5)
        if eta is not None:
            for kind, direction in (("equal", d), ("swap", other)):
                vec = delta[direction]
                arms[kind + "_" + k] = (
                    d,
                    vec * (eta / lengths[direction]) if lengths[direction] else vec * 0,
                )
    if eta is not None:
        d = last - span
        arms["equal_middle"] = (
            d,
            delta[d] * (eta / lengths[d]) if lengths[d] else delta[d] * 0,
        )
    cosine = (
        float(torch.dot(delta[early], delta[last]) / (lengths[early] * lengths[last]))
        if lengths[early] * lengths[last]
        else None
    )
    return arms, dict(eta=eta, h1=h1, lengths=lengths, cosine=cosine)


def boundaries(run, ids):
    ends = {}

    def save(d, prev, h):
        if d % run.span == 0:
            ends[d] = h

    run.forward(array(ids), observe=save)
    return ends


def branch(run, ends, depth, position, delta, freq, scores_from=None):
    original = ends[depth][0, position].float()
    h = ends[depth].clone()
    h[0, position] = (original - delta).to(h.dtype)
    change = float(norm(h[0, position].float() - original))
    distances = {depth: change}
    for i in range(depth, len(run.order)):
        h, _, _ = run.m.layers[run.order[i]](h, freq, cache=None)
        if (i + 1) % run.span == 0:
            distances[i + 1] = float(
                norm(h[0, position].float() - ends[i + 1][0, position].float())
            )
    return run.head(h[:, position if scores_from is None else scores_from :])[
        0
    ], distances


def score(z, gold):
    scores = z.log_softmax(-1).gather(-1, array(gold).T)[:, 0].tolist()
    assert len(scores) == len(gold)
    return dict(
        S=sum(scores) / len(scores), logprobs=scores, first=first_read(z[0], gold[0])
    )


def experiment(run, row, peer, fp32):
    ids, gold = encode(run.tk, row, "normal")
    pos = len(ids) - 1
    t = time.perf_counter()
    ends = boundaries(run, ids)
    peer_min = None
    if peer is not None:
        with gzip.open(peer, "rt") as f:
            peer_moves = json.load(f)["movement"]
        peer_min = min(peer_moves[1]["fixed"], peer_moves[-1]["fixed"])
    arms, meta = perturbations(ends, run.span, len(run.order), peer_min)
    seq = ids + gold[:-1]
    ref_states = boundaries(run, seq) if len(seq) != len(ids) else ends
    freq = run.m.rope.get_freqs_cis(0, len(seq), ends[run.span].device)
    freq_prompt = freq[: len(ids)]
    baseline = run.head(ref_states[len(run.order)][:, pos:])[0]
    normal = score(baseline, gold)
    # Same tensor shape for every score. Causality masks all future reference pieces.
    results = {}
    for arm, (d, vec) in arms.items():
        z, full_distances = branch(run, ref_states, d, pos, vec, freq)
        entry = score(z, gold)
        if arm.startswith("zero") or arm == "normal":
            assert torch.equal(z, baseline)
        # Prompt-only recovery at the next segment and exit, including BF16 rounding.
        if len(seq) == len(ids):
            prompt_z, dist = z, full_distances
        else:
            prompt_z, dist = branch(run, ends, d, pos, vec, freq_prompt)
        entry.update(
            H=normal["S"] - entry["S"],
            depth=d,
            requested_write=float(norm(vec)),
            actual_write=dist[d],
            distance_from_normal=dist,
            first_prompt_only=first_read(prompt_z[0], gold[0]),
        )
        results[arm] = entry
    torch.cuda.synchronize()
    return dict(
        id=row["id"],
        dataset=row["dataset"],
        group=row["group"],
        prompt_ids=ids,
        answer_ids=gold,
        edited_position=pos,
        **meta,
        conditions=results,
        seconds=time.perf_counter() - t,
    )


@torch.inference_mode()
def main(a):
    torch.set_num_threads(1)
    run = Runner(a.artifacts / a.model, a.fp32)
    rows = [r for r in records(a.split) if (r["micro"] or a.split == "pilot")]
    if a.fp32:
        rows = sorted(rows, key=lambda r: rank("micro", r["id"]))[:128]
    if a.dataset:
        rows = [r for r in rows if r["dataset"] == a.dataset]
    name = "intervention" + ("_fp32" if a.fp32 else "")
    part = OUT / a.split / a.model / name
    part.mkdir(parents=True, exist_ok=True)
    json_dump(part / "metadata.json", run.meta)
    for j, r in enumerate(rows):
        if j % a.shards != a.shard:
            continue
        filename = r["id"] + ".json.gz"
        dest = part / filename
        if dest.exists():
            continue
        peer = None
        if a.model in ("ouro", "d112"):
            peer = (
                OUT
                / a.split
                / ("d112" if a.model == "ouro" else "ouro")
                / ("trace_fp32" if a.fp32 else "trace")
                / filename
            )
        rec = experiment(run, r, peer, a.fp32)
        json_dump(dest, rec)
        if j // a.shards % 32 == 0:
            print(a.model, r["dataset"], j, round(rec["seconds"], 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=("ouro", "d112", "d28"))
    p.add_argument("artifacts", type=Path)
    p.add_argument("--split", default="eval")
    p.add_argument("--dataset")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--fp32", action="store_true")
    main(p.parse_args())
