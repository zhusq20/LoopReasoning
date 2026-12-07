"""Test bank-only interventions; both branches retain the clean receiver prelude."""

import argparse
import csv
import hashlib
import json
import re
from itertools import product
from pathlib import Path

import torch
from transformers import AutoTokenizer
from bridge_transfer import (
    dataset,
    split_groups,
    features,
    read,
    seed_for,
    specs,
    REFERENCE,
)
from data import ROOT
from inkling_batch import PackedPrompt

OUT = ROOT / "results/message_bridge"
SOURCES = ("question", "named_context", "name_word")
SITES = ("mention", "followup", "first", "through_query")
SCHEDULES = ("1", "2", "3", "4", "12", "34", "1234")
GAINS = (1, 3, 8)
GENERIC = "Which entity answers that question?"
KEY = ("source", "site", "schedule", "gain")


def configs():
    return list(product(SOURCES, SITES, SCHEDULES, GAINS))


def parse(tk, stem, tail, name=None):
    s = specs(tk, stem, tail)
    q = tail.splitlines()[0]
    body = (
        "Consider this question: "
        + stem
        + REFERENCE
        + "\nNow select one answer. "
        + tail
        + "\nReply with the letter only."
    )
    full = (
        tk.apply_chat_template(
            [dict(role="user", content=body)], tokenize=False, reasoning_effort="none"
        )
        + "<|message_model|><|content_text|>"
    )
    enc = tk(full, add_special_tokens=False, return_offsets_mapping=True)
    assert enc.input_ids == s["ids"]
    start = (
        full.index(body)
        + body.index("\nNow select one answer. ")
        + len("\nNow select one answer. ")
    )
    end = start + len(q)

    def at(char):
        return next(i for i, (a, b) in enumerate(enc.offset_mapping) if a <= char < b)

    s["query"] = list(range(at(start), at(end - 1) + 1))
    m = re.search(r"\bentity\b", q, re.I)
    assert m is not None, q
    s["mention"] = at(start + m.end() - 1)
    s["lead"] = list(range(s["ref"][-1] + 1, s["query"][0]))
    if name is not None:
        a = full.index(body) + len("Consider this question: The answer is ")
        b = max(i for i, c in enumerate(name) if c.isalnum())
        s["name_word"] = at(a + b)
    s["source_ids"] = s["ids"][: s["query"][-1] + 1]
    assert s["source_ids"] == tk.encode(full[:end], add_special_tokens=False)
    return s


def indices(dst, donor, orig, site, source):
    # Every destination is before the first displayed answer option.
    if site == "mention":
        groups = [[s["mention"]] for s in (dst, donor, orig)]
    else:
        n = min(len(s["stem"]) for s in (dst, donor, orig))
        groups = []
        for s in (dst, donor, orig):
            first = s["stem"][-n:] + s["ref"]
            query = [
                s["query"][round(j * (len(s["query"]) - 1) / (len(dst["query"]) - 1))]
                for j in range(len(dst["query"]))
            ]
            groups.append(
                first
                if site == "first"
                else query
                if site == "followup"
                else first + s["lead"] + query
            )
    if source == "name_word":
        for j, s in enumerate((donor, orig), start=1):
            groups[j] = [s["name_word"]] * len(groups[0])
    assert len(set(map(len, groups))) == 1 and len(set(groups[0])) == len(groups[0])
    assert max(groups[0]) <= dst["query"][-1]
    return groups


@torch.inference_mode()
def compute(model, tk, rows, settings, stage):
    dst = [parse(tk, r["stem"], r["tail"]) for r in rows]
    src = {}
    for key in ("qorig", "qdonor", "norig", "ndonor"):
        names = [
            r["self" if key == "norig" else "other"] if key.startswith("n") else None
            for r in rows
        ]
        src[key] = [
            parse(
                tk,
                "The answer is " + name + "."
                if name
                else r["stem" if key == "qorig" else "donor"],
                GENERIC,
                name,
            )
            for r, name in zip(rows, names)
        ]
    n = max(
        [len(s["ids"]) for s in dst]
        + [len(s["source_ids"]) for group in src.values() for s in group]
    )
    states = {
        key: features(model, [s["source_ids"] for s in sp], n, tk.eos_token_id)[0]
        for key, sp in src.items()
    }
    clean, meta = features(model, [s["ids"] for s in dst], n, tk.eos_token_id)
    ends = torch.tensor(
        [i * n + len(s["ids"]) - 1 for i, s in enumerate(dst)], device="cuda"
    )
    letters = torch.tensor([s["letters"] for s in dst], device="cuda")
    offset = model.prelude_blocks * model.config.width
    bank = slice(offset, -1)
    width = model.config.width
    fixed = clean[1][:, :offset]
    flag = clean[1][:, -1]

    def check(h):
        assert torch.equal(h[:, :offset], fixed) and torch.equal(h[:, -1], flag)

    for h in clean.values():
        check(h)
    results = []

    def save(h, setting, arm, d, view):
        logits = read(model, h, meta, ends, letters).tolist()
        for r, z in zip(rows, logits):
            results.append(
                dict(
                    group=r["group"],
                    id=r["id"],
                    task=r["task"],
                    **dict(zip(KEY, setting)),
                    arm=arm,
                    loop=d,
                    view=view,
                    orig=r["gold"],
                    cf=r["cf"],
                    pred=max(range(5), key=z.__getitem__),
                    margin=z[r["cf"]] - z[r["gold"]],
                )
            )

    for d in range(1, 6) if stage == "heldout" else (5,):
        save(clean[d], ("clean", "clean", "0", 0), "clean", d, "ordinary")
    for source, site in dict.fromkeys((c[0], c[1]) for c in settings):
        other, own = (
            ("qdonor", "qorig") if source == "question" else ("ndonor", "norig")
        )
        positions = [
            indices(x, y, z, site, source) for x, y, z in zip(dst, src[other], src[own])
        ]
        loc, dl, ol = [
            torch.tensor(
                [i * n + j for i, ps in enumerate(positions) for j in ps[k]],
                device="cuda",
            )
            for k in range(3)
        ]
        shifts = {}
        for d in range(1, 5):
            delta = (
                states[other][d][dl, bank].float() - states[own][d][ol, bank].float()
            )
            vectors = delta.reshape(len(loc), -1, width)
            assert vectors.shape[1] == 2
            noise = []
            for i, (part, r) in enumerate(
                zip(vectors.split([len(p[0]) for p in positions]), rows)
            ):
                gen = torch.Generator(device="cuda").manual_seed(
                    seed_for(r, ("bankonly", source, site, d))
                )
                g = torch.randn(part.shape, device="cuda", generator=gen)
                g -= (
                    (g * part).sum(-1, keepdim=True)
                    / part.square().sum(-1, keepdim=True).clamp_min(1e-20)
                ) * part
                g *= part.norm(dim=-1, keepdim=True) / g.norm(
                    dim=-1, keepdim=True
                ).clamp_min(1e-20)
                noise.append(g)
            shifts[d] = (delta, torch.cat(noise).flatten(1))
        for setting in settings:
            if tuple(setting[:2]) != (source, site):
                continue
            sched = list(map(int, setting[2]))
            for arm_idx, arm in enumerate(("target", "orthogonal")):
                h = clean[sched[0]].clone()
                for d in range(sched[0], 6):
                    if d > sched[0]:
                        h, _ = model.recurrent_prepared(h, meta, None)
                    if d in sched:
                        h[loc, bank] = (
                            h[loc, bank].float() + setting[3] * shifts[d][arm_idx]
                        ).to(h.dtype)
                    check(h)
                    if d == 5 or stage == "heldout":
                        save(h, setting, arm, d, "ordinary")
                        restored = h.clone()
                        restored[loc, bank] = clean[d][loc, bank]
                        if d == sched[0]:
                            assert torch.equal(restored, clean[d])
                        save(restored, setting, arm, d, "restored")
    return results


def run(stage, weights, shard, shards, model=None):
    rows = dataset()
    splits = split_groups(rows)
    halves = {
        "search": splits["dev"][:20],
        "confirm": splits["dev"][20:],
        "heldout": splits["heldout"],
    }
    if stage == "dev":
        settings = configs()
        groups = splits["dev"]
        rows = [r for r in rows if r["task"] == "bridge"]
    else:
        lock = json.loads((OUT / "decision.json").read_text())
        if not lock["winner"]:
            raise ValueError("The development bridge criterion did not pass.")
        assert (
            lock["split"] == splits
            and lock["inference_sha256"]
            == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        )
        settings = [tuple(lock["winner"])]
        groups = splits["heldout"]
    groups = set(groups[shard::shards])
    rows = sorted(
        [r for r in rows if r["group"] in groups],
        key=lambda r: (r["group"], r["id"], r["task"]),
    )
    tk = AutoTokenizer.from_pretrained(weights)
    if model is None:
        model = PackedPrompt(weights)
    output = {
        key: [] for key in (("search", "confirm") if stage == "dev" else ("heldout",))
    }
    for start in range(0, len(rows), 8):
        batch = compute(model, tk, rows[start : start + 8], settings, stage)
        for record in batch:
            key = next(k for k in output if record["group"] in halves[k])
            output[key].append(record)
        print(stage, min(start + 8, len(rows)), len(rows), flush=True)
    for key, records in output.items():
        path = OUT / f"{key}_{shard}_of_{shards}.csv"
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(records)
        tmp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["dev", "heldout"])
    p.add_argument("weights", type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    assert 0 <= a.shard < a.shards
    run(a.stage, a.weights, a.shard, a.shards)
