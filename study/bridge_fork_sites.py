"""Follow-up localization: hold the restoration mask fixed across message-writing sites."""

import argparse
import csv
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoTokenizer
from bridge_fork import OUT, PackedPrompt, spec, get_rows, align, features, read, digest
from build_bridge_fork import words, BAD

DEST = OUT / "sites"


def make_alternates(path):
    data = json.loads(path.read_text())
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == json.loads((OUT / "frozen.json").read_text())["mquake_sha256"]
    )
    pairs = [json.loads(x) for x in (OUT / "pairs.jsonl").read_text().splitlines()]
    old = {
        r["case_id"]
        for r in map(
            json.loads,
            (OUT.parent.parent / "data/natural_chains.jsonl").read_text().splitlines(),
        )
    }
    excluded = {s for p in pairs for s in p["subjects"]} | {
        r["orig"]["triples"][0][0] for r in data if r["case_id"] in old
    }
    truth = defaultdict(set)
    edges = {}
    aliases = defaultdict(set)
    for r in data:
        for (s, rel, b), (_, _, bn), h in zip(
            r["orig"]["triples"], r["orig"]["triples_labeled"], r["single_hops"]
        ):
            truth[s, rel].add(b)
            edges[s, rel, b] = h["question"]
            aliases[b].update(
                words(x) for x in [bn, h["answer"], *h["answer_alias"]] if x.strip()
            )
    incoming = defaultdict(lambda: defaultdict(list))
    for (s, rel, b), q in sorted(edges.items()):
        if s not in excluded and rel not in BAD and len(truth[s, rel]) == 1:
            incoming[b][rel].append((s, q))
    result = {}
    assigned = {}
    for p in pairs:
        a, b = p["bridge_ids"]
        available = set(incoming[a]) & set(incoming[b])
        forbidden = {v for k in (a, b) for v in aliases[k]} | {
            words(v) for r in p["relations"] for v in r["answers"]
        }
        combos = [
            (r, x, y)
            for r in available
            for x, y in itertools.product(incoming[a][r], incoming[b][r])
            if x[0] != y[0]
            and all(assigned.get(c, p["group"]) == p["group"] for c in [x[0], y[0]])
            and not any(v in words(q) for v in forbidden for q in (x[1], y[1]))
        ]
        if combos:
            r, x, y = min(
                combos,
                key=lambda item: (
                    item[0] != p["first_relation"],
                    digest(str((p["pair"], item))),
                ),
            )
            result[p["pair"]] = {
                "relation": r,
                "subjects": [x[0], y[0]],
                "stems": [x[1], y[1]],
            }
            for s in [x[0], y[0]]:
                assigned[s] = p["group"]
    DEST.mkdir(exist_ok=True)
    (DEST / "alternate_questions.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    )
    print("alternate first-question pairs", len(result))


@torch.inference_mode()
def compute(model, tk, rows, alt, cross):
    dst = [spec(tk, r["own"], r["q"], r["options"]) for r in rows]
    texts = {
        key: [
            alt[r["pair"]]["stems"][r["i"] if key == "own" else 1 - r["i"]]
            if cross
            else r[key]
            for r in rows
        ]
        for key in ("own", "donor")
    }
    subsets = {k: [spec(tk, x) for x in seq] for k, seq in texts.items()}
    n = max(len(s["ids"]) for allsp in [dst, *subsets.values()] for s in allsp)

    def hist(sp):
        return features(model, [s["ids"] for s in sp], n, tk.eos_token_id)

    src = {k: hist(sp)[0][4] for k, sp in subsets.items()}
    clean, meta = hist(dst)
    pos = {k: [seq.index(txt) for txt in seq] for k, seq in texts.items()}
    pos["dst"] = list(range(len(rows)))
    ends = torch.tensor(
        [i * n + len(s["ids"]) - 1 for i, s in enumerate(dst)], device="cuda"
    )
    letters = torch.tensor([s["letters"] for s in dst], device="cuda")
    offset = model.prelude_blocks * model.config.width
    bank = slice(offset, -1)
    idx = [
        align(v, x, y, "first")
        for v, x, y in zip(dst, subsets["own"], subsets["donor"])
    ]

    for sp in zip(dst, subsets["own"], subsets["donor"]):
        assert len({tuple(s["ids"][j] for j in s["tail"]) for s in sp}) == 1

    def locations(site):
        sets = []
        for v, g in zip(dst, idx):
            nt = len(v["tail"])
            sets.append(
                [
                    p if site == "first" else p[:-nt] if site == "stem" else p[-nt:]
                    for p in g
                ]
            )
        locs = [
            torch.tensor(
                [i * n + j for i, g in zip(pos[k], sets) for j in g[m]], device="cuda"
            )
            for m, k in enumerate(["dst", "own", "donor"])
        ]
        return locs, [len(g[0]) for g in sets]

    restore = locations("first")[0][0]
    result = []
    for site in ("first", "suffix") if cross else ("first", "stem", "suffix"):
        (loc, own, other), sizes = locations(site)
        a = src["own"][own, bank]
        b = src["donor"][other, bank]
        delta = (b.float() - a.float()).view(len(a), 2, -1)
        noise = []
        for r, v in zip(rows, delta.split(sizes)):
            g = torch.randn(
                v.shape,
                generator=torch.Generator(device="cuda").manual_seed(
                    int(
                        digest(f"fork/sites/{r['pair']}/{r['i']}/{site}/{cross}")[:15],
                        16,
                    )
                ),
                device="cuda",
            )
            g -= (
                (g * v).sum(-1, keepdim=True)
                / v.square().sum(-1, keepdim=True).clamp_min(1e-20)
            ) * v
            g *= v.norm(dim=-1, keepdim=True) / g.norm(dim=-1, keepdim=True).clamp_min(
                1e-20
            )
            noise.append(g)
        for arm, value in [
            ("self", a),
            ("donor", b),
            ("orthogonal", (a.float() + torch.cat(noise).flatten(1)).to(a.dtype)),
        ]:
            h = clean[4].clone()
            h[loc, bank] = value
            assert torch.equal(h[:, :offset], clean[4][:, :offset]) and torch.equal(
                h[:, -1], clean[4][:, -1]
            )
            h, _ = model.recurrent_prepared(h, meta, None)
            assert torch.equal(h[:, :offset], clean[5][:, :offset]) and torch.equal(
                h[:, -1], clean[5][:, -1]
            )
            h[restore, bank] = clean[5][restore, bank]
            z = read(model, h, meta, ends, letters)
            for r, p in zip(rows, z.argmax(1).tolist()):
                result.append(
                    {k: r[k] for k in ("group", "pair", "i", "task", "orig", "cf")}
                    | dict(
                        source="new_subject" if cross else "original",
                        site=site,
                        arm=arm,
                        pred=p,
                    )
                )
    return result


def run(weights, shard, shards, model=None):
    for f, h in json.loads((DEST / "lock.json").read_text()).items():
        assert hashlib.sha256((DEST / f).read_bytes()).hexdigest() == h
    pairs = [json.loads(x) for x in (OUT / "pairs.jsonl").read_text().splitlines()][
        shard::shards
    ]
    alt = json.loads((DEST / "alternate_questions.json").read_text())
    if model is None:
        model = PackedPrompt(weights)
    tk = AutoTokenizer.from_pretrained(weights)
    dest = DEST / f"raw_{shard}_of_{shards}.csv"
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = None
        for i in range(0, len(pairs), 2):
            subset = pairs[i : i + 2]
            records = compute(model, tk, list(get_rows(subset)), alt, False)
            extra = [p for p in subset if p["pair"] in alt]
            if extra:
                records.extend(compute(model, tk, list(get_rows(extra)), alt, True))
            if writer is None:
                writer = csv.DictWriter(
                    f, fieldnames=list(records[0]), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerows(records)
            f.flush()
    tmp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["data", "run"])
    p.add_argument("path", type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    if args.action == "data":
        make_alternates(args.path)
    else:
        run(args.path, args.shard, args.shards)
