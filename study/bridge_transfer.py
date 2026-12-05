"""Select a pre-follow-up patch on bridge questions, then replay the locked interventions."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer
from inkling_batch import PackedPrompt
from natural_bridge_patch import cases
from data import ROOT

OUT = ROOT / "results/bridge_transfer"
SITES = ("last", "reference", "question_reference")
MODES = ("messages", "pulse", "sustained")
SOURCES = ("implicit", "entity_only")
LOOPS = (1, 2, 3, 4)
REFERENCE = " Keep that entity in mind."
BATCH = 8


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def split_groups(rows):
    groups = sorted(
        {r["group"] for r in rows}, key=lambda g: digest("bridge-transfer-3771/" + g)
    )
    assert len(groups) == 128
    return {"dev": groups[:40], "heldout": groups[40:]}


def dataset():
    rows = list(cases())
    facts = {
        r["case_id"]: r
        for r in (
            json.loads(line)
            for line in (ROOT / "data/natural_chains.jsonl").read_text().splitlines()
        )
        if r["arm"] == "fact1"
    }
    for r in rows:
        rec = facts[r["id"]]
        donor = next(i for i in rec["pair"] if i != r["id"])
        for name, i in [("self", r["id"]), ("other", donor)]:
            fact = facts[i]
            r[name] = fact["options"][fact["gold"]]
    return rows


def specs(tk, stem, tail):
    body = "Consider this question: " + stem + REFERENCE
    body_full = (
        body + "\nNow select one answer. " + tail + "\nReply with the letter only."
    )
    full = (
        tk.apply_chat_template(
            [dict(role="user", content=body_full)],
            tokenize=False,
            reasoning_effort="none",
        )
        + "<|message_model|><|content_text|>"
    )
    enc = tk(full, add_special_tokens=False, return_offsets_mapping=True)
    end = full.index(body_full) + len(body)
    start = end - len(REFERENCE) - len(stem)

    def positions(left, right):
        pos = [i for i, (a, b) in enumerate(enc.offset_mapping) if left < b <= right]
        assert pos and enc.offset_mapping[pos[-1]][1] == right
        return pos

    stempos = positions(start, end - len(REFERENCE))
    ref = positions(end - len(REFERENCE), end)
    ids = enc.input_ids
    prefix = ids[: ref[-1] + 1]
    assert prefix == tk.encode(full[:end], add_special_tokens=False)
    letters = [tk.encode(full + c, add_special_tokens=False) for c in "ABCDE"]
    assert all(v[:-1] == ids for v in letters)
    return dict(
        ids=ids, prefix=prefix, stem=stempos, ref=ref, letters=[v[-1] for v in letters]
    )


def batch_specs(tk, rows):
    return {
        name: [specs(tk, stem(r), r["tail"]) for r in rows]
        for name, stem in [
            ("clean", lambda r: r["stem"]),
            ("implicit", lambda r: r["donor"]),
            ("named_self", lambda r: "The answer is " + r["self"] + "."),
            ("named_other", lambda r: "The answer is " + r["other"] + "."),
        ]
    }


def location(spans, site):
    refs = [s["ref"] for s in spans]
    assert len({tuple(s["ids"][j] for j in s["ref"]) for s in spans}) == 1
    if site == "last":
        return [r[-1:] for r in refs]
    if site == "reference":
        return refs
    size = min(len(s["stem"]) for s in spans)
    return [s["stem"][-size:] + ref for s, ref in zip(spans, refs)]


def features(model, seqs, n, pad):
    ids = torch.tensor([s + [pad] * (n - len(s)) for s in seqs], device="cuda")
    h = model.prefill(ids)
    history = {}
    for t in range(1, 6):
        meta = SimpleNamespace(
            positions=range(ids.numel()), graph_variant="first" if t == 1 else "later"
        )
        h, _ = model.recurrent_prepared(h, meta, None)
        history[t] = h
    return history, meta


def read(model, h, meta, ends, letters):
    after = model.coda_hidden_prepared(h, meta, None)[ends]
    return model.lm.logit_softcap(model.lm.lm_head(after).float()).gather(1, letters)


def seed_for(row, setting):
    # The same perturbation is used on the bridge and final branches for each direction.
    return int(digest("/".join(map(str, [row["id"], *setting])))[:15], 16)


@torch.inference_mode()
def compute(model, tk, rows, configs, stage):
    specs_by = batch_specs(tk, rows)
    n = max(len(s["ids"]) for arr in specs_by.values() for s in arr)
    pad = tk.eos_token_id
    letters = torch.tensor([s["letters"] for s in specs_by["clean"]], device="cuda")

    def endpoints(spec):
        return torch.tensor(
            [i * n + len(s["ids"]) - 1 for i, s in enumerate(spec)], device="cuda"
        )

    ends = endpoints(specs_by["clean"])
    offset = model.prelude_blocks * model.config.width
    states = {}
    records = []

    def save(z, source, site, t, mode, arm, d, view):
        for r, logits in zip(rows, z.tolist(), strict=True):
            a, b = r["gold"], r["cf"]
            records.append(
                dict(
                    group=r["group"],
                    id=r["id"],
                    task=r["task"],
                    source=source,
                    site=site,
                    patch_loop=t,
                    mode=mode,
                    arm=arm,
                    read_loop=d,
                    view=view,
                    original=a,
                    cf=b,
                    pred=max(range(5), key=logits.__getitem__),
                    margin=logits[b] - logits[a],
                )
            )

    for src in ("implicit", "named_self", "named_other"):
        spec = specs_by[src]
        states[src], meta = features(model, [s["prefix"] for s in spec], n, pad)
        if stage == "heldout":
            text_states, meta = features(model, [s["ids"] for s in spec], n, pad)
            save(
                read(model, text_states[5], meta, endpoints(spec), letters),
                src,
                "text",
                0,
                "text",
                "input",
                5,
                "ordinary",
            )
            del text_states
    clean, meta = features(model, [s["ids"] for s in specs_by["clean"]], n, pad)
    for d in range(1, 6) if stage == "heldout" else (5,):
        save(
            read(model, clean[d], meta, ends, letters),
            "clean",
            "none",
            0,
            "none",
            "clean",
            d,
            "ordinary",
        )
    for source, site, t, mode in configs:
        src_names = (
            ["clean", "implicit"]
            if source == "implicit"
            else ["clean", "named_other", "named_self"]
        )
        indices = [
            location([specs_by[k][i] for k in src_names], site)
            for i in range(len(rows))
        ]
        locs = [
            torch.tensor(
                [
                    i * n + p
                    for i, positions in enumerate(indices)
                    for p in positions[j]
                ],
                device="cuda",
            )
            for j in range(len(src_names))
        ]
        loc = locs[0]
        cols = slice(offset if mode == "messages" else 0, -1)
        base = clean[t][loc, cols].float()
        donor = states[src_names[1]][t][locs[1], cols].float()
        origin = (
            base
            if source == "implicit"
            else states["named_self"][t][locs[2], cols].float()
        )
        delta = donor - origin
        norms = []
        start = 0
        for r, indices_row in zip(rows, indices):
            count = len(indices_row[0])
            v = delta[start : start + count]
            gen = torch.Generator(device="cuda").manual_seed(
                seed_for(r, (source, site, t, mode))
            )
            # Match each position's injected norm, separately for fixed and mutable blocks.
            blocks = (
                [v]
                if mode == "messages"
                else list(v.split([offset, v.shape[-1] - offset], dim=1))
            )
            orth = []
            for block in blocks:
                noise = torch.randn(block.shape, device="cuda", generator=gen)
                noise -= (
                    (noise * block).sum(-1, keepdim=True)
                    / block.square().sum(-1, keepdim=True).clamp_min(1e-16)
                ) * block
                noise *= block.norm(dim=-1, keepdim=True) / noise.norm(
                    dim=-1, keepdim=True
                ).clamp_min(1e-16)
                orth.append(noise)
            norms.append(torch.cat(orth, dim=1))
            start += count
        for arm, shift in (("target", delta), ("orthogonal", torch.cat(norms))):
            h = clean[t].clone()
            if source == "implicit" and arm == "target":
                h[loc, cols] = donor.to(h.dtype)
                assert torch.equal(h[loc, cols], donor.to(h.dtype))
            else:
                h[loc, cols] = (base + shift).to(h.dtype)
            for d in range(t, 6):
                if d > t:
                    h, _ = model.recurrent_prepared(h, meta, None)
                    if mode == "pulse" and d == t + 1:
                        h[loc, :offset] = clean[d][loc, :offset]
                if stage == "heldout" or d == 5:
                    save(
                        read(model, h, meta, ends, letters),
                        source,
                        site,
                        t,
                        mode,
                        arm,
                        d,
                        "ordinary",
                    )
                if stage == "heldout":
                    # Prevent the coda from directly consulting edited prefix positions.
                    restored = h.clone()
                    restored[loc] = clean[d][loc]
                    save(
                        read(model, restored, meta, ends, letters),
                        source,
                        site,
                        t,
                        mode,
                        arm,
                        d,
                        "restored",
                    )
                    if d == t:
                        assert torch.equal(restored, clean[t])
    return records


def configs_all():
    return [
        (source, site, t, mode)
        for source in SOURCES
        for site in SITES
        for t in LOOPS
        for mode in MODES
    ]


def run(args):
    rows = dataset()
    splits = split_groups(rows)
    if args.stage == "dev":
        configs = configs_all()
        groups = splits["dev"]
        rows = [r for r in rows if r["task"] == "bridge"]
    else:
        lock = json.loads((OUT / "selection.json").read_text())
        assert lock["split"] == splits
        assert (
            lock["inference_sha256"]
            == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        )
        configs = [tuple(x) for x in lock["settings"]]
        groups = splits["heldout"]
    groups = set(groups[args.shard :: args.shards])
    rows = sorted(
        [r for r in rows if r["group"] in groups],
        key=lambda r: (r["group"], r["id"], r["task"]),
    )
    tk = AutoTokenizer.from_pretrained(args.weights)
    model = PackedPrompt(args.weights)
    dest = OUT / f"{args.stage}_{args.shard}_of_{args.shards}.csv"
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = None
        for j in range(0, len(rows), BATCH):
            out = compute(model, tk, rows[j : j + BATCH], configs, args.stage)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
                writer.writeheader()
            writer.writerows(out)
            f.flush()
            print(args.stage, j + len(rows[j : j + BATCH]), len(rows), flush=True)
    tmp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["dev", "heldout"])
    p.add_argument("weights", type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    assert 0 <= args.shard < args.shards
    OUT.mkdir(exist_ok=True)
    run(args)
