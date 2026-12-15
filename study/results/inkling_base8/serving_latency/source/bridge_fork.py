"""Natural donor messages across a single loop boundary with relation-specific endpoints."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer
from bridge_transfer import features, read, digest
from inkling_batch import PackedPrompt
from build_bridge_fork import OUT

ACK = "I will remember that entity."
CUE = "\nAnswer:"
MODEL = "<|message_model|><|content_text|>"
NEUTRAL = "Which entity should be kept in mind?"
CONFIGS = (
    ("single", "anchored", "relay", "4"),
    ("prefix", "anchored", "first", "4"),
    ("repeated", "anchored", "relay", "1234"),
    ("neutral", "neutral", "relay", "4"),
)


def spec(tk, stem, query=None, options=None):
    u = "Identify the entity. Give only its name.\n" + stem + CUE
    start = (
        tk.apply_chat_template(
            [dict(role="user", content=u)], tokenize=False, reasoning_effort="none"
        )
        + MODEL
    )
    prefix = start + ACK + "<|end_message|>"
    if query is None:
        full = prefix
    else:
        tail = (
            query
            + "\n"
            + "\n".join(f"{c}. {v}" for c, v in zip("ABCDE", options))
            + "\nGive only the letter."
            + CUE
        )
        full = (
            tk.apply_chat_template(
                [
                    dict(role="user", content=u),
                    dict(role="assistant", content=ACK),
                    dict(role="user", content=tail),
                ],
                tokenize=False,
                reasoning_effort="none",
            )
            + MODEL
        )
        assert full.startswith(prefix)
    enc = tk(full, add_special_tokens=False, return_offsets_mapping=True)

    def span(left, right):
        pos = [
            j for j, (a, b) in enumerate(enc.offset_mapping) if a < right and b > left
        ]
        assert (
            pos
            and enc.offset_mapping[pos[0]][0] <= left
            and enc.offset_mapping[pos[-1]][1] >= right
        )
        return pos

    mainstart = full.index(stem, full.index(u))
    stempos = span(mainstart, mainstart + len(stem))
    firstcue = span(mainstart + len(stem), len(start))
    ackpos = span(len(start), len(prefix))
    k = full.index("that entity", len(start))
    ref = span(k, k + len("that entity"))
    ids = enc.input_ids
    assert ids[: firstcue[-1] + 1] == tk.encode(start, add_special_tokens=False)
    out = dict(
        ids=ids,
        stem=stempos,
        tail=firstcue + ackpos,
        cue=firstcue,
        ref=ref,
        open=firstcue[-1],
    )
    if query is not None:
        k = full.index("that entity", len(prefix))
        c = full.rindex(CUE)
        out.update(mention=span(k, k + len("that entity")), late=span(c, len(full)))
        letters = [tk.encode(full + a, add_special_tokens=False) for a in "ABCDE"]
        assert all(x[:-1] == ids for x in letters)
        out["letters"] = [x[-1] for x in letters]
    return out


def align(dst, own, other, site):
    specs = (dst, own, other)
    size = min(len(s["stem"]) for s in specs)
    pos = [s["stem"][-size:] + s["tail"] for s in specs]
    if site == "relay":
        for arr, s in zip(pos, specs):
            arr.extend(s["mention"] if s is dst else s["ref"])
            arr.extend(s["late"] if s is dst else s["cue"])
    assert len(set(map(len, pos))) == 1 and len(pos[0]) == len(set(pos[0]))
    return pos


def get_rows(pairs):
    for p in pairs:
        for i in (0, 1):
            branches = [
                (
                    "bridge",
                    "Which name identifies that entity?",
                    p["bridge_options"],
                    p["bridge_keys"],
                )
            ]
            branches += [
                (r["id"], r["query"], p["final_options"], r["keys"])
                for r in p["relations"]
            ]
            for task, q, options, keys in branches:
                yield dict(
                    group=p["group"],
                    pair=p["pair"],
                    i=i,
                    task=task,
                    q=q,
                    options=options,
                    orig=keys[i],
                    cf=keys[1 - i],
                    own=p["stems"][i],
                    donor=p["stems"][1 - i],
                    name=p["bridges"][1 - i],
                )


def greedy_names(model, tk, items, cache):
    # The first token is read under the actual donor trajectory used for the swap.
    keys = list(
        dict.fromkeys(
            (text, first) for text, _, first in items if (text, first) not in cache
        )
    )
    lookup = {text: ids for text, ids, first in items}
    stops = set(tk.all_special_ids)
    if not keys:
        return
    generated = [[first] for _, first in keys]

    def done(g):
        return g[-1] in stops or "\n" in tk.decode(g)

    for _ in range(11):
        active = [j for j, g in enumerate(generated) if not done(g)]
        if not active:
            break
        seq = [lookup[keys[j][0]] + generated[j] for j in active]
        width = max(map(len, seq))
        ids = torch.tensor(
            [s + [tk.eos_token_id] * (width - len(s)) for s in seq], device="cuda"
        )
        h = model.prefill(ids)
        for d in range(1, 5):
            meta = SimpleNamespace(
                positions=range(ids.numel()),
                graph_variant="first" if d == 1 else "later",
            )
            h, _ = model.recurrent_prepared(h, meta, None)
        end = [j * width + len(s) - 1 for j, s in enumerate(seq)]
        state = model.coda_hidden_prepared(h, meta, None)[end]
        tops = (
            model.lm.logit_softcap(model.lm.lm_head(state).float()).argmax(1).tolist()
        )
        for j, t in zip(active, tops):
            generated[j].append(t)
    for key, g in zip(keys, generated):
        cache[key] = tk.decode(g, skip_special_tokens=True).split("\n")[0].strip()


@torch.inference_mode()
def compute(model, tk, rows, cache):
    src = {k: [spec(tk, r[k]) for r in rows] for k in ("own", "donor")}
    dest = {
        k: [spec(tk, stem(r), r["q"], r["options"]) for r in rows]
        for k, stem in (
            ("anchored", lambda r: r["own"]),
            ("neutral", lambda r: NEUTRAL),
            ("text", lambda r: "The entity identified is " + r["name"] + "."),
        )
    }
    n = max(len(s["ids"]) for v in [*src.values(), *dest.values()] for s in v)

    def history(sp):
        return features(model, [s["ids"] for s in sp], n, tk.eos_token_id)

    source = {k: history(v)[0] for k, v in src.items()}
    # Every fork reads the very same tensor row from each blinded source.
    canonical = {"dst": list(range(len(rows)))}
    for key in src:
        first_row = {}
        canonical[key] = [first_row.setdefault(r[key], i) for i, r in enumerate(rows)]
    entries = [i * n + s["open"] for i, s in zip(canonical["donor"], src["donor"])]
    meta = SimpleNamespace(positions=range(n * len(rows)), graph_variant="later")
    hs = model.coda_hidden_prepared(source["donor"][4], meta, None)[entries]
    first = model.lm.logit_softcap(model.lm.lm_head(hs).float()).argmax(1).tolist()
    greedy_names(
        model,
        tk,
        [
            (r["donor"], s["ids"][: s["open"] + 1], f)
            for r, s, f in zip(rows, src["donor"], first)
        ],
        cache,
    )
    offset = model.prelude_blocks * model.config.width
    bank = slice(offset, -1)
    records = []
    for context, sp in dest.items():
        clean, meta = history(sp)
        ends = torch.tensor(
            [i * n + len(s["ids"]) - 1 for i, s in enumerate(sp)], device="cuda"
        )
        letters = torch.tensor([s["letters"] for s in sp], device="cuda")

        def save(h, conf, arm, d, view):
            z = read(model, h, meta, ends, letters).tolist()
            for r, vals, token in zip(rows, z, first):
                records.append(
                    {k: r[k] for k in ("group", "pair", "i", "task", "orig", "cf")}
                    | dict(
                        config=conf,
                        arm=arm,
                        loop=d,
                        view=view,
                        pred=max(range(5), key=vals.__getitem__),
                        margin=vals[r["cf"]] - vals[r["orig"]],
                        donor_name=cache[r["donor"], token],
                    )
                )

        save(clean[5], context, "clean", 5, "ordinary")
        if context == "text":
            continue
        fixed = clean[1][:, :offset]
        flag = clean[1][:, -1]
        for conf, ctx, site, schedule in CONFIGS:
            if ctx != context:
                continue
            ps = [
                align(dst, s, v, site)
                for dst, s, v in zip(sp, src["own"], src["donor"])
            ]
            loc, own, other = [
                torch.tensor(
                    [i * n + j for i, p in zip(canonical[key], ps) for j in p[k]],
                    device="cuda",
                )
                for k, key in enumerate(("dst", "own", "donor"))
            ]
            writes = {}
            for boundary in map(int, schedule):
                a = source["own"][boundary][own, bank]
                b = source["donor"][boundary][other, bank]
                delta = (b.float() - a.float()).view(len(a), 2, -1)
                chunks = delta.split([len(p[0]) for p in ps])
                orth = []
                for r, v in zip(rows, chunks):
                    seed = int(
                        digest(
                            f"fork/{r['pair']}/{r['i']}/{context}/{site}/{boundary}"
                        )[:15],
                        16,
                    )
                    g = torch.randn(
                        v.shape,
                        generator=torch.Generator(device="cuda").manual_seed(seed),
                        device="cuda",
                    )
                    g -= (
                        (g * v).sum(-1, keepdim=True)
                        / v.square().sum(-1, keepdim=True).clamp_min(1e-20)
                    ) * v
                    g *= v.norm(dim=-1, keepdim=True) / g.norm(
                        dim=-1, keepdim=True
                    ).clamp_min(1e-20)
                    orth.append(g)
                writes[boundary] = {
                    "self": a,
                    "donor": b,
                    "orthogonal": (a.float() + torch.cat(orth).flatten(1)).to(a.dtype),
                }
            t = int(schedule[0])
            for arm in ("self", "donor", "orthogonal"):
                h = clean[t].clone()
                for d in range(t, 6):
                    if d > t:
                        h, _ = model.recurrent_prepared(h, meta, None)
                    if d in writes:
                        h[loc, bank] = writes[d][arm]
                        assert torch.equal(h[loc, bank], writes[d][arm])
                    assert torch.equal(h[:, :offset], fixed) and torch.equal(
                        h[:, -1], flag
                    )
                    if d in (4, 5):
                        save(h, conf, arm, d, "ordinary")
                        restored = h.clone()
                        restored[loc, bank] = clean[d][loc, bank]
                        if d == t:
                            assert torch.equal(restored, clean[d])
                        save(restored, conf, arm, d, "restored")
    return records


def run(weights, shard, shards, model=None):
    lock = json.loads((OUT / "frozen.json").read_text())
    for file, hashval in lock["files"].items():
        assert hashlib.sha256((OUT / file).read_bytes()).hexdigest() == hashval
    pairs = [json.loads(x) for x in (OUT / "pairs.jsonl").read_text().splitlines()]
    pairs = pairs[shard::shards]
    tk = AutoTokenizer.from_pretrained(weights)
    if model is None:
        model = PackedPrompt(weights)
    cache = {}
    dest = OUT / f"raw_{shard}_of_{shards}.csv"
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = None
        for i in range(0, len(pairs), 2):
            record = compute(model, tk, list(get_rows(pairs[i : i + 2])), cache)
            if writer is None:
                writer = csv.DictWriter(
                    f, fieldnames=list(record[0]), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerows(record)
            f.flush()
            print(min(i + 2, len(pairs)), len(pairs), flush=True)
    tmp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    run(a.weights, a.shard, a.shards)
