"""An isolated message-only follow-up on the archived natural fork questions."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from bridge_fork import ACK, CUE, OUT as ARCHIVE, align, digest, get_rows, spec
from review2_inkling_interventions import (
    CONDITIONS,
    OUT,
    answers,
    checkpoint,
    forward,
    record,
    states,
    write,
)


def plain(tk, stem, query=None, options=None):
    intro = "Identify the entity. Give only its name.\n"
    prefix = intro + stem + CUE + " " + ACK + "\n"
    text = prefix
    if query is not None:
        opts = "\n".join(f"{c}. {x}" for c, x in zip("ABCDE", options, strict=True))
        text += query + "\n" + opts + "\nGive only the letter." + CUE
    enc = tk(text, add_special_tokens=False, return_offsets_mapping=True)
    start, end = len(intro), len(intro) + len(stem)
    ps = [j for j, (a, b) in enumerate(enc.offset_mapping) if a < end and b > start]
    n = len(tk.encode(prefix, add_special_tokens=False))
    r = dict(ids=enc.input_ids, stem=ps, tail=list(range(ps[-1] + 1, n)))
    if query is not None:
        ids, r["letters"] = answers(tk, text, False)
        assert ids == r["ids"]
    return r


def batches(pairs, tk, chat, sha):
    fmt = spec if chat else plain
    for start in range(0, len(pairs), 4):
        rows = list(get_rows(pairs[start : start + 4]))
        stems = list(dict.fromkeys(x["own"] for x in rows))
        src = [fmt(tk, s) for s in stems]
        dst = [fmt(tk, r["own"], r["q"], r["options"]) for r in rows]
        pos, seeds = [], []
        info = []
        for i, (s, r) in enumerate(zip(dst, rows, strict=True)):
            a, b = (stems.index(r[k]) for k in ("own", "donor"))
            assert s["ids"][: len(src[a]["ids"])] == src[a]["ids"]
            ps = align(s, src[a], src[b], "first")
            assert ps[0] == ps[1]
            pos.append([(i, ps[0]), (a, ps[1]), (b, ps[2])])
            seeds.append(
                int(digest(f"fork/{r['pair']}/{r['i']}/anchored/first/2")[:15], 16)
            )
            info.append({k: r[k] for k in ("group", "pair", "i", "task", "orig", "cf")})
        sha.update(json.dumps([info, src, dst, pos, seeds]).encode())
        yield src, dst, pos, seeds, info


def orthogonal(a, b, sizes, seeds):
    d = (b.float() - a.float()).view(len(a), 2, -1)
    noise = []
    for v, seed in zip(d.split(sizes), seeds, strict=True):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        g = torch.randn(v.shape, generator=gen, device="cuda")
        g -= ((g * v).sum(-1, True) / v.square().sum(-1, True).clamp_min(1e-20)) * v
        g *= v.norm(dim=-1, keepdim=True) / g.norm(dim=-1, keepdim=True).clamp_min(
            1e-20
        )
        noise.append(g)
    x = torch.cat(noise)
    torch.testing.assert_close(d.norm(dim=-1), x.norm(dim=-1))
    return (a.float() + x.flatten(1)).to(a.dtype)


def rows(model, inputs, stats, joint):
    offset = model.prelude_blocks * model.config.width
    bank = slice(offset, -1)
    for j, (src, dst, pos, seeds, info) in enumerate(inputs):
        seqs = [s["ids"] for s in src]
        if joint:
            # Prefix rows end at the acknowledgment. Only padding follows it.
            combined = [dict(s, letters=dst[0]["letters"]) for s in src] + dst
            width, hist, meta, read = forward(model, combined, stats, "fork")
            source = hist[2]
            n = width
        else:
            n = max(map(len, seqs))
            source = states(model, seqs, n, rounds=2)[1][2]
            width, hist, meta, read = forward(model, dst, stats, "fork")
        loc, own, other = [
            torch.tensor(
                [
                    i * w + k
                    for p in pos
                    for i, positions in [p[col]]
                    for k in positions
                ],
                device="cuda",
            )
            for col, w in enumerate((width, n, n))
        ]
        if joint:
            loc += len(src) * width
        assert loc.unique().numel() == len(loc)
        a, b = source[own, bank], source[other, bank]
        assert a.shape[1] == 2 * model.config.width
        equals = (a == hist[2][loc, bank]).all(1).split([len(p[0][1]) for p in pos])
        stats["fork"]["self_exact"] = stats["fork"].get("self_exact", 0) + int(
            torch.stack([e.all() for e in equals]).sum()
        )
        random = orthogonal(a, b, [len(p[0][1]) for p in pos], seeds)
        results = {"clean": read(hist[3]).tolist()}
        for name, tensor in (("self", a), ("donor", b), ("random", random)):
            h = hist[2].clone()
            h[loc, bank] = tensor
            assert torch.equal(h[loc, bank], tensor)
            assert torch.equal(h[:, :offset], hist[2][:, :offset]) and torch.equal(
                h[:, -1], hist[2][:, -1]
            )
            h, _ = model.recurrent_prepared(h, meta, None)
            assert torch.equal(h[:, :offset], hist[3][:, :offset]) and torch.equal(
                h[:, -1], hist[3][:, -1]
            )
            h[loc, bank] = hist[3][loc, bank]
            assert torch.equal(h[loc], hist[3][loc])
            results[name] = read(h).tolist()
        for i, x in enumerate(info):
            row = x.copy()
            for name, z in results.items():
                y = record(x, z[i + len(src) if joint else i])
                row[name], row[name + "_margin"] = y["pred"], y["margin"]
            yield row
        if j % 10 == 0:
            print("batch", j, flush=True)


def dataset():
    lock = json.loads((ARCHIVE / "frozen.json").read_text())
    path = ARCHIVE / "pairs.jsonl"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == lock["files"][path.name]
    pairs = list(map(json.loads, path.read_text().splitlines()))
    assert len(pairs) == 262 and len(set(p["group"] for p in pairs)) == 217
    return pairs


@torch.inference_mode()
def run(condition, path, joint):
    tk, model = checkpoint(condition, path)
    stats = {}
    sha = hashlib.sha256()
    inputs = batches(dataset(), tk, condition == "chat", sha)
    tag = "_joint" if joint else ""
    write(OUT / f"{condition}_fork{tag}.csv", rows(model, inputs, stats, joint), 1104)
    stats["fork"]["input_sha256"] = sha.hexdigest()
    (OUT / f"{condition}_fork{tag}_validation.json").write_text(
        json.dumps(stats, indent=2) + "\n"
    )
    print("complete", condition, stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("condition", choices=CONDITIONS)
    p.add_argument("weights", type=Path)
    p.add_argument("--joint-batch", action="store_true")
    args = p.parse_args()
    run(args.condition, args.weights, args.joint_batch)
