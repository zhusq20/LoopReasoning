"""Matched three-pass Inkling checkpoints on the locked review-2 interventions."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from data import DOMAINS, lookup
from restore_review_bridge import Capture, load, old
from review2_bridge import indices
from review2_inkling import CHECKPOINTS, OUT as PARENT
from review2_sites import control, LAYERS, GROUPS, regions

OUT = PARENT / "interventions"
CONDITIONS = ("base", "post", "chat")
PAD = 199998
R = 3


def checkpoint(condition, path):
    key = "base" if condition == "base" else "post"
    lock = CHECKPOINTS[key]
    for filename, digest in lock["files_sha256"].items():
        with (path / filename).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == digest, filename
    tk, lm = load(path)
    model = Capture(path, lm)
    assert model.tm.config.loop_num_passes == R and not model.config.is_varloop
    return tk, model


def prompt(tk, body, chat):
    if chat:
        return (
            tk.apply_chat_template(
                [dict(role="user", content=body)],
                tokenize=False,
                reasoning_effort="none",
            )
            + "<|message_model|><|content_text|>"
        )
    return body + "\nAnswer:"


def answers(tk, text, chat):
    ids = tk.encode(text, add_special_tokens=False)
    tails = [
        tk.encode(text + ("" if chat else " ") + s, add_special_tokens=False)
        for s in "ABCDE"
    ]
    assert all(t[:-1] == ids for t in tails) and len(set(t[-1] for t in tails)) == 5
    return ids, [t[-1] for t in tails]


def bridge_spec(tk, r, chat):
    if chat:
        return old.specs(tk, r["stem"], r["tail"])
    stem = "Consider this question: " + r["stem"]
    body = stem + old.REFERENCE
    text = prompt(
        tk,
        body
        + "\nNow select one answer. "
        + r["tail"]
        + "\nReply with the letter only.",
        False,
    )
    ids, letters = answers(tk, text, False)
    prefix = tk.encode(body, add_special_tokens=False)
    assert ids[: len(prefix)] == prefix
    enc = tk(text, add_special_tokens=False, return_offsets_mapping=True)

    def positions(start, end):
        result = [j for j, (_, b) in enumerate(enc.offset_mapping) if start < b <= end]
        assert result and enc.offset_mapping[result[-1]][1] == end
        return result

    return dict(
        ids=ids,
        prefix=prefix,
        letters=letters,
        stem=positions(len(stem) - len(r["stem"]), len(stem)),
        ref=positions(len(stem), len(body)),
    )


def states(model, seqs, width, rounds=R):
    ids = torch.tensor([s + [PAD] * (width - len(s)) for s in seqs], device="cuda")
    h = model.prefill(ids)
    history = {}
    for t in range(1, rounds + 1):
        meta = SimpleNamespace(
            positions=range(ids.numel()), graph_variant="first" if t == 1 else "later"
        )
        h, _ = model.recurrent_prepared(h, meta, None)
        history[t] = h
    return ids, history, meta


def forward(model, specs, stats, task):
    seqs = [s["ids"] for s in specs]
    lengths = [len(s) for s in seqs]
    width = max(lengths)
    ids, history, meta = states(model, seqs, width)
    ends = torch.tensor(lengths, device="cuda") - 1
    last = ends + torch.arange(len(seqs), device="cuda") * width
    letters = torch.tensor([s["letters"] for s in specs], device="cuda")

    def read(h):
        logits = old.read(model, h, meta, last, letters)
        assert torch.isfinite(logits).all()
        return logits

    if task not in stats:
        unique, inv = ends.unique(sorted=True, return_inverse=True)
        ref = model.lm(
            input_ids=ids, logits_to_keep=unique, use_cache=False
        ).logits.float()
        hidden = model.coda_hidden_prepared(history[R], meta, None).view(
            len(seqs), width, -1
        )
        z = model.lm.logit_softcap(model.lm.lm_head(hidden[:, unique]).float())
        torch.testing.assert_close(ref, z, rtol=1e-5, atol=1e-5)
        expected = ref[torch.arange(len(seqs), device="cuda"), inv].gather(1, letters)
        actual = read(history[R])
        stats[task] = dict(
            n=len(seqs),
            max_error=float((ref - z).abs().max()),
            choices_changed=int((actual.argmax(1) != expected.argmax(1)).sum()),
            max_letter_error=float((actual - expected).abs().max()),
        )
        print(task, stats[task], flush=True)
    return width, history, meta, read


def record(info, values):
    pred = max(range(5), key=values.__getitem__)
    return dict(pred=pred, margin=values[info["cf"]] - values[info["orig"]])


def clean_rows(info, history, read):
    rows = []
    for d, h in history.items():
        scores = read(h).tolist()
        for x, z in zip(info, scores, strict=True):
            rows.append(dict(**x, loop=d, **record(x, z)))
    return rows


def component_rows(model, hist, meta, read, take, give, final, info, baseline):
    split = model.prelude_blocks * model.config.width
    assert torch.equal(hist[2][take, -1], hist[2][give, -1])
    for part, span in (
        ("fixed", slice(None, split)),
        ("messages", slice(split, -1)),
        ("both", slice(None, -1)),
    ):
        h = hist[2].clone()
        h[take, span] = hist[2][give, span]
        if part == "messages":
            assert torch.equal(h[:, :split], hist[2][:, :split])
        elif part == "fixed":
            assert torch.equal(h[:, split:], hist[2][:, split:])
        else:
            assert torch.equal(h[take], hist[2][give])
        h, _ = model.recurrent_prepared(h, meta, None)
        h[take] = hist[3][take]
        scores = read(h).tolist()
        for i in final:
            result = record(info[i], scores[i])
            yield dict(
                **info[i],
                part=part,
                clean=baseline[i]["pred"],
                clean_margin=baseline[i]["margin"],
                swap=result["pred"],
                swap_margin=result["margin"],
            )


def bridge(tk, model, chat, stats, normal, digest, *, components=False):
    lock = json.loads((old.OUT / "selection.json").read_text())
    assert (
        hashlib.sha256(Path(old.__file__).read_bytes()).hexdigest()
        == lock["inference_sha256"]
    )
    source = old.dataset()
    assert old.split_groups(source) == lock["split"]
    for part in range(4):
        groups = set(lock["split"]["heldout"][part::4])
        chunk = sorted(
            [r for r in source if r["group"] in groups],
            key=lambda r: (r["group"], r["id"], r["task"]),
        )
        for start in range(0, len(chunk), old.BATCH):
            rows = chunk[start : start + old.BATCH]
            specs = [bridge_spec(tk, r, chat) for r in rows]
            info = [
                dict(
                    group=r["group"],
                    id=r["id"],
                    task=r["task"],
                    orig=r["gold"],
                    cf=r["cf"],
                )
                for r in rows
            ]
            width, hist, meta, read = forward(model, specs, stats, "bridge")
            clean = clean_rows(info, hist, read)
            normal.extend(clean)
            baseline = clean[-len(rows) :]
            final = [i for i, r in enumerate(rows) if r["task"] == "final"]
            digest.update(json.dumps([info, specs]).encode())
            for site in ("question_reference", "instruction"):
                take, give, sizes = indices(tk, rows, specs, width, site)
                assert len(take) == len(take.unique()) and torch.equal(
                    take.sort().values, give.sort().values
                )
                digest.update(json.dumps([take.tolist(), give.tolist()]).encode())
                if components:
                    yield from component_rows(
                        model, hist, meta, read, take, give, final, info, baseline
                    )
                    break
                for restore in (0, 2, 3):
                    h = hist[1].clone()
                    for d in range(1, R + 1):
                        if d > 1:
                            h, _ = model.recurrent_prepared(h, meta, None)
                        h[take] = hist[d][take if restore and d >= restore else give]
                    direct = read(h).tolist()
                    h[take] = hist[R][take]
                    transmitted = read(h).tolist()
                    if restore == 0:
                        ablated = h
                    if restore == R:
                        assert torch.equal(ablated, h)
                    for i, size in zip(final, sizes, strict=True):
                        x = info[i]
                        out = dict(
                            **x,
                            site=site,
                            positions=size,
                            restore=restore,
                            clean=baseline[i]["pred"],
                            clean_margin=baseline[i]["margin"],
                        )
                        for view, z in [
                            ("direct", direct[i]),
                            ("transmitted", transmitted[i]),
                        ]:
                            y = record(x, z)
                            out[view] = y["pred"]
                            out[view + "_margin"] = y["margin"]
                        yield out
        print("bridge", part + 1, flush=True)


def site_inputs(tk, start, chat, labels):
    specs, info = [], []
    for i in range(start, min(start + GROUPS, 3000)):
        pair = list(lookup(3, 1000 + i, True))
        for j, r in enumerate(pair):
            text = prompt(
                tk,
                r["prompt"].removesuffix("\nAnswer:") + "\nReply with the letter only.",
                chat,
            )
            ids, letters = answers(tk, text, chat)
            if i >= 2500:
                assert [DOMAINS[k].index(r["chain"][k]) for k in (1, 2, 3)] == labels[
                    i, j
                ]
            specs.append(dict(ids=ids, letters=letters))
            info.append(dict(table=i, query=j, orig=r["gold"], cf=pair[1 - j]["gold"]))
    return specs, info


def suffix_regions(tk, ids, bounds, chat):
    tail = "\nReply with the letter only." + (
        "<|end_message|><|message_model|><|content_text|>" if chat else "\nAnswer:"
    )
    suffix = tk.encode(tail, add_special_tokens=False)
    start = len(ids) - len(suffix)
    assert ids[start:] == suffix and len(suffix) == 10
    options = list(bounds["options"])
    text = tk.decode(ids[options[0] : start])
    assert [line[:3] for line in text.splitlines()] == [c + ". " for c in "ABCDE"]
    parts = dict(
        options=options,
        answer=bounds["answer"],
        choices=range(options[0], start),
        cue=range(start, len(ids) - 1),
        suffix=range(start, len(ids)),
    )
    assert list(parts["choices"]) + list(parts["cue"]) == options
    return parts


def sites(tk, model, chat, stats, normal, digest, *, suffix=False):
    with gzip.open(LAYERS / "test_predictions.jsonl.gz", "rt") as f:
        labels = {(r["table"], r["query"]): r["gold"] for r in map(json.loads, f)}
    assert len(labels) == 1000
    offset = model.prelude_blocks * model.config.width
    for start in range(2500 // GROUPS * GROUPS, 3000, GROUPS):
        specs, info = site_inputs(tk, start, chat, labels)
        bounds = [
            regions(
                tk,
                specs[i]["ids"],
                specs[i + 1]["ids"],
                answer_marker="<|content_text|>" if chat else ":",
            )
            for i in range(0, len(specs), 2)
        ]
        if suffix:
            bounds = [
                suffix_regions(tk, specs[2 * j]["ids"], b, chat)
                for j, b in enumerate(bounds)
            ]
        width, hist, meta, read = forward(model, specs, stats, "sites")
        clean = clean_rows(info, hist, read)
        normal.extend(r for r in clean if r["table"] >= 2500)
        baseline = clean[-len(info) :]
        digest.update(json.dumps([info, specs]).encode())
        for j, site in enumerate(bounds[0]):
            positions = [
                i * width + p for i in range(len(specs)) for p in bounds[i // 2][site]
            ]
            digest.update(json.dumps(positions).encode())
            loc = torch.tensor(positions, device="cuda")
            donor = ((loc // width) ^ 1) * width + loc % width
            for t in (R,) if suffix else range(1, R + 1):
                base = hist[t][loc, :-1]
                change = hist[t][donor, :-1]
                seed_site = j + 2 if suffix else j
                random = control(
                    model, base, change, 121405 + start * 20 + 5 * seed_site + t
                )
                results = {}
                for arm, replacement in [("swap", change), ("random", random)]:
                    h = hist[t].clone()
                    h[loc, :-1] = replacement
                    for d in range(t + 1, R + 1):
                        h, _ = model.recurrent_prepared(h, meta, None)
                        if d == t + 1:
                            h[loc, :offset] = hist[d][loc, :offset]
                    results[arm] = read(h).tolist()
                for i, x in enumerate(info):
                    if x["table"] < 2500:
                        continue
                    row = dict(
                        **x,
                        site=site,
                        loop=t,
                        clean=baseline[i]["pred"],
                        clean_margin=baseline[i]["margin"],
                    )
                    for arm, z in results.items():
                        result = record(x, z[i])
                        row[arm] = result["pred"]
                        row[arm + "_margin"] = result["margin"]
                    yield row
        if start % 64 == 0:
            print("sites", start, flush=True)


def write(dest, rows, n):
    tmp = dest.with_suffix(".tmp")
    count = 0
    with tmp.open("w", newline="") as f:
        for row in rows:
            if not count:
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            count += 1
    assert count == n, (dest, count, n)
    tmp.replace(dest)


@torch.inference_mode()
def run(condition, path, suffix=False, template_path=None, components=False):
    tk, model = checkpoint(condition, path)
    stats = {}
    if components:
        assert not suffix and not template_path and condition in ("base", "post")
        digest = hashlib.sha256()
        stream = bridge(tk, model, False, stats, [], digest, components=True)
        write(OUT / f"{condition}_components.csv", stream, 528)
        stats["bridge"]["input_sha256"] = digest.hexdigest()
        (OUT / f"{condition}_components_validation.json").write_text(
            json.dumps(stats, indent=2) + "\n"
        )
        print("complete", condition, "components", stats, flush=True)
        return
    if suffix:
        if template_path:
            assert condition == "base"
            from transformers import AutoTokenizer

            fmt = template_path / "chat_template.jinja"
            assert (
                hashlib.sha256(fmt.read_bytes()).hexdigest()
                == CHECKPOINTS["post"]["files_sha256"][fmt.name]
            )
            tk.chat_template = AutoTokenizer.from_pretrained(
                template_path
            ).chat_template
            condition = "basechat"
        normal = []
        digest = hashlib.sha256()
        stream = sites(
            tk,
            model,
            condition in ("basechat", "chat"),
            stats,
            normal,
            digest,
            suffix=True,
        )
        write(OUT / f"{condition}_suffix.csv", stream, 5000)
        stats["sites"]["input_sha256"] = digest.hexdigest()
        (OUT / f"{condition}_suffix_validation.json").write_text(
            json.dumps(stats, indent=2) + "\n"
        )
        print("complete", condition, "suffix", stats, flush=True)
        return
    assert not template_path
    for fn, n, k in [(bridge, 1056, 1056), (sites, 12000, 3000)]:
        task = fn.__name__
        normal = []
        digest = hashlib.sha256()
        write(
            OUT / f"{condition}_{task}.csv",
            fn(tk, model, condition == "chat", stats, normal, digest),
            n,
        )
        write(OUT / f"{condition}_{task}_clean.csv", normal, k)
        stats[task]["input_sha256"] = digest.hexdigest()
        (OUT / f"{condition}_validation.json").write_text(
            json.dumps(stats, indent=2) + "\n"
        )
        print("complete", condition, task, n, k, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("condition", choices=CONDITIONS)
    p.add_argument("weights", type=Path)
    p.add_argument("--suffix", action="store_true")
    p.add_argument("--template-path", type=Path)
    p.add_argument("--components", action="store_true")
    a = p.parse_args()
    run(a.condition, a.weights, a.suffix, a.template_path, a.components)
