"""Patch the state after a first-hop question, before a second relation is visible."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer
from data import ROOT
from inkling_batch import PackedPrompt
from score_loop_evidence import OUT, write_csv


def cases():
    groups = defaultdict(lambda: defaultdict(dict))
    for line in (ROOT / "data/natural_chains.jsonl").read_text().splitlines():
        r = json.loads(line)
        groups[r["group"]][r["case_id"]][r["arm"]] = r
    for group, pair in groups.items():
        a, b = pair.values()
        for receiver, donor in ((a, b), (b, a)):
            first = receiver["fact1"]
            second = receiver["fact2"]
            other = donor["fact1"]
            orig = second["prompt"][: second["query_end"]]
            names = {first["options"][first["gold"]], first["chain"][0][-1]}
            pattern = "|".join(
                re.escape(n) for n in sorted(names, key=lambda s: (-len(s), s))
            )
            suffix, n = re.subn(
                r"(?<!\w)(?:" + pattern + r")(?!\w)", "that entity", orig, flags=re.I
            )
            if n != 1:
                continue
            for task, tail, row, cf in (
                ("bridge", "Which entity answers that question?", first, other),
                ("final", suffix, second, donor["fact2"]),
            ):
                assert row["options"] == cf["options"] and row["gold"] != cf["gold"]
                yield dict(
                    group=group,
                    id=first["case_id"],
                    task=task,
                    stem=first["prompt"][: first["query_end"]],
                    donor=other["prompt"][: other["query_end"]],
                    tail=tail
                    + "\n"
                    + "\n".join(
                        f"{chr(65 + j)}. {opt}" for j, opt in enumerate(row["options"])
                    ),
                    gold=row["gold"],
                    cf=cf["gold"],
                )


def inputs(tk, rows):
    seqs, sites, letters = [], [], []
    for key in ("stem", "donor"):
        for r in rows:
            q = "Consider this question: " + r[key]
            body = (
                q
                + "\nNow select one answer. "
                + r["tail"]
                + "\nReply with the letter only."
            )
            text = (
                tk.apply_chat_template(
                    [dict(role="user", content=body)],
                    tokenize=False,
                    reasoning_effort="none",
                )
                + "<|message_model|><|content_text|>"
            )
            enc = tk(text, add_special_tokens=False, return_offsets_mapping=True)
            stop = text.index(body) + len(q)
            site = max(
                i for i, (a, b) in enumerate(enc.offset_mapping) if 0 < b <= stop
            )
            assert enc.offset_mapping[site][1] == stop
            seqs.append(enc.input_ids)
            sites.append(site)
            choices = [tk.encode(text + c, add_special_tokens=False) for c in "ABCDE"]
            assert all(z[:-1] == enc.input_ids for z in choices)
            letters.append([z[-1] for z in choices])
    return seqs, sites, letters


@torch.inference_mode()
def run(path):
    tk = AutoTokenizer.from_pretrained(path)
    model = PackedPrompt(path)
    offset = model.prelude_blocks * model.config.width
    data = list(cases())
    out = []
    rng = torch.Generator(device="cuda").manual_seed(19074)
    for start in range(0, len(data), 8):
        rows = data[start : start + 8]
        seqs, sites, letters = inputs(tk, rows)
        length = max(map(len, seqs))
        n = len(rows)
        ids = torch.tensor(
            [s + [tk.eos_token_id] * (length - len(s)) for s in seqs], device="cuda"
        )
        loc = torch.tensor([j * length + s for j, s in enumerate(sites)], device="cuda")
        ends = torch.tensor(
            [j * length + len(s) - 1 for j, s in enumerate(seqs)], device="cuda"
        )
        letters = torch.tensor(letters, device="cuda")
        state = model.prefill(ids)
        cache = {}
        later = SimpleNamespace(positions=range(ids.numel()), graph_variant="later")
        for t in range(1, 6):
            meta = SimpleNamespace(
                positions=range(ids.numel()),
                graph_variant="first" if t == 1 else "later",
            )
            state, _ = model.recurrent_prepared(state, meta, None)
            if t in (1, 3):
                cache[t] = state

        def read(h):
            after = model.coda_hidden_prepared(h, later, None)[ends]
            logits = model.lm.logit_softcap(model.lm.lm_head(after).float()).gather(
                1, letters
            )
            return logits

        def record(t, arm, z):
            for r, vec in zip(rows, z.tolist(), strict=True):
                out.append(
                    dict(
                        group=r["group"],
                        id=r["id"],
                        task=r["task"],
                        patch_loop=t,
                        arm=arm,
                        original=r["gold"],
                        counterfactual=r["cf"],
                        prediction=max(range(5), key=vec.__getitem__),
                        cf_margin=vec[r["cf"]] - vec[r["gold"]],
                    )
                )

        base = read(state)
        record(0, "clean", base[:n])
        record(0, "input_swap", base[n:])
        for t, h in cache.items():
            recipient = h[loc[:n], offset:-1].float()
            delta = h[loc[n:], offset:-1].float() - recipient
            sham = torch.randn(delta.shape, device="cuda", generator=rng)
            sham = sham - (sham * delta).sum(
                1, keepdim=True
            ) * delta / delta.square().sum(1, keepdim=True).clamp_min(1e-20)
            sham *= delta.norm(dim=1, keepdim=True) / sham.norm(dim=1, keepdim=True)
            for arm, change in (("donor", delta), ("orthogonal", sham)):
                patched = h.clone()
                patched[loc[:n], offset:-1] = (recipient + change).to(h.dtype)
                if arm == "donor":
                    torch.testing.assert_close(
                        patched[loc[:n], offset:-1],
                        h[loc[n:], offset:-1],
                        rtol=0,
                        atol=0,
                    )
                for _ in range(t + 1, 6):
                    patched, _ = model.recurrent_prepared(patched, later, None)
                record(t, arm, read(patched)[:n])
        if start % 80 == 0:
            print(start, len(data), flush=True)
    write_csv(OUT / "natural_bridge_patch.csv", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    run(p.parse_args().weights)
