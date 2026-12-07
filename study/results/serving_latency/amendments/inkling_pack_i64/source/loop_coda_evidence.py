"""Observe the native recurrent boundary and pre-unembedding state on the same answers."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.stats import spearmanr
from score_loop_evidence import write_csv
from coda_trajectory import answer_prefix, rlt_steps
from score_more_math import REF, load

OUT = Path(__file__).resolve().parent / "results/loop_evidence"


def inkling_steps(model, rows, depth, pad, verify):
    width = max(len(r["ids"]) for r in rows)
    ids = torch.tensor(
        [r["ids"] + [pad] * (width - len(r["ids"])) for r in rows], device="cuda"
    )
    ends = torch.tensor(
        [i * width + len(r["ids"]) - 1 for i, r in enumerate(rows)], device="cuda"
    )
    state = model.prefill(ids)
    for d in range(1, depth + 1):
        meta = SimpleNamespace(
            positions=range(ids.numel()), graph_variant="first" if d == 1 else "later"
        )
        state, _ = model.recurrent_prepared(state, meta, None)
        before = state[ends, model.prelude_blocks * model.config.width : -1]
        after = model.coda_hidden_prepared(state, meta, None)
        logits = model.lm.logit_softcap(model.lm.lm_head(after[ends]).float())
        if verify and d == depth:
            model.tm.config.loop_num_passes = d
            full = model.lm.logit_softcap(
                model.lm.lm_head(after.reshape(*ids.shape, -1)).float()
            )
            native = model.lm(input_ids=ids, use_cache=False).logits.float()
            torch.testing.assert_close(full, native, atol=1e-5, rtol=1e-5)
            # The reduced GEMM can round differently in BF16. Record rankings from this path.
        yield logits, before.float(), after[ends].float()


def normalized_u_gram(a):
    centered = a - a.mean(0)
    gram = centered @ centered.T
    dimension = gram.trace() ** 2 / np.square(gram).sum()
    # Remove self-similarities and U-center the off-diagonal entries.
    np.fill_diagonal(gram, 0)
    s = gram.sum(1) / (len(a) - 2)
    gram -= s[:, None] + s[None, :] - s.sum() / (len(a) - 1)
    np.fill_diagonal(gram, 0)
    return dimension, gram / np.linalg.norm(gram)


def geometry(pairs, groups, records):
    groups = np.array(groups)
    rng = np.random.default_rng(4524)
    perms = []
    for _ in range(199):
        idx = np.arange(len(groups))
        for group in np.unique(groups):
            ix = np.where(groups == group)[0]
            idx[ix] = rng.permutation(ix)
        perms.append(idx)
    results = []
    observations = []
    prev = None
    for d, stacks in enumerate(pairs, 1):
        x, y = (np.concatenate(v).astype(np.float64) for v in stacks)
        row = dict(loop=d, n=len(x))
        centered_grams = []
        for name, a in (("core", x), ("coda", y)):
            rms = np.sqrt(np.mean(a * a, axis=1))
            row.update(
                {name + "_width": a.shape[1], name + "_rms_median": np.median(rms)}
            )
            dimension, gram = normalized_u_gram(a)
            row[name + "_participation_ratio"] = dimension
            centered_grams.append(gram)
        a, b = centered_grams
        row["debiased_linear_cka"] = (a * b).sum()
        row["within_group_shuffle_cka_median"] = np.median(
            [(a * b[np.ix_(idx, idx)]).sum() for idx in perms]
        )
        row["rho_core_coda_relative_step"] = row["rho_coda_step_gold_logp_change"] = (
            None
        )
        row["delta_cka"] = row["delta_shuffled_median"] = None
        moves = [np.full(len(x), np.nan), np.full(len(x), np.nan)]
        if prev is not None:
            moves = [
                np.linalg.norm(cur - old, axis=1) / np.linalg.norm(old, axis=1)
                for cur, old in zip((x, y), prev)
            ]
            gain = np.array(
                [r[d - 1]["gold_logp"] - r[d - 2]["gold_logp"] for r in records]
            )
            row["rho_core_coda_relative_step"] = spearmanr(*moves).statistic
            row["rho_coda_step_gold_logp_change"] = spearmanr(moves[1], gain).statistic
            da, db = [normalized_u_gram(cur - old)[1] for cur, old in zip((x, y), prev)]
            row["delta_cka"] = (da * db).sum()
            row["delta_shuffled_median"] = np.median(
                [(da * db[np.ix_(idx, idx)]).sum() for idx in perms]
            )
        for i, r in enumerate(records):
            observations.append(
                dict(
                    dataset=r[0]["dataset"],
                    id=r[0]["id"],
                    group=groups[i],
                    loop=d,
                    core_rms=np.sqrt(np.mean(x[i] ** 2)),
                    coda_rms=np.sqrt(np.mean(y[i] ** 2)),
                    core_relative_step=moves[0][i] if d > 1 else None,
                    coda_relative_step=moves[1][i] if d > 1 else None,
                )
            )
        results.append(row)
        prev = (x, y)
    write_csv(OUT / "coda_geometry.csv", results)
    write_csv(OUT / "coda_observations.csv", observations)


@torch.inference_mode()
def run(args):
    from tokenizers import Tokenizer

    ink = args.model.startswith("tml")
    par = args.model.startswith("parcae")
    if ink:
        from transformers import AutoTokenizer
        from inkling_batch import PackedPrompt

        tk = AutoTokenizer.from_pretrained(args.weights)
        model = PackedPrompt(args.weights)
    else:
        tk = Tokenizer.from_file(str(args.weights / "tokenizer.json"))
        if par:
            from parcae_prefill import ParcaePrefill

            model = ParcaePrefill(args.weights)
        else:
            from run import AutoModelForCausalLM

            model = AutoModelForCausalLM.from_pretrained(
                args.weights, device="cuda", dtype=torch.bfloat16
            ).eval()
    rows = load(args.model)
    for row in rows:
        encode, prompt, row["ids"] = answer_prefix(row["question"], True, tk, ink)
        assert encode(prompt + row["values"][-1]) == row["ids"] + [
            row["target_ids"][-1]
        ]
    depth = REF[args.model]
    pairs = [([], []) for _ in range(depth)]
    records = [[] for _ in rows]
    for start in range(0, len(rows), args.batch):
        batch = rows[start : start + args.batch]
        gold = torch.tensor([r["target_ids"][-1] for r in batch], device="cuda")
        steps = (
            inkling_steps(model, batch, depth, tk.eos_token_id, start == 0)
            if ink
            else ((z, h, None) for z, h in rlt_steps(model, batch, depth, par))
        )
        for d, (z, x, y) in enumerate(steps, 1):
            if ink:
                for dest, state in zip(pairs[d - 1], (x, y)):
                    dest.append(state.cpu().numpy())
            g = z.gather(1, gold[:, None])
            ranks = (
                (z > g).sum(1)
                + (
                    (z == g)
                    & (torch.arange(z.shape[1], device=z.device) < gold[:, None])
                ).sum(1)
                + 1
            )
            top = z.argmax(1)
            assert torch.equal(ranks == 1, top == gold)
            lp = (g[:, 0] - z.logsumexp(1)).tolist()
            for j, (rank, chosen) in enumerate(zip(ranks.tolist(), top.tolist())):
                r = batch[j]
                records[start + j].append(
                    dict(
                        model=args.model,
                        dataset=r["dataset"],
                        id=r["id"],
                        group=r["group"],
                        loop=d,
                        gold_rank=rank,
                        gold_logp=lp[j],
                        top_id=chosen,
                        archived_top_id=r["scores"][d - 1]["top_id"],
                    )
                )
    OUT.mkdir(exist_ok=True)
    write_csv(OUT / (args.model + "_ranks.csv"), [s for r in records for s in r])
    if ink:
        geometry(pairs, [r["group"] for r in rows], records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=REF)
    p.add_argument("weights", type=Path)
    p.add_argument("--batch", type=int, default=8)
    run(p.parse_args())
