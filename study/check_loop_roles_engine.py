"""Engine checks A-C from LOOP_ROLES_PLAN.md: agreement with archived runs, seeded init, steering, gradient."""
import argparse
import gzip
import json

import torch

from loop_roles_data import answer_tokens, load_items
from loop_roles_engine import Engine
from token_positions import prompt_text

DEST = "results/loop_roles"


def main(a):
    e = Engine(a.model)  # weights must stay ordinary tensors for exit_grad
    with torch.inference_mode():
        checks(a, e)


def checks(a, e):
    out = {}
    archived = {}
    for line in gzip.open(f"results/token_positions/{a.model}.jsonl.gz", "rt"):
        r = json.loads(line)
        if r["mode"] == "direct":
            archived[r["id"]] = r
    items = [r for r in load_items() if r["dataset"] == "GSM8K" and r["steps"] == 2][:a.n]
    # Prompt ids built here equal the archived direct-answer prompts.
    seqs, same = [], 0
    for r in items:
        prompt = prompt_text(r["question"], "direct", a.model, e.tk)
        ids, ans = answer_tokens(e.backend, prompt, r["values"][-1])
        seqs.append(ids)
        same += ids == archived[r["id"]]["ids"]
    out["prompt_ids_equal"] = f"{same}/{len(items)}"
    # Check A: top-1 at the answer position for every archived loop.
    agree = total = 0
    seeds = [1301+i for i in range(len(seqs))]
    for s in range(0, len(seqs), a.batch):
        chunk = seqs[s:s+a.batch]
        read = [[len(x)-1] for x in chunk]
        tops = [[] for _ in chunk]
        for k, (z, h) in enumerate(e.run(chunk, e.R, read, seeds[s:s+a.batch]), 1):
            for i, zi in enumerate(z):
                tops[i].append(int(zi[0].argmax()))
        for i, r in enumerate(items[s:s+a.batch]):
            ref = archived[r["id"]]["targets"][0]["top"]
            agree += sum(x == y for x, y in zip(tops[i], ref[:e.R]))
            total += e.R
    out["checkA_top1_agree"] = f"{agree}/{total}"
    # Check B: the same item inside two different batches.
    x = seqs[0]
    one = [z[0].clone() for z, _ in e.run([x], e.R, [[len(x)-1]], [7])]
    two = [z[1].clone() for z, _ in e.run([seqs[1], x, seqs[2]], e.R, [[len(seqs[1])-1], [len(x)-1], [len(seqs[2])-1]], [8, 7, 9])]
    out["checkB_max_abs_diff"] = max((p-q).abs().max().item() for p, q in zip(one, two))
    # Check C1: a zero steer changes nothing.
    zero = [z[0].clone() for z, h in e.run([x], e.R, [[len(x)-1]], [7], steer={1: [(0, len(x)-1, torch.zeros(1, device="cuda"))]})]
    out["checkC_zero_steer_diff"] = max((p-q).abs().max().item() for p, q in zip(one, zero))
    # Check C2: a small step along the exit gradient raises the logit difference at that loop.
    signs = []
    for i in range(8):
        x = seqs[i]
        k = max(1, e.R//2)
        z = [zz[0][0] for zz, _ in e.run([x], k, [[len(x)-1]], [7])][-1]
        tok_a, tok_b = z.topk(2).indices.tolist()
        with torch.inference_mode(False):
            g, h = e.exit_grad(x, k, 7, tok_a, tok_b)
        step = 0.02*h.norm()*g/g.norm()
        z2 = [zz[0][0] for zz, _ in e.run([x], k, [[len(x)-1]], [7], steer={k: [(0, len(x)-1, step)]})][-1]
        signs.append(float((z2[tok_b]-z2[tok_a])-(z[tok_b]-z[tok_a])))
    out["checkC_grad_step_gain"] = signs
    if e.family == "ink":
        out["ink_official_max_abs"] = e.verify_ink(seqs[:2], e.R)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--batch", type=int, default=8)
    main(ap.parse_args())
