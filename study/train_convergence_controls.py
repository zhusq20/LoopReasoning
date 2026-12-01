"""Cross input reinjection, pretraining text and training depth at matched token budgets."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "convergence_controls"
DOMAINS = ("wiki", "math")
FIRST_SEEDS = (11, 23, 37, 53)
REPEAT_SEEDS = (67, 79, 97, 109)
SEEDS = FIRST_SEEDS + REPEAT_SEEDS
LENGTH, BATCH, STEPS, WIDTH, VOCAB, NTEST = 64, 24, 256, 128, 2048, 64


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def prepare(args):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    def wiki(path, limit):
        result = []
        for batch in pq.ParquetFile(path).iter_batches(
            columns=["text"], batch_size=4096
        ):
            result.extend(
                s.strip() for s in batch.column(0).to_pylist() if len(s.strip()) >= 200
            )
            if len(result) >= limit:
                break
        return list(dict.fromkeys(result))[:limit]

    def math_text(path):
        rows = (json.loads(line) for line in path.read_text().splitlines())
        return list(
            dict.fromkeys(
                r["question"].strip() + "\n" + r["answer"].strip() for r in rows
            )
        )

    train = {"wiki": wiki(args.wiki_train, 12000), "math": math_text(args.math_train)}
    test = {"wiki": wiki(args.wiki_test, 5000), "math": math_text(args.math_test)}
    tokenizer_file = OUT / "tokenizer.json"
    if tokenizer_file.is_file():
        tok = Tokenizer.from_file(str(tokenizer_file))
    else:
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        trainer = trainers.BpeTrainer(
            vocab_size=VOCAB,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tok.train_from_iterator(
            ("\n".join(train[d])[:1_000_000] for d in DOMAINS), trainer=trainer
        )
        tok.save(str(tokenizer_file))
    assert tok.get_vocab_size() == VOCAB

    arrays = {}
    for domain in DOMAINS:
        documents = set(train[domain])
        rows = tok.encode_batch(train[domain])
        windows = np.array(
            [
                r.ids[i : i + LENGTH + 1]
                for r in rows
                for i in range(0, len(r.ids) - LENGTH, LENGTH + 1)
            ],
            dtype=np.uint16,
        )
        order = np.random.default_rng(810).permutation(len(windows))
        size = BATCH * STEPS
        arrays["train_" + domain] = windows[order[:size]]
        assert len(arrays["train_" + domain]) == size
        seen = {row.tobytes() for row in arrays["train_" + domain]}
        repeat = []
        for index in order[size:]:
            row = windows[index]
            if row.tobytes() not in seen:
                repeat.append(row)
                seen.add(row.tobytes())
            if len(repeat) == size:
                break
        assert len(repeat) == size
        arrays["repeat_" + domain] = np.stack(repeat)
        selected = []
        for i in np.random.default_rng(811).permutation(len(test[domain])):
            doc = test[domain][i]
            if doc in documents:
                continue
            ids = tok.encode(doc).ids
            if len(ids) <= LENGTH:
                continue
            # One initial prefix per held-out paragraph or question with its worked answer.
            row = np.array(ids[: LENGTH + 1], dtype=np.uint16)
            if row.tobytes() not in seen:
                selected.append(row)
                seen.add(row.tobytes())
            if len(selected) == NTEST:
                break
        assert len(selected) == NTEST
        arrays["test_" + domain] = np.stack(selected)
    for a, b in itertools.product(DOMAINS, repeat=2):
        assert set(map(bytes, arrays["train_" + a])).isdisjoint(
            map(bytes, arrays["test_" + b])
        )
        assert set(map(bytes, arrays["repeat_" + a])).isdisjoint(
            map(bytes, arrays["test_" + b])
        )
    args.cache.mkdir(parents=True, exist_ok=True)
    np.savez(args.cache / "windows.npz", **arrays)
    manifest = {
        "sources": {
            key: digest(getattr(args, key))
            for key in ("math_train", "math_test", "wiki_train", "wiki_test")
        },
        "tokenizer_sha256": digest(tokenizer_file),
        "windows": {
            key: hashlib.sha256(value.tobytes()).hexdigest()
            for key, value in arrays.items()
        },
        "train_steps": STEPS,
        "batch": BATCH,
        "context": LENGTH,
        "held_out_per_domain": NTEST,
        "seeds": SEEDS,
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    (OUT / "data.json").write_text(json.dumps(manifest, indent=2) + "\n")


class LoopLM(nn.Module):
    def __init__(self, reinject):
        super().__init__()
        self.reinject = reinject
        self.word = nn.Embedding(VOCAB, WIDTH)
        self.position = nn.Embedding(LENGTH, WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.attention_out = nn.Linear(WIDTH, WIDTH, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(WIDTH),
            nn.Linear(WIDTH, 4 * WIDTH),
            nn.GELU(),
            nn.Linear(4 * WIDTH, WIDTH),
        )
        self.readout = nn.Linear(WIDTH, VOCAB, bias=False)

    def input_state(self, ids):
        return F.layer_norm(
            self.word(ids)
            + self.position(torch.arange(ids.size(1), device=ids.device)),
            (WIDTH,),
        )

    def update(self, state, origin, depth):
        mixed = state + origin if self.reinject and depth > 1 else state
        x = F.layer_norm(mixed, (WIDTH,))
        b, n, _ = x.shape
        q, k, v = (
            self.qkv(x).view(b, n, 3, 4, WIDTH // 4).permute(2, 0, 3, 1, 4).unbind()
        )
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.attention_out(attended.transpose(1, 2).reshape(b, n, WIDTH))
        return F.layer_norm(x + self.ff(x), (WIDTH,))


@torch.no_grad()
def observe(model, windows):
    # Read distances before projection, in FP32. Record all independent test prefixes.
    ids = windows[:, :-1]
    origin = model.input_state(ids)
    state = origin
    by_depth = {}
    late = []
    for depth in range(1, 33):
        prev, state = state, model.update(state, origin, depth)
        delta = (state - prev).flatten(1).norm(dim=1) / prev.flatten(1).norm(dim=1)
        if depth >= 29:
            late.append(delta)
        if depth == 24:
            start = state
        if depth in (2, 4, 8, 16, 24, 28, 29, 30, 31, 32):
            scores = model.readout(state)
            loss = F.cross_entropy(
                scores.transpose(1, 2), windows[:, 1:], reduction="none"
            )
            by_depth[depth] = {
                "step": delta.cpu().tolist(),
                "nll": loss.mean(1).cpu().tolist(),
                "top": scores[:, -1].argmax(1).cpu().tolist(),
            }
    net = (state - start).flatten(1).norm(dim=1) / start.flatten(1).norm(dim=1)
    return {
        "rounds": by_depth,
        "late_step": torch.stack(late).mean(0).cpu().tolist(),
        "net_24_32": net.cpu().tolist(),
    }


def run(args):
    arrays = np.load(args.cache / "windows.npz")
    manifest = json.loads((OUT / "data.json").read_text())
    for name, a in arrays.items():
        assert hashlib.sha256(a.tobytes()).hexdigest() == manifest["windows"][name]
    test = (
        torch.from_numpy(np.concatenate([arrays["test_" + d] for d in DOMAINS]))
        .long()
        .cuda()
    )
    torch.set_float32_matmul_precision("highest")
    for seed, domain, inject, schedule in itertools.product(
        args.seeds, DOMAINS, (False, True), ("four", "two_six")
    ):
        dst = OUT / f"{seed}_{domain}_{int(inject)}_{schedule}.json"
        if dst.exists():
            continue
        torch.manual_seed(seed)
        model = LoopLM(inject).cuda()
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=0.001,
            betas=(0.9, 0.95),
            weight_decay=0.01,
            fused=True,
        )
        rng = np.random.default_rng(seed + 100)
        order = rng.permutation(STEPS * BATCH).reshape(STEPS, BATCH)
        source = "train_" if seed in FIRST_SEEDS else "repeat_"
        train = torch.from_numpy(arrays[source + domain][order]).long().cuda()
        first = rng.choice([2, 6], STEPS // 2)
        depths = (
            np.stack([first, 8 - first], axis=1).ravel()
            if schedule == "two_six"
            else np.full(STEPS, 4)
        )
        assert sum(depths) == STEPS * 4
        rec = {
            "seed": seed,
            "corpus": domain,
            "reinject": inject,
            "schedule": schedule,
            "parameters": sum(p.numel() for p in model.parameters()),
            "gpu": torch.cuda.get_device_name(),
            "observations": {0: observe(model, test)},
        }
        for step, (window, depth) in enumerate(zip(train, depths), 1):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                origin = state = model.input_state(window[:, :-1])
                for r in range(1, int(depth) + 1):
                    state = model.update(state, origin, r)
                loss = F.cross_entropy(
                    model.readout(state).flatten(0, 1), window[:, 1:].reshape(-1)
                )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            if step in (STEPS // 2, STEPS):
                rec["observations"][step] = observe(model, test)
        tmp = dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, separators=(",", ":"), allow_nan=False))
        tmp.replace(dst)
        print(dst.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train"))
    parser.add_argument(
        "--cache", type=Path, default=Path("/tmp/loop_corpus_attribution")
    )
    parser.add_argument(
        "--wiki-train",
        type=Path,
        default=ROOT.parent.parent
        / "LoopKnowledge/data/wikitext/wikitext-103-raw-v1/train-00000-of-00002.parquet",
    )
    parser.add_argument("--wiki-test", type=Path)
    parser.add_argument("--math-train", type=Path)
    parser.add_argument(
        "--math-test", type=Path, default=ROOT / "data/gsm8k_test.jsonl"
    )
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    args.wiki_test = args.wiki_test or args.cache / "wiki_test.parquet"
    args.math_train = args.math_train or args.cache / "gsm8k_train.jsonl"
    if args.action == "prepare":
        prepare(args)
    else:
        run(args)
