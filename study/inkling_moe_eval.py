"""MATH-500 direct answers at matched stored weights and controlled expert choices."""

import argparse
import fcntl
import hashlib
import json
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer

from convergence_infra_engine import InklingRunner

OUT = Path(__file__).resolve().parent / "results" / "inkling_moe"
DATA_SHA = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"
SUFFIX = r"Give only the final answer in \boxed{}."
PREFIX = r"\boxed{"
CAP = 96
BATCH = 10
ARMS = {
    "one": (1, 0),
    "two": (2, 0),
    "three": (3, 0),
    "reuse_first": (3, 1),
    "reuse_second": (3, 2),
}


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    os.replace(f.name, path)


def problems(path):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != DATA_SHA:
        raise ValueError("Expected the pinned HuggingFaceH4/MATH-500 test.jsonl")
    rows = [json.loads(x) for x in payload.splitlines()]
    assert len(rows) == len({r["unique_id"] for r in rows}) == 500
    return rows


def input_ids(tk, row):
    chat = tk.apply_chat_template(
        [{"role": "user", "content": row["problem"] + "\n" + SUFFIX}],
        tokenize=False,
        reasoning_effort="none",
    )
    return tk.encode(
        chat + "<|message_model|><|content_text|>" + PREFIX, add_special_tokens=False
    )


def pack(seqs, pad):
    width = max(map(len, seqs))
    ids = torch.tensor([[pad] * (width - len(s)) + s for s in seqs], device="cuda")
    mask = torch.tensor(
        [[0] * (width - len(s)) + [1] * len(s) for s in seqs], device="cuda"
    )
    return ids, mask, (mask.cumsum(1) - 1).clamp(min=0)


class Routes:
    """Anchor IDs at the same layer and token within a single forward, retain current scores."""

    def __init__(self, model):
        tm = model.model.language_model
        self.layers = list(
            tm.layers[tm.config.loop_layer_index_start : tm.config.loop_layer_index_end]
        )
        self.original = [layer.mlp.gate.forward for layer in self.layers]
        self.installed = False

    def install(self, anchor):
        self.anchor = anchor
        if self.installed:
            return
        for i, layer in enumerate(self.layers):
            layer.mlp.gate.forward = self.wrapper(i, layer.mlp.gate)
        self.installed = True

    def remove(self):
        for layer, forward in zip(self.layers, self.original):
            layer.mlp.gate.forward = forward
        self.installed = False

    def begin(self, batch, capture=False):
        self.step = [0] * len(self.layers)
        self.saved = [None] * len(self.layers)
        self.samples = [[] for _ in self.layers]
        self.batch = batch
        self.capture = capture

    def wrapper(self, i, gate):
        def routed(hidden):
            self.step[i] += 1
            visit = self.step[i]
            if self.anchor and visit > self.anchor:
                idx = self.saved[i]
                logits = F.linear(
                    hidden.float().reshape(-1, gate.hidden_dim), gate.weight
                )
                score = gate.score_fn(logits).gather(1, idx)
                weights = score / (score.sum(-1, keepdim=True) + 1e-20)
                result = logits, weights * gate.routed_scaling_factor, idx
            else:
                result = self.original[i](hidden)
                if visit == self.anchor:
                    self.saved[i] = result[2]
            if self.capture:
                self.samples[i].append(
                    result[2].reshape(self.batch, -1, gate.top_k)[:, -1].clone()
                )
            return result

        return routed

    def prompt_routes(self, depth):
        if self.step != [depth] * len(self.layers):
            raise ValueError(f"Unexpected visits: {self.step}")
        # [questions, physical middle layers, passes, selected IDs].
        return torch.stack(
            [torch.stack(v, dim=1) for v in self.samples], dim=1
        ).tolist()


def closed(text):
    # The assistant prefix already opened the outer box. Escaped literal braces
    # delimit set notation, not LaTeX groups.
    depth = 1
    escaped = False
    for i, ch in enumerate(text):
        if ch == "\\":
            escaped = not escaped
        else:
            if not escaped and ch in "{}":
                depth += 1 if ch == "{" else -1
                if depth == 0:
                    return i
            escaped = False
    return None


def load(weights, name):
    # Bind the human-readable arm name to the released config and tokenizer.
    manifest = json.loads((OUT / "weights.json").read_text())[name]["files_sha256"]
    for filename in ("config.json", "tokenizer.json", "chat_template.jinja"):
        if (
            hashlib.sha256((weights / filename).read_bytes()).hexdigest()
            != manifest[filename]
        ):
            raise ValueError(f"Checkpoint mismatch for {name}: {filename}")
    tokenizer = AutoTokenizer.from_pretrained(weights, padding_side="left")
    model = InklingRunner(weights.name, weights).model
    return tokenizer, model, Routes(model)


@torch.inference_mode()
def generate(model, tk, control, arm, seqs, *, capture_routes=True):
    depth, anchor = ARMS[arm]
    model.model.language_model.config.loop_num_passes = depth
    if capture_routes or anchor:
        control.install(anchor)
    n = len(seqs)
    first_routes = [None] * n
    ids, mask, pos = pack(seqs, model.generation_config.pad_token_id)
    stops = {
        model.generation_config.eos_token_id,
        tk.convert_tokens_to_ids("<|end_message|>"),
    }
    generated = [[] for _ in seqs]
    reasons = [None] * n
    answers = [""] * n
    cache = None
    torch.cuda.synchronize()
    start = time.perf_counter()
    for step in range(CAP):
        if control.installed:
            control.begin(n, capture=capture_routes and step == 0)
        out = model(
            input_ids=ids,
            cache=cache,
            attention_mask=mask,
            position_ids=pos,
            logits_to_keep=1,
            use_cache=True,
        )
        cache = out.cache
        tokens = out.logits[:, -1].argmax(-1)
        if capture_routes and step == 0:
            first_routes = control.prompt_routes(depth)
            if not anchor:
                control.remove()
        for j, tok in enumerate(tokens.tolist()):
            if reasons[j] is not None:
                continue
            generated[j].append(tok)
            text = tk.decode(
                generated[j],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            end = closed(text)
            if end is not None:
                reasons[j], answers[j] = "box", text[:end]
            elif tok in stops:
                reasons[j] = "stop"
        if all(reasons):
            break
        ids = tokens[:, None]
        pos = pos[:, -1:] + 1
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    control.remove()
    items = [
        dict(
            answer=a,
            stop=r or "cap",
            output_ids=g,
            prompt_routes=s,
            text=tk.decode(
                g, skip_special_tokens=False, clean_up_tokenization_spaces=False
            ),
        )
        for a, r, g, s in zip(answers, reasons, generated, first_routes)
    ]
    return items, elapsed


@contextmanager
def claim(path):
    locks = Path(tempfile.gettempdir()) / "loopreasoning-moe-claims"
    locks.mkdir(exist_ok=True)
    key = hashlib.sha256(str(path.resolve()).encode()).hexdigest()
    with (locks / key).open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--name", choices=["fixed", "variable"], required=True)
    p.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--batches", type=int, default=50)
    p.add_argument(
        "--offset", type=int, default=0, help="Rotate work order among workers."
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    if not 1 <= args.batches <= 50:
        p.error("--batches must be between 1 and 50")
    tk, model, control = load(args.weights, args.name)
    rows = problems(args.data)
    seqs = {r["unique_id"]: input_ids(tk, r) for r in rows}
    rows.sort(key=lambda r: (len(seqs[r["unique_id"]]), r["unique_id"]))
    jobs = [(arm, b) for b in range(args.batches) for arm in args.arms]
    k = args.offset % len(jobs)
    for arm, b in jobs[k:] + jobs[:k]:
        path = args.out / args.name / arm / f"{b:02}.json"
        with claim(path) as owned:
            if not owned or path.exists():
                continue
            batch = rows[b * BATCH : (b + 1) * BATCH]
            chosen = [seqs[r["unique_id"]] for r in batch]
            items, seconds = generate(model, tk, control, arm, chosen)
            for item, row, ids in zip(items, batch, chosen, strict=True):
                item.update(id=row["unique_id"], prompt_tokens=len(ids))
            save(
                path,
                dict(model=args.name, arm=arm, batch=b, seconds=seconds, items=items),
            )
            print(
                args.name,
                arm,
                b,
                f"{seconds:.2f}s",
                [len(x["output_ids"]) for x in items],
                flush=True,
            )


if __name__ == "__main__":
    main()
