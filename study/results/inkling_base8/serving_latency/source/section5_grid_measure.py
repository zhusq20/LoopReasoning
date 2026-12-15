"""Measure released loop and plain decoder checkpoints on the frozen section-five corpus.

Each record holds one text, with physical layer executions in model order. Position
categories use teacher-forced targets. --per-source processes a deterministic pilot.
"""

import argparse
import bisect
import contextlib
import fcntl
import gzip
import io
import itertools
import json
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from early_late_families import ReleasedFamily
from early_late_loop_data import ROOT
from paper_depths import BASE, VAR_LOOPS

GRID = ROOT / "results/section5_grid"
LAYOUT = {
    "ouro-1.4b": (0, 24, 4),
    "ouro-2.6b": (0, 48, 4),
    "huginn-0125": (2, 4, 32),
    "parcae-770m": (6, 6, 8),
    "dory1.0-4b-bf16": (16, 40, 2),
    "inkling-2-mini": (6, 12, 3),
    BASE: (6, 12, 3),
    "tml-d24-varloop-research": (6, 12, VAR_LOOPS),
}
SUBSETS = (
    "all",
    "scored",
    "computed",
    "copy",
    "ordinary",
    "answer",
    "repeated_result",
    "final",
    "first_answer",
)
METRICS = (
    "update",
    "write_cos",
    "previous_write_cos",
    "previous_output_move",
    "entropy",
    "far",
    "sink",
    "paired_write_cos",
    "support",
    "control",
    "question",
    "prompt",
    "solution",
    "entry_update",
    "entry_cos",
)
PILOT = {"GSM8K": 11, "WikiText": 11, "2Wiki": 5, "MuSiQue": 5}


class Plain:
    def __init__(self, path):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.tk = self.tokenizer.backend_tokenizer
        self.bos = (
            self.tokenizer.encode("test")
            != self.tk.encode("test", add_special_tokens=False).ids
        )
        self.m = (
            AutoModelForCausalLM.from_pretrained(
                path, dtype=torch.bfloat16, attn_implementation="eager"
            )
            .eval()
            .cuda()
        )
        self.layers = list(self.m.model.layers)
        self.ink = self.seeded = self.dory = False

    def encode(self, text):
        return self.tokenizer.encode(text)


class IFM:
    def __init__(self, path):
        from early_late_ifm import Runner as Native

        self.native = Native(path)
        self.m = self.native.m
        self.tk = self.native.tk._tokenizer.backend_tokenizer
        self.bos = True
        self.ink = self.dory = self.seeded = False
        self.layers = list(self.m.layers)
        self.tied = path.name == "ouro"

    def encode(self, text):
        return self.native.tk.encode(text, True, False)

    def begin(self, ids, key, alternate):
        tokens = torch.tensor([ids], device="cuda")
        self.freqs = self.m.rope.get_freqs_cis(0, len(ids), tokens.device)
        return self.m.embed(tokens)

    def step(self, h, r):
        width = len(self.layers) // 4
        layers = self.layers if self.tied else self.layers[(r - 1) * width : r * width]
        for layer in layers:
            h, _, _ = layer(h, self.freqs, cache=None)
        return h

    def read(self, h, pos):
        return self.native.head(h)[0, pos].float()


class Text:
    def __init__(self, row, model):
        self.row = row
        enc = model.tk.encode(row["text"], add_special_tokens=False)
        tokens = model.encode(row["text"])
        offsets = ([(0, 0)] if model.bos else []) + enc.offsets
        assert len(tokens) == len(offsets) and tokens[int(model.bos) :] == enc.ids
        self.ids = tokens[:-1]
        self.targets = torch.tensor(tokens[1:], device="cuda")
        units = row["units"]
        ends = [u[1] for u in units]
        clean = np.ones(len(units), dtype=bool)
        by_unit = [[] for _ in units]
        for t, (a, b) in enumerate(offsets):
            if a == b:
                continue
            first = bisect.bisect_right(ends, a)
            last = bisect.bisect_left(ends, b)
            if last >= len(units):
                raise ValueError((row["id"], a, b))
            if first != last or t == 0:
                clean[first : last + 1] = False
            else:
                by_unit[first].append(t - 1)
        clean &= np.array([bool(u) for u in by_unit])
        self.clean = clean
        self.back = torch.tensor(
            [b > row["cut"] for a, b in offsets[1:]], device="cuda"
        )
        self.input_offsets = offsets[:-1]
        self.predict_offsets = offsets[1:]
        self.scored = np.array(
            [row["dataset"] == "WikiText" or b > row["cut"] for a, b, _ in units]
        )
        self.unit_classes = np.array([u[2] for u in units])
        self.scored_ids = np.flatnonzero(clean & self.scored)
        self.groups = [by_unit[i] for i in self.scored_ids]
        self.unit_tokens = torch.tensor(
            [t for g in self.groups for t in g], dtype=torch.long, device="cuda"
        )
        self.owners = torch.tensor(
            [i for i, g in enumerate(self.groups) for _ in g],
            dtype=torch.long,
            device="cuda",
        )
        self.mass = torch.zeros(len(SUBSETS), len(self.ids), device="cuda")
        self.mass[0].fill_(1 / len(self.ids))
        self.group_masks = []
        for k, name in enumerate(SUBSETS[1:], 1):
            selected = (
                self.scored_ids
                if name == "scored"
                else self.scored_ids[self.unit_classes[self.scored_ids] == name]
            )
            if name == "first_answer":
                first = np.flatnonzero(self.unit_classes == "answer")[:1]
                selected = first[self.clean[first]]
            self.group_masks.append(np.isin(self.scored_ids, selected))
            weights = np.zeros(len(self.ids), dtype=np.float32)
            for i in selected:
                weights[by_unit[i]] = 1 / (len(selected) * len(by_unit[i]))
            self.mass[k] = torch.as_tensor(weights)
        self.present = self.mass.sum(1) > 0

    def score(self, logits):
        logits = logits.float()
        token_loss = (
            logits.logsumexp(-1) - logits.gather(1, self.targets[:, None])[:, 0]
        )
        losses = token_loss.new_zeros(len(self.groups))
        losses.scatter_add_(0, self.owners, token_loss[self.unit_tokens])
        return losses, logits.argmax(-1)[self.unit_tokens]


class Runner:
    def __init__(self, name, path, fp32=False, alternate=False):
        self.name = name
        self.ifm = name in ("ifm-ouro", "ifm-d112", "ifm-d28")
        self.plain = name not in LAYOUT and name != "ifm-ouro"
        self.m = (
            IFM(path)
            if self.ifm
            else Plain(path)
            if self.plain
            else ReleasedFamily(name, path)
        )
        self.alternate = alternate
        if fp32:
            if self.m.ink:
                self.m.m.cpu()
                torch.cuda.empty_cache()
                self.m.m.lm.set_experts_implementation("eager")
                self.m.m.tm.float().cuda()
                self.m.m.lm.lm_head.float().cuda()
                self.m.m.lm.logit_softcap.float().cuda()
                self.m.m.readout_dtype = torch.float32
            else:
                self.m.m.float()
        if self.plain:
            self.edge, self.width, self.rounds = 0, len(self.m.layers) // 4, 4
            assert self.width * 4 == len(self.m.layers)
        else:
            self.edge, self.width, self.rounds = (
                (0, 28, 4) if self.ifm else LAYOUT[name]
            )
        self.grid = []
        for stage, rnd, indices in self.sequence():
            self.grid.extend((stage, rnd, i, j + 1) for j, i in enumerate(indices))
        self.where = None
        self.selected = set()
        self.handles = []

    def sequence(self):
        if self.plain:
            for r in range(4):
                yield "segment", r + 1, range(r * self.width, (r + 1) * self.width)
        else:
            yield "prelude", 0, range(self.edge)
            for r in range(self.rounds):
                yield "loop", r + 1, range(self.edge, self.edge + self.width)
            yield "coda", 0, range(self.edge + self.width, len(self.m.layers))

    def run(self, text, *, capture=False, checkpoints=False, restart=None, exits=False):
        self.capture = capture
        self.at = 0
        self.writes, self.outputs = {}, {}
        self.current = None
        self.entry = None
        self.pair = None
        self.stats = []
        exit_losses = []
        cache = {}
        if self.plain and not self.ifm:
            z = self.m.m(
                torch.tensor([text.ids], device="cuda"), use_cache=False
            ).logits[0]
        else:
            if restart is None:
                h = self.m.begin(text.ids, text.row["id"], self.alternate)
                first = 1
            else:
                first, h = restart
                self.at = self.edge + (first - 1) * self.width
            for r in range(first, self.rounds + 1):
                if checkpoints:
                    cache[r] = h
                if capture and self.m.seeded:
                    self.entry = self.m.view(h)
                old_h = h
                h = self.m.step(h, r)
                if self.m.ink and self.selected:
                    # One message slot per completed residual block. Its writer is the
                    # last core layer in the block. Preserve that slot across a skip.
                    blocks = self.m.m.config.block_layers
                    for j in range(blocks - 1, self.width, blocks):
                        index = self.edge + (r - 1) * self.width + j
                        if index in self.selected:
                            start = self.m.start + (j // blocks) * self.m.m.config.width
                            part = slice(start, start + self.m.m.config.width)
                            h[:, part] = self.masked(old_h[:, part], h[:, part])
                if exits and r < self.rounds:
                    save = self.at
                    self.observe = False
                    z = self.m.read(h, slice(None))
                    exit_losses.append(text.score(z)[0])
                    self.observe = True
                    self.at = save
            z = self.m.read(h, slice(None))
        if self.handles:
            assert self.at == len(self.grid), (self.name, self.at, len(self.grid))
        return z, cache, exit_losses

    def masked(self, original, value):
        if isinstance(self.where, torch.Tensor):
            assert (
                self.where.shape == self.text.back.shape
                and self.where.dtype == torch.bool
            )
            return torch.where(self.where[:, None], original.reshape_as(value), value)
        if self.where == "all":
            return original
        mask = self.text.back if self.where == "back" else ~self.text.back
        return torch.where(mask[:, None], original.reshape_as(value), value)

    def attention(self, prob, window):
        if not self.capture or not self.observe:
            return
        p = prob.float()[0]
        n = p.shape[-1]
        mass = p.sum(-1)
        conditional = p / mass.clamp_min(1e-30).unsqueeze(-1)
        idx = torch.arange(n, device=p.device)
        counts = idx + 1 if not window else (idx + 1).clamp_max(window)
        ent = torch.special.entr(conditional).sum(-1) / counts.clamp_min(2).log()
        valid = (counts > 1) & (mass > 0)
        ent = torch.where(valid, ent, torch.nan).nanmean(0)
        avg = p.mean(0)
        dist = idx[:, None] - idx
        self.current = {
            "entropy": ent,
            "far": (avg * ((dist > 32) & (idx > 0))).sum(-1),
            "sink": avg[:, 0] + ((1 - mass).mean(0) if self.m.ink else 0),
        }
        row = self.text.row
        if "passages" in row:
            regions = row["passages"] + [
                [row["question_start"], len(row["text"]), "question"]
            ]
            query = self.text.region_query
        elif row["dataset"] == "GSM8K":
            regions = [
                [0, row["cut"], "prompt"],
                [row["cut"], len(row["text"]), "solution"],
            ]
            query = self.text.back
        else:
            regions = []
        for kind in {reg[2] for reg in regions}:
            mass_k = avg @ self.text.region_keys[kind]
            self.current[kind] = torch.where(query, mass_k, torch.nan)

    def prepare(self, text):
        self.text = text
        row = text.row
        regions = row.get("passages", []) + (
            [[row["question_start"], len(row["text"]), "question"]]
            if "passages" in row
            else [[0, row["cut"], "prompt"], [row["cut"], len(row["text"]), "solution"]]
        )
        text.region_keys = {}
        for kind in {reg[2] for reg in regions}:
            spans = [(s, e) for s, e, k in regions if k == kind]
            text.region_keys[kind] = torch.tensor(
                [
                    any(b > s and a < e for s, e in spans) and b > a
                    for a, b in text.input_offsets
                ],
                device="cuda",
                dtype=torch.float32,
            )
        if "question_start" in row:
            text.region_query = torch.tensor(
                [b > row["question_start"] for a, b in text.input_offsets],
                device="cuda",
            )
        self.observe = True

    def hook(self, i):
        def collect(mod, args, kwargs, out):
            if not self.observe:
                return
            stage, r, physical, local = self.grid[self.at]
            assert i == physical, (self.name, self.at, i, physical)
            idx = self.at
            self.at += 1
            raw = args[0] if args else kwargs["hidden_states"]
            output = out[0] if isinstance(out, tuple) else out
            if idx in self.selected:
                changed = self.masked(raw, output)
                return (changed, *out[1:]) if isinstance(out, tuple) else changed
            if not self.capture:
                return
            x, y = (t.reshape(-1, t.shape[-1]).float() for t in (raw, output))
            delta = y - x
            vals = self.current or {}
            self.current = None

            def geom(d, base):
                return d.norm(dim=-1) / base.norm(dim=-1).clamp_min(
                    1e-12
                ), F.cosine_similarity(d, base)

            vals["update"], vals["write_cos"] = geom(delta, x)
            if self.entry is not None:
                base = self.entry.float().reshape_as(x)
                vals["entry_update"], vals["entry_cos"] = geom(x - base, base)
                self.entry = None
            if self.m.dory:
                if local % 2:
                    self.pair = x
                else:
                    vals["paired_write_cos"] = F.cosine_similarity(
                        y - self.pair, self.pair
                    )
            if stage == "loop":
                if i in self.writes:
                    vals["previous_write_cos"] = F.cosine_similarity(
                        delta, self.writes[i]
                    )
                    vals["previous_output_move"] = geom(
                        y - self.outputs[i], self.outputs[i]
                    )[0]
                self.writes[i], self.outputs[i] = delta, y
            data = torch.stack([vals[k] for k in vals])
            finite = torch.isfinite(data)
            weights = self.text.mass
            denom = finite.float() @ weights.T
            reduced = (data.nan_to_num() @ weights.T) / denom
            target = data.new_full((len(METRICS), len(SUBSETS)), torch.nan)
            target[[METRICS.index(k) for k in vals]] = reduced
            self.stats.append(target)

        return collect

    @contextlib.contextmanager
    def hooks(self):
        try:
            for i, layer in enumerate(self.m.layers):
                self.handles.append(
                    layer.register_forward_hook(self.hook(i), with_kwargs=True)
                )
                if (self.plain and not self.ifm) or self.m.ink:

                    def att(mod, args, out):
                        self.attention(out[1], getattr(mod, "sliding_window", None))

                    self.handles.append(layer.self_attn.register_forward_hook(att))
            if self.ifm:
                from xllm.modules import causal_attention

                original = causal_attention.F

                def capture_softmax(*args, **kwargs):
                    prob = original.softmax(*args, **kwargs)
                    self.attention(prob, None)
                    return prob

                causal_attention.F = SimpleNamespace(softmax=capture_softmax)
            elif not self.plain and not self.m.ink:
                self.m.att.observer = self.attention
            yield
        finally:
            for h in self.handles:
                h.remove()
            self.handles.clear()
            if self.ifm:
                causal_attention.F = original
            elif not self.plain:
                self.m.att.observer = None


def rows(path, pilot, shard, shards):
    with gzip.open(path, "rt") as f:
        for line in f:
            row = json.loads(line)
            if pilot and row["index"] >= PILOT[row["dataset"]]:
                continue
            if row["index"] % shards == shard:
                yield row


def cooperative_rows(con, candidates, path, helper):
    """Hold a host-wide record lock through the SQLite commit for one complete text."""
    # The primary walks forwards and must account for every key before it exits.
    # Helpers walk backwards, skipping keys currently owned by another worker.
    if helper:
        candidates = reversed(list(candidates))
    sources = {name: i for i, name in enumerate(PILOT)}
    with path.with_suffix(".locks").open("a+b") as locks:
        for row in candidates:
            ds, idx = row["dataset"], row["index"]
            assert 0 <= idx < 2**32
            offset = (sources[ds] << 32) + idx
            flags = fcntl.LOCK_EX | (fcntl.LOCK_NB if helper else 0)
            try:
                fcntl.lockf(locks, flags, 1, offset)
            except BlockingIOError:
                if not helper:
                    raise
                continue
            try:
                existing = con.execute(
                    "SELECT 1 FROM records WHERE dataset=? AND idx=?", (ds, idx)
                ).fetchone()
                if existing is None:
                    yield row
            finally:
                fcntl.lockf(locks, fcntl.LOCK_UN, 1, offset)


def save(con, row, payload):
    f = io.BytesIO()
    np.savez_compressed(f, **payload)
    with con:
        con.execute(
            "INSERT INTO records VALUES(?,?,?)",
            (row["dataset"], row["index"], f.getvalue()),
        )


@torch.inference_mode()
def main(args, runner=None):
    torch.backends.cuda.matmul.allow_tf32 = False
    if runner is None:
        runner = Runner(args.model, args.weights, args.fp32, args.alternate)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    con = sqlite3.connect(args.out, timeout=120)
    con.execute(
        "CREATE TABLE IF NOT EXISTS records(dataset TEXT, idx INT, payload BLOB, PRIMARY KEY(dataset,idx))"
    )
    con.execute(
        "CREATE TABLE IF NOT EXISTS metadata(id INTEGER PRIMARY KEY, payload TEXT)"
    )
    metadata = dict(
        model=args.model,
        grid=runner.grid,
        measures=METRICS,
        subsets=SUBSETS,
        mode=args.mode,
        fp32=args.fp32,
        alternate=args.alternate,
        pilot=args.pilot,
        torch=torch.__version__,
        corpus=json.loads(args.corpus.with_name("manifest.json").read_text())["sha256"],
        skip_fraction=args.skip_fraction,
        split_fraction=args.split_fraction,
    )
    if args.audit64:
        metadata["audit_texts"] = 64
    if args.delta:
        import hashlib
        from inkling_schedule_training import trainable

        if not runner.m.ink:
            raise ValueError("--delta requires an Inkling model")
        expected = {
            n: h
            for h, n in (
                line.split()
                for line in (ROOT / "results/inkling_schedule/checkpoints.sha256")
                .read_text()
                .splitlines()
            )
        }
        with args.delta.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        assert expected[args.model + "/" + args.delta.name] == digest
        updates = torch.load(args.delta, map_location="cpu", weights_only=True)
        params = trainable(runner.m.m)
        assert updates.keys() == params.keys()
        for name, value in updates.items():
            params[name].copy_(value)
        metadata.update(delta_sha256=digest, delta=args.delta.name)
    serialized = json.dumps(metadata)
    existing = con.execute("SELECT payload FROM metadata").fetchone()
    if existing and existing[0] != serialized:
        raise ValueError("Output database belongs to a different experiment")
    with con:
        con.execute("INSERT OR IGNORE INTO metadata VALUES (1,?)", (serialized,))
    done = set(con.execute("SELECT dataset,idx FROM records"))

    def eligible_rows():
        for row in rows(args.corpus, args.pilot, args.shard, args.shards):
            ds, idx = row["dataset"], row["index"]
            if args.audit64 and idx >= 2 * PILOT[ds]:
                continue
            if runner.ifm and idx >= (171 if ds in ("GSM8K", "WikiText") else 85):
                continue
            if (ds, idx) in done:
                continue
            n_skip = 2048 if ds in ("WikiText", "GSM8K") else 1024
            if args.mode == "skip" and idx >= n_skip * args.skip_fraction:
                continue
            yield row

    candidates = eligible_rows()
    cooperation = getattr(args, "cooperate", None)
    if cooperation:
        candidates = cooperative_rows(
            con, candidates, args.out, cooperation == "helper"
        )
        limit = getattr(args, "helper_texts", None)
        if limit is not None:
            if cooperation != "helper" or limit < 1:
                raise ValueError(
                    "--helper-texts requires a helper and a positive number"
                )
            candidates = itertools.islice(candidates, limit)
    checked = False
    for row in candidates:
        ds, idx = row["dataset"], row["index"]
        n_skip = 2048 if ds in ("WikiText", "GSM8K") else 1024
        text = Text(row, runner.m)
        runner.prepare(text)
        t0 = time.monotonic()
        if not checked:
            native = runner.run(text)[0]
        with runner.hooks():
            base, cache, exits = runner.run(
                text,
                capture=args.mode == "forward",
                checkpoints=args.mode == "skip",
                exits=args.mode == "forward",
            )
            if not checked:
                assert torch.equal(base, native), (
                    args.model,
                    (base - native).abs().max(),
                )
                del native
                checked = True
            losses, top = text.score(base)
            del base
            payload = dict(
                unit_ids=text.scored_ids.astype(np.int32),
                clean=text.clean,
                ntokens=len(text.ids) + 1,
                loss=losses.cpu().numpy(),
                unit_token_counts=np.array(list(map(len, text.groups)), np.int32),
            )
            if args.mode == "forward":
                payload.update(
                    values=torch.stack(runner.stats).cpu().numpy(),
                    exits=torch.stack([*exits, losses]).cpu().numpy(),
                )
            else:
                cells = list(range(len(runner.grid)))
                columns = [
                    [
                        i
                        for i, (s, r, p, k) in enumerate(runner.grid)
                        if s in ("segment", "loop") and k == col
                    ]
                    for col in range(1, runner.width + 1)
                ]
                for where in ("all", "front", "back"):
                    torch.cuda.synchronize()
                    arm_start = time.monotonic()
                    split_count = n_skip * args.skip_fraction * args.split_fraction
                    if runner.ifm:
                        split_count = 86 if ds in ("GSM8K", "WikiText") else 42
                    if where != "all" and idx >= split_count:
                        continue
                    dloss, flips = [], []
                    for edit in [[i] for i in cells] + (
                        columns if where == "all" else []
                    ):
                        runner.selected = set(edit)
                        runner.where = where
                        stage, r, _, _ = runner.grid[edit[0]]
                        restart = None
                        if not runner.plain and stage == "loop":
                            restart = (r, cache[r])
                        z = runner.run(text, restart=restart)[0]
                        v, other = text.score(z)
                        dloss.append(v - losses)
                        flips.append(other != top)
                    payload[where] = torch.stack(dloss).cpu().numpy()
                    payload[where + "_flips"] = np.packbits(
                        torch.stack(flips).cpu().numpy(), axis=-1
                    )
                    torch.cuda.synchronize()
                    payload[where + "_seconds"] = time.monotonic() - arm_start
                runner.selected = set()
        torch.cuda.synchronize()
        payload["seconds"] = time.monotonic() - t0
        save(con, row, payload)
        if cooperation == "helper" or idx < 2 or idx % 100 == 0:
            print(ds, idx, round(payload["seconds"], 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("weights", type=Path)
    p.add_argument("mode", choices=["forward", "skip"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--corpus", type=Path, default=GRID / "corpus/texts.jsonl.gz")
    p.add_argument("--delta", type=Path)
    p.add_argument("--audit64", action="store_true")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--alternate", action="store_true")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument(
        "--cooperate",
        choices=("primary", "helper"),
        help="Share this output database with other GPUs on the same host. One primary covers all keys.",
    )
    p.add_argument(
        "--helper-texts",
        type=int,
        help="Return the helper GPU after committing this many texts.",
    )
    p.add_argument("--skip-fraction", type=float, choices=[0.5, 1.0], default=1.0)
    p.add_argument("--split-fraction", type=float, choices=[0.25, 0.5], default=0.5)
    main(p.parse_args())
