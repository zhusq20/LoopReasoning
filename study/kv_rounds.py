"""Measure which round of generated history a pretrained recurrent reader can use."""

import argparse
import hashlib
import json
import math
import random
import re
import subprocess
import time
from decimal import Decimal
from pathlib import Path

import torch
from tokenizers import Tokenizer
from paper_depths import BASE, VAR, VAR_LOOPS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/kv_rounds"
MODEL = ROOT.parent.parent / "models/ouro-2.6b"
DATA = ROOT / "data/gsm8k_test.jsonl"
SEED, COUNT, LIMIT = 11292027, 128, 256
BLOCK = 16
NAMES = {
    BASE: "Inkling 2 Mini Base",
    "ouro-2.6b": "Ouro-2.6B",
    "ouro-1.4b": "Ouro-1.4B",
    "parcae-770m": "Parcae-770M",
    "dory1.0-4b-bf16": "Dory-4B",
    "inkling-2-mini": "Inkling 固定版",
    "tml-d24-varloop-research": "Inkling 可变版",
    "tml-d24-varloop-research-r3": "Inkling 可变版",
}
DEPTH = {
    BASE: 3,
    "ouro-2.6b": 4,
    "ouro-1.4b": 4,
    "parcae-770m": 8,
    "dory1.0-4b-bf16": 2,
    "inkling-2-mini": 3,
    "tml-d24-varloop-research": 5,
    "tml-d24-varloop-research-r3": 3,
}


def output_dir(name):
    return OUT if name == "ouro-2.6b" else OUT / name


def model_path(name):
    if name == BASE:
        from loop_roles_engine import path_of
        return path_of(name)
    name = name.removesuffix("-r3")
    if name == "inkling-2-mini":
        return Path("/dev/shm/siqizhu4-loopstudy/inkling-2-mini")
    return Path("/tmp/lk_parcae") if name == "parcae-770m" else MODEL.parent / name


EXAMPLES = """Q: There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?
A: There were originally 15 trees. Now there are 21 trees. So the workers planted 21 - 15 = 6 trees. The answer is 6.

Q: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?
A: There are 3 cars in the parking lot already. 2 more arrive. Now there are 3 + 2 = 5 cars. The answer is 5.

Q: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?
A: Originally, Leah and her sister had 32 + 42 = 74 chocolates. They ate 35, so they had 74 - 35 = 39 chocolates left. The answer is 39.

"""
NUMBER = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
ANSWER = re.compile(
    r"(?:the (?:final )?answer is|####)\s*[:=]?\s*[$£]?\s*(" + NUMBER + r")",
    re.IGNORECASE,
)
STOPS = ("\n\n", "\nQ:", "\nQuestion:")


def dataset():
    rows = [json.loads(s) for s in DATA.read_text().splitlines()]
    ids = random.Random(SEED).sample(range(len(rows)), COUNT)
    return [
        {
            "id": i,
            "question": rows[i]["question"],
            "gold": rows[i]["answer"].split("#### ")[-1].strip(),
        }
        for i in ids
    ]


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def stop_reason(tk, ids, eos):
    if ids[-1] in eos:
        return "eos"
    tail = tk.decode(ids[-8:], skip_special_tokens=False)
    return "boundary" if any(marker in tail for marker in STOPS) else None


def score(text, reason, *, include_euro=True, first=False):
    if include_euro:
        text = text.replace("€", "$")
    matches = list(ANSWER.finditer(text))
    if not matches:
        return None
    match = matches[0] if first else matches[-1]
    if reason == "limit" and not text[match.end() :].strip():
        return None  # a number at the cap can be truncated mid-number
    return format(Decimal(match[1].replace(",", "")).normalize(), "f")


def protocol(rows, name="ouro-2.6b"):
    path = model_path(name)
    depth = DEPTH[name]
    if name == "parcae-770m":
        revision = "86c1403b16941e746ecbfbcc35885f51d060892e"
        with (path / "pytorch_model.bin").open("rb") as f:
            weight_hash = hashlib.file_digest(f, "sha256").hexdigest()
    elif name == BASE:
        record = json.loads((ROOT / "results/inkling_base8/weights.json").read_text())
        revision = record["revision"]
        weight_hash = record["files_sha256"]["model-00001-of-00001.safetensors"]
    elif name == "inkling-2-mini":
        revision = (path / "REVISION").read_text().strip()
        with (path / "model-00001-of-00001.safetensors").open("rb") as f:
            weight_hash = hashlib.file_digest(f, "sha256").hexdigest()
    else:
        metadata = path / ".cache/huggingface/download"
        revision = (metadata / "config.json.metadata").read_text().splitlines()[0]
        weight_hash = (
            (
                metadata
                / (
                    "model-00001-of-00001.safetensors.metadata"
                    if name.startswith("tml-d24-varloop-research")
                    else "model.safetensors.metadata"
                )
            )
            .read_text()
            .splitlines()[1]
        )
    return {
        "model": NAMES[name],
        "revision": revision,
        "checkpoint_file_sha256": weight_hash,
        "engine_commit": subprocess.check_output(
            ["git", "-C", str(ROOT.parent / "vllm-rlt"), "rev-parse", "HEAD"], text=True
        ).strip(),
        "data_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "seed": SEED,
        "ids": [x["id"] for x in rows],
        "max_generated_tokens": LIMIT,
        "examples": EXAMPLES,
        "template": "Q: {question}\nA:",
        "selection": "uniform random without replacement from all GSM8K test rows",
        "generator": f"greedy, {depth} rounds for prompt and every output",
        "stops": list(STOPS) + ["EOS"],
        "scoring": "last explicit 'the [final] answer is' or #### number before stop, missing answer counts as incorrect",
        "histories": ["per-loop", *range(1, depth + 1)],
        "fixed_prefix": "full-cache greedy completion, including the first predicted token and stop",
        "statistics": "question-paired bootstrap percentile 95% intervals; pointwise, 20000 replicates, seed 406",
        "runtime": "Released BF16 Transformers forward and per-round attention KV; preserve convolution histories and loop messages. Measures quality only."
        if name.startswith(("inkling-2-mini", "tml-d24-varloop-research"))
        else "BF16 vllm-rlt native layers, Triton attention; separate allocated planes mirror the selected KV after each generated position. Measures quality only.",
    }


class Decoder:
    def __init__(
        self,
        model,
        questions_per_batch,
        capacity,
        name="ouro-2.6b",
        *,
        shared_sources=None,
        target_depth=None,
    ):
        from run import KVCacheManager
        from vllm_rlt.worker.metadata import DeviceKVMetadata

        self.meta_type = DeviceKVMetadata
        self.model = model
        self.depth = DEPTH[name] if target_depth is None else target_depth
        shared = (
            tuple(range(1, self.depth + 1))
            if shared_sources is None
            else tuple(shared_sources)
        )
        assert len(set(shared)) == len(shared) and all(
            1 <= r <= self.depth for r in shared
        )
        self.sources = (0, *shared, *shared)
        self.boundary = hasattr(model, "prelude_prepared")
        self.bos = (
            model.config.bos_token_id
            if name in ("parcae-770m", "huginn-0125")
            else None
        )
        self.initial = None
        self.eos = getattr(model.config, "eos_token_id", None)
        if name in ("parcae-770m", "huginn-0125"):
            if name == "parcae-770m":
                self.eos = 1
                self.init_std = model.cfg.init.get_std("embedding")
                self.init_scale = model.m.emb_scale
            else:
                self.init_std = model.config.initializer_range
                self.init_scale = math.sqrt(model.config.n_embd)
            self.initial = torch.zeros(
                (questions_per_batch, capacity, model.config.n_embd),
                device="cuda",
                dtype=torch.bfloat16,
            )
        if name == "dory1.0-4b-bf16":
            self.eos = json.loads(
                (model_path(name) / "generation_config.json").read_text()
            )["eos_token_id"]
            for module in model.modules():
                if getattr(module, "window", None) is not None:
                    assert capacity <= module.window
                    module.window = (
                        None  # all experiment prefixes fit inside the native window
                    )
        self.eos = set(self.eos) if isinstance(self.eos, list) else {self.eos}
        self.b = questions_per_batch
        self.n = self.b * len(self.sources)
        self.capacity = capacity
        self.core = slice(None)
        if self.boundary:
            layers = model.recurrent_kv_layers
            assert list(layers) == list(range(layers[0], layers[-1] + 1))
            self.core = slice(layers[0], layers[-1] + 1)
        self.pages = math.ceil(capacity / BLOCK)
        cfg = model.config
        self.cache = KVCacheManager(
            getattr(cfg, "num_kv_layers", cfg.num_hidden_layers),
            cfg.num_key_value_heads,
            cfg.head_dim,
            self.n * self.pages * self.depth,
            BLOCK,
            self.depth,
            device="cuda",
            dtype=torch.bfloat16,
            backend="triton",
        )
        names = [str(i) for i in range(self.n)]
        for request in names:
            assert self.cache.allocate(request, capacity)
        self.tables = torch.tensor(
            [
                [self.cache.get_block_table(name, d) for name in names]
                for d in range(self.depth)
            ],
            device="cuda",
            dtype=torch.int32,
        )
        self.allocs = self.cache._prepare_batch(
            names, [0] * self.n, [0] * self.n
        ).allocations
        self.pos = torch.zeros(self.n, device="cuda", dtype=torch.long)
        self.ids = torch.zeros_like(self.pos)
        self.lanes = torch.arange(self.n, device="cuda")
        self.selected = self.lanes[self.lanes % len(self.sources) != 0]
        self.source = (
            torch.tensor(self.sources * self.b, device="cuda")[self.selected] - 1
        )
        self.question_rows = self.lanes // len(self.sources)
        self.graph = torch.cuda.CUDAGraph()
        self.forward()
        torch.cuda.synchronize()
        with torch.cuda.graph(self.graph):
            self.logits, self.first = self.forward()

    def forward(self):
        block_ids = self.tables[:, self.lanes, self.pos // BLOCK].long()
        offsets = self.pos % BLOCK
        lengths = (self.pos + 1).int()
        for d in range(self.depth):
            meta = self.meta_type(
                self.allocs, self.pos, block_ids[d], offsets, self.tables[d], lengths
            )
            if d == 0:
                h = self.begin(self.ids, meta, self.question_rows)
            h, _ = self.model.recurrent_prepared(
                h, meta, self.cache, compute_gate=False
            )
            if d == 0:
                first = self.readout(h, meta).argmax(-1)
        logits = self.readout(h, meta)
        # Current Q/K/V stay depth-specific until its entire forward pass completes.
        # Only finalized generated positions are mirrored. All prompt KV stay per-depth.
        sel = self.selected
        src = block_ids[self.source, sel]
        at = offsets[sel]
        for bank in (self.cache.key_cache, self.cache.value_cache):
            snapshot = bank[src, self.core, at]
            for d in range(self.depth):
                bank[block_ids[d, sel], self.core, at] = snapshot
        return logits, first

    def begin(self, tokens, meta, question_rows):
        if not self.boundary:
            return self.model.prelude(tokens)
        hidden = self.model.prelude_prepared(tokens, meta, self.cache)
        if self.initial is not None:
            hidden[:, : self.model.config.n_embd] = self.initial[
                question_rows, meta.position_ids.long()
            ]
        return hidden

    def readout(self, hidden, meta):
        if self.boundary:
            return self.model.coda_prepared(hidden, meta, self.cache)
        return self.model.coda(hidden)

    def prefill(self, q, ids, clone=True, lane=0):
        base = q * len(self.sources) + lane
        pos = list(range(len(ids)))
        tokens = torch.tensor(ids, device="cuda")
        for d in range(self.depth):
            meta = self.cache._prepare_batch(
                [str(base)] * len(ids), [d] * len(ids), pos
            )
            if d == 0:
                h = self.begin(tokens, meta, q)
            h, _ = self.model.recurrent_prepared(
                h, meta, self.cache, compute_gate=False
            )
            if self.boundary and d == 0:
                self.readout(
                    h, meta
                )  # populate the separate shallow diagnostic's coda history
        logits = (
            self.readout(h, meta)[-1].float()
            if self.boundary
            else self.model.coda(h[-1:])[0].float()
        )
        if clone:
            blocks = math.ceil(len(ids) / BLOCK)
            for bank in (self.cache.key_cache, self.cache.value_cache):
                for d in range(self.depth):
                    source = bank[self.tables[d, base, :blocks].long()]
                    for dest in range(base + 1, base + len(self.sources)):
                        bank[self.tables[d, dest, :blocks].long()] = source
        return logits

    def validate(self, ids, token):
        # All lanes have the same prompt and current token. Compare graph with ordinary
        # causal full-prefix inference. Verify every K and V for every layer and round.
        self.pos.zero_()
        self.pos[: len(self.sources)].fill_(len(ids))
        self.ids.fill_(token)
        self.graph.replay()
        ix = len(ids) // BLOCK
        at = len(ids) % BLOCK
        for bank in (self.cache.key_cache, self.cache.value_cache):
            reference = bank[self.tables[:, 0, ix].long(), self.core, at]
            assert not torch.equal(reference[0], reference[-1])
            for lane, depth in enumerate(self.sources):
                got = bank[self.tables[:, lane, ix].long(), self.core, at]
                expected = (
                    reference if depth == 0 else reference[depth - 1].expand_as(got)
                )
                torch.testing.assert_close(got, expected, rtol=0, atol=0)
        same = (self.logits[: len(self.sources)] == self.logits[0]).all().item()
        assert same
        ref = self.prefill(0, ids + [token], clone=False)
        diff = (ref - self.logits[0].float()).abs()
        return {
            "graph_all_arms_initial_logits_equal": same,
            "all_physical_layers_and_planes_checked": True,
            "ordinary_full_prefix_top": int(ref.argmax()),
            "graph_top": int(self.logits[0].argmax()),
            "max_abs_logit_error": float(diff.max()),
            "mean_abs_logit_error": float(diff.mean()),
        }


def run_batch(decoder, tk, rows, check):
    width = len(decoder.sources)
    arms_count = (width + 1) // 2
    if decoder.initial is not None:
        for i, r in enumerate(rows):
            generator = torch.Generator().manual_seed(SEED + r["id"])
            init = torch.empty(decoder.capacity, decoder.model.config.n_embd)
            std = decoder.init_std
            torch.nn.init.trunc_normal_(
                init, std=std, a=-3 * std, b=3 * std, generator=generator
            )
            decoder.initial[i].copy_(init * decoder.init_scale)
    prompts = [
        tk.encode(
            EXAMPLES + "Q: " + r["question"] + "\nA:", add_special_tokens=False
        ).ids
        for r in rows
    ]
    if decoder.bos is not None:
        prompts = [[decoder.bos, *prompt] for prompt in prompts]
    first = [int(decoder.prefill(0, prompts[0]).argmax())]
    validation = None
    if check:
        validation = decoder.validate(prompts[0], first[0])
        assert validation["graph_top"] == validation["ordinary_full_prefix_top"], (
            validation
        )
        # Restore all lanes from an identical prompt-only prefill after the reference check.
        first[0] = int(decoder.prefill(0, prompts[0]).argmax())
    first.extend(
        int(decoder.prefill(i, ids).argmax()) for i, ids in enumerate(prompts[1:], 1)
    )
    lens = torch.tensor([len(p) for p in prompts], device="cuda").repeat_interleave(
        width
    )
    current = torch.tensor(first, device="cuda").repeat_interleave(width)
    histories = [[[t] for _ in range(arms_count)] for t in first]
    reasons = [[stop_reason(tk, [t], decoder.eos)] * arms_count for t in first]
    comparisons = [[] for _ in rows]
    eos = decoder.eos
    for step in range(1, LIMIT):
        decoder.pos.copy_(lens + step - 1)
        decoder.ids.copy_(current)
        decoder.graph.replay()
        z = decoder.logits.view(len(rows), width, -1)
        tops = z.argmax(-1)
        reference = tops[:, 0:1]
        ref_p = z[:, 0].float().softmax(-1)
        replay = z[:, arms_count:].float().softmax(-1)
        tv = 0.5 * (replay - ref_p[:, None]).abs().sum(-1)
        packed = torch.cat(
            [tops.float(), tv, decoder.first.view(len(rows), width)[:, :1].float()],
            dim=1,
        ).tolist()
        for i, values in enumerate(packed):
            # The common prefix is the baseline's greedy answer, up to its stop only.
            if reasons[i][0] is None:
                comparisons[i].append(
                    {
                        "position": step,
                        "full": int(values[0]),
                        "shared": list(map(int, values[arms_count:width])),
                        "tv": values[width:-1],
                        "full_first_round": int(values[-1]),
                    }
                )
            for arm in range(arms_count):
                if reasons[i][arm] is not None:
                    continue
                ids = histories[i][arm]
                ids.append(int(values[arm]))
                reasons[i][arm] = stop_reason(tk, ids, eos)
        current = torch.cat(
            [tops[:, :arms_count], reference.expand(-1, arms_count - 1)], dim=1
        ).reshape(-1)
        if all(all(s is not None for s in rr) for rr in reasons):
            break
    result = []
    for i, r in enumerate(rows):
        arms = []
        for arm in range(arms_count):
            ids = histories[i][arm]
            stop = reasons[i][arm] or "limit"
            text = tk.decode(ids, skip_special_tokens=True)
            for marker in STOPS:
                text = text.split(marker)[0]
            number = score(text, stop)
            arms.append(
                {
                    "source": decoder.sources[arm],
                    "ids": ids,
                    "text": text,
                    "stop": stop,
                    "prediction": number,
                    "correct": number is not None
                    and Decimal(number) == Decimal(r["gold"].replace(",", "")),
                }
            )
        result.append(
            dict(**r, prompt_ids=prompts[i], arms=arms, common_prefix=comparisons[i])
        )
    return result, validation


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--model", choices=NAMES, default="ouro-2.6b")
    p.add_argument("--init", action="store_true")
    args = p.parse_args()
    # The unsuffixed on-disk directory is a frozen five-pass run.
    name = f"{VAR}-r{VAR_LOOPS}" if args.model == VAR else args.model
    path = model_path(name)
    out = output_dir(name)
    rows = dataset()
    out.mkdir(parents=True, exist_ok=True)
    proto = protocol(rows, name)
    if args.init:
        path = out / "protocol.json"
        if path.exists():
            assert json.loads(path.read_text()) == proto
        else:
            save(path, proto)
        return
    assert json.loads((out / "protocol.json").read_text()) == proto
    if name.startswith(("inkling-2-mini", "tml-d24-varloop-research")):
        from inkling_kv_rounds import generate

        generate(name, rows, args.batch, args.shards, args.shard)
        return
    from run import AutoModelForCausalLM

    tk = Tokenizer.from_file(str(path / "tokenizer.json"))
    max_len = max(
        len(
            tk.encode(
                EXAMPLES + "Q: " + r["question"] + "\nA:", add_special_tokens=False
            ).ids
        )
        for r in rows
    )
    if name == "parcae-770m":
        from parcae_prefill import ParcaePrefill

        model = ParcaePrefill(path)
        max_len += 1
    else:
        model = AutoModelForCausalLM.from_pretrained(
            path, device="cuda", dtype=torch.bfloat16
        ).eval()
    decoder = Decoder(model, args.batch, max_len + LIMIT, name)
    checks = []
    for batch_no, start in enumerate(range(0, len(rows), args.batch)):
        if batch_no % args.shards != args.shard:
            continue
        batch = rows[start : start + args.batch]
        if all((out / f"item_{r['id']}.json").exists() for r in batch):
            continue
        assert len(batch) == args.batch
        now = time.monotonic()
        items, validation = run_batch(decoder, tk, batch, not checks)
        if validation:
            checks.append(validation)
            save(
                out / f"validation_{args.shard}.json",
                dict(
                    **validation,
                    torch_version=torch.__version__,
                    gpu=torch.cuda.get_device_name(),
                    batch=args.batch,
                    capacity=decoder.capacity,
                    question_id=batch[0]["id"],
                ),
            )
        for item in items:
            save(out / f"item_{item['id']}.json", item)
        print(
            f"batch {batch_no}: {len(items)} questions, {time.monotonic() - now:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
