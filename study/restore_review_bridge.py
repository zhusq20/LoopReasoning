"""Replay Figure 3b with the downstream reference returned to its unedited trajectory."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from lookup_replay import load

import bridge_transfer as old
from inkling_prefill import Inkling2Config

OUT = old.ROOT / "results/review_restore"


class Capture(old.PackedPrompt):
    """Retain exactly the states sent to the original readout without changing its code."""

    capture = None

    def __init__(self, path, model):
        # Preserve the packed state layout while loading the experts directly on GPU.
        torch.nn.Module.__init__(self)
        self.config = Inkling2Config.from_dict(
            json.loads((path / "config.json").read_text())
        )
        self.lm = model
        self.tm = model.model.language_model
        self.prelude_blocks = self.config.core_start // self.config.block_layers + 1
        self.recurrent_kv_layers = range(self.config.core_start, self.config.core_end)
        self.coda_kv_layers = range(self.config.core_end, self.config.num_hidden_layers)

    def coda_hidden_prepared(self, hidden, metadata, cache):
        if self.capture is not None:
            self.capture.append(hidden)
        return super().coda_hidden_prepared(hidden, metadata, cache)


def sites(tk, specs, rows):
    result = {}
    for name, phrase in [("mention", " that entity"), ("instruction", " select one")]:
        tokens = tk.encode(phrase, add_special_tokens=False)
        assert len(tokens) == 2
        positions = []
        for i, (sp, r) in enumerate(zip(specs, rows, strict=True)):
            if r["task"] != "final":
                continue
            s = sp["ids"]
            start = len(sp["prefix"])
            end = len(s) - 2
            (j,) = [j for j in range(start, end) if s[j : j + 2] == tokens]
            assert j + 1 < len(s) - 2
            positions.extend([(i, j), (i, j + 1)])
        result[name] = tuple(torch.tensor(a, device="cuda") for a in zip(*positions))
    return result


@torch.inference_mode()
def execute(model, tk, rows, setting, *, passes=5):
    specs = old.batch_specs(tk, rows)["clean"]
    indices = sites(tk, specs, rows)
    model.capture = []
    original = old.compute(model, tk, rows, [setting], "heldout")
    saved = model.capture
    model.capture = None
    first = {}
    expected = {}
    for rec, h in zip(original[:: len(rows)], saved, strict=True):
        if rec["view"] != "ordinary" or rec["arm"] == "input":
            continue
        if rec["read_loop"] == 1:
            first[rec["arm"]] = h
    for r in original:
        if r["read_loop"] == passes and r["arm"] != "input" and r["view"] == "ordinary":
            expected[r["arm"], r["id"], r["task"]] = r["pred"]
    assert set(first) == {"clean", "target", "orthogonal"}
    n = model.length
    meta = SimpleNamespace(positions=range(n * len(rows)), graph_variant="later")
    ends = torch.tensor(
        [i * n + len(s["ids"]) - 1 for i, s in enumerate(specs)], device="cuda"
    )
    letters = torch.tensor([s["letters"] for s in specs], device="cuda")
    clean = {}
    records = []
    for arm in ["clean", "target", "orthogonal"]:
        for scope in ["none"] if arm == "clean" else ["none", "mention", "instruction"]:
            step = 0

            def restore(layer, args, out):
                nonlocal step
                if arm == "clean":
                    clean[step] = {k: out[ix].clone() for k, ix in indices.items()}
                elif scope != "none":
                    out[indices[scope]] = clean[step][scope]
                step += 1

            handles = [m.register_forward_hook(restore) for m in model.tm.layers[6:]]
            try:
                h = first[arm]
                for _ in range(passes - 1):
                    h, _ = model.recurrent_prepared(h, meta, None)
                z = old.read(model, h, meta, ends, letters).tolist()
            finally:
                for handle in handles:
                    handle.remove()
            assert step == (passes - 1) * 12 + 6
            for row, logits in zip(rows, z, strict=True):
                pred = max(range(5), key=logits.__getitem__)
                if scope == "none" or row["task"] == "bridge":
                    assert pred == expected[arm, row["id"], row["task"]]
                if row["task"] == "bridge" and scope != "none":
                    continue
                records.append(
                    dict(
                        group=row["group"],
                        id=row["id"],
                        task=row["task"],
                        arm=arm,
                        restore=scope,
                        orig=row["gold"],
                        cf=row["cf"],
                        pred=pred,
                        margin=logits[row["cf"]] - logits[row["gold"]],
                    )
                )
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    a = p.parse_args()
    lock = json.loads((old.OUT / "selection.json").read_text())
    assert (
        hashlib.sha256(Path(old.__file__).read_bytes()).hexdigest()
        == lock["inference_sha256"]
    )
    rows = old.dataset()
    assert old.split_groups(rows) == lock["split"]
    setting = tuple(lock["settings"][0])
    assert setting == ("entity_only", "question_reference", 1, "sustained")
    tk, lm = load(a.weights)
    model = Capture(a.weights, lm)
    for part in range(a.shard, 4, a.shards):
        keep = set(lock["split"]["heldout"][part::4])
        sample = sorted(
            [r for r in rows if r["group"] in keep],
            key=lambda r: (r["group"], r["id"], r["task"]),
        )
        path = a.dest / f"restore_{part}.csv"
        with path.with_suffix(".tmp").open("w") as f:
            writer = None
            for j in range(0, len(sample), old.BATCH):
                data = execute(model, tk, sample[j : j + old.BATCH], setting)
                if writer is None:
                    writer = csv.DictWriter(
                        f, fieldnames=list(data[0]), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerows(data)
                print(part, j, flush=True)
        path.with_suffix(".tmp").replace(path)
