"""Prepare private copies of two vLLM SM90 source files for the three-pass A/B test."""

import argparse
import hashlib
from pathlib import Path


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected upstream source near {old!r}")
    return source.replace(old, new)


def prepare(source, out, expanded, audit):
    out.mkdir(parents=True, exist_ok=True)
    moe = (source / "moe.py").read_text()
    moe = replace_once(
        moe, "from collections.abc", "import copy\nimport os\nfrom collections.abc"
    )
    moe = replace_once(
        moe,
        "self.experts = Inkling2Experts(config, quant_format)",
        "self.experts = Inkling2Experts(config, quant_format)\n"
        "        self.experts.visits = tuple(visit_ids)",
    )
    start = "        # The Humming copies replace the checkpoint layout."
    copies = """
        count = len(self.visits)
        assert count in (1, 3) and not self.sm120 and not self.sm100
        banks = [self.humming]
        packed_bytes = sum(t.nbytes for group in self.humming.tensors.values()
                           for t in group.values() if isinstance(t, torch.Tensor))
        for _ in range(count - 1):
            duplicate = copy.copy(self.humming)
            duplicate.tensors = {
                proj: {key: tensor.clone() if isinstance(tensor, torch.Tensor) else tensor
                       for key, tensor in group.items()}
                for proj, group in self.humming.tensors.items()
            }
            for proj, group in duplicate.tensors.items():
                for key, tensor in group.items():
                    if isinstance(tensor, torch.Tensor) and tensor.numel():
                        assert all(tensor.data_ptr() != bank.tensors[proj][key].data_ptr() for bank in banks)
                        assert torch.equal(tensor.view(torch.uint8), self.humming.tensors[proj][key].view(torch.uint8))
            banks.append(duplicate)
        self.pass_banks = tuple(banks)
        print("S6_BANK", self.visits, len(banks), packed_bytes, flush=True)
"""
    if not expanded:
        copies = copies.replace("range(count - 1)", "range(0)").replace(
            "self.pass_banks = tuple(banks)",
            "self.pass_banks = (self.humming,) * count",
        )
    moe = replace_once(moe, start, copies + start)
    old = "        push: SeqParallel | None = None,\n    ) -> torch.Tensor | tuple"
    moe = replace_once(
        moe, old, old.replace("    ) ->", "        pass_idx: int = 0,\n    ) ->")
    )
    moe = replace_once(moe, "down = self.humming(", "down = self.pass_banks[pass_idx](")
    old = "            return experts(x, selected, None, None, reduce, push)"
    model = (source / "model.py").read_text()
    check = ""
    if audit:
        # Eager single-request validation. Warmup runs before the marker is created.
        audit_fn = """
def _audit_tensor(kind, tag, tensor):
    import hashlib
    import json
    from pathlib import Path
    marker = Path(os.environ["S6_AUDIT"])
    if marker.is_file():
        data = tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        record = dict(kind=kind, tag=tag, shape=list(tensor.shape), sha256=hashlib.sha256(data).hexdigest())
        if kind == "route":
            record["expert_counts"] = torch.bincount(tensor.reshape(-1).long(), minlength=128).tolist()
        with marker.with_suffix(".jsonl").open("a") as log:
            log.write(json.dumps(record) + "\\n")
"""
        moe = replace_once(
            moe,
            "class ExpertsLoRA(Protocol):",
            audit_fn + "\n\nclass ExpertsLoRA(Protocol):",
        )
        check = '            _audit_tensor("route", self.routing_captures[pass_idx].layer_id, selected[0])\n'
        old_logits = "        return self.logits_processor(self.lm_head, hidden_states)"
        model = replace_once(
            model,
            old_logits,
            """        from .moe import _audit_tensor
        scores = self.logits_processor(self.lm_head, hidden_states)
        _audit_tensor("logits", 0, scores)
        return scores""",
        )
    moe = replace_once(
        moe, old, check + old.replace("reduce, push)", "reduce, push, pass_idx)")
    )
    for name, content in [("moe.py", moe), ("model.py", model)]:
        (out / name).write_text(content)
        print(name, hashlib.sha256(content.encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    prepare(args.source, args.out, args.expanded, args.audit)
