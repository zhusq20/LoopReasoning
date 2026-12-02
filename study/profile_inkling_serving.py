"""Run fixed-shape prefill and decode through vLLM with an optional CUPTI forward-range library."""

import argparse
import json
import os
from pathlib import Path


def insert_probe(source, dest):
    s = source.read_text()
    a = "        if inputs_embeds is None:\n            assert input_ids is not None"
    b = "        return self.logits_processor(self.lm_head, hidden_states)"
    if s.count(a) != 1 or s.count(b) != 1:
        raise ValueError("Unsupported vLLM model source")
    s = s.replace(
        a,
        """        import ctypes
        from pathlib import Path
        import os
        marker = Path(os.environ["S6_AUDIT"])
        self.s6_profile = marker.is_file()
        if self.s6_profile:
            if not hasattr(self, "s6_counters"):
                self.s6_counters = ctypes.CDLL(os.environ["S6_COUNTER_LIB"])
                self.s6_counters.begin_forward.argtypes = [ctypes.c_char_p]
            label = f"{marker.read_text()}_T{positions.numel()}"
            torch.cuda.synchronize()
            self.s6_counters.begin_forward(label.encode())
"""
        + a,
    )
    s = s.replace(
        b,
        """        scores = self.logits_processor(self.lm_head, hidden_states)
        if self.s6_profile:
            torch.cuda.synchronize()
            self.s6_counters.end_forward()
        return scores""",
    )
    dest.write_text(s)


def measure(a):
    # Enqueue the whole batch before stepping, including its first prefill.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tk = AutoTokenizer.from_pretrained(a.model)
    llm = LLM(
        model=a.model,
        max_model_len=4352,
        gpu_memory_utilization=0.7,
        enforce_eager=True,
        max_num_seqs=8,
        max_num_batched_tokens=8192,
        enable_prefix_caching=False,
        limit_mm_per_prompt={"image": 0, "video": 0},
        dtype="bfloat16",
        generation_config="vllm",
    )
    docs = [json.loads(s)["context"] for s in a.docs.read_text().splitlines()[:4]]
    prompts = [tk.encode(s, add_special_tokens=False) for s in docs]
    marker = Path(os.environ["S6_AUDIT"])
    results = []
    for width in (256, 2048):
        for batch in (1, 4):
            seqs = [
                {"prompt_token_ids": (p * (1 + width // len(p)))[:width]}
                for p in prompts[:batch]
            ]
            sp = SamplingParams(temperature=0, ignore_eos=True, max_tokens=5)
            llm.generate(seqs, sp, use_tqdm=False)
            for rep in range(3):
                label = f"{a.name}_L{width}_B{batch}_R{rep}"
                marker.write_text(label)
                try:
                    ans = llm.generate(seqs, sp, use_tqdm=False)
                finally:
                    marker.unlink(missing_ok=True)
                results.append(
                    dict(label=label, ids=[list(r.outputs[0].token_ids) for r in ans])
                )
    a.out.write_text(json.dumps(results) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    i = sub.add_parser("instrument")
    i.add_argument("source", type=Path)
    i.add_argument("dest", type=Path)
    m = sub.add_parser("measure")
    m.add_argument("--model", required=True)
    m.add_argument("--docs", type=Path, required=True)
    m.add_argument("--name", required=True)
    m.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.action == "instrument":
        insert_probe(args.source, args.dest)
    else:
        measure(args)
