"""Score the released IFM models on the two prespecified MQuAKE prompt variants."""

import argparse
import hashlib
import json
import platform
import subprocess
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/natural_chains.jsonl"
OUT = ROOT / "results/ifm_loop_vs_depth"
DATA_SHA = "7f8d967650e0544e709fab8300c361d77ee20f8a063cfa6b9f77afe17cea537d"
XLLM_COMMIT = "755c7b3a91081fe0f83500eabd53bd2490b8b745"
ARMS = ("composed", "bridge_given")
KEYS = ("case_id", "group", "arm", "id", "gold")
# HF revision and the digest verified by xLLM's native artifact loader.
MODELS = {
    "ouro": ("e87db19b5e9d5bc188ca2230e0299f260ba579ee", "03239f331cef416e9ba4ee3a377cb5ccf00e6665909f8276bb74d0e84db590c8"),
    "d112": ("6792a315287b01127b9b6d509a66cdd6bb06f939", "489881502006f664728df28705b970bfbc4250fcb75a3780ed192ff1de7e1b75"),
    "d28": ("0ae1ce772b7126a31de22f1daab6ee12aac8ae99", "28715ddb6bae8fe4e1d2ab4a99faa3ce7af717f580a5c7917b88689568673c20"),
}


def questions():
    raw = DATA.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DATA_SHA
    rows = [r for r in map(json.loads, raw.splitlines()) if r["arm"] in ARMS]
    pairs = defaultdict(dict)
    for r in rows:
        assert len(r["options"]) == 5 and 0 <= r["gold"] < 5 and r["prompt"].endswith("Answer:")
        assert r["arm"] not in pairs[r["case_id"]]
        pairs[r["case_id"]][r["arm"]] = r
    assert len(pairs) == 256 and len({r["id"] for r in rows}) == len(rows) == 512
    groups = Counter()
    for pair in pairs.values():
        plain, hinted = (pair[arm] for arm in ARMS)
        assert all(plain[k] == hinted[k] for k in ("options", "gold", "group"))
        assert hinted["prompt"].endswith("\n" + plain["prompt"])
        groups[plain["group"]] += 1
    assert len(groups) == 128 and set(groups.values()) == {2}
    return rows


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def evaluate(name, artifact):
    import torch
    from xllm.modules.causal_attention import CausalSoftmaxAttention
    from xllm.paper_part1 import native_inference

    rows = questions()
    revision, manifest_sha = MODELS[name]
    manifest = json.loads((artifact / "artifact_manifest.json").read_text())
    assert manifest["manifest_sha256"] == manifest_sha
    source_dir = Path(native_inference.__file__).resolve().parent
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source_dir, text=True).strip()
    assert commit == XLLM_COMMIT
    model, tokenizer, config = native_inference.load_native_model(artifact)
    attention = [m for m in model.modules() if isinstance(m, CausalSoftmaxAttention)]
    assert len(attention) == config.num_layers == len(model.layers)
    for m in attention:
        m.backend = None

    # Record the actual block order on the first forward before scoring the rest.
    trace = []
    hooks = [layer.register_forward_pre_hook(lambda _m, _x, i=i: trace.append(i))
             for i, layer in enumerate(model.layers)]
    expected = list(range(112 if name == "d112" else 28)) * (4 if name == "ouro" else 1)
    first_group = rows[0]["group"]
    pilot = [r for r in rows if r["group"] == first_group]
    rest = [r for r in rows if r["group"] != first_group]
    assert len(pilot) == 4
    records = []
    device = next(model.parameters()).device
    with torch.inference_mode():
        for i, r in enumerate(pilot + rest):
            ids = tokenizer.encode(r["prompt"], bos=True, eos=False)
            letters = []
            for c in "ABCDE":
                joined = tokenizer.encode(r["prompt"] + " " + c, bos=True, eos=False)
                assert joined[:-1] == ids
                letters.append(joined[-1])
            assert len(set(letters)) == 5
            logits, _, cache = model(torch.tensor([ids], device=device), multi_segments=False)
            scores = logits[0, -1, letters].float().cpu()
            assert cache is None and scores.isfinite().all()
            records.append({**{k: r[k] for k in KEYS}, "model": name, "prompt_tokens": len(ids),
                            "letter_ids": letters, "scores": scores.tolist(), "pred": scores.argmax().item()})
            if i == 0:
                for hook in hooks:
                    hook.remove()
                assert trace == expected
            if i + 1 == len(pilot) or (i + 1) % 64 == 0:
                print(f"{name}: {i + 1}/512", flush=True)
    metadata = dict(model=name, revision=revision, manifest_sha256=manifest_sha, dataset_sha256=DATA_SHA,
                    xllm_commit=commit, python=platform.python_version(), torch=torch.__version__,
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                    transformers=version("transformers"), tokenizers=version("tokenizers"),
                    precision=str(next(model.parameters()).dtype), attention="xLLM eager causal",
                    batch_size=1, tf32=torch.backends.cuda.matmul.allow_tf32, pilot_group=first_group,
                    parameters=sum(p.numel() for p in model.parameters()), first_forward_layer_order=trace)
    write_json(OUT / f"{name}.json", {"metadata": metadata, "rows": records})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("artifact", type=Path)
    args = parser.parse_args()
    evaluate(args.model, args.artifact)
