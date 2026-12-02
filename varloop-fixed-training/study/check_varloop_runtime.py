"""Check multi-GPU placement, native logits, backward, and 64-pass memory."""
import copy
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from inkling_expert_devices import place_model
from inkling_jacobian import InklingModel
from inkling_schedule_training import ROOT, heldout, scores, trainable, windows
from inkling_schedule_trajectory import measure
from inkling_varloop_longer import DEST, MODEL, REVISION, put_weights
from loop_roles_engine import PATHS
from real_loop_paths import questions


def main():
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.device_count() == 3
    for i in range(3):
        with torch.cuda.device(i):
            assert torch.cuda.is_bf16_supported()
    torch.cuda.set_device(0)
    report = {"torch": str(torch.__version__), "devices": [torch.cuda.get_device_name(i) for i in range(3)],
              "inter_device_transfer": "via_host_memory",
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}

    # The actual extra operation is an autograd-preserving device copy. Check it
    # independently, with identical small networks on one GPU and three GPUs.
    torch.manual_seed(20261201)
    small = torch.nn.ModuleList([
        torch.nn.ModuleDict({"mlp": torch.nn.ModuleDict({"experts": torch.nn.Linear(8, 8)})})
        for _ in range(3)
    ]).double()
    reference = copy.deepcopy(small).cuda()
    place_model(small)
    x = torch.randn(4, 8, dtype=torch.float64, device="cuda", requires_grad=True)
    xref = x.detach().clone().requires_grad_(True)
    a, b = x, xref
    for block, ref in zip(small, reference, strict=True):
        a, b = block["mlp"]["experts"](a).tanh(), ref["mlp"]["experts"](b).tanh()
    torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
    a.sum().backward(); b.sum().backward()
    torch.testing.assert_close(x.grad, xref.grad, rtol=1e-12, atol=1e-12)
    for p, q in zip(small.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(p.grad.cpu(), q.grad.cpu(), rtol=1e-12, atol=1e-12)
    del small, reference, x, xref, a, b, p, q, block, ref
    torch.cuda.empty_cache()
    print("Placement forward/backward check passed", flush=True)

    PATHS[MODEL] = Path(os.environ["MODEL_DIR"]).resolve()
    started = time.monotonic()
    engine = InklingModel(MODEL, validation_dir=DEST / "runtime_validation")
    assert engine.revision == REVISION
    params = trainable(engine.model)
    assert sum(p.numel() for p in params.values()) == 18172928
    assert {p.device for p in params.values()} == {torch.device("cuda:0")}
    weights = torch.load(ROOT.parent / "inputs/inkling_schedule_weights" / MODEL / "three_117.pt", weights_only=True)
    put_weights(params, weights)
    batch, _ = windows(engine.tokenizer, ROOT / "data/gsm8k_test.jsonl", 8670, 2)
    report["model_load_seconds"] = time.monotonic() - started
    report["native_max_abs"] = {}
    report["heldout_96_losses"] = {}
    ids = batch[:, :-1]
    with torch.no_grad():
        for depth in (1, 3, 5):
            engine.model.tm.config.loop_num_passes = depth
            expected = engine.model.lm(input_ids=ids, use_cache=False).logits.float()
            actual = dict(scores(engine.model, ids, [depth]))[depth]
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
            report["native_max_abs"][depth] = float((actual - expected).abs().max())
            report["heldout_96_losses"][depth] = F.cross_entropy(
                actual.transpose(1, 2), batch[:, 1:], reduction="none").mean(1).tolist()
            del actual, expected
            print("Native logits match at depth", depth, flush=True)
    opt = torch.optim.AdamW(params.values(), lr=0.0003, betas=(0.9, 0.95), weight_decay=0.0)
    started = time.monotonic()
    _, logits = next(scores(engine.model, ids, [5]))
    loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1))
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(params.values(), 1, error_if_nonfinite=True)
    opt.step()
    torch.cuda.synchronize()
    report.update(five_pass_update_seconds=time.monotonic()-started, loss=float(loss.detach()), grad_norm=float(grad))
    report["training_peak_GiB"] = [torch.cuda.max_memory_allocated(i)/2**30 for i in range(3)]
    print("Five-pass backward and optimizer step passed", report, flush=True)
    opt.zero_grad(set_to_none=True)
    put_weights(params, weights)
    del opt, logits, loss, weights, params
    engine.model.requires_grad_(False)
    torch.cuda.empty_cache()
    for i in range(3):
        torch.cuda.reset_peak_memory_stats(i)
    fresh = [json.loads(l) for l in (DEST / "fresh_test_questions.jsonl").read_text().splitlines()]
    prompts = [(q, p) for q, p, _ in questions(16)] + [(r["key"], r["prompt"]) for r in fresh]
    key, prompt = max(prompts, key=lambda p: len(engine.tokenizer.encode(p[1], add_special_tokens=False).ids))
    with torch.no_grad():
        engine.prepare(ids[:1, :24].contiguous())
        started = time.monotonic()
        trajectory = measure(engine, key, prompt)
    report.update(longest_prompt=key, prompt_tokens=len(engine.tokenizer.encode(prompt, add_special_tokens=False).ids),
                  trajectory_seconds=time.monotonic()-started,
                  trajectory_peak_GiB=[torch.cuda.max_memory_allocated(i)/2**30 for i in range(3)])
    assert len(trajectory) == 64
    out = DEST / "runtime_check.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print("64-pass longest-prompt check passed", report, flush=True)


if __name__ == "__main__":
    main()
