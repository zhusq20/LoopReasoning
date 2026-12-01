"""Measure consecutive recurrent states against a fixed pass-64 or pass-128 endpoint."""

import argparse
import csv
import json
import math

import torch
from tokenizers import Tokenizer

from check_jacobian_families import DenseAttention, DenseModel
from loop_roles_engine import DEPTHS, path_of
from real_loop_paths import questions
from verify_loop_jacobian import AutoModelForCausalLM, KVCacheManager, ROOT


class HuginnOuro:
    def __init__(self, name):
        path = path_of(name)
        self.model = AutoModelForCausalLM.from_pretrained(path, device="cuda", dtype=torch.float32)
        self.model.eval().requires_grad_(False)
        self.huginn = name.startswith("huginn")
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.revision = (
            (path / ".cache/huggingface/download/config.json.metadata").read_text().splitlines()[0]
        )

    def setup(self, prompt, seed):
        m, cfg = self.model, self.model.config
        ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
        if self.huginn:
            ids = [cfg.bos_token_id] + ids
        n = len(ids)
        tokens = torch.tensor(ids, device="cuda")
        cache = KVCacheManager(
            cfg.num_hidden_layers,
            cfg.num_key_value_heads,
            cfg.head_dim,
            math.ceil(n / 16) + 1,
            16,
            1,
            device="cuda",
            dtype=torch.float32,
            backend="triton",
            recurrent_layers=getattr(m, "recurrent_kv_layers", None),
        )
        assert cache.allocate("p", n)
        meta = cache._prepare_batch(["p"] * n, [0] * n, list(range(n)))
        if self.huginn:
            _, fixed = m.prelude_prepared(tokens, meta, cache).chunk(2, dim=-1)
            # Match the CPU draw and initial BF16 rounding in the preceding Jacobian study.
            g = torch.Generator().manual_seed(seed)
            std = cfg.initializer_range
            h = torch.empty(n, cfg.n_embd)
            torch.nn.init.trunc_normal_(h, std=std, a=-3 * std, b=3 * std, generator=g)
            h = (h * math.sqrt(cfg.n_embd)).to(torch.bfloat16).to("cuda", torch.float32)
        else:
            h = m.prelude(tokens)

        def step(state):
            x = torch.cat((state, fixed), dim=-1) if self.huginn else state
            y, _ = m.recurrent_prepared(x, meta, DenseAttention(), compute_gate=False)
            return y[:, : state.size(-1)].contiguous()

        return ids, h, step, None


def inkling_diagnostics(states):
    """Measure returns to earlier states and move the endpoint by one or two passes."""
    later = [x.double() for x in states[-3:-1]]
    values = []
    for i, state in enumerate(states):
        current = state.double()
        distances = [(current - ref).norm() for ref in later]
        distances += [
            (current - states[i - lag].double()).norm() if i >= lag else current.new_zeros(())
            for lag in (2, 3, 4, 5, 6)
        ]
        values.append(torch.stack(distances))
    rows = torch.stack(values).cpu().tolist()
    for i, row in enumerate(rows[:6]):
        for lag in range(2, 7):
            if i < lag:
                row[lag] = None
    return rows


def fixed_route_control(model, step, states):
    # The first controlled update uses the same expert identities as the normal update.
    routes = []
    with model.routes(record=routes):
        step(states[32])
    assert len(routes) == len(model.gates)
    frozen = [states[32]]
    with model.routes(freeze=routes):
        for _ in range(33, 64):
            frozen.append(step(frozen[-1]))
    torch.testing.assert_close(frozen[1], states[33], rtol=0, atol=0)
    output = []
    for k in range(49, 64):
        distances = []
        for trajectory, first in ((states, 1), (frozen, 33)):
            idx = k - first
            current = trajectory[idx].double()
            for lag in (1, 2, 3):
                distances.append((current - trajectory[idx - lag].double()).norm() / current.norm())
        output.append(torch.stack(distances))
    return torch.stack(output).cpu().tolist()


@torch.no_grad()
def run(name, passes=128):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    out = ROOT / f"results/loop{passes}_distance"
    raw = out / "prompts"
    raw.mkdir(exist_ok=True, parents=True)
    inkling = name.startswith(("inkling", "tml"))
    if inkling:
        from inkling_jacobian import InklingModel

        model = InklingModel(name, validation_dir=out / "validation")
    elif name.startswith(("dory", "parcae")):
        model = DenseModel(name)
    else:
        model = HuginnOuro(name)
    manifest = {
        "model": name,
        "revision": model.revision,
        "recurrent_dtype": "float32",
        "distance_dtype": "float64",
        "passes": passes,
        "torch": str(torch.__version__),
    }
    fixed_study = passes == 64 and name == "inkling-2-mini"
    items = questions(32 if fixed_study else 8)
    if fixed_study:
        items.sort(key=lambda r: int(r[0].split("-")[1]) >= 8)
    for item, prompt, _ in items:
        index = int(item.split("-")[1])
        folder = out / "replication" if index >= 8 else raw
        folder.mkdir(exist_ok=True)
        dest = folder / f"{name}_{item}.csv"
        control = out / "fixed_routes" / f"{item}.csv"
        needs_control = fixed_study and index < 8
        if dest.exists() and not (needs_control and not control.exists()):
            continue
        seed = 100 + int(item.split("-")[1]) + 16 * item.startswith("gsm")
        ids, h, step, _ = model.setup(prompt, seed)
        h = h if inkling else step(h)
        states = [h]
        for _ in range(1, passes):
            states.append(step(states[-1]))
        target = states[-1].double()
        measurements = []
        previous = None
        for state in states:
            current = state.double()
            measurements.append(
                torch.stack(
                    (
                        (current - target).norm(),
                        current.norm(),
                        (
                            (current - previous).norm()
                            if previous is not None
                            else current.new_zeros(())
                        ),
                    )
                )
            )
            previous = current
        data = torch.stack(measurements).cpu().tolist()
        base = data[0][0]
        assert base > 0 and data[-1][0] == 0 and all(math.isfinite(x) for row in data for x in row)
        details = inkling_diagnostics(states) if passes == 64 and inkling else None
        tmp = dest.with_suffix(".tmp")
        with tmp.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "model",
                    "prompt",
                    "seed",
                    "positions",
                    "state_width",
                    "pass",
                    f"distance_to_{passes}",
                    "distance_relative_to_pass_1",
                    "state_norm",
                    "distance_from_previous",
                ]
                + (
                    ["distance_to_62", "distance_to_63"] + [f"lag_{lag}" for lag in (2, 3, 4, 5, 6)]
                    if details
                    else []
                )
            )
            for k, (distance, norm, update) in enumerate(data, 1):
                writer.writerow(
                    [
                        name,
                        item,
                        seed,
                        len(ids),
                        h.shape[1],
                        k,
                        distance,
                        distance / base,
                        norm,
                        update if k > 1 else "",
                    ]
                    + (details[k - 1] if details else [])
                )
        tmp.replace(dest)
        if needs_control:
            control.parent.mkdir(exist_ok=True)
            control_rows = fixed_route_control(model, step, states)
            tmp = control.with_suffix(".tmp")
            with tmp.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    ["pass"]
                    + [
                        f"{mode}_lag_{lag}_over_state"
                        for mode in ("normal", "frozen")
                        for lag in (1, 2, 3)
                    ]
                )
                writer.writerows([k, *r] for k, r in enumerate(control_rows, 49))
            tmp.replace(control)
        print(name, item, flush=True)
    (raw / f"{name}.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=DEPTHS)
    parser.add_argument("--passes", type=int, choices=(64, 128), default=128)
    args = parser.parse_args()
    run(args.model, args.passes)
