"""Record normal per-question trajectories and replay interventions across model families."""

import argparse
import time
from collections import defaultdict
from pathlib import Path

import torch

from early_late_answers import grade
from early_late_families import IFM, load_family
from early_late_ifm import (
    OUT,
    first_read,
    geometry,
    json_dump,
    norm,
    records,
    write_array,
)
from early_late_inputs import prompt
from early_late_loop_data import rank
from loop_roles_engine import DEPTHS


def execute(
    m,
    seq,
    key,
    depth,
    pos,
    read,
    *,
    capture=False,
    inspect=False,
    measure_entropy=True,
    patch=None,
    alternate=False,
):
    history = []
    saved = []
    physical = []
    ent_at_layer = []
    captured_attention = 0
    handles = []

    def save(i):
        def collect(mod, args, out):
            nonlocal captured_attention
            assert len(ent) in (captured_attention, captured_attention + 1)
            ent_at_layer.append(len(ent) - 1 if len(ent) > captured_attention else None)
            captured_attention = len(ent)
            x = out[0] if isinstance(out, tuple) else out
            saved.append(x.reshape(-1, x.shape[-1])[pos].detach().clone())
            physical.append(i)

        return collect

    if capture:
        handles = [
            layer.register_forward_hook(save(i)) for i, layer in enumerate(m.layers)
        ]
    try:
        with m.entropy(capture and measure_entropy) as ent:
            h = m.begin(seq, key, alternate)
            if inspect:
                history.append(m.view(h).clone())
            for k in range(1, depth + 1):
                h = m.step(h, k)
                if patch and k == patch[0]:
                    h = h.clone()
                    v = m.view(h)
                    v[pos] = (v[pos].float() - patch[1]).to(v.dtype)
                if inspect:
                    history.append(m.view(h).clone())
            z = m.read(h, read)
    finally:
        for hook in handles:
            hook.remove()
    vals = torch.stack(ent).tolist() if ent else []
    return (
        z,
        history,
        saved,
        physical,
        [vals[i] if i is not None else None for i in ent_at_layer],
    )


def outputs(m, ids, g, depth, pos, patch=None):
    return execute(
        m, ids + g[:-1], m.key, depth, pos, list(range(pos, pos + len(g))), patch=patch
    )[0]


def score(z, g):
    v = (
        z.float()
        .log_softmax(-1)
        .gather(1, torch.tensor(g, device=z.device)[:, None])[:, 0]
    )
    return dict(S=float(v.mean()), logprobs=v.tolist(), first=first_read(z[0], g[0]))


def capture(m, r, ids, g, phase, variant):
    pos = len(ids) - 1
    dep = m.R * (2 if phase == "extended" else 1)
    cap = r["dataset"] != "GSM8K" and phase != "extended"
    z, h, states, phys, ent = execute(
        m,
        ids,
        r["id"],
        dep,
        pos,
        [pos],
        capture=cap,
        inspect=True,
        alternate=phase == "alternate",
    )
    if cap:
        assert len(states) == len(phys) == len(ent), (m.name, len(phys), len(ent))
    moves = []
    for k in range(1, len(h)):
        info, positions = geometry(h[k - 1][None], h[k][None], h[1][None])
        info["positions"] = positions
        if m.ink:
            width = m.m.config.width
            d = (h[k][pos].float() - h[k - 1][pos].float()).reshape(-1, width)
            info["message_slot_step"] = norm(d).tolist()
        moves.append(info)
    result = dict(
        movement=moves, readout=first_read(z[0], g[0]), physical=phys, entropy=ent
    )
    if phase == "extended":
        info, positions = geometry(h[m.R][None], h[2 * m.R][None], h[1][None])
        result["reference_to_double"] = dict(**info, positions=positions)
    return result, states


def edits(m, h, pos):
    early, late = 2, m.R
    vectors = {k: h[k][pos].float() - h[k - 1][pos].float() for k in (early, late)}
    arms = {
        "normal": None,
        "zero_E": (early, vectors[early] * 0),
        "half_E": (early, vectors[early] * 0.5),
    }
    if early != late:
        lengths = {k: float(norm(v)) for k, v in vectors.items()}
        eta = 0.5 * min(lengths.values())
        arms.update(
            zero_L=(late, vectors[late] * 0), half_L=(late, vectors[late] * 0.5)
        )
        for tag, k, other in (("E", early, late), ("L", late, early)):
            for name, d in (("equal", k), ("swap", other)):
                v = vectors[d]
                arms[name + "_" + tag] = (
                    k,
                    v * (eta / lengths[d]) if lengths[d] else v * 0,
                )
    return arms


def interventions(m, r, ids, g):
    pos = len(ids) - 1
    _, h, *_ = execute(m, ids, m.key, m.R, pos, [pos], inspect=True)
    arms = edits(m, h, pos)
    rows = {}
    seq = ids + g[:-1]
    read = list(range(pos, pos + len(g)))
    state = m.begin(seq, m.key)
    checkpoints = {}
    boundaries = {patch[0] for patch in arms.values() if patch}
    for k in range(1, m.R + 1):
        state = m.step(state, k)
        if k in boundaries:
            checkpoints[k] = state
    ref = m.read(state, read)
    for a, patch in arms.items():
        if patch:
            d, vec = patch
            state = checkpoints[d].clone()
            mutable = m.view(state)
            mutable[pos] = (mutable[pos].float() - vec).to(mutable.dtype)
            for k in range(d + 1, m.R + 1):
                state = m.step(state, k)
            z = m.read(state, read)
        else:
            z = ref
        if a.startswith("zero"):
            assert torch.equal(ref, z)
        rec = score(z, g)
        rec["H"] = float(score(ref, g)["S"] - rec["S"])
        if patch:
            k, v = patch
            old = h[k][pos]
            rec.update(
                depth=k,
                requested_write=float(norm(v)),
                actual_write=float(
                    norm((old.float() - v).to(old.dtype).float() - old.float())
                ),
            )
        rows[a] = rec
    return dict(conditions=rows), []


def answers(m, r, ids, g):
    pos = len(ids) - 1
    depths = (
        (1, 2, 4, 8, 16, 24, 31, 32) if m.name == "huginn-0125" else range(1, m.R + 1)
    )
    cfg = {f"depth_{d}": (d, None) for d in depths}
    if r["micro"]:
        _, h, *_ = execute(m, ids, m.key, m.R, pos, [pos], inspect=True)
        for a, p in edits(m, h, pos).items():
            if p and not a.startswith("zero"):
                cfg[a] = (m.R, p)
    active = {arm: () for arm in cfg}
    done = {}
    while active:
        groups = defaultdict(list)
        for arm, prefix in active.items():
            groups[prefix].append(arm)
        for prefix, names in groups.items():
            seq = ids + list(prefix)
            state = m.begin(seq, m.key)
            needed = {cfg[arm][0] for arm in names}
            needed.update(cfg[arm][1][0] for arm in names if cfg[arm][1])
            cache = {}
            for k in range(1, max(needed) + 1):
                state = m.step(state, k)
                if k in needed:
                    cache[k] = state
            scores = {}
            direct_output = m.name == "ouro-raw-injection" or m.name.startswith("ouro-")
            for arm in names:
                d, patch = cfg[arm]
                if patch and not (prefix and direct_output and patch[0] == d):
                    edit, vec = patch
                    changed = cache[edit].clone()
                    view = m.view(changed)
                    view[pos] = (view[pos].float() - vec).to(view.dtype)
                    for k in range(edit + 1, d + 1):
                        changed = m.step(changed, k)
                    z = m.read(changed, [-1])[0]
                else:
                    if d not in scores:
                        scores[d] = m.read(cache[d], [-1])[0]
                    z = scores[d]
                tok = int(z.argmax())
                gen = (*prefix, tok)
                text = m.decode(list(gen))
                stop = (
                    "eos"
                    if tok in m.eos
                    else "newline"
                    if "\n" in text
                    else "limit"
                    if len(gen) == 32
                    else ""
                )
                if stop:
                    ans = (
                        m.decode(list(gen[:-1]))
                        if stop == "eos"
                        else text.partition("\n")[0]
                    ).strip()
                    done[arm] = dict(
                        tokens=list(gen), text=ans, stop=stop, **grade(ans, r)
                    )
                    del active[arm]
                else:
                    active[arm] = gen
    return dict(answers=done), []


@torch.inference_mode()
def main(a):
    torch.set_num_threads(1)
    m = load_family(a.model, a.path)
    if a.fp32:
        torch.backends.cuda.matmul.allow_tf32 = False
        if m.ink:
            # The experiment executes only the language backbone and vocabulary head.
            # Move through CPU to keep the BF16 and FP32 copies out of GPU memory together.
            m.m.cpu()
            torch.cuda.empty_cache()
            m.m.lm.set_experts_implementation("eager")
            m.m.tm.float().cuda()
            m.m.lm.lm_head.float().cuda()
            m.m.lm.logit_softcap.float().cuda()
            m.m.readout_dtype = torch.float32
        else:
            m.m.float()
        m.meta = {**m.meta, "precision": "FP32 replay of published weights"}
    if a.phase == "precision":
        assert a.fp32
        for phase in ("trace", "intervention"):
            a.phase = phase
            run_stage(a, m)
    elif a.phase == "features":
        from copy import copy

        for split, variant in (
            ("validation", "normal"),
            ("train", "normal"),
            ("eval", "reverse"),
            ("eval", "no_question"),
        ):
            opt = copy(a)
            opt.split, opt.phase, opt.variant = split, "trace", variant
            run_stage(opt, m)
    elif a.phase == "suite":
        from copy import copy

        stages = [
            ("eval", "intervention", "normal"),
            ("eval", "answers", "normal"),
            ("eval", "extended", "normal"),
            ("train", "trace", "normal"),
            ("validation", "trace", "normal"),
            ("eval", "trace", "reverse"),
            ("eval", "trace", "no_question"),
        ]
        if a.model in ("huginn", "parcae-770m", "huginn-0125"):
            stages.insert(0, ("eval", "alternate", "normal"))
        for split, phase, variant in stages:
            opt = copy(a)
            opt.split, opt.phase, opt.variant = split, phase, variant
            run_stage(opt, m)
    else:
        run_stage(a, m)


def run_stage(a, m):
    part = (
        OUT
        / a.split
        / a.model
        / (a.phase if a.variant == "normal" else a.phase + "_" + a.variant)
    )
    if a.fp32:
        part = part.with_name(part.name + "_fp32")
    part.mkdir(parents=True, exist_ok=True)
    json_dump(
        part / "metadata.json",
        {
            **m.meta,
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "rounds": m.R,
        },
    )
    rows = records(a.split)
    if a.phase in ("alternate", "extended", "intervention") or a.fp32:
        rows = [r for r in rows if r["micro"]]
        if a.phase == "alternate" or a.fp32:
            rows = sorted(rows, key=lambda r: rank("micro", r["id"]))[:128]
    if a.variant != "normal":
        rows = [r for r in rows if r["dataset"] != "GSM8K"]
    if a.dataset:
        rows = [r for r in rows if r["dataset"] == a.dataset]
    for j, r in enumerate(rows):
        if j % a.shards != a.shard or (a.limit is not None and j >= a.limit):
            continue
        path = part / (r["id"] + ".json.gz")
        if path.exists():
            if a.phase != "extended":
                continue
            from score_early_late import getrow

            if "reference_to_double" in getrow(path):
                continue
        m.key = r["id"]
        t = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        p = prompt(r, a.variant)
        ids = m.encode(p)
        join = m.encode(p + " " + r["answer"])
        assert join[: len(ids)] == ids, (m.name, m.key)
        g = join[len(ids) :]
        assert g
        if a.phase == "intervention":
            item, states = interventions(m, r, ids, g)
        elif a.phase == "answers":
            item, states = answers(m, r, ids, g)
        elif a.split in ("train", "validation") or a.variant != "normal":
            z, _, states, physical, _ = execute(
                m,
                ids,
                m.key,
                m.R,
                len(ids) - 1,
                [-1],
                capture=True,
                measure_entropy=False,
            )
            item = dict(physical=physical, readout=first_read(z[0], g[0]))
        else:
            item, states = capture(m, r, ids, g, a.phase, a.variant)
        if states:
            write_array(
                part / (r["id"] + ".npy"),
                torch.stack(states)
                .float()
                .cpu()
                .numpy()
                .astype("float32" if a.fp32 else "float16"),
            )
        item.update(
            id=m.key,
            dataset=r["dataset"],
            group=r["group"],
            prompt_ids=ids,
            gold_ids=g,
            seconds=time.perf_counter() - t,
            peak_bytes=torch.cuda.max_memory_allocated(),
        )
        json_dump(path, item)
        if j // a.shards % 128 == 0:
            print(m.name, j, round(item["seconds"], 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=(*IFM, *DEPTHS))
    p.add_argument("path", type=Path)
    p.add_argument("split", choices=("pilot", "train", "validation", "eval"))
    p.add_argument(
        "phase",
        choices=(
            "trace",
            "extended",
            "alternate",
            "answers",
            "intervention",
            "suite",
            "precision",
            "features",
        ),
    )
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--dataset")
    p.add_argument("--limit", type=int)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument(
        "--variant", choices=("normal", "no_question", "reverse"), default="normal"
    )
    main(p.parse_args())
