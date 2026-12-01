"""Check quadrature refinement and localize an expert switch on real state segments."""

import argparse
import json

import torch

from check_jacobian_families import OUT, compare, integrate, length
from inkling_jacobian import InklingModel
from real_loop_paths import questions


def bracket_switch(model, step, h, delta, actual):
    def at(s):
        route = []
        with model.routes(record=route):
            y = step(h + s * delta)
        return y, torch.stack(route).sort(dim=-1).values

    left, right = 0.0, 1.0
    (yl, rl), (yr, rr) = at(left), at(right)
    if torch.equal(rl, rr):
        return []
    trajectory = []
    for i in range(1, 20):
        mid = (left + right) / 2
        ym, rm = at(mid)
        if torch.equal(rl, rm):
            left, yl, rl = mid, ym, rm
        else:
            right, yr, rr = mid, ym, rm
        if i not in (10, 13, 16, 19):
            continue
        w = right - left
        row = dict(
            left=left,
            right=right,
            width=w,
            output_change_over_whole_step=length(yr - yl) / length(actual),
            changed_fraction=float((rl != rr).any(-1).float().mean()),
        )
        for s0, s1, first in ((left - w, left, True), (right, right + w, False)):
            if s0 < 0 or s1 > 1:
                continue
            if first:
                y0, r0 = at(s0)
                y1, r1 = yl, rl
            else:
                y0, r0 = yr, rr
                y1, r1 = at(s1)
            if torch.equal(r0, r1):
                row["same_routes_neighbor_change_over_whole_step"] = length(y1 - y0) / length(
                    actual
                )
                break
        trajectory.append(row)
    return trajectory


@torch.no_grad()
def audit(name):
    m = InklingModel(name)
    dest = OUT / "routes"
    dest.mkdir(exist_ok=True, parents=True)
    for item, prompt, _ in questions(8):
        if item not in ("arc-0", "gsm-0"):
            continue
        _, h, step, _ = m.setup(prompt, 100 if item == "arc-0" else 116)
        states = [None, h]
        for _ in range(31):
            states.append(step(states[-1]))
        rows = {}
        for t in (1, 30):
            h, nxt, after = states[t : t + 3]
            d, actual = nxt - h, after - nxt
            row = {"brackets": bracket_switch(m, step, h, d, actual)}
            left = []
            with m.routes(record=left):
                step(h)
            for n in (16, 32):
                row[f"dynamic{n}"] = compare(integrate(step, h, d, n), actual)
                with m.routes(freeze=left):
                    fixed_target = step(nxt) - step(h)
                    row[f"fixed{n}"] = compare(integrate(step, h, d, n), fixed_target)
            rows[t] = row
            print(name, item, t, row, flush=True)
        (dest / f"{name}_{item}.json").write_text(
            json.dumps(rows, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=("inkling-2-mini", "tml-d24-varloop-research"))
    audit(p.parse_args().model)
