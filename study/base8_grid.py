"""Archive and score the fixed-depth base checkpoint with the original grid criteria."""

from pathlib import Path
import argparse

import finish_varloop3_grid as grid
from paper_depths import BASE, DEFAULTS

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    grid.VAR, grid.VAR_LOOPS = BASE, DEFAULTS[BASE]
    grid.EXPECTED = {"forward": 20965, "skip": 6144}
    grid.OUT = grid.ROOT / "results/inkling_base8/grid"
    grid.ARCHIVE = (
        grid.ROOT.parents[1] / "experiment-runs/section5-layer-loop-grid-base8"
    )
    grid.run(a.work.resolve(), a.wait)
