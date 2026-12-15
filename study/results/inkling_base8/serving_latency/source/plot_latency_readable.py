"""Render separated serving curves from audited CSVs, without rerunning scoring."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, NullLocator
import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT / "results/serving_latency"
MODELS = {
    "ouro-1.4b": "Ouro-1.4B",
    "ouro-2.6b": "Ouro-2.6B",
    "dory1.0-4b-bf16": "Dory-4B",
    "huginn-0125": "Huginn",
    "parcae-770m": "Parcae-770M",
    "inkling-2-mini": "Inkling fixed",
    "tml-d24-varloop-research": "Inkling variable",
}
STYLES = {
    "full": ("Baseline", "#294f78", "o", "-"),
    "spec": ("Spec decoding", "#bd5b16", "^", "--"),
    "shared": ("KV sharing", "#00776b", "s", ":"),
    "joint": ("Both", "#813f82", "D", "-."),
}
COMPARISONS = {"full": ("spec/full", "Spec decoding versus Baseline"),
               "shared": ("joint/shared", "Both versus KV sharing")}
FIELDS = {
    "latency_p50_s": ("latency_median", "Median latency (s)", "median request latency"),
    "latency_p95_s": ("latency_p95", "P95 latency (s)", "95th-percentile request latency"),
    "tpot_p50_ms": ("decode_median", "Median TPOT (ms)", "median per-request time per output token"),
}
POS, NEG = "#15806c", "#c75d37"
CONDITIONS = (
    "Seven released checkpoints use a 120 GiB single-GPU memory allowance. Each point is one "
    "closed-loop concurrency measurement with immediate request replacement, a 256-output-token "
    "cap and the same 128 evaluation questions for latency, all followed to completion under "
    "continuing load. The variable-loop Inkling checkpoint runs a fixed five loops. A token is "
    "one piece of text processed by the model, sometimes a digit or part of a word. Output "
    "throughput counts all committed output in the timing window, including first and emitted "
    "stop tokens; it excludes prompts, rejected guesses and padding. Warm requests already "
    "active at the timer boundary contribute to throughput but not to the latency cohort. "
    "Request latency includes internal admission waiting and prefill. Per-request TPOT is "
    "(last-token time minus first-token time)/(output length minus one); single-token answers "
    "are excluded from TPOT. Output lengths and accuracy can differ, so these curves are not "
    "quality-normalized goodput. There are no repeated-run confidence intervals. See the "
    "[full protocol and measurement conditions](../README.md) and "
    "[interpretation](../INTERPRETATION.md)."
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e1e5e8", lw=.55, zorder=0)
    ax.tick_params(length=2.5, pad=2)


def log_limits(points, field):
    values = [float(p[field]) for p in points]
    assert values and min(values) > 0
    lo, hi = min(values) / 1.16, max(values) * 1.16
    ticks = [m * 10.0**e for e in range(math.floor(math.log10(lo)),
              math.ceil(math.log10(hi)) + 1) for m in (1, 2, 5)
              if lo <= m * 10.0**e <= hi]
    if len(ticks) > 5:
        ticks = [ticks[i] for i in np.linspace(0, len(ticks)-1, 5).round().astype(int)]
    return lo, hi, ticks


def draw_curve(ax, points, arm, field):
    label, color, marker, line = STYLES[arm]
    points = sorted(points, key=lambda r: int(r["concurrency"]))
    x, y = [float(p["output_tokens_s"]) for p in points], [float(p[field]) for p in points]
    ax.plot(x, y, color=color, ls=line, lw=1.5, marker=marker,
            ms=3.2, mfc="white", mew=.8, zorder=3)
    assert int(points[0]["concurrency"]) == 1
    ax.plot(x[0], y[0], color=color, marker=marker, ms=4, zorder=4)
    return Line2D([], [], color=color, ls=line, marker=marker, mfc="white", label=label)


def absolute_axis(ax, model_points, field):
    style_axis(ax)
    lo, hi, ticks = log_limits(model_points, field)
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    ax.set_yticks(ticks, labels=[f"{v:g}" for v in ticks])
    ax.yaxis.set_minor_locator(NullLocator())
    xmax = max(float(p["output_tokens_s"]) for p in model_points)
    ax.set_xlim(0, xmax * 1.07)
    # Keep the last tick away from the adjacent panel's zero label.
    exponent = math.floor(math.log10(xmax))
    steps = [m * 10.0**e for e in range(exponent-2, exponent+1)
             for m in (1, 1.5, 2, 2.5, 3, 4, 5, 7.5)]
    step = max(v for v in steps if v <= .45*xmax)
    ax.set_xticks(np.arange(0, .9*xmax, step))


def save_bundle(fig, out, name, caption, details, manifest, paper_details):
    # Inspect at the actual 6.75-inch export width: nothing is hidden by tight cropping.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = fig.bbox
    for ax in fig.axes:
        box = ax.get_tightbbox(renderer)
        assert box.x0 >= -1 and box.y0 >= -1 and box.x1 <= bounds.x1+1 and box.y1 <= bounds.y1+1, (name, box)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=220)
    plt.close(fig)
    (out / f"{name}.md").write_text(
        f"# {caption}\n\n{details}\n\n{CONDITIONS}\n\n"
        "Figures are exported at 6.75 inches wide, with 9-point axis labels and 8.5-point ticks. "
        "No observations are offset, smoothed or dropped to separate curves.\n\n"
        f"[PDF]({name}.pdf) · [LaTeX]({name}.tex) · [Plot index](README.md) · "
        "[Measurements](../metrics.csv) · [Matched comparisons](../paired.csv)\n"
    )
    try:
        image_path = (out / f"{name}.pdf").relative_to(ROOT.parent).as_posix()
    except ValueError:
        image_path = (out / f"{name}.pdf").as_posix()
    tex_caption = caption + ". " + paper_details.replace("%", r"\%") + (
        " Each point uses one measurement under closed-loop concurrency with a 120 GiB memory "
        "allowance, a 256-output-token cap and the same 128 evaluation questions for latency."
    )
    (out / f"{name}.tex").write_text(
        "\\begin{figure*}[t]\n  \\centering\n"
        f"  \\includegraphics[width=\\textwidth]{{{image_path}}}\n"
        f"  \\caption{{{tex_caption}}}\n  \\label{{fig:readable-{name.replace('_', '-')}}}\n"
        "\\end{figure*}\n"
    )
    manifest[name] = {ext: digest(out / f"{name}.{ext}") for ext in ("png", "pdf", "md", "tex")}


def facets(metrics, out, manifest):
    for field, (name, ylabel, phrase) in FIELDS.items():
        fig, axes = plt.subplots(7, 4, figsize=(6.75, 8.2), sharey="row", sharex="row")
        fig.subplots_adjust(left=.14, right=.965, bottom=.065, top=.95, hspace=.42, wspace=.14)
        for i, (model, label) in enumerate(MODELS.items()):
            points = [p for p in metrics if p["model"] == model]
            for j, arm in enumerate(STYLES):
                ax = axes[i, j]
                handle = draw_curve(ax, [p for p in points if p["arm"] == arm], arm, field)
                absolute_axis(ax, points, field)
                if i == 0:
                    ax.legend(handles=[handle], loc="lower center", bbox_to_anchor=(.5, 1.07),
                              frameon=False, borderaxespad=0, handlelength=1.3, handletextpad=.4)
                if j == 0:
                    ax.set_ylabel(f"{label}\n{ylabel}")
        fig.supxlabel("Output throughput (token/s)", y=.02, fontsize=9)
        caption = f"{phrase.capitalize()} versus throughput with methods separated"
        details = ("Rows show checkpoints; columns show Baseline, Spec decoding, KV sharing and Both. "
                   "Each panel contains exactly one method. All four panels within a row share identical "
                   "axis limits and ticks. Throughput uses a linear scale; latency uses a logarithmic "
                   "scale to expose the low-load region as well as the capacity boundary. Lines connect "
                   "measured points in increasing concurrency, which can turn back in throughput. "
                   "Filled markers identify one concurrent request. Limits differ between checkpoints.")
        save_bundle(fig, out, name, caption, details, manifest,
                    "Each row uses common axis limits across the four methods. Latency is "
                    "logarithmic; throughput is linear. Lines connect increasing concurrency; "
                    "filled markers indicate one request.")


def details_by_model(metrics, out, manifest):
    field = "latency_p95_s"
    for model, label in MODELS.items():
        points = [p for p in metrics if p["model"] == model]
        fig, axes = plt.subplots(2, 2, figsize=(6.75, 4.4), sharex=True, sharey=True)
        fig.subplots_adjust(left=.105, right=.965, bottom=.13, top=.90, hspace=.40, wspace=.14)
        for ax, arm in zip(axes.flat, STYLES):
            handle = draw_curve(ax, [p for p in points if p["arm"] == arm], arm, field)
            absolute_axis(ax, points, field)
            ax.legend(handles=[handle], loc="lower center", bbox_to_anchor=(.5, 1.015),
                      frameon=False, borderaxespad=0)
        for ax in axes[:, 0]:
            ax.set_ylabel("P95 latency (s, log scale)")
        for ax in axes[-1]:
            ax.set_xlabel("Output throughput (token/s)")
        save_bundle(fig, out, f"{model}_latency_p95",
                    f"{label}: request tail latency versus throughput",
                    "The four methods occupy separate panels with identical axis limits and ticks. "
                    "The horizontal axis is linear; the vertical axis is logarithmic. Lines connect "
                    "measured points in increasing concurrency; filled markers identify one request. "
                    "Each panel contains one curve, so coincident methods cannot hide each other.", manifest,
                    "All panels share axis limits. Latency is logarithmic; throughput is linear. "
                    "Lines connect increasing concurrency; filled markers indicate one request.")


def gains(metrics, pairs, out, manifest):
    index = {(p["model"], p["arm"], int(p["concurrency"])): p for p in metrics}
    rows = []
    for p in pairs:
        method, base = p["comparison"].split("/")
        ref, candidate = [index[(p["model"], a, int(p["concurrency"]))] for a in (base, method)]
        # Recompute from measured values, and independently check the audited pair ratios.
        t = float(candidate["output_tokens_s"]) / float(ref["output_tokens_s"])
        d = float(candidate["tpot_p50_ms"]) / float(ref["tpot_p50_ms"])
        e = float(candidate["latency_p95_s"]) / float(ref["latency_p95_s"])
        assert np.allclose([t, 1/d, 1/e], [float(p[k]) for k in
                           ("throughput_ratio", "tpot_p50_speedup", "latency_p95_speedup")], rtol=1e-12)
        rows.append(dict(model=p["model"], comparison=p["comparison"], concurrency=int(p["concurrency"]),
                         throughput_gain_pct=100*(t-1), tpot_reduction_pct=100*(1-d),
                         p95_reduction_pct=100*(1-e)))
    fields = (("throughput_gain_pct", "Throughput\ngain (%)"),
              ("tpot_reduction_pct", "Median TPOT\nreduction (%)"),
              ("p95_reduction_pct", "P95 latency\nreduction (%)"))
    with (out / "gains.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for family, (comparison, label) in COMPARISONS.items():
        fig, axes = plt.subplots(7, 3, figsize=(6.75, 8.2))
        fig.subplots_adjust(left=.14, right=.965, bottom=.065, top=.94, hspace=.50, wspace=.55)
        for i, (model, model_label) in enumerate(MODELS.items()):
            selected = sorted([p for p in rows if (p["model"], p["comparison"]) == (model, comparison)],
                              key=lambda p: p["concurrency"])
            x = np.array([p["concurrency"] for p in selected])
            # Both comparison figures use the same x range for each checkpoint.
            maximum = max(p["concurrency"] for p in rows if p["model"] == model)
            for j, (field, ylabel) in enumerate(fields):
                ax = axes[i, j]
                style_axis(ax)
                y = np.array([p[field] for p in selected])
                ax.fill_between(x, 0, y, where=y >= 0, color=POS, alpha=.18, interpolate=True)
                ax.fill_between(x, 0, y, where=y <= 0, color=NEG, alpha=.22, interpolate=True)
                ax.plot(x, y, color="#273b49", lw=1.35, zorder=3)
                ax.scatter(x, y, c=np.where(y >= 0, POS, NEG), s=12, linewidths=.5,
                           edgecolors="white", zorder=4)
                ax.axhline(0, color="#3e454a", ls="--", lw=.85, zorder=2)
                ax.set_xscale("log", base=2)
                ticks = [v for v in (1, 4, 16, 64, 256, 1024) if v <= maximum]
                ax.set_xticks(ticks, labels=[str(v) for v in ticks])
                ax.set_xlim(.8, maximum*1.15)
                # Shared y ranges across all checkpoints and both comparison figures.
                low = min(0, min(p[field] for p in rows))
                high = max(0, max(p[field] for p in rows))
                margin = (high-low)*.10
                ax.set_ylim(low-margin, high+margin)
                ax.yaxis.set_major_locator(MaxNLocator(4))
                ax.set_ylabel((model_label+"\n" if j == 0 else "")+ylabel)
        fig.supxlabel("Concurrent requests (log scale)", y=.02, fontsize=9)
        fig.legend(handles=[Patch(facecolor=POS, alpha=.3, label="Positive: improvement"),
                            Patch(facecolor=NEG, alpha=.35, label="Negative: regression")],
                   loc="upper center", bbox_to_anchor=(.55, .988), ncol=2, frameon=False)
        save_bundle(fig, out, f"spec_gains_{family}", f"{label}: benefit versus concurrency",
                    "Each panel contains one matched-concurrency comparison. Columns show throughput "
                    "gain, median per-request TPOT reduction and P95 request-latency reduction. "
                    "Throughput gain is 100 times (speculative throughput / reference throughput - 1). "
                    "Latency reduction is 100 times (1 - speculative latency / reference latency). "
                    "Positive values favor speculation for every metric; the dashed zero line marks "
                    "equality. Color and shading also distinguish positive and negative values. The "
                    "concurrency axis is logarithmic. Each metric uses identical vertical limits "
                    "across checkpoints and both KV configurations. Lines and shading connect "
                    "observations, not measured crossover thresholds. No comparison is drawn where "
                    "one method has no measured point. These compare equal concurrency, not equal "
                    "throughput; use the absolute curves and the across-loads table for the latter.", manifest,
                    "Comparisons use equal concurrency. Throughput gain is 100(spec/reference - 1); "
                    "latency reduction is 100(1 - spec/reference). Positive values favor speculation. "
                    "The dashed line marks equality; vertical scales match across checkpoints and "
                    "KV configurations.")
    return len(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=DEFAULT)
    args = ap.parse_args()
    source = args.source.resolve()
    out = source / "figures_readable"
    out.mkdir(exist_ok=True)
    inputs = {name: digest(source/name) for name in
              ("metrics.csv", "paired.csv", "across_loads.csv", "audit.json", "report_complete.json")}
    audit = json.loads((source / "audit.json").read_text())
    metrics, pairs = load_csv(source/"metrics.csv"), load_csv(source/"paired.csv")
    assert audit["complete"] and len(metrics) == audit["points"] and len(pairs) == audit["paired_points"]
    assert len({(p["model"], p["arm"], p["concurrency"]) for p in metrics}) == len(metrics)
    assert {p["model"] for p in metrics} == set(MODELS)
    assert {p["arm"] for p in metrics} == set(STYLES)
    plt.rcParams.update({"font.size":9, "axes.labelsize":9, "xtick.labelsize":8.5,
                         "ytick.labelsize":8.5, "legend.fontsize":8.5, "pdf.fonttype":42})
    manifest = {}
    facets(metrics, out, manifest)
    details_by_model(metrics, out, manifest)
    count = gains(metrics, pairs, out, manifest)
    lines = ["# Separated latency and throughput figures", "",
        "This presentation revision uses the completed, audited 393 measurements and 186 matched "
        "comparisons. It changes only the presentation. Every original point remains visible. "
        "The original scoring snapshot, CSVs and audit are unchanged.", "",
        "## How to read the figures", "",
        "Use the method-separated plots to compare throughput and latency without four lines "
        "covering one another. Each row has common limits across all four methods. The logarithmic "
        "latency axis preserves low-load detail while retaining the capacity boundary. Separate "
        "single-checkpoint figures enlarge the tail-latency curves.", "",
        "Use the percent-change plots to see the size and sign of speculation's effect at the "
        "same concurrent-request count. Full KV and shared KV occupy separate figures; each panel "
        "contains one curve. Above zero means improvement for both throughput and latency. Read "
        "the captions for the percentage denominators. Equal-concurrency gains do not replace "
        "a comparison at a target throughput.", "", CONDITIONS, "",
        "## Method-separated overviews", "",
        "| Metric | Preview | PDF | Caption | LaTeX |", "|---|---|---|---|---|"]
    for _, (name, _, phrase) in FIELDS.items():
        lines.append(f"| {phrase.capitalize()} | [PNG]({name}.png) | [PDF]({name}.pdf) | "
                     f"[MD]({name}.md) | [TeX]({name}.tex) |")
    lines += ["", "## Speculation gains at matched concurrency", ""]
    for family, (_, label) in COMPARISONS.items():
        name = f"spec_gains_{family}"
        lines += [f"{label}: [PNG]({name}.png) · [PDF]({name}.pdf) · [Caption]({name}.md) · "
                  f"[LaTeX]({name}.tex)", ""]
    lines += ["Percentage values are retained in [gains.csv](gains.csv).", "",
              "## Enlarged tail-latency plots", ""]
    for model, label in MODELS.items():
        name = f"{model}_latency_p95"
        lines.append(f"- {label}: [PNG]({name}.png) · [PDF]({name}.pdf) · "
                     f"[Caption]({name}.md) · [LaTeX]({name}.tex)")
    lines += ["", "## Reproduction and provenance", "", "```sh",
        "/tmp/lr-supp/e1/bin/python study/plot_latency_readable.py", "```", "",
        "[Renderer snapshot](plot_latency_readable_snapshot.py) · [Input and output hashes](render_manifest.json). "
        "Every exported PDF is 6.75 inches wide; use it at text width to retain 9-point axis labels "
        "and 8.5-point ticks. The renderer checks figure bounds and independently verifies every "
        "percent change against both the original metrics and audited comparison ratios.", ""]
    (out / "README.md").write_text("\n".join(lines))
    (out / "plot_latency_readable_snapshot.py").write_bytes(Path(__file__).read_bytes())
    assert inputs == {name: digest(source/name) for name in inputs}
    (out / "render_manifest.json").write_text(json.dumps(dict(
        complete=True, measured_points=len(metrics), paired_points=count,
        inputs=inputs, renderer_sha256=digest(Path(__file__)), figures=manifest,
        gains_sha256=digest(out/"gains.csv"), numpy=np.__version__, matplotlib=matplotlib.__version__,
        width_inches=6.75, axis_label_points=9, tick_label_points=8.5), indent=2)+"\n")
    print(f"Rendered {len(manifest)} figure bundles from {len(metrics)} measured points and {count} comparisons.")


if __name__ == "__main__":
    main()
