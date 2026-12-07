"""Audit the frozen-budget Inkling rerun and compare it with archived measurements."""

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tokenizers import Tokenizer

from kv_rounds import score
from score_model_budget_serving import audit_window, STYLES
from serving_peak_protocol import ARMS, digest, read, write

MODELS = ("inkling-2-mini", "tml-d24-varloop-research")
LABELS = dict(zip(MODELS, ("Inkling fixed", "Inkling variable")))
DEFAULT = Path(__file__).parent / "results/serving_budget/inkling_kv_optimized_v2"


def csv_file(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def collect(root, model, budget, cap, manifest, tokenizer, gold):
    directory = root / model / f"{budget}GiB"
    if cap != manifest["cap"]:
        directory /= f"cap{cap}"
    rows = []
    order = random.Random(manifest["seeds"][0]).sample(manifest["held"], len(manifest["held"]))
    for arm in ARMS:
        result = read(directory / f"result-{arm}.json")
        assert result["status"] == "measured"
        assert result["protocol_hash"] == digest(dict(protocol=manifest, cap=cap))
        b = result["batch"]
        trial = read(directory / f"confirm-{arm}-{b}-0.json")
        audit_window(trial, order, cap, budget)
        assert trial["gpu"] == result["gpu"]
        answers = trial["answers"]
        assert len(answers) == 512 and [a["item"] for a in answers] == order
        for answer in answers:
            parsed = score(tokenizer.decode(answer["tokens"], skip_special_tokens=False), answer["reason"])
            assert parsed == answer["answer"]
            assert answer["correct"] == (parsed == gold[answer["item"]])
        rows.append(dict(model=model, budget_GiB=budget, cap=cap, arm=arm, concurrency=b,
                         tokens_s=trial["tokens"]/trial["seconds"],
                         requests_s=trial["requests"]/trial["seconds"],
                         peak_GiB=trial["peak_bytes"]/2**30,
                         correct_512=sum(a["correct"] for a in answers),
                         mean_output_tokens=sum(len(a["tokens"]) for a in answers)/512,
                         capped_512=sum(a["reason"]=="limit" for a in answers),
                         acceptance=trial["accepted"]/trial["proposed"] if trial["proposed"] else "",
                         largest_tested_feasible=result["largest_tested_feasible"],
                         largest_temporary_KV_MiB=trial.get("kv_pack_max_bytes",0)/2**20,
                         convolution_scratch_MiB=trial.get("convolution_scratch_bytes",0)/2**20,
                         gpu=trial["gpu"]))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT)
    ap.add_argument("--before", type=Path, default=DEFAULT.parent / "model_budgets")
    ap.add_argument("--weights", type=Path, default=Path("/tmp/lr-supp/models"))
    a = ap.parse_args()
    manifest = read(a.out / "protocol.json")
    assert manifest == read(a.before / "protocol.json")
    assert read(a.out/"measurement_policy.json") == read(a.before/"measurement_policy.json")
    dataset = Path(__file__).parent / "data/gsm8k_test.jsonl"
    assert hashlib.sha256(dataset.read_bytes()).hexdigest() == manifest["dataset_sha256"]
    gold = [json.loads(s)["answer"].rsplit("####",1)[1].strip().replace(",","")
            for s in dataset.read_text().splitlines()]
    rows, comparison, memory, cats = [], [], [], []
    for model in MODELS:
        tk = Tokenizer.from_file(str(a.weights/model/"tokenizer.json"))
        plan = read(a.out/model/"budgets.json")
        assert plan == read(a.before/model/"budgets.json")
        assert read(a.out/model/"verifier_check.json")["exact_tokens_hits_and_admissions"]
        jobs = [(b, manifest["cap"]) for b in plan["budgets_gib"]]
        jobs += [(plan["budgets_gib"][1], manifest["supplemental_cap"])]
        for budget, cap in jobs:
            directory = a.out/model/f"{budget}GiB"
            if cap != manifest["cap"]:
                directory /= f"cap{cap}"
            env = read(directory/"environment.json")
            assert not env["load_gpu_activity"]["foreign_samples"]
            for name, sha in env["sources"].items():
                assert hashlib.sha256((a.out/"sources"/f"{sha}.py").read_bytes()).hexdigest() == sha, name
            for path in directory.glob("*.json"):
                if not path.name.startswith(("probe-","capacity-","search-","retune-","confirm-")):
                    continue
                trial = read(path)
                assert trial["gpu"] == env["gpu"]
                assert trial["gpu_activity"]["samples"] > 0
                assert not trial["gpu_activity"]["foreign_samples"], path
                if trial["feasible"]:
                    assert trial["peak_bytes"] <= budget * 2**30
                    if path.name.startswith(("search-","retune-")):
                        seed = manifest["tune_seed"] + int(path.name.startswith("retune-"))
                        order = random.Random(seed).sample(manifest["tune"],256)
                        audit_window(trial, order, cap, budget)
            after = collect(a.out, model, budget, cap, manifest, tk, gold)
            before = collect(a.before, model, budget, cap, manifest, tk, gold)
            rows.extend(after)
            for new, old in zip(after, before, strict=True):
                comparison.append(dict(model=model, budget_GiB=budget, cap=cap, arm=new["arm"],
                    same_physical_gpu=new["gpu"] == old["gpu"],
                    before_concurrency=old["concurrency"], after_concurrency=new["concurrency"],
                    before_tokens_s=old["tokens_s"], after_tokens_s=new["tokens_s"],
                    speedup=new["tokens_s"]/old["tokens_s"],
                    before_correct_512=old["correct_512"], after_correct_512=new["correct_512"]))
        budget = plan["budgets_gib"][1]
        olddir = a.before/model/f"{budget}GiB"
        newdir = a.out/"matched_original"/model/f"{budget}GiB"
        old = {(r["arm"], r["batch"]): r for r in read(olddir/"profile-summary.json")["records"]}
        for new in read(newdir/"profile-summary.json")["records"]:
            prev = old[new["arm"], new["batch"]]
            for prefix, directory in (("before", olddir), ("after", newdir)):
                raw = read(directory/f"profile-{new['arm']}-{new['batch']}.json")
                order = random.Random(manifest["seeds"][0]).sample(manifest["held"],512)
                audit_window(raw, order, manifest["cap"], budget)
            memory.append(dict(model=model, budget_GiB=budget, arm=new["arm"], batch=new["batch"],
                persistent_KV_GiB=new["persistent_KV_GiB"],
                before_peak_GiB=prev["serving_peak_GiB"], after_peak_GiB=new["serving_peak_GiB"],
                saved_GiB=prev["serving_peak_GiB"]-new["serving_peak_GiB"],
                before_non_KV_GiB=prev["non_KV_peak_GiB"], after_non_KV_GiB=new["non_KV_peak_GiB"],
                before_graph_ms=prev["graph_ms_per_tick"], after_graph_ms=new["graph_ms_per_tick"],
                before_tokens_s=prev["tokens_s"], after_tokens_s=new["tokens_s"]))
        for arm in ARMS:
            row = dict(model=model, arm=arm)
            for prefix, directory in (("before", olddir), ("after", newdir)):
                trace = read(directory/f"operators-{arm}.json")
                assert not trace.get("gpu_activity",{}).get("foreign_samples")
                events = [e for e in trace["operators"] if e["name"]=="aten::cat"]
                row.update({prefix+"_cat_calls":sum(e["count"] for e in events),
                            prefix+"_cat_gpu_ms":sum(e["self_gpu_us"] for e in events)/1000})
                events = [e for e in trace["operators"] if e["name"]=="aten::copy_"]
                row.update({prefix+"_copy_calls":sum(e["count"] for e in events),
                            prefix+"_copy_gpu_ms":sum(e["self_gpu_us"] for e in events)/1000})
            cats.append(row)
    for name, data in (("peaks",rows),("before_after",comparison),("matched_memory",memory),("concatenation",cats)):
        csv_file(a.out/f"{name}.csv",data)
    write(a.out/"audit.json",dict(primary_points=24,length_control_points=8,
          answers=32*512, matched_profiles=len(memory), same_protocol=True,
          same_budgets=True,same_physical_gpus=all(r["same_physical_gpu"] for r in comparison),
          changed_device_points=[dict(model=r["model"],budget_GiB=r["budget_GiB"],cap=r["cap"],arm=r["arm"])
                                 for r in comparison if not r["same_physical_gpu"]],exact_validation=True))
    figure(rows, a.out)
    report(a.out, rows, comparison, memory, cats)


def figure(rows, out):
    plt.rcParams.update({"font.size":9,"axes.labelsize":9,"legend.fontsize":8})
    fig, axes = plt.subplots(2,2,figsize=(7.0,4.6))
    for i, model in enumerate(MODELS):
        sub = [r for r in rows if r["model"]==model and r["cap"]==256]
        for arm,(label,color,marker,line) in STYLES.items():
            pts = sorted((r for r in sub if r["arm"]==arm),key=lambda r:r["budget_GiB"])
            for ax,field in zip(axes[i],("tokens_s","concurrency")):
                ax.plot([r["budget_GiB"] for r in pts],[r[field] for r in pts],label=label,
                        color=color,marker=marker,ls=line,lw=1.6,ms=4,mfc="white")
        axes[i,0].set_ylabel(f"{LABELS[model]}\nOutput tokens/s")
        axes[i,1].set_ylabel("Concurrent requests")
        for ax in axes[i]:
            ax.set_xlabel("Total GPU memory budget (GiB)")
            ax.set_xticks(sorted({r["budget_GiB"] for r in sub}))
            ax.grid(axis="y",color="#dddddd",lw=.5)
            ax.spines[["top","right"]].set_visible(False)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",ncol=4,frameon=False,bbox_to_anchor=(.52,1.0))
    fig.tight_layout(rect=(0,0,1,.94),pad=.7,h_pad=1.0,w_pad=1.2)
    for ext in ("pdf","png"):
        fig.savefig(out/f"optimized_serving.{ext}",dpi=220)
    plt.close(fig)
    (out/"optimized_serving.tex").write_text(r"""% Designed at 7 inches wide; use the full two-column text width.
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{study/results/serving_budget/inkling_kv_optimized_v2/optimized_serving.pdf}
  \caption{Sustained Inkling serving after directly packing attention inputs and reusing temporary storage. Each method independently selects concurrency on the original calibration pool under the same total GPU memory budgets. Throughput counts emitted output tokens, including stop tokens and excluding prompts and rejected guesses. The output cap is 256 tokens. Each point uses one confirmation window; lines do not indicate uncertainty.}
  \label{fig:inkling-reusable-kv-serving}
\end{figure*}
""")


def report(out, rows, comparisons, memory, cats):
    lines = ["# Inkling temporary-buffer optimization", "",
        "The optimization preserves the model computations and the verifier-before-draft publication order. It directly packs both visits into the attention input with one copy per query head, removing the separate compact buffers, batch concatenation and subsequent grouped-query head expansion. The resulting tensor is local to each attention call; the CUDA Graph pool reuses its storage for later layers and MLP workspaces, with no allocation during replay. Convolution gathers write directly into a reusable final batch buffer. Persistent prompt KV, generated KV, recurrent messages, and per-pass convolution history keep their original meaning.", "",
        "The frozen protocol uses 256 calibration questions and 512 independent evaluation questions and the original three total-memory budgets per checkpoint. All four methods at a budget use the same exclusive NVIDIA L20X. Original physical GPUs are retained except for fixed Inkling at 67 GiB, reassigned to another L20X because the original card was occupied by an unrelated resident service; treat its before/after timing comparison accordingly. The middle-budget matched-concurrency diagnostics retain the original physical GPUs. Every method repeats concurrency selection. The timed queue stays full, includes replacement prompt processing, and runs for at least 60 seconds and 128 ticks. Each primary point has one confirmation window. Output token counts include emitted stopping tokens and exclude prompts, padding, and rejected guesses. A token is a text fragment handled by the model, sometimes a digit or part of a word.", "",
        "## Same-budget results", "",
        "| Checkpoint | Budget (GiB) | Method | Before → after concurrency | Before → after output tokens/s | Ratio | Correct / 512 after |",
        "|---|---:|---|---:|---:|---:|---:|"]
    for r in comparisons:
        if r["cap"] != 256: continue
        lines.append(f"| {LABELS[r['model']]} | {r['budget_GiB']} | {STYLES[r['arm']][0]} | {r['before_concurrency']} → {r['after_concurrency']} | {r['before_tokens_s']:.1f} → {r['after_tokens_s']:.1f} | {r['speedup']:.3f}× | {r['after_correct_512']} |")
    lines += ["", "## Original matched-concurrency diagnostic", "",
        "These separate instrumented windows preserve the original matched batch sizes. Serving peaks exclude loading; all persistent KV bytes are unchanged at the same batch size. Their time breakdown is not an additive decomposition of the independently retuned primary results.", "",
        "| Checkpoint | Method | Batch | Before → after serving peak (GiB) | Saved (GiB) | Before → after graph time (ms/tick) |",
        "|---|---|---:|---:|---:|---:|"]
    for r in memory:
        lines.append(f"| {LABELS[r['model']]} | {STYLES[r['arm']][0]} | {r['batch']} | {r['before_peak_GiB']:.3f} → {r['after_peak_GiB']:.3f} | {r['saved_GiB']:.3f} | {r['before_graph_ms']:.3f} → {r['after_graph_ms']:.3f} |")
    lines += ["", "## Validation and limits", "",
        "Both checkpoints reproduce every old output, guess hit/miss flag, and slot-admission result across four methods, three simultaneous slots and 100 ticks per method. The check forces wrong guesses, replaces requests at different ticks, and recycles slots at the output cap. Synthetic buffer checks compare exact KV contents and donor-bank updates against explicit assembly, including mixed ages, strided projections and CUDA Graph replay. Convolution ring checks include wraparound and mixed ages.", "",
        "At unchanged concurrency the buffer rewrite is numerically identical. Retuning concurrency changes BF16 matrix shapes and request grouping, so complete freely generated answers need not remain identical across operating points. Accuracy, actual lengths, capped answers and requests/s are retained in peaks.csv. These measurements use the existing BF16 Transformers implementation with eager attention and grouped expert matrix multiplication, not the native quantized release engine.", "",
        "Speculation still computes extra suffix and output-head rows and maintains a second live position. Rejected guesses still require repair. The measured residual difference includes these effects and remaining implementation workspace; it is not a lower bound required by the algorithm.", "",
        "[Full measurements](peaks.csv) · [Before/after comparison](before_after.csv) · [Matched memory](matched_memory.csv) · [Concatenation and copy operators](concatenation.csv) · [Audit](audit.json) · [Figure](optimized_serving.pdf) · [LaTeX](optimized_serving.tex)", "",
        "The operator diagnostic sums all aten::cat and aten::copy_ operators across eight eager ticks at batch eight; it is not restricted to KV and is separate from the graph-replay throughput denominator. The 512-token output-cap control is in peaks.csv and before_after.csv; it changes both reserved storage and the generated workload."]
    (out/"README.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
