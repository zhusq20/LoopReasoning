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
from score_model_budget_serving import audit_window, STYLES as BASE_STYLES
from serving_peak_protocol import ARMS, digest, read, write

MODELS = ("inkling-2-mini", "tml-d24-varloop-research")
LABELS = dict(zip(MODELS, ("Inkling fixed", "Inkling variable")))
DEFAULT = Path(__file__).parent / "results/serving_budget/inkling_kv_optimized_v2"
STYLES = {**BASE_STYLES, "joint": ("Spec + KV sharing", *BASE_STYLES["joint"][1:])}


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
        assert (trial["model"], trial["arm"], trial["batch"], trial["cap"], trial["budget_gib"]) == (model, arm, b, cap, budget)
        audit_window(trial, order, cap, budget)
        assert trial["gpu"] == result["gpu"]
        answers = trial["answers"]
        assert len(answers) == 512 and [a["item"] for a in answers] == order
        for answer in answers:
            assert 1 <= len(answer["tokens"]) <= cap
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
    assert len({r["gpu"] for r in rows}) == 1, directory
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT)
    ap.add_argument("--before", type=Path, default=DEFAULT.parent / "model_budgets")
    ap.add_argument("--weights", type=Path, default=Path("/tmp/lr-supp/models"))
    ap.add_argument("--include-length-control", action="store_true")
    a = ap.parse_args()
    validation = read(a.out/"validation.json")
    assert validation["exact_tokens_hits_and_admissions"]
    assert read(a.out/"kernel_check.json")["exact"]
    for short in ("fixed", "var"):
        before_check = read(a.out/f"check-{short}-before.json")
        after_check = read(a.out/f"check-{short}-after.json")
        assert after_check["exact_tokens_hits_and_admissions"]
        for arm in ARMS:
            for field in ("ticks", "admissions"):
                assert before_check["records"][arm][field] == after_check["records"][arm][field]
    manifest = read(a.out / "protocol.json")
    assert manifest == read(a.before / "protocol.json")
    assert read(a.out/"measurement_policy.json") == read(a.before/"measurement_policy.json")
    dataset = Path(__file__).parent / "data/gsm8k_test.jsonl"
    assert hashlib.sha256(dataset.read_bytes()).hexdigest() == manifest["dataset_sha256"]
    pools = [set(manifest[k]) for k in ("tune", "held", "excluded")] + [{manifest["warm"]}]
    assert len(pools[0]) == 256 and len(pools[1]) == 512
    assert all(pools[i].isdisjoint(pools[j]) for i in range(4) for j in range(i + 1, 4))
    gold = [json.loads(s)["answer"].rsplit("####",1)[1].strip().replace(",","")
            for s in dataset.read_text().splitlines()]
    rows, comparison, memory, cats, exact_answers = [], [], [], [], []
    for model in MODELS:
        tk = Tokenizer.from_file(str(a.weights/model/"tokenizer.json"))
        plan = read(a.out/model/"budgets.json")
        assert plan == read(a.before/model/"budgets.json")
        assert read(a.out/model/"verifier_check.json")["exact_tokens_hits_and_admissions"]
        jobs = [(b, manifest["cap"]) for b in plan["budgets_gib"]]
        if a.include_length_control:
            jobs += [(plan["budgets_gib"][1], manifest["supplemental_cap"])]
        for budget, cap in jobs:
            directory = a.out/model/f"{budget}GiB"
            if cap != manifest["cap"]:
                directory /= f"cap{cap}"
            env = read(directory/"environment.json")
            assert not env["load_gpu_activity"]["foreign_samples"]
            for name, sha in env["sources"].items():
                assert hashlib.sha256((a.out/"sources"/f"{sha}.py").read_bytes()).hexdigest() == sha, name
                if name in validation["source_sha256"]:
                    assert sha == validation["source_sha256"][name], name
            for path in directory.glob("*.json"):
                if not path.name.startswith(("probe-","capacity-","search-","retune-","confirm-")):
                    continue
                trial = read(path)
                assert (trial["model"], trial["cap"], trial["budget_gib"]) == (model, cap, budget)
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
                if new["concurrency"] == old["concurrency"]:
                    olddir = a.before/model/f"{budget}GiB"
                    if cap != manifest["cap"]:
                        olddir /= f"cap{cap}"
                    filename = f"confirm-{new['arm']}-{new['concurrency']}-0.json"
                    old_answers = read(olddir/filename)["answers"]
                    new_answers = read(directory/filename)["answers"]
                    matches = sum(x["item"] == y["item"] and x["tokens"] == y["tokens"]
                                  and x["reason"] == y["reason"]
                                  for x, y in zip(old_answers, new_answers, strict=True))
                    assert matches == 512, (model, budget, cap, new["arm"], matches)
                    exact_answers.append(dict(model=model, budget_GiB=budget, cap=cap, arm=new["arm"],
                        concurrency=new["concurrency"], same_answers=matches, total_answers=512,
                        old_correct=old["correct_512"], new_correct=new["correct_512"]))
                comparison.append(dict(model=model, budget_GiB=budget, cap=cap, arm=new["arm"],
                    same_physical_gpu=new["gpu"] == old["gpu"],
                    before_concurrency=old["concurrency"], after_concurrency=new["concurrency"],
                    before_largest_tested_feasible=old["largest_tested_feasible"],
                    after_largest_tested_feasible=new["largest_tested_feasible"],
                    before_tokens_s=old["tokens_s"], after_tokens_s=new["tokens_s"],
                    speedup=new["tokens_s"]/old["tokens_s"],
                    before_correct_512=old["correct_512"], after_correct_512=new["correct_512"]))
        budget = plan["budgets_gib"][1]
        olddir = a.before/model/f"{budget}GiB"
        newdir = a.out/"matched_original"/model/f"{budget}GiB"
        profile_env = read(newdir/"profile-environment.json")
        for name, sha in validation["source_sha256"].items():
            if name != "check_inkling_buffers.py":
                assert profile_env["sources"][name] == sha, name
        old = {(r["arm"], r["batch"]): r for r in read(olddir/"profile-summary.json")["records"]}
        for new in read(newdir/"profile-summary.json")["records"]:
            prev = old[new["arm"], new["batch"]]
            devices = set()
            for prefix, directory in (("before", olddir), ("after", newdir)):
                raw = read(directory/f"profile-{new['arm']}-{new['batch']}.json")
                assert (raw["model"], raw["arm"], raw["batch"]) == (model, new["arm"], new["batch"])
                devices.add(raw["gpu"])
                order = random.Random(manifest["seeds"][0]).sample(manifest["held"],512)
                audit_window(raw, order, manifest["cap"], budget)
            assert len(devices) == 1, (model, new["arm"], new["batch"])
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
    write(a.out/"deployment_output_check.json", dict(checks=exact_answers,
        same_answers=sum(r["same_answers"] for r in exact_answers),
        total_answers=sum(r["total_answers"] for r in exact_answers)))
    excluded = [str(p.relative_to(a.out)) for p in a.out.rglob("interference/*.json")
                if read(p).get("gpu_activity", {}).get("foreign_samples")]
    write(a.out/"audit.json",dict(primary_points=24,length_control_points=len(rows)-24,
          answers=len(rows)*512, matched_profiles=len(memory), same_protocol=True,
          excluded_overlapping_trials=excluded,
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
        axes[i,1].set_ylabel("Selected concurrency\n(requests)")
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
    picture = (out/"optimized_serving.pdf").resolve()
    try:
        picture = picture.relative_to(Path(__file__).resolve().parent.parent)
    except ValueError:
        pass
    (out/"optimized_serving.tex").write_text(r"""% Designed at 7 inches wide; use the full two-column text width.
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{study/results/serving_budget/inkling_kv_optimized_v2/optimized_serving.pdf}
  \caption{Sustained Inkling serving after directly packing attention inputs and reusing temporary storage. Top: fixed-depth Inkling at three loops; bottom: variable-depth Inkling at five loops. Left: output throughput; right: selected concurrency. Each method independently selects concurrency on the original calibration pool under the same total GPU memory budgets. Throughput counts emitted output tokens, including stop tokens and excluding prompts and rejected guesses. The output cap is 256 tokens. Each point uses one confirmation window; lines do not indicate uncertainty.}
  \label{fig:inkling-reusable-kv-serving}
\end{figure*}
""".replace("study/results/serving_budget/inkling_kv_optimized_v2/optimized_serving.pdf",
            picture.as_posix()))
    captions = ["# Sustained Inkling serving after temporary-buffer optimization", "",
        "The upper row shows fixed-depth Inkling at three loops; the lower row shows variable-depth Inkling at five loops. Left: emitted output tokens per second. Right: concurrent requests selected on the calibration pool. Baseline keeps separate KV history for every loop; Spec decoding adds shallow guesses with full-depth verification; KV sharing uses the third loop's generated-history KV; Spec + KV sharing enables both. Prompt KV remains loop-specific in every method.", "",
        "Each checkpoint uses its original three total GPU memory budgets, including weights, KV, CUDA Graph pools and workspaces. All four methods at a budget run on the same exclusive NVIDIA L20X. Concurrency is independently selected using 256 calibration questions. The always-full confirmation queue uses 512 independent GSM8K questions, at least 60 seconds and 128 ticks, and a 256-token output cap. The timed window includes replacement prompts; output counts include emitted stop tokens and exclude prompts, padding and rejected guesses. Each point is one confirmation window, so connecting lines do not represent statistical uncertainty.", "",
        "## Observed ranking", ""]
    for model in MODELS:
        budgets = sorted({r["budget_GiB"] for r in rows if r["model"] == model and r["cap"] == 256})
        for budget in budgets:
            group = [r for r in rows if r["model"] == model and r["budget_GiB"] == budget and r["cap"] == 256]
            best = max(group, key=lambda r: r["tokens_s"])
            captions.append(f"- {LABELS[model]}, {budget} GiB: {STYLES[best['arm']][0]} has the highest observed rate, {best['tokens_s']:.1f} output tokens/s at {best['concurrency']} concurrent requests.")
    captions += ["", "The figure is designed at seven inches wide for a full two-column figure. Axis labels are 9 pt and the legend is 8 pt at that size. [PDF](optimized_serving.pdf) · [PNG](optimized_serving.png) · [LaTeX](optimized_serving.tex) · [Measurements and limits](README.md)"]
    (out/"optimized_serving.md").write_text("\n".join(captions)+"\n")


def report(out, rows, comparisons, memory, cats):
    deployment = read(out/"deployment_output_check.json")
    findings = ["The measurements separate removable implementation costs from the extra work in this speculative schedule. Direct packing removes intermediate copies without changing model arithmetic. Speculation still schedules 54 rather than 48 layer-row visits per fixed-depth request per tick, and 78 rather than 72 for variable depth; both checkpoints also evaluate two output-head rows, and rejected guesses need repair.", ""]
    for model in MODELS:
        large_batch = max(r["batch"] for r in memory if r["model"] == model)
        matched = {r["arm"]: r for r in memory if r["model"] == model and r["batch"] == large_batch}
        shared, joint = matched["shared"], matched["joint"]
        small_batch = min(r["batch"] for r in memory if r["model"] == model)
        small = {r["arm"]: r for r in memory if r["model"] == model and r["batch"] == small_batch}
        kv_saving = (small["full"]["persistent_KV_GiB"] - small["shared"]["persistent_KV_GiB"]) * large_batch / small_batch
        old_extra = joint["before_non_KV_GiB"] - shared["before_non_KV_GiB"]
        new_extra = joint["after_non_KV_GiB"] - shared["after_non_KV_GiB"]
        findings += [f"At the original matched concurrency of {large_batch}, {LABELS[model]}'s combined path changes from {joint['before_peak_GiB']:.3f} to {joint['after_peak_GiB']:.3f} GiB of serving peak memory and from {joint['before_graph_ms']:.1f} to {joint['after_graph_ms']:.1f} ms per graph tick. Its extra non-KV peak relative to KV sharing alone changes from {old_extra:.3f} to {new_extra:.3f} GiB. Persistent KV is unchanged; generated-history sharing still saves {kv_saving:.3f} GiB at this concurrency. These are separate memory components, not an exact subtraction of the full and combined paths' total peaks. The remaining difference includes both live algorithm state and other implementation workspace.", ""]
    lines = ["# Inkling temporary-buffer optimization", "",
        *findings,
        "The optimization preserves the model computations and the verifier-before-draft publication order. It directly packs both visits into the attention input with one copy per query head, removing the separate compact buffers, batch concatenation and subsequent grouped-query head expansion. The resulting tensor is local to each attention call; the CUDA Graph pool reuses its storage for later layers and MLP workspaces, with no allocation during replay. Convolution gathers write directly into a reusable final batch buffer. Persistent prompt KV, generated KV, recurrent messages, and per-pass convolution history keep their original meaning.", "",
        "The frozen protocol uses 256 calibration questions and 512 independent evaluation questions and the original three total-memory budgets per checkpoint. All four methods at a budget use the same exclusive NVIDIA L20X. Original physical GPUs are retained except for fixed Inkling at 67 GiB, reassigned to another L20X because the original card was occupied by an unrelated resident service; treat its before/after timing comparison accordingly. The middle-budget matched-concurrency diagnostics retain the original physical GPUs. Every method repeats concurrency selection. The timed queue stays full, includes replacement prompt processing, and runs for at least 60 seconds and 128 ticks. Each primary point has one confirmation window. Output token counts include emitted stopping tokens and exclude prompts, padding, and rejected guesses. A token is a text fragment handled by the model, sometimes a digit or part of a word.", "",
        "## Same-budget results", "",
        "Concurrency below is selected by calibration throughput. It can be smaller than the largest tested feasible setting, whose before/after values are retained separately in before_after.csv. Small differences in these single confirmation windows do not establish a stable ranking.", "",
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
    lines += ["", "## Operator evidence", "",
        "The combined path's eager diagnostic uses eight ticks at batch eight. These totals include all concatenate and copy operators, including unrelated operations that remain. They are separate from the graph-replay throughput denominator.", "",
        "| Checkpoint | Before → after concatenate calls | Before → after concatenate GPU time (ms) | Before → after copy GPU time (ms) |",
        "|---|---:|---:|---:|"]
    for r in cats:
        if r["arm"] == "joint":
            lines.append(f"| {LABELS[r['model']]} | {r['before_cat_calls']} → {r['after_cat_calls']} | {r['before_cat_gpu_ms']:.2f} → {r['after_cat_gpu_ms']:.2f} | {r['before_copy_gpu_ms']:.2f} → {r['after_copy_gpu_ms']:.2f} |")
    lines += ["", "## Validation and limits", "",
        "Both checkpoints reproduce every old output, guess hit/miss flag, and slot-admission result across four methods, three simultaneous slots and 100 ticks per method. The check forces wrong guesses, replaces requests at different ticks, and recycles slots at the output cap. Synthetic buffer checks compare exact KV contents and donor-bank updates against explicit assembly, including mixed ages, strided projections and CUDA Graph replay. Convolution ring checks include wraparound and mixed ages.", "",
        f"At deployment size, the {len(deployment['checks'])} operating points with unchanged selected concurrency reproduce {deployment['same_answers']:,}/{deployment['total_answers']:,} archived complete answers token for token, including their stopping reason; see deployment_output_check.json. Retuning concurrency changes BF16 matrix shapes and request grouping, so complete freely generated answers need not remain identical across operating points. Accuracy, actual lengths, capped answers and requests/s are retained in peaks.csv. These measurements use the existing BF16 Transformers implementation with eager attention and grouped expert matrix multiplication, not the native quantized release engine.", "",
        "Speculation still computes extra suffix and output-head rows and maintains a second live position. Rejected guesses still require repair. The optimized path still materializes dense, query-head-expanded histories for the unchanged eager attention consumer. The measured residual difference includes these effects and remaining implementation workspace; it is not a lower bound required by the algorithm.", "",
        "[Implementation and reproduction](IMPLEMENTATION.md) · [Exact checks](validation.json) · [Full measurements](peaks.csv) · [Before/after comparison](before_after.csv) · [Matched memory](matched_memory.csv) · [Concatenation and copy operators](concatenation.csv) · [Audit](audit.json) · [Figure](optimized_serving.pdf) · [LaTeX](optimized_serving.tex)", "",
        "The operator diagnostic sums all aten::cat and aten::copy_ operators across eight eager ticks at batch eight; it is not restricted to KV and is separate from the graph-replay throughput denominator. This rerun covers the 24 primary operating points with the original 256-token output cap."]
    (out/"README.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
