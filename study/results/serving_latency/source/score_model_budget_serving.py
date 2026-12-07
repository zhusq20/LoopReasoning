"""Audit, summarize and plot the model-specific sustained throughput experiment."""

import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path
from statistics import fmean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from tokenizers import Tokenizer

from kv_rounds import ANSWER, score
from bench_serving_budget import POLICY
from serving_peak_protocol import ARMS, MODELS, OUT, ROOT, confirmation_seeds, digest, read, write

LABELS = {"ouro-1.4b":"Ouro-1.4B", "ouro-2.6b":"Ouro-2.6B", "dory1.0-4b-bf16":"Dory-4B",
          "huginn-0125":"Huginn", "parcae-770m":"Parcae-770M",
          "inkling-2-mini":"Inkling fixed", "tml-d24-varloop-research":"Inkling variable"}
STYLES = {"full":("Baseline", "#294f78", "o", "-"),
          "spec":("Spec decoding", "#bd5b16", "^", "--"),
          "shared":("KV sharing", "#00776b", "s", ":"),
          "joint":("Both", "#813f82", "D", "-.")}


def csv_file(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit_window(row, order, cap, limit):
    assert row["order"] == order and row["feasible"]
    if "gpu_activity" in row:
        assert not row["gpu_activity"]["foreign_samples"]
    assert row["peak_bytes"] <= limit * 2**30
    assert row["seconds"] >= row["requested_min_seconds"]
    assert row["ticks"] >= row["requested_min_ticks"]
    assert row["requests"] >= row["requested_min_completions"]
    start, end = row["start_slots"], row["end_slots"]
    assert len(start) == len(end) == row["batch"]
    assert all(1 <= n < cap for _, n in start+end)
    completions = row["completions"]
    assert len(completions) == row["requests"] == row["next_arrival"]-row["first_arrival"]
    assert all(order[r["serial"] % len(order)] == r["item"] for r in completions)
    assert row["tokens"] == sum(r["length"] for r in completions)+sum(n for _,n in end)-sum(n for _,n in start)
    assert row["tokens"]-row["requests"]+row["repair_row_ticks"] == row["ticks"]*row["batch"]
    assert row["proposed"] == (row["tokens"]-row["requests"] if row["arm"] in ("spec","joint") else 0)
    assert 0 <= row["accepted"] <= row["proposed"]
    arrivals = set(range(row["first_arrival"],row["next_arrival"]))
    assert {s for s,_ in start}|arrivals == {s for s,_ in end}|{r["serial"] for r in completions}


def summarize(out, weights):
    manifest = read(out/"protocol.json")
    dataset=(ROOT/"data/gsm8k_test.jsonl").read_bytes()
    assert hashlib.sha256(dataset).hexdigest()==manifest["dataset_sha256"]
    pools=[set(manifest[k]) for k in ("tune","held","excluded")]+[{manifest["warm"]}]
    assert len(pools[0])==256 and len(pools[1])==512
    assert all(pools[i].isdisjoint(pools[j]) for i in range(4) for j in range(i+1,4))
    gold=[json.loads(line)["answer"].rsplit("####",1)[1].strip().replace(",", "") for line in dataset.splitlines()]
    audits=dict(raw_measurements=0,ownership_guarded_measurements=0,queue_windows=0,scored_answers=0)
    primary_repeats = len(confirmation_seeds(out, manifest))
    summary, trials, searches, lengths, diagnostics = [], [], [], [], []
    for model in MODELS:
        tokenizer = Tokenizer.from_file(str(weights/model/"tokenizer.json"))
        plan = read(out/model/"budgets.json")
        jobs = [(b, manifest["cap"]) for b in plan["budgets_gib"]]
        if model in MODELS[-2:]:
            jobs.append((plan["budgets_gib"][1],manifest["supplemental_cap"]))
        for budget, cap in jobs:
            d = out/model/f"{budget}GiB"
            if cap != manifest["cap"]:
                d = d/f"cap{cap}"
            for path in d.glob("*.json"):
                if not path.name.startswith(("probe-","capacity-","search-","retune-","confirm-","profile-")):
                    continue
                raw=read(path)
                if "arm" not in raw:
                    continue
                audits["raw_measurements"]+=1
                assert (raw["model"],raw["cap"],raw["budget_gib"])==(model,cap,budget)
                if "gpu_activity" in raw:
                    activity=raw["gpu_activity"]
                    assert activity["samples"]>0 and not activity["foreign_samples"],path
                    audits["ownership_guarded_measurements"]+=1
                if raw["feasible"]:
                    assert raw["peak_bytes"]<=budget*2**30,path
            devices = set()
            for arm in ARMS:
                result = read(d/f"result-{arm}.json")
                assert result["status"] == "measured", (d,arm,result)
                b = result["batch"]
                devices.add(result["gpu"])
                assert result["protocol_hash"] == digest(dict(protocol=manifest,cap=cap))
                runs, available = [], []
                for rep,seed in enumerate(manifest["seeds"]):
                    path = d/f"confirm-{arm}-{b}-{rep}.json"
                    if rep >= primary_repeats and (not path.exists() or not read(path)["feasible"]):
                        continue
                    row = read(path)
                    order = random.Random(seed).sample(manifest["held"],len(manifest["held"]))
                    assert (row["model"],row["arm"],row["batch"],row["gpu"],row["cap"],row["budget_gib"]) == (model,arm,b,result["gpu"],cap,budget)
                    audit_window(row,order,cap,budget)
                    audits["queue_windows"]+=1
                    if rep == 0:
                        answers = row["answers"]
                        assert len(answers) == 512 and [a["item"] for a in answers] == order
                        for answer in answers:
                            assert 1 <= len(answer["tokens"]) <= cap
                            parsed = score(tokenizer.decode(answer["tokens"],skip_special_tokens=False),answer["reason"])
                            assert answer["answer"] == parsed
                            assert answer["correct"] == (parsed == gold[answer["item"]])
                        audits["scored_answers"]+=len(answers)
                    available.append(row)
                    if rep < primary_repeats:
                        runs.append(row)
                    trials.append(dict(model=model,budget_GiB=budget,cap=cap,arm=arm,repeat=rep,
                        primary=rep < primary_repeats,
                        concurrency=b,tokens=row["tokens"],seconds=row["seconds"],tokens_s=row["tokens"]/row["seconds"],
                        requests=row["requests"],peak_GiB=row["peak_bytes"]/2**30,gpu=row["gpu"]))
                proposed = sum(r["proposed"] for r in runs)
                seconds = sum(r["seconds"] for r in runs)
                point = dict(model=model,budget_GiB=budget,cap=cap,arm=arm,concurrency=b,
                    initially_selected_concurrency=result.get("initial_selection_batch",b),
                    evaluation_memory_failures=len(result.get("confirmation_failures",[])),
                    primary_repeats=len(runs),available_repeats=len(available),
                    output_tokens_s=sum(r["tokens"] for r in runs)/seconds,
                    min_tokens_s=min(r["tokens"]/r["seconds"] for r in runs),
                    max_tokens_s=max(r["tokens"]/r["seconds"] for r in runs),
                    available_min_tokens_s=min(r["tokens"]/r["seconds"] for r in available),
                    available_max_tokens_s=max(r["tokens"]/r["seconds"] for r in available),
                    calibration_tokens_s=result["calibration_tokens_s"],
                    peak_GiB=max(r["peak_bytes"] for r in runs)/2**30,
                    correct_512=sum(a["correct"] for a in answers),
                    accuracy_pct=100*fmean(a["correct"] for a in answers),
                    capped_512=sum(a["reason"]=="limit" for a in answers),
                    mean_output_tokens=fmean(len(a["tokens"]) for a in answers),
                    requests_s=sum(r["requests"] for r in runs)/seconds,
                    acceptance=sum(r["accepted"] for r in runs)/proposed if proposed else "",
                    repair_fraction=sum(r["repair_row_ticks"] for r in runs)/(b*sum(r["ticks"] for r in runs)),
                    largest_tested_feasible=result["largest_tested_feasible"],gpu=result["gpu"])
                completed_repeats=result.get("confirmation_repeats",len(manifest["seeds"]))
                recorded=available[:completed_repeats]
                assert len(recorded)==completed_repeats
                assert sum(r["tokens"] for r in recorded)/sum(r["seconds"] for r in recorded)==result["output_tokens_s"]
                (summary if cap == manifest["cap"] else lengths).append(point)
                for path in sorted(d.glob("search-*.json")) + sorted(d.glob("retune-*.json")):
                    r = read(path)
                    if r["arm"] != arm:
                        continue
                    if r["feasible"]:
                        tune_seed=manifest["tune_seed"]+int(path.name.startswith("retune-"))
                        order=random.Random(tune_seed).sample(manifest["tune"],len(manifest["tune"]))
                        audit_window(r,order,cap,budget)
                        audits["queue_windows"]+=1
                    searches.append(dict(model=model,budget_GiB=budget,cap=cap,arm=arm,
                        trial=path.stem,concurrency=r["batch"],feasible=r["feasible"],
                        tokens_s=r["tokens"]/r["seconds"] if r["feasible"] else ""))
            assert len(devices) == 1, (model,budget,devices)
        if model in MODELS[-2:]:
            d=out/model/f"{plan['budgets_gib'][1]}GiB"
            profile=read(d/"profile-summary.json")
            order=random.Random(manifest["seeds"][0]).sample(manifest["held"],len(manifest["held"]))
            for item in profile["records"]:
                raw=read(d/f"profile-{item['arm']}-{item['batch']}.json")
                audit_window(raw,order,manifest["cap"],plan["budgets_gib"][1])
                audits["queue_windows"]+=1
                assert item["tokens_s"]==raw["tokens"]/raw["seconds"]
                assert abs(sum(raw["timing"].values())-raw["seconds"])<1e-8
                assert 0 < raw["decode_gpu_seconds"] <= 1.1*raw["seconds"]
            for arm in ARMS:
                operators=read(d/f"operators-{arm}.json")
                assert not operators.get("gpu_activity",{}).get("foreign_samples",[])
            diagnostics.extend(dict(model=model,budget_GiB=plan["budgets_gib"][1],**r) for r in profile["records"])
    return summary,trials,searches,lengths,diagnostics,audits


def figure(rows,out):
    fig,axes=plt.subplots(7,2,figsize=(7.2,8.2))
    fig.subplots_adjust(left=.14,right=.985,bottom=.062,top=.945,hspace=.40,wspace=.29)
    for i,model in enumerate(MODELS):
        subset=[r for r in rows if r["model"]==model]
        budgets=sorted({r["budget_GiB"] for r in subset})
        for arm,(label,color,marker,line) in STYLES.items():
            series=sorted([r for r in subset if r["arm"]==arm],key=lambda r:r["budget_GiB"])
            x=[r["budget_GiB"] for r in series]
            y=[r["output_tokens_s"] for r in series]
            style=dict(color=color,marker=marker,ls=line,lw=1.35,ms=4,mfc="white",mew=.8)
            if all(r["primary_repeats"] > 1 for r in series):
                axes[i,0].errorbar(x,y,yerr=[[v-r["min_tokens_s"] for v,r in zip(y,series)],
                                           [r["max_tokens_s"]-v for v,r in zip(y,series)]],capsize=2,elinewidth=.7,**style)
            else:
                axes[i,0].plot(x,y,**style)
            axes[i,1].plot(x,[r["concurrency"] for r in series],**style)
        for ax,field in zip(axes[i],("output_tokens_s","concurrency")):
            ax.set_xticks(budgets)
            ax.set_ylim(0,1.12*max((r[field] for r in subset),default=1))
            ax.yaxis.set_major_locator(MaxNLocator(3,integer=True))
            ax.grid(axis="y",color="#dde1e5",lw=.5)
            ax.spines[["top","right"]].set_visible(False)
            ax.tick_params(length=2,pad=2)
        axes[i,0].set_ylabel(LABELS[model]+"\nOutput (token/s)")
        axes[i,1].set_ylabel("Concurrency\n(requests)")
    for ax in axes[-1]:
        ax.set_xlabel("Single-GPU memory budget (GiB)")
    fig.legend(handles=[Line2D([],[],color=c,marker=m,ls=s,label=n,mfc="white") for n,c,m,s in STYLES.values()],
               loc="upper center",ncol=4,frameon=False,bbox_to_anchor=(.54,.992))
    for ext in ("pdf","png"):
        fig.savefig(out/f"throughput_concurrency.{ext}",dpi=250)
    plt.close(fig)


def profile_figure(rows,out):
    fig,axes=plt.subplots(2,1,figsize=(7.2,4.4))
    fig.subplots_adjust(left=.12,right=.99,bottom=.15,top=.91,hspace=.48)
    colors=("#9dbbd2","#00776b","#d6b37a")
    for ax,model in zip(axes,MODELS[-2:]):
        selected=sorted([r for r in rows if r["model"]==model],key=lambda r:(r["batch"],ARMS.index(r["arm"])))
        x=list(range(len(selected)))
        bottom=[0.]*len(selected)
        for key,label,color in zip(("prefill_seconds","replay_seconds","scheduler_seconds"),
                                   ("Prompt admission","Decode and transfer","Host scheduling"),colors):
            values=[1000*r[key]/(r["seconds"]*r["tokens_s"]) for r in selected]
            ax.bar(x,values,bottom=bottom,color=color,label=label,width=.68)
            bottom=[a+b for a,b in zip(bottom,values)]
        ax.set_xticks(x,[STYLES[r["arm"]][0].replace(" decoding","").replace("KV sharing","Shared")+f"\n{r['batch']}" for r in selected])
        ax.set_ylabel(LABELS[model]+"\nTime (ms/output token)")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
        ax.set_axisbelow(True)
    axes[-1].set_xlabel("Method and concurrent requests")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",ncol=3,frameon=False)
    for ext in ("pdf","png"):
        fig.savefig(out/f"inkling_timing.{ext}",dpi=250)
    plt.close(fig)


def paired_quality(rows,out):
    from plot_infra_cost import paired_bounds
    pairs=[]
    for model,budget,cap in sorted({(r["model"],r["budget_GiB"],r["cap"]) for r in rows}):
        directory=out/model/f"{budget}GiB"
        if cap!=256:
            directory=directory/f"cap{cap}"
        group={r["arm"]:r for r in rows if (r["model"],r["budget_GiB"],r["cap"])==(model,budget,cap)}
        answers={a:{x["item"]:x["correct"] for x in read(directory/f"confirm-{a}-{group[a]['concurrency']}-0.json")["answers"]} for a in ARMS}
        for base,other in (("full","spec"),("full","shared"),("full","joint"),("spec","joint"),("shared","joint")):
            assert answers[base].keys()==answers[other].keys()
            plus=sum(not answers[base][i] and answers[other][i] for i in answers[base])
            minus=sum(answers[base][i] and not answers[other][i] for i in answers[base])
            lo,hi=paired_bounds(plus,minus,512)
            pairs.append(dict(model=model,budget_GiB=budget,cap=cap,reference=base,comparison=other,
                              throughput_ratio=group[other]["output_tokens_s"]/group[base]["output_tokens_s"],
                              questions=512,wrong_to_correct=plus,correct_to_wrong=minus,
                              accuracy_change_pp=100*(plus-minus)/512,paired_95_low_pp=lo,paired_95_high_pp=hi))
    csv_file(out/"paired.csv",pairs)


def answer_endings(rows,out,weights):
    """Describe output after an answer line without changing measured stopping."""
    stats=[]
    for model in MODELS[-2:]:
        tokenizer=Tokenizer.from_file(str(weights/model/"tokenizer.json"))
        for point in [r for r in rows if r["model"]==model]:
            d=out/model/f"{point['budget_GiB']}GiB"
            if point["cap"]!=256:
                d=d/f"cap{point['cap']}"
            answers=read(d/f"confirm-{point['arm']}-{point['concurrency']}-0.json")["answers"]
            total=extra=has_line=capped_with_line=changed_answer=0
            def answer_line(text):
                match=ANSWER.search(text)
                if match is None:
                    return None
                end=text.find("\n",match.end())
                return end+1 if end>=0 else None
            for a in answers:
                ids=a["tokens"]
                total+=len(ids)
                text=tokenizer.decode(ids,skip_special_tokens=False)
                end=answer_line(text)
                if end is None:
                    continue
                has_line+=1
                capped_with_line+=a["reason"]=="limit"
                changed_answer+=score(text[:end],"boundary")!=a["answer"]
                low,high=1,len(ids)
                while low<high:
                    middle=(low+high)//2
                    if answer_line(tokenizer.decode(ids[:middle],skip_special_tokens=False)) is None:
                        low=middle+1
                    else:
                        high=middle
                extra+=len(ids)-low
            stats.append(dict(model=model,budget_GiB=point["budget_GiB"],cap=point["cap"],arm=point["arm"],
                              answers=512,answers_with_complete_answer_line=has_line,
                              capped_after_answer_line=capped_with_line,final_number_differs_from_first=changed_answer,
                              total_output_tokens=total,tokens_after_first_answer_line=extra,
                              output_after_answer_line_pct=100*extra/total))
    csv_file(out/"answer_endings.csv",stats)
    return stats


def documents(rows,lengths,diagnostics,out):
    prefix="study/results/serving_budget/model_budgets"
    for name,caption,label in (
        ("throughput_concurrency","Sustained output throughput at the best concurrency found by calibration under three model-specific GPU memory budgets. Four continuous-batching configurations use the same workload and per-point physical GPU. Every primary point uses the first prespecified 60-second-or-longer evaluation window. Concurrency is selected using separate calibration questions. Completed additional repeats are retained separately.","fig:model-budget-throughput"),
        ("inkling_timing","Inkling serving time per emitted output token at matched concurrency. Separate diagnostic runs partition prompt admission, decode and transfer, and host scheduling. These instrumented timings explain the independently measured uninstrumented throughput results.","fig:inkling-serving-timing")):
        (out/f"{name}.tex").write_text("\\begin{figure*}[t]\n  \\centering\n  \\includegraphics[width=\\textwidth]{"+prefix+"/"+name+".pdf}\n  \\caption{"+caption+"}\n  \\label{"+label+"}\n\\end{figure*}\n")
        if name == "throughput_concurrency":
            (out/f"{name}.md").write_text(
                "# Sustained serving throughput and selected concurrency\n\n"+caption+"\n\n"
                "The left column reports emitted output tokens/s; the right column gives the corresponding number of concurrent requests. A token is one piece of text handled by the model. Counts include emitted first and stop tokens, and exclude prompts and rejected guesses. Requests stop naturally or at 256 output tokens. The queue stays full, and replacement prompt processing is timed. The three budgets are chosen separately for each checkpoint from its measured fixed memory and KV cost. Each method uses 256 calibration questions and 512 independent evaluation questions. The selected concurrency is the best found by the recorded search, not an exhaustive maximum over all integers. Each primary point has one evaluation window, so small differences do not establish a repeat-stable ranking.\n\n"
                "The PDF is 7.2 by 8.2 inches. At a 6.75-inch paper width, axis labels are approximately 8.3 points and ticks and legends approximately 8 points. The shared legend sits above the panels. [Full conditions and results](README.md) · [CSV](peaks.csv) · [PDF](throughput_concurrency.pdf) · [LaTeX](throughput_concurrency.tex)\n")
        else:
            matched={model:max(r["batch"] for r in diagnostics if r["model"]==model) for model in MODELS[-2:]}
            (out/f"{name}.md").write_text(
                "# Inkling serving time at matched concurrency\n\n"+caption+"\n\n"
                f"All four methods are measured at eight concurrent requests. KV sharing and the combined method are additionally compared at {matched[MODELS[-2]]} requests for fixed Inkling and {matched[MODELS[-1]]} for variable Inkling. Each window runs for at least 20 seconds and 64 scheduler ticks after every initial request has completed. Waiting requests continually replenish the queue; fresh prompt processing is timed. The output cap is 256 tokens. A token is one piece of text handled by the model. Counts include emitted first and stop tokens and exclude prompts and rejected guesses. CUDA events additionally time the decode graph.\n\n"
                "The separate operator traces use eight eager ticks at eight concurrent requests, starting from calibration prompts. They illustrate which stages execute; they do not attribute every cost at the larger concurrency or replace the graph-replay throughput denominator.\n\n"
                "[Full conditions and results](README.md) · [Phase and memory measurements](inkling_diagnostics.csv) · [PDF](inkling_timing.pdf) · [LaTeX](inkling_timing.tex)\n")
    lines=["# Sustained serving throughput at model specific memory budgets", "",
           "Each method selects its concurrency using 256 calibration questions, then evaluates a prespecified permutation of 512 independent GSM8K questions with an always-full queue. The timed window lasts at least 60 seconds and 128 scheduler ticks. This measures saturated throughput without a latency bound. All initial requests finish before timing starts. Replacement prompts are processed afresh inside the timed window. The first full evaluation permutation supplies 512 complete answers, finishing outside the timed window when necessary.","",
           "A token is one piece of text handled by the model, sometimes a digit or part of a word. Throughput counts emitted output tokens, including the first token and emitted stop tokens. It excludes question tokens, padding and rejected guesses. Answers stop naturally at EOS or the solution delimiter, or at 256 output tokens. The additional Inkling control allows 512 output tokens. Each physical slot reserves its checkpoint's aligned prompt width and the full output cap. Raising that cap reserves additional KV even when a response ends early; actual output lengths and capped counts are reported separately. These are operating points of this fixed-slot implementation, not a paged-KV production engine.","",
           "![Throughput and concurrency](throughput_concurrency.png)","",
           "**Figure 1. Independently evaluated throughput and the best calibrated concurrency.** Each row has its own three memory budgets, selected before throughput measurements from observed fixed runtime memory and full-KV bytes per slot. The spacing adds KV allowances equivalent to 8, 32 and 96 full-KV slots above a conservative fixed bound, plus 0.75 GiB, with a maximum allowance of 120 GiB. Actual capacity is measured and can be larger when the checkpoint-loading peak exceeds the fixed serving footprint. Memory includes checkpoint-loading peaks, graph pools, temporary activations, KV and sampled external CUDA allocations. The allowance covers CUDA-visible memory; fixed driver-reserved memory outside CUDA's usable total is excluded. The chips physically contain more memory than the enforced allocator budgets. Estimates are checked against the complete measured run. To reduce runtime at the user's request, pending second and third repeats were canceled. Every primary point, including points completed before that change, uses repeat zero. Completed extra repeats remain in the raw records and confirmations CSV; the figure has no repeat-range error bars. [Recorded measurement-policy change](measurement_policy.json). Points report the best operating point found by the documented calibration search, rather than an exhaustive proof over every integer concurrency. [PDF](throughput_concurrency.pdf) · [LaTeX](throughput_concurrency.tex) · [All points](peaks.csv) · [Searches](search.csv)","",
           "## Measured operating points","",
           "Each entry is output tokens/s followed by concurrent requests in parentheses.","",
           "| Checkpoint | Budget (GiB) | Baseline | Spec decoding | KV sharing | Both |","|---|---:|---:|---:|---:|---:|"]
    for model in MODELS:
        for budget in sorted({r["budget_GiB"] for r in rows if r["model"]==model}):
            group={r["arm"]:r for r in rows if r["model"]==model and r["budget_GiB"]==budget}
            lines.append("| "+LABELS[model]+f" | {budget} | "+" | ".join(f"{group[a]['output_tokens_s']:.1f} ({group[a]['concurrency']})" for a in ARMS)+" |")
    budgets=["## Memory points and deployed policies","",
             "Prompts retain each visit's own KV. Only generated-token history is shared; each current position still uses its own KV. The donor and draft depth are frozen across the three budgets. Speculation uses one-token lookahead with full-depth greedy verification.","",
             "| Checkpoint | Budgets (GiB) | Fixed bound (GiB) | Full KV per slot (MiB) | Shared KV per slot (MiB) | Full passes | Draft pass | KV donor pass |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for model in MODELS:
        plan=read(out/model/"budgets.json")
        depth,donor=POLICY[model]
        budgets.append(f"| {LABELS[model]} | {', '.join(map(str,plan['budgets_gib']))} | {plan['fixed_bound_gib']:.2f} | {plan['full_slot_mib']:.2f} | {plan['shared_slot_mib']:.2f} | {depth} | {(depth+1)//2} | {donor} |")
    budgets += ["","The four experiment devices are NVIDIA L20X cards with 143,771 MiB reported by NVML and driver 570.148.08. Every method at one model-budget point uses the same physical card. [Hardware record](hardware.json) · [Checkpoint identities and previously verified weight digests](checkpoint_provenance.json)",""]
    where=lines.index("## Measured operating points")
    lines[where:where]=budgets
    lines += ["","## Answer quality and output lengths","",
              "Accuracy uses all 512 evaluation questions, including capped or unparseable answers. Questions are excluded from all earlier donor-selection and serving-selection pools. Concurrency and draft acceptance are measured under each method's own KV policy; KV sharing can change answers. Close BF16 scores can also change choices across batch shapes. Every answer is scored from its actual emitted IDs. [Per-budget accuracy, capped counts and lengths](peaks.csv) · [Individual timing repeats](confirmations.csv) · [Paired gains, losses and conservative pointwise 95% intervals](paired.csv)","",
              "Separate GPU checks exercise verification, forced rejection and slot replacement against sequential decoding under the same KV policy. Both Ouro checkpoints match all checked decisions (over 1,000 per policy); Dory, Huginn, Parcae and fixed Inkling match 90/90 per speculative arm. Variable Inkling matches 89/90 with full KV and 88/90 with shared KV. Its differing choices have reference top-two score margins of 0.019–0.032, and two speculative scores are tied at BF16 precision. These checks do not establish bitwise equivalence for every serving shape; actual answer differences remain in the quality results. [Variable Inkling check and score margins](tml-d24-varloop-research/verifier_check.json)","",
              "## Inkling timing and the longer output control","",
              "![Inkling timing](inkling_timing.png)","",
              "**Figure 2. Time per delivered output token at matched concurrency.** Separate instrumented windows time fresh prompt admission, graph replay with output transfer, and host-side stopping and replacement work. All four methods use a common small concurrency of at most eight. The shared and combined methods are additionally compared at the smaller of their two independently selected concurrencies, to measure execution cost near their operating points. CUDA events additionally measure the decode graph itself. Repair-row fraction counts rows producing no committed token, divided by concurrency times scheduler ticks; this includes first-step setup as well as post-rejection repair. Acceptance divides accepted proposals by all proposals reaching verification. Operator traces use eager calls to recover operator names and are not substituted for graph-replay throughput. [PDF](inkling_timing.pdf) · [LaTeX](inkling_timing.tex) · [Phase timings](inkling_diagnostics.csv)","",
              "| Checkpoint | Output cap | Budget (GiB) | Method | token/s | Requests/s | Concurrency | Accuracy (%) | Mean output tokens | Capped / 512 |",
              "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for model in MODELS[-2:]:
        middle=read(out/model/"budgets.json")["budgets_gib"][1]
        for r in [x for x in rows+lengths if x["model"]==model and x["budget_GiB"]==middle]:
            lines.append(f"| {LABELS[model]} | {r['cap']} | {middle} | {STYLES[r['arm']][0]} | {r['output_tokens_s']:.1f} | {r['requests_s']:.3f} | {r['concurrency']} | {r['accuracy_pct']:.1f} | {r['mean_output_tokens']:.1f} | {r['capped_512']} |")
    quality=["The table averages the three budget-specific accuracies for each method. Each accuracy has denominator 512 and uses the same questions; averaging budgets does not increase the number of independent questions.","",
             "| Checkpoint | Baseline (%) | Spec decoding (%) | KV sharing (%) | Both (%) |",
             "|---|---:|---:|---:|---:|"]
    for model in MODELS:
        quality.append("| "+LABELS[model]+" | "+" | ".join(
            f"{fmean(r['accuracy_pct'] for r in rows if r['model']==model and r['arm']==arm):.1f}"
            for arm in ARMS)+" |")
    quality += ["", "Parcae's low GSM8K accuracy limits the practical interpretation of its high raw token rate. The measured answer quality is part of the comparison, and no quality-preservation claim follows from throughput alone.", ""]
    where=lines.index("## Inkling timing and the longer output control")
    lines[where:where]=quality
    lines += ["","[Measured explanation of the Inkling execution costs](inkling_diagnosis.md)"]
    lines += ["","## Search and reproduction","",
              "A one-slot probe starts a geometric capacity search; allocation failures bracket the feasible boundary to within two percent or one slot. Actual continuously replenished streams validate that boundary. A geometric sweep includes one request and the historical 48-request setting when feasible. Two rounds refine neighboring points around the fastest observed calibration setting. The three fastest candidates are retimed on a second calibration permutation; pooled calibration throughput freezes the selected concurrency before evaluation. A candidate that later fails the longer evaluation stream is excluded for memory infeasibility. The next smaller eligible candidate is ranked by calibration throughput; additional smaller candidates are calibrated on both tuning orders if necessary. Its earlier evaluation orders are also rerun at the new concurrency. Failures, initial selections and fallback histories remain in raw records and the summary table. No evaluation throughput is used for selection. GPU exclusivity was initially checked at startup and through sampled external memory use. After detecting another service on the same cards, NVML ownership sampling every 0.25 seconds was added through checkpoint loading, warm-up, timing and answer completion. Known overlapping records are preserved under invalidated/ or per-point interference/ and are excluded from selection and reporting. New measurements wait for exclusive access and retry overlap cases without lowering concurrency. The primary confirmation runs methods in the same prespecified order on the same physical card. Additional repeats completed before the runtime reduction used reverse and rotated orders; those observations remain supplementary. Memory-recovery reruns retain their actual timestamps. Each model uses the released checkpoint and the same depth, donor, BF16 backend and one-token lookahead as the prior four-arm study.","",
              "Run from the repository root with the established environment:","","```sh",
              "export PYTHONPATH=study:vllm-rlt:/tmp/lr-supp/par OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false",
              "/tmp/lr-supp/e1/bin/python study/check_peak_serving_protocol.py",
              "/tmp/lr-supp/e1/bin/python study/run_peak_serving.py --gpus 4,5,6,7",
              "/tmp/lr-supp/e1/bin/python study/score_model_budget_serving.py --weights /tmp/lr-supp/models",
              "```","",
              "[Frozen workload and measurement settings](protocol.json) · [Runner](../../../bench_peak_serving.py) · [Concurrency selection](../../../search_steady_serving.py) · [Queue accounting](../../../steady_serving.py). Per-point environment files record source hashes, GPU UUID, runtime and weight storage. [Completed data audit](audit.json). Prior finite-queue and preliminary uncapped results remain in their original directories."]
    (out/"README.md").write_text("\n".join(lines)+"\n")


def diagnosis(diagnostics,out,endings):
    text=["# Why the combined Inkling path can lose throughput","",
          "Removing the former 48-request ceiling does not make the combined path consistently fastest. The measurements identify two costs: speculation can add execution and repair work at a fixed concurrency, and its extra non-KV workspace can reduce the concurrency that fits the same budget. The balance differs between the two released checkpoints. The table below separates these effects at the middle memory budget; the matched-concurrency runs are separate instrumented windows, so they are not an exact additive decomposition of the primary throughput gap.","",
          "| Checkpoint | Budget (GiB) | Primary shared → both (token/s) | Selected shared → both concurrency | Matched concurrency | Matched shared → both (token/s) | Extra non-KV peak (GiB) |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for model in MODELS[-2:]:
        budget=read(out/model/"budgets.json")["budgets_gib"][1]
        d=out/model/f"{budget}GiB"
        selected={arm:read(d/f"result-{arm}.json")["batch"] for arm in ("shared","joint")}
        primary={arm:read(d/f"confirm-{arm}-{selected[arm]}-0.json") for arm in selected}
        b=max(r["batch"] for r in diagnostics if r["model"]==model)
        phases={r["arm"]:r for r in diagnostics if r["model"]==model and r["batch"]==b}
        s,j=phases["shared"],phases["joint"]
        rates={a:r["tokens"]/r["seconds"] for a,r in primary.items()}
        text.append(f"| {LABELS[model]} | {budget} | {rates['shared']:.1f} → {rates['joint']:.1f} | {selected['shared']} → {selected['joint']} | {b} | {s['tokens_s']:.1f} → {j['tokens_s']:.1f} | {j['non_KV_peak_GiB']-s['non_KV_peak_GiB']:+.3f} |")
    text += ["",
          "For fixed Inkling, the combined path is slower even at the same larger concurrency, and its smaller budget-feasible concurrency adds a second constraint. For variable Inkling, the larger matched-concurrency comparison is close, while the combined path fits fewer requests; its small execution benefit does not survive the independent memory-constrained selection. These are measurements of the present implementation, not a claim that the two techniques cannot be made complementary. Each primary operating point has one evaluation window after the runtime reduction; small differences should not be treated as repeat-stable wins.","",
          "The comparisons below hold concurrency fixed and partition observed time per emitted output token. The primary throughput figure independently tunes each method under its memory budget. These two comparisons answer different questions: execution cost at the same batch size, and the best measured deployment throughput at the same memory allowance.",""]
    for model in MODELS[-2:]:
        plan=read(out/model/"budgets.json")
        d=out/model/f"{plan['budgets_gib'][1]}GiB"
        info=read(d/"profile-summary.json")
        layout=info["layout"]
        text += ["## "+LABELS[model],"",
                 f"The checkpoint executes {layout['pre_layers']} prefix layers, a {layout['recurrent_layers']}-layer recurrent block visited {layout['depth']} times, and {layout['post_layers']} suffix layers. The draft stops after pass {layout['draft_depth']}. Baseline schedules {layout['baseline_layer_rows_per_request']} layer-row visits per request per tick. The speculative schedule executes {layout['speculative_layer_rows_per_tick_per_request']}, because both the verified state and the draft pass through the suffix, and it evaluates two output-head rows. It reduces serial layer stages from {layout['baseline_serial_layer_stages']} to {layout['speculative_serial_layer_stages']} by packing verifier and draft rows together. It therefore trades fewer serial stages for more total work; these counts alone do not predict the measured time.",""]
        text += ["| Budget (GiB) | Method | Largest short-stream feasible concurrency | Selected concurrency | Confirmed token/s |",
                 "|---:|---|---:|---:|---:|"]
        for budget in plan["budgets_gib"]:
            for arm in ARMS:
                result=read(out/model/f"{budget}GiB"/f"result-{arm}.json")
                first=read(out/model/f"{budget}GiB"/f"confirm-{arm}-{result['batch']}-0.json")
                text.append(f"| {budget} | {STYLES[arm][0]} | {result['largest_tested_feasible']} | {result['batch']} | {first['tokens']/first['seconds']:.1f} |")
        text.append("")
        for b in sorted({r["batch"] for r in diagnostics if r["model"]==model}):
            group={r["arm"]:r for r in diagnostics if r["model"]==model and r["batch"]==b}
            s,j=group["shared"],group["joint"]
            delta={key:1000*(j[key]/(j["seconds"]*j["tokens_s"])-s[key]/(s["seconds"]*s["tokens_s"]))
                   for key in ("prefill_seconds","replay_seconds","scheduler_seconds")}
            names={"prefill_seconds":"prompt admission", "replay_seconds":"decode replay and output transfer", "scheduler_seconds":"host scheduling"}
            largest=max(delta,key=lambda key:abs(delta[key]))
            gpu_s=s["graph_ms_per_tick"]/(b*s["committed_per_row_tick"])
            gpu_j=j["graph_ms_per_tick"]/(b*j["committed_per_row_tick"])
            text += [f"At **{b} concurrent requests**, shared KV delivered {s['tokens_s']:.1f} output tokens/s and the combined path delivered {j['tokens_s']:.1f} ({j['tokens_s']/s['tokens_s']:.3f}×). The CUDA graph took {s['graph_ms_per_tick']:.3f} versus {j['graph_ms_per_tick']:.3f} ms per tick. The combined path committed {j['committed_per_row_tick']:.3f} output tokens per row per tick; {100*j['repair_fraction']:.1f}% of row-ticks produced no committed token, including admission setup and repair after rejected guesses. Its acceptance rate was {100*j['acceptance']:.2f}%. GPU graph time per committed decode token was {gpu_s:.4f} versus {gpu_j:.4f} ms. The combined-minus-shared changes in total time per delivered token were {delta['prefill_seconds']:+.4f} ms for prompt admission, {delta['replay_seconds']:+.4f} ms for decode and transfer, and {delta['scheduler_seconds']:+.4f} ms for host scheduling. The largest absolute phase difference was in {names[largest]}.",""]
            text += [f"At this same concurrency, serving peak memory was {s['serving_peak_GiB']:.3f} GiB for shared KV and {j['serving_peak_GiB']:.3f} GiB for the combined path. Both reserved {s['persistent_KV_GiB']:.3f} GiB of persistent attention KV. The measured non-KV peak difference was {j['non_KV_peak_GiB']-s['non_KV_peak_GiB']:+.3f} GiB. This includes graph pools, activations, recurrent state and allocator effects; it is not a tensor-by-tensor attribution. The serving peak excludes checkpoint loading, which can otherwise conceal execution workspace differences at small concurrency.",""]
            if b==max(r["batch"] for r in diagnostics if r["model"]==model):
                saved=b*(plan["full_slot_mib"]-plan["shared_slot_mib"])/1024
                extra=j["non_KV_peak_GiB"]-s["non_KV_peak_GiB"]
                text += [f"At {b} requests, switching from full to shared history saves {saved:.3f} GiB of persistent attention KV ({plan['full_slot_mib']-plan['shared_slot_mib']:.0f} MiB per request). Adding speculation to shared KV costs {extra:.3f} GiB of measured non-KV peak memory, about {100*extra/saved:.0f}% of that storage saving. This shows why the combined path retains much less of sharing's capacity benefit. These are two memory components; their difference is not an exact full-versus-combined peak estimate because the other workspaces can also differ.",""]
        text += ["Layer hooks also group GPU kernel time by the actual prefix, recurrent, suffix and output-head executions. Rows denote the batch dimension seen by that stage. Kernel time is attributed to non-overlapping layer scopes; CPU launch gaps are excluded.","",
                 "| Method | Stage and rows | GPU time (ms / 8 ticks) | Layer or head calls |","|---|---|---:|---:|"]
        for arm in ("shared","joint"):
            ops=read(d/f"operators-{arm}.json")
            for event in ops["stages"]:
                text.append(f"| {STYLES[arm][0]} | `{event['name']}` | {event['inclusive_gpu_us']/1000:.3f} | {event['count']} |")
        text += ["","The following separate eager diagnostic reports GPU time owned by PyTorch operators over eight ticks at the smaller matched concurrency. It starts from the first eight calibration prompts and four warm-up ticks, so its generated positions and expert routing need not match the timed evaluation streams. CUDA kernel rows are excluded from this sum to avoid counting kernels again alongside their owning operators. These measurements locate operator costs; their total is not the graph-replay throughput denominator.","",
                 "| Method | Operator | GPU time (ms / 8 ticks) | Calls |","|---|---|---:|---:|"]
        for arm in ("shared","joint"):
            ops=read(d/f"operators-{arm}.json")
            for event in ops["operators"][:8]:
                text.append(f"| {STYLES[arm][0]} | `{event['name']}` | {event['self_gpu_us']/1000:.3f} | {event['count']} |")
        text += ["",f"[Raw phase timings]({model}/{plan['budgets_gib'][1]}GiB/profile-summary.json)",""]
    text += ["## Temporary KV buffers in this implementation", "",
             "Sharing persistent generated KV does not eliminate the temporary attention inputs used by speculation. Each visit first materializes a contiguous prompt-plus-generation KV buffer. When draft and verifier visits run together, the implementation then concatenates those buffers along the batch dimension. These intermediate buffers, recurrent state and graph pools contribute to the non-KV difference measured above. The code identifies a concrete source of extra storage and copies; the peak-memory difference is not a tensor-by-tensor attribution. [Per-visit packing](../../../continuous_kv_decode.py) · [Draft/verifier concatenation](../../../inkling_continuous_stages.py)", ""]
    text += ["## Longer output-cap control", "",
             "At each Inkling checkpoint's middle budget, all four methods are independently recalibrated with a 512-token cap on the same physical GPU. The table compares KV sharing with the combined path using the first evaluation window. The larger cap changes both reserved KV and the generated workload, so it is not an intervention on generation length alone. Actual lengths, completed requests/s and answer quality are reported in the main report and length_control.csv.", "",
             "| Checkpoint | Cap (output tokens) | Shared (token/s; concurrency) | Both (token/s; concurrency) | Both / shared |",
             "|---|---:|---:|---:|---:|"]
    for model in MODELS[-2:]:
        budget=read(out/model/"budgets.json")["budgets_gib"][1]
        for cap in (256,512):
            d=out/model/f"{budget}GiB"
            if cap==512:
                d=d/"cap512"
            values={}
            for arm in ("shared","joint"):
                b=read(d/f"result-{arm}.json")["batch"]
                row=read(d/f"confirm-{arm}-{b}-0.json")
                values[arm]=(row["tokens"]/row["seconds"],b)
            s,j=values["shared"],values["joint"]
            text.append(f"| {LABELS[model]} | {cap} | {s[0]:.1f}; {s[1]} | {j[0]:.1f}; {j[1]} | {j[0]/s[0]:.3f}× |")
    text.append("")
    text += ["## Scope","",
             "The raw token-rate benchmark includes all emitted text until the frozen stop rule or output cap. Inspection of actual Inkling answers found repeated answers and notes after an initial final-answer sentence. The following accounting detects a complete answer line followed by a newline, independently of the gold answer. Text after that line is not necessarily all useless: later corrections can change the number. This analysis does not stop generation early and is not a retimed application throughput result. The 512-token control therefore tests output-cap and storage effects, not necessarily longer useful reasoning.","",
             "| Checkpoint | Cap | Budget (GiB) | Method | Output after first answer line (%) | Capped after answer line / 512 | Final number differs from first |",
             "|---|---:|---:|---|---:|---:|---:|"]
    for model in MODELS[-2:]:
        middle=read(out/model/"budgets.json")["budgets_gib"][1]
        for row in [r for r in endings if r["model"]==model and r["budget_GiB"]==middle]:
            text.append(f"| {LABELS[model]} | {row['cap']} | {middle} | {STYLES[row['arm']][0]} | {row['output_after_answer_line_pct']:.1f} | {row['capped_after_answer_line']} | {row['final_number_differs_from_first']} |")
    text += ["","[All answer-ending statistics](answer_endings.csv). Completed requests/s, actual output lengths and full-answer accuracy are retained in the main CSV alongside output tokens/s.","",
             "The measured implementation uses released Transformers Inkling layers, BF16 expert weights, grouped matrix multiplication and eager attention inside CUDA graphs. The optional causal_conv1d extension is absent; Transformers reports using its reference PyTorch fallback. It does not measure the release's native quantized serving engine. Shared generated KV reduces storage while all recurrent visits still execute. Extra concurrency helps only while it improves the measured service rate; neither shared storage nor a high proposal acceptance rate guarantees that adding speculation reduces wall time.",""]
    (out/"inkling_diagnosis.md").write_text("\n".join(text))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=OUT)
    ap.add_argument("--weights",type=Path,default=Path("/tmp/lr-supp/models"))
    args=ap.parse_args()
    rows,trials,searches,lengths,diagnostics,audits=summarize(args.out,args.weights)
    for name,data in (("peaks",rows),("confirmations",trials),("search",searches),("length_control",lengths),("inkling_diagnostics",diagnostics)):
        csv_file(args.out/f"{name}.csv",data)
    with plt.rc_context({"font.size":8.5,"axes.labelsize":8.8,"pdf.fonttype":42}):
        figure(rows,args.out)
        profile_figure(diagnostics,args.out)
    documents(rows,lengths,diagnostics,args.out)
    endings=answer_endings(rows+lengths,args.out,args.weights)
    diagnosis(diagnostics,args.out,endings)
    paired_quality(rows+lengths,args.out)
    write(args.out/"audit.json",dict(status="passed",completed_unix=time.time(),main_points=len(rows),length_controls=len(lengths),
        primary_repeats=sorted({r["primary_repeats"] for r in rows+lengths}),
        confirmation_windows=len(trials),**audits,
        checks=["frozen dataset hash and disjoint question pools","no observed foreign process in ownership-guarded raw records",
                "feasible measurements within memory allowance","queue token and request conservation",
                "prespecified calibration and evaluation orders","minimum duration, ticks and completions",
                "512 actual answers decoded and scored at every operating point","profile phase and GPU timing consistency"],
        ownership_note="Early records predate NVML ownership sampling. Known interference was archived and excluded; this count does not claim continuous ownership monitoring for those earlier records."))
    print(f"Audited {len(rows)} main points, {len(lengths)} length controls and {len(trials)} timing windows.")
