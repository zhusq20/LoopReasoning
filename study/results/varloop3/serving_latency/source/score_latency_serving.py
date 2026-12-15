"""Audit measured request timelines and plot seven-model latency/throughput curves."""

import argparse
import ast
import csv
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from latency_protocol import OUT
from kv_rounds import score
from serving_peak_protocol import ARMS, MODELS, digest, read, write

LABELS = {"ouro-1.4b":"Ouro-1.4B","ouro-2.6b":"Ouro-2.6B","dory1.0-4b-bf16":"Dory-4B",
          "huginn-0125":"Huginn","parcae-770m":"Parcae-770M",
          "inkling-2-mini":"Inkling fixed","tml-d24-varloop-research":"Inkling variable"}
STYLE = {"full":("Baseline","#294f78","o","-"),
         "spec":("Spec decoding","#bd5b16","^","--"),
         "shared":("KV sharing","#00776b","s",":"),
         "joint":("Both","#813f82","D","-.")}


def save_csv(path,rows):
    if not rows:
        return
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit(row,protocol):
    assert row["protocol_hash"] == digest(protocol)
    assert row["feasible"] and row["peak_bytes"] <= row["budget_gib"]*2**30
    assert not row["gpu_activity"]["foreign_samples"]
    assert row["seconds"] >= protocol["min_seconds"] and row["ticks"] >= protocol["min_ticks"]
    assert row["tokens"] == sum(c["length"] for c in row["completions"])+row["end_tokens"]-row["start_tokens"]
    assert row["tokens"]-row["admissions"]+row["repairs"] == row["ticks"]*row["batch"]
    assert row["requests"] == row["admissions"] == len(row["completions"])
    assert row["proposed"] == (row["tokens"]-row["admissions"] if row["arm"] in ("spec","joint") else 0)
    assert 0 <= row["accepted"] <= row["proposed"]
    answers=row["answers"]
    assert len(answers)==protocol["cohort_size"]
    assert [a["item"] for a in answers]==protocol["order"][:protocol["cohort_size"]]
    for i,a in enumerate(answers):
        assert a["serial"] == i
        assert 1 <= a["length"] == len(a["tokens"]) == len(a["token_times"]) <= protocol["cap"]
        assert 0 <= a["arrival"] <= a["first"] <= a["last"] <= row["seconds"]
        assert a["first"] == a["token_times"][0] and a["last"] == a["token_times"][-1]
        assert all(x<=y for x,y in zip(a["token_times"],a["token_times"][1:]))
        assert a["ttft_seconds"] == a["first"]-a["arrival"]
        assert a["latency_seconds"] == a["last"]-a["arrival"]
        assert a["tpot_seconds"] == ((a["last"]-a["first"])/(a["length"]-1) if a["length"]>1 else None)


def statistics(rows,out,partial=False,weights=Path("/tmp/lr-supp/models")):
    protocol=read(out/"protocol.json")
    if not partial:
        for name,sha in protocol["source_hashes"].items():
            assert hashlib.sha256((out/"source"/name).read_bytes()).hexdigest()==sha,name
        for name,sha in protocol["adapter_hashes"].items():
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha,name
    amendments=read(out/"protocol_amendments.json") if (out/"protocol_amendments.json").exists() else {}
    dataset=(out/"source/data/gsm8k_test.jsonl").read_bytes()
    assert hashlib.sha256(dataset).hexdigest()==protocol["workload"]["dataset_sha256"]
    import json
    gold=[json.loads(line)["answer"].rsplit("####",1)[1].strip().replace(",", "")
          for line in dataset.splitlines()]
    metrics,requests,failures=[],[],[]
    for model in MODELS:
        active_protocol=protocol
        if model in amendments:
            amended=out/amendments[model]["out"]
            active_protocol=read(amended/"protocol.json")
            assert digest(active_protocol)==amendments[model]["protocol_hash"]
            assert all(active_protocol[k]==v for k,v in protocol.items() if k!="source_hashes")
            changed={k for k,v in protocol["source_hashes"].items() if active_protocol["source_hashes"][k]!=v}
            assert changed=={"continuous_kv_decode.py"}
            assert hashlib.sha256((amended/"source/continuous_kv_decode.py").read_bytes()).hexdigest()==active_protocol["source_hashes"]["continuous_kv_decode.py"]
            if not partial:
                for name,sha in active_protocol["source_hashes"].items():
                    assert hashlib.sha256((amended/"source"/name).read_bytes()).hexdigest()==sha,name
                validation=read(amended/"gpu_validation.json")
                assert all(c["identical_ptx"] for c in validation["compile"]["small_specializations"])
                assert validation["compile"]["original_large_compile_failed"] and validation["compile"]["corrected_large_compile_passed"]
                assert all(c["correct"] for c in validation["gpu"]["cases"])
                assert not validation["gpu_activity"]["foreign_samples"]
        directory=out/"measurements"/model
        tokenizer=Tokenizer.from_file(str(weights/model/"tokenizer.json"))
        if not partial:
            assert (directory/"done.json").exists(),model
            done=read(directory/"done.json")
            assert done["protocol_hash"]==digest(active_protocol)
            for arm,grid in done["grids"].items():
                assert all((directory/f"point-{arm}-{b}.json").exists() for b in grid)
                boundary=done["capacities"][arm]["largest_stream_feasible"]
                assert read(directory/f"point-{arm}-{boundary}.json")["feasible"]
        cards=set()
        for path in sorted(directory.glob("point-*.json")):
            r=read(path)
            if not r["feasible"]:
                failures.append(dict(model=model,arm=r["arm"],concurrency=r["batch"],reason=r["reason"]))
                continue
            audit(r,active_protocol)
            cards.add(r["gpu"])
            a=r["answers"]
            ready_counts=Counter(answer["arrival"] for answer in a)
            burst_time,burst_size=ready_counts.most_common(1)[0]
            preceding=[c for c in r["completions"] if c["last"]==burst_time]
            assert len(preceding)>=burst_size
            warm=[c for c in r["completions"] if c["serial"] is None]
            assert len(warm)<=r["batch"]
            warm_tokens=sum(c["length"] for c in warm)-r["start_tokens"] if len(warm)==r["batch"] else None
            assert warm_tokens is None or 0<=warm_tokens<=r["tokens"]
            for answer in a:
                parsed=score(tokenizer.decode(answer["tokens"],skip_special_tokens=False),answer["reason"])
                assert parsed==answer["answer"]
                assert answer["correct"]==(parsed==gold[answer["item"]])
            point=dict(model=model,budget_GiB=r["budget_gib"],arm=r["arm"],concurrency=r["batch"],
                output_tokens_s=r["tokens"]/r["seconds"],requests_s=r["requests"]/r["seconds"],
                seconds=r["seconds"],latency_requests=len(a),
                cohort_ready_events=len(ready_counts),max_cohort_ready_burst=burst_size,
                refill_completions_at_burst=len(preceding),
                refill_caps_at_burst=sum(c["reason"]=="limit" for c in preceding),
                warm_requests_completed=len(warm),warm_requests_remaining=r["batch"]-len(warm),
                warm_output_fraction=warm_tokens/r["tokens"] if warm_tokens is not None else None,
                accuracy_pct=100*np.mean([x["correct"] for x in a]),
                capped_requests=sum(x["reason"]=="limit" for x in a),
                mean_output_tokens=np.mean([x["length"] for x in a]),
                output_tokens_p50=float(np.quantile([x["length"] for x in a],.5)),
                output_tokens_p95=float(np.quantile([x["length"] for x in a],.95)),
                acceptance=r["accepted"]/r["proposed"] if r["proposed"] else None,
                repair_fraction=r["repairs"]/(r["batch"]*r["ticks"]),
                peak_GiB=r["peak_bytes"]/2**30,gpu=r["gpu"])
            for field,unit,scale in (("latency","s",1),("ttft","ms",1000),("tpot","ms",1000)):
                values=[x[f"{field}_seconds"]*scale for x in a if x[f"{field}_seconds"] is not None]
                point[f"{field}_mean_{unit}"]=float(np.mean(values)) if values else None
                point[f"{field}_p50_{unit}"]=float(np.quantile(values,.5)) if values else None
                point[f"{field}_p95_{unit}"]=float(np.quantile(values,.95)) if values else None
            intervals=[1000*(y-x) for ans in a for x,y in zip(ans["token_times"],ans["token_times"][1:])]
            point["itl_p95_ms"]=float(np.quantile(intervals,.95)) if intervals else None
            metrics.append(point)
            rows[(model,r["arm"],r["batch"])]=r
            for ans in a:
                requests.append(dict(model=model,arm=r["arm"],concurrency=r["batch"],item=ans["item"],
                    output_tokens=ans["length"],correct=ans["correct"],reason=ans["reason"],
                    latency_s=ans["latency_seconds"],ttft_ms=1000*ans["ttft_seconds"],
                    tpot_ms=1000*ans["tpot_seconds"] if ans["tpot_seconds"] is not None else None))
        assert len(cards)<=1,model
        if not partial:
            assert all((model,arm,1) in rows for arm in ARMS),model
            if model in amendments:
                assert cards=={validation["gpu"]["gpu"]},model
    metrics.sort(key=lambda r:(MODELS.index(r["model"]),ARMS.index(r["arm"]),r["concurrency"]))
    save_csv(out/"metrics.csv",metrics)
    save_csv(out/"requests.csv",requests)
    save_csv(out/"infeasible.csv",failures)
    return metrics


def paired(metrics,raw,out):
    bykey={(r["model"],r["arm"],r["concurrency"]):r for r in metrics}
    pairs=[]
    for model in MODELS:
        for base,method in (("full","spec"),("shared","joint")):
            bs=sorted({r["concurrency"] for r in metrics if r["model"]==model})
            for b in bs:
                keys=[(model,a,b) for a in (base,method)]
                if not all(k in bykey for k in keys):
                    continue
                left,right=[bykey[k] for k in keys]
                la,ra=[raw[k]["answers"] for k in keys]
                pairs.append(dict(model=model,comparison=f"{method}/{base}",concurrency=b,
                    throughput_ratio=right["output_tokens_s"]/left["output_tokens_s"],
                    requests_s_ratio=right["requests_s"]/left["requests_s"],
                    latency_p50_speedup=left["latency_p50_s"]/right["latency_p50_s"],
                    latency_p95_speedup=left["latency_p95_s"]/right["latency_p95_s"],
                    ttft_p50_speedup=left["ttft_p50_ms"]/right["ttft_p50_ms"],
                    ttft_p95_speedup=left["ttft_p95_ms"]/right["ttft_p95_ms"],
                    tpot_p50_speedup=left["tpot_p50_ms"]/right["tpot_p50_ms"],
                    tpot_p95_speedup=left["tpot_p95_ms"]/right["tpot_p95_ms"],
                    accuracy_difference_pp=right["accuracy_pct"]-left["accuracy_pct"],
                    mean_length_ratio=right["mean_output_tokens"]/left["mean_output_tokens"],
                    p95_length_ratio=right["output_tokens_p95"]/left["output_tokens_p95"],
                    capped_request_difference=right["capped_requests"]-left["capped_requests"],
                    identical_outputs=sum(x["tokens"]==y["tokens"] for x,y in zip(la,ra)),
                    requests=len(la)))
    save_csv(out/"paired.csv",pairs)
    return pairs


def across_loads(metrics,out):
    """Compare actual points at equal or higher throughput, without interpolation."""
    rows=[]
    for model in MODELS:
        for base,method in (("full","spec"),("shared","joint")):
            reference=[r for r in metrics if (r["model"],r["arm"])==(model,base)]
            candidates=[r for r in metrics if (r["model"],r["arm"])==(model,method)]
            for field in ("tpot_p50_ms","latency_p95_s"):
                for left in reference:
                    if left[field] is None:
                        continue
                    on_frontier=not any(r["output_tokens_s"]>=left["output_tokens_s"] and r[field]<=left[field]
                                        and (r["output_tokens_s"]>left["output_tokens_s"] or r[field]<left[field])
                                        for r in reference if r[field] is not None)
                    eligible=[r for r in candidates if r["output_tokens_s"]>=left["output_tokens_s"]
                              and r[field] is not None]
                    right=min(eligible,key=lambda r:(r[field],-r["output_tokens_s"])) if eligible else None
                    rows.append(dict(model=model,comparison=f"{method}/{base}",latency_metric=field,
                        reference_concurrency=left["concurrency"],reference_tokens_s=left["output_tokens_s"],
                        reference_latency=left[field],reference_on_frontier=on_frontier,
                        candidate_concurrency=right["concurrency"] if right else None,
                        candidate_tokens_s=right["output_tokens_s"] if right else None,
                        candidate_latency=right[field] if right else None,
                        latency_speedup=left[field]/right[field] if right else None,
                        lower_latency=bool(right and right[field]<left[field]),
                        accuracy_difference_pp=right["accuracy_pct"]-left["accuracy_pct"] if right else None,
                        mean_length_ratio=right["mean_output_tokens"]/left["mean_output_tokens"] if right else None,
                        p95_length_ratio=right["output_tokens_p95"]/left["output_tokens_p95"] if right else None,
                        capped_request_difference=right["capped_requests"]-left["capped_requests"] if right else None))
    save_csv(out/"across_loads.csv",rows)
    return rows


def layout(ncols=2):
    fig,axes=plt.subplots(7,ncols,figsize=(7.2,8.4))
    fig.subplots_adjust(left=.14,right=.965,bottom=.06,top=.945,hspace=.48,wspace=.35)
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(color="#e0e3e6",lw=.45)
        ax.tick_params(length=2,pad=2)
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.xaxis.set_major_locator(MaxNLocator(4))
    return fig,axes


def save_figure(fig,out,name):
    fig.align_ylabels()
    for ext in ("pdf","png"):
        fig.savefig(out/f"{name}.{ext}",dpi=240)
    plt.close(fig)


def concurrency_axis(ax,maximum):
    ticks=[b for b in (1,4,16,64,256,1024) if b<=maximum]
    ax.set_xscale("log",base=2)
    ax.set_xticks(ticks,labels=list(map(str,ticks)))
    ax.set_xlim(.85,max(1.3,maximum*1.12))


def figures(metrics,pairs,out):
    plt.rcParams.update({"font.size":8.5,"axes.labelsize":8.8,"xtick.labelsize":8.2,
                         "ytick.labelsize":8.2,"legend.fontsize":8.5,"pdf.fonttype":42})
    handles=[Line2D([],[],label=n,color=c,marker=m,ls=l,mfc="white") for n,c,m,l in STYLE.values()]
    for name,fields in (("latency_throughput",(("latency_p50_s","Median latency\n(s)"),("latency_p95_s","P95 latency (s)"))),
                        ("decode_throughput",(("tpot_p50_ms","Median TPOT\n(ms)"),("tpot_p95_ms","P95 TPOT (ms)"))),
                        ("load_curves",(("output_tokens_s","Output (token/s)"),("tpot_p50_ms","Median TPOT\n(ms)"))),
                        ("first_token_latency",(("ttft_p50_ms","Median TTFT\n(ms)"),("ttft_p95_ms","P95 TTFT (ms)")))):
        load=name in ("load_curves","first_token_latency")
        fig,axes=layout()
        for i,model in enumerate(MODELS):
            for arm,(label,color,marker,line) in STYLE.items():
                points=[r for r in metrics if (r["model"],r["arm"])==(model,arm)]
                if not points:
                    continue
                x=[r["concurrency" if load else "output_tokens_s"] for r in points]
                for j,(field,ylab) in enumerate(fields):
                    y=[r[field] for r in points]
                    axes[i,j].plot(x,y,color=color,marker=marker,ls=line,lw=1.25,ms=3.6,mfc="white",mew=.8)
                    axes[i,j].plot(x[0],y[0],color=color,marker=marker,ms=4,mfc=color,mew=.8)
            for j,(_,label) in enumerate(fields):
                axes[i,j].set_ylabel((LABELS[model]+"\n" if j==0 else "")+label)
                ymax=axes[i,j].dataLim.ymax
                axes[i,j].set_ylim(0,ymax*1.08 if np.isfinite(ymax) and ymax>0 else 1)
                if load:
                    concurrency_axis(axes[i,j],max((r["concurrency"] for r in metrics if r["model"]==model),default=1))
                else:
                    xmax=axes[i,j].dataLim.xmax
                    axes[i,j].set_xlim(0,xmax*1.06 if np.isfinite(xmax) and xmax>0 else 1)
        for ax in axes[-1]:
            ax.set_xlabel("Concurrent requests" if load else "Output throughput (token/s)")
        fig.legend(handles=handles,loc="upper center",ncol=4,frameon=False,bbox_to_anchor=(.54,.992))
        save_figure(fig,out,name)
    fig,axes=layout(3)
    fig.subplots_adjust(left=.12,wspace=.48)
    fields=(("throughput_ratio","Throughput ratio"),("tpot_p50_speedup","TPOT speedup"),("latency_p95_speedup","P95 latency\nspeedup"))
    ph=[]
    for pair,color,marker,line,label in (("spec/full","#bd5b16","^","--","Spec / Baseline"),("joint/shared","#813f82","D","-.","Both / KV sharing")):
        ph.append(Line2D([],[],color=color,marker=marker,ls=line,label=label,mfc="white"))
        for i,model in enumerate(MODELS):
            points=[r for r in pairs if (r["model"],r["comparison"])==(model,pair)]
            for j,(field,ylab) in enumerate(fields):
                axes[i,j].plot([r["concurrency"] for r in points],[r[field] for r in points],color=color,marker=marker,ls=line,lw=1.25,ms=3.6,mfc="white")
                axes[i,j].set_ylabel((LABELS[model]+"\n" if j==0 else "")+ylab)
    for i,model in enumerate(MODELS):
        for ax in axes[i]:
            ax.axhline(1,color="#555555",lw=.7,ls=":")
            concurrency_axis(ax,max((r["concurrency"] for r in pairs if r["model"]==model),default=1))
    for ax in axes[-1]:
        ax.set_xlabel("Concurrent requests")
    fig.legend(handles=ph,loc="upper center",ncol=2,frameon=False,bbox_to_anchor=(.54,.992))
    save_figure(fig,out,"spec_load_benefit")


def documents(metrics,pairs,out,partial,across):
    protocol=read(out/"protocol.json")
    policy_tree=ast.parse((out/"source/bench_serving_budget.py").read_text())
    policy=next(ast.literal_eval(node.value) for node in policy_tree.body
                if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="POLICY" for t in node.targets))
    conditions=("A token is one piece of text processed by the model, sometimes a digit or part of a word. "
        "The model reads the frozen worked examples and a GSM8K question, then writes its solution from its actual committed text. "
        "Baseline and KV sharing run every configured loop to choose each next token. Spec decoding and Both use earlier loops "
        "to draft ahead while later loops verify a preceding guess; the full-depth prediction decides what is emitted. "
        "Both shallow drafts and final decisions choose the highest-probability token.\n\n"
        "Seven released checkpoints each use a 120 GiB single-GPU memory budget to include high load beyond the previous model-specific budgets. "
        "Four methods use the same GPU, frozen runtime, question order, fixed loop count, greedy full-depth verification and 256-output-token cap. "
        "The variable-loop Inkling checkpoint is evaluated at five loops; this is not an adaptive-halting sweep. "
        "Prompts retain per-pass KV; shared methods reuse only generated-history KV.\n\n"
        "Concurrency is a closed-loop client count with zero think time. Arrival is when a replacement request becomes ready, "
        "before serialized replacement prefills; this is not an externally imposed arrival rate or a network service. "
        "TTFT includes that internal wait and prefill. Request latency ends when the final token is host-visible. "
        "TPOT for each request is (last-token time minus first-token time)/(output length minus one); single-token answers have no TPOT.\n\n"
        "Quantiles use linear interpolation over the same 128 newly admitted evaluation questions at every point. "
        "All 128 finish while replacements continue, so slow unfinished answers are not omitted. "
        "New timed admissions cycle through a frozen permutation of 512 independent held-out GSM8K questions. "
        "Before timing, the first concurrency-count warm-up admissions finish while replacements from a separate 256-question tuning pool continue. "
        "Any warm-up replacements still active at the start contribute their output emitted inside the timed window to aggregate throughput, "
        "but never enter the latency cohort. Completion records identify these requests by a null serial number; the metrics CSV records their "
        "completed and remaining counts, and their exact output fraction when all have finished by the window's end. "
        "The timed window lasts at least 60 seconds and 128 scheduler ticks and includes replacement prompt processing, "
        "drafting, verification, rejected-proposal repair and host stopping. Throughput counts all emitted output in that window, "
        "including first and emitted stop tokens, and excludes prompts, padding and rejected guesses. "
        "Loading, graph capture, warm-up, tokenization and retrospective answer scoring are outside timing. "
        "Acceptance divides accepted guesses by all guesses reaching verification. Repair fraction divides row-ticks with no "
        "committed output by concurrency times scheduler ticks, including first-step setup as well as rejection recovery.\n\n"
        "Results describe the pinned BF16 fixed-slot implementation on NVIDIA L20X GPUs, including its Inkling kernels. "
        "GPU process ownership is sampled throughout each measurement; runs overlapping another GPU process are excluded "
        "and retained under interference records or archived preflights. "
        "One measurement per point follows the existing reduced-repeat policy; small differences are not repeat-stable evidence. "
        "Actual output strings can differ across methods and batch shapes. The paired data retain identical-output counts, accuracy, "
        "mean and p95 output-length ratios, and changes in capped-answer counts; faster per-token decoding does not guarantee lower end-to-end tail latency. "
        "No p95 service-level capacity or online goodput is inferred from these closed-loop curves.")
    conditions += ("\n\nThe metrics CSV also records the largest group of latency-cohort requests becoming ready at the same "
        "timestamp, and the total and length-capped completions triggering that refill. These counts help distinguish "
        "serialized prefill waiting after synchronized completions from changes in per-token decoding speed. If multiple "
        "groups tie for largest, the first observed group is reported. See the interpretation for the variable-loop "
        "checkpoint's first-token waiting spikes.")
    if (out/"protocol_amendments.json").exists():
        conditions += ("\n\nThe fixed-loop Inkling sweep uses a separately frozen indexing correction for KV buffers whose bank offset exceeds 2^31-1 elements. "
            "Four offline specializations confirm unchanged generated instructions below that boundary; a reserved-GPU check verifies packing and cache updates above it. "
            "No formal fixed-loop Inkling point preceded this correction. Workload, timing, memory allowance and all four methods are unchanged. "
            "See the [runtime amendment](amendments/inkling_pack_i64/AMENDMENT.md) and [protocol mappings](protocol_amendments.json).")
    captions={
        "latency_throughput":"Request latency versus simultaneously measured output throughput. Left and right panels show median and 95th-percentile request latency. Curves connect increasing concurrency, which need not increase throughput monotonically.",
        "decode_throughput":"Per-request average time per output token versus simultaneously measured output throughput. Left and right panels show the median and 95th percentile across requests, excluding the first token from the interval denominator.",
        "load_curves":"Output throughput and median per-request time per output token versus the number of concurrent requests. The concurrency axis uses a base-two logarithmic scale.",
        "first_token_latency":"Median and 95th-percentile time to the first output token versus concurrency. The measurements include serialized prompt-admission waiting after a slot becomes available.",
        "spec_load_benefit":"The effect of enabling speculation at matched concurrency under full KV and shared generated-history KV. Ratios above one favor speculation: throughput is speculative divided by reference; time speedups are reference divided by speculative. The dotted reference line is one."}
    prefix="study/results/serving_latency"
    for name,caption in captions.items():
        paper_caption=(caption+" Each point uses a 120 GiB GPU memory allowance and one measurement under fixed "
            "closed-loop concurrency with immediate request replacement. Latency quantiles use the same 128 evaluation "
            "questions, all followed to completion under continuing load, with a 256-output-token cap.")
        (out/f"{name}.md").write_text(f"# {caption.split('.')[0]}\n\n{caption}\n\n{conditions}\n\n"
            "Solid-filled markers on the four-method curves indicate one request; other markers are hollow. "
            "Memory-infeasible points are omitted and retained in the failure records. "
            "At a 6.75-inch printed width the 7.2-inch PDF uses approximately 8.25-point axis labels and 7.7-point ticks.\n\n"
            f"[PDF]({name}.pdf) · [LaTeX]({name}.tex) · [Measurements](metrics.csv) · [Request records](requests.csv) · [Result interpretation](INTERPRETATION.md)\n")
        (out/f"{name}.tex").write_text("\\begin{figure*}[t]\n  \\centering\n"
            f"  \\includegraphics[width=\\textwidth]{{{prefix}/{name}.pdf}}\n"
            f"  \\caption{{{paper_caption}}}\n  \\label{{fig:{name.replace('_','-')}}}\n\\end{{figure*}}\n")
    lines=["# Latency and throughput from one request to capacity", "",
           "Status: "+("partial; some model sweeps are still running." if partial else "all seven four-method sweeps completed and audited."),
           f"This report snapshot contains {len(metrics)} measured points from {len({r['model'] for r in metrics})} checkpoints.","",conditions,"",
           "| Checkpoint | Full decoding loops | Draft loops in speculative methods |",
           "|---|---:|---:|"]
    for model in MODELS:
        depth=policy[model][0]
        lines.append(f"| {LABELS[model]} | {depth} | {(depth+1)//2} |")
    lines += ["",
           "![Request latency and throughput](latency_throughput.png)","",
           "![Speculation benefits at matched concurrency](spec_load_benefit.png)","",
           "## Single-request versus highest matched concurrency", "",
           "Every speedup is reference time / speculative time; throughput ratios are speculative / reference. These are observed points, not significance tests. Different output lengths and quality must be considered alongside end-to-end latency.","",
           "| Checkpoint | Comparison | Concurrent requests | Throughput ratio | Median TPOT speedup | P95 request latency speedup | Accuracy change (pp) |", "|---|---|---:|---:|---:|---:|---:|"]
    for model in MODELS:
        for comparison in ("spec/full","joint/shared"):
            points=[p for p in pairs if (p["model"],p["comparison"])==(model,comparison)]
            if not points:
                continue
            for p in [points[0]]+([points[-1]] if len(points)>1 else []):
                lines.append(f"| {LABELS[model]} | {comparison} | {p['concurrency']} | {p['throughput_ratio']:.3f} | {p['tpot_p50_speedup']:.3f} | {p['latency_p95_speedup']:.3f} | {p['accuracy_difference_pp']:+.2f} |")
    lines += ["","## Measured crossover brackets","",
        "A bracket contains adjacent measured concurrencies where the median TPOT speedup crosses one. It does not locate an exact threshold or establish a repeat-stable change; no extrapolation fills the interval.","",
        "| Checkpoint | Comparison | Adjacent concurrent requests | Median TPOT speedups |","|---|---|---|---|"]
    for model in MODELS:
        for comparison in ("spec/full","joint/shared"):
            points=[p for p in pairs if (p["model"],p["comparison"])==(model,comparison)]
            for p,q in zip(points,points[1:]):
                if (p["tpot_p50_speedup"]-1)*(q["tpot_p50_speedup"]-1)<0:
                    lines.append(f"| {LABELS[model]} | {comparison} | {p['concurrency']}–{q['concurrency']} | {p['tpot_p50_speedup']:.3f} → {q['tpot_p50_speedup']:.3f} |")
    lines += ["","## Loads with simultaneous measured improvements","",
        "Each cell lists measured concurrent-request counts, not a continuous interval. Both the throughput ratio and the named latency speedup must exceed one. These descriptive comparisons do not impose a significance margin or normalize answer quality; consult the paired accuracy and output-length fields before interpreting them as useful serving gains.","",
        "| Checkpoint | Comparison | Higher throughput and lower median TPOT | Higher throughput and lower p95 request latency |",
        "|---|---|---|---|"]
    for model in MODELS:
        for comparison in ("spec/full","joint/shared"):
            points=[p for p in pairs if (p["model"],p["comparison"])==(model,comparison)]
            if not points:
                continue
            cells=[", ".join(str(p["concurrency"]) for p in points
                             if p["throughput_ratio"]>1 and p[field]>1) or "None observed"
                   for field in ("tpot_p50_speedup","latency_p95_speedup")]
            lines.append(f"| {LABELS[model]} | {comparison} | {cells[0]} | {cells[1]} |")
    lines += ["","## Equal or higher throughput at a different load","",
        "First retain reference points for which no other reference load has both equal-or-higher throughput and equal-or-lower named latency, with at least one strict improvement. For each such point, select the speculative point with the lowest named latency among those reaching at least the reference throughput. The cells list retained reference concurrencies for which that candidate has strictly lower latency. Only measured points are compared, with no interpolation. A blank candidate in the CSV means the measured speculative curve did not reach that throughput. The CSV also retains dominated reference points, flagged as outside the frontier, and all output-length and accuracy changes; these comparisons do not establish service-level goodput.","",
        "| Checkpoint | Comparison | Reference loads with lower median TPOT available | Reference loads with lower p95 request latency available |",
        "|---|---|---|---|"]
    for model in MODELS:
        for comparison in ("spec/full","joint/shared"):
            points=[p for p in across if (p["model"],p["comparison"])==(model,comparison)]
            if not points:
                continue
            cells=[", ".join(str(p["reference_concurrency"]) for p in points
                             if p["latency_metric"]==field and p["reference_on_frontier"] and p["lower_latency"]) or "None observed"
                   for field in ("tpot_p50_ms","latency_p95_s")]
            lines.append(f"| {LABELS[model]} | {comparison} | {cells[0]} | {cells[1]} |")
    lines += ["","## Load coverage and throughput peaks","",
        "Largest concurrency is the largest completed feasible stream under the 120 GiB allowance. It is a measured memory boundary, not proof of compute saturation. Peak throughput is the largest observed token rate across the sampled loads. The final column shows whether continuing to the boundary preserved that peak.","",
        "| Checkpoint | Method | Largest concurrency | Peak throughput (token/s) | Concurrency at peak | Boundary / peak throughput |",
        "|---|---|---:|---:|---:|---:|"]
    for model in MODELS:
        for arm in ARMS:
            points=[r for r in metrics if (r["model"],r["arm"])==(model,arm)]
            if not points:
                continue
            peak=max(points,key=lambda r:r["output_tokens_s"])
            last=max(points,key=lambda r:r["concurrency"])
            lines.append(f"| {LABELS[model]} | {STYLE[arm][0]} | {last['concurrency']} | {peak['output_tokens_s']:.2f} | {peak['concurrency']} | {last['output_tokens_s']/peak['output_tokens_s']:.3f} |")
    lines += ["","## Artifacts and reproduction","",
        "[Result interpretation](INTERPRETATION.md) · [All metrics](metrics.csv) · [Paired comparisons](paired.csv) · [Comparisons across loads](across_loads.csv) · [Request records](requests.csv) · [Protocol and frozen source hashes](protocol.json) · [Audit](audit.json)","",
        "[Latency–throughput PDF](latency_throughput.pdf) · [Per-token latency PDF](decode_throughput.pdf) · [Load curves](load_curves.pdf) · [First-token latency](first_token_latency.pdf) · [Speculation benefits](spec_load_benefit.pdf)","",
        "These commands resume the saved snapshots on their recorded GPU assignments, then regenerate the report. Completed points are reused. Fixed-loop Inkling uses its amended snapshot and dedicated validation driver.","",
        "```sh","PYTHONPATH=study:vllm-rlt:/tmp/lr-supp/par /tmp/lr-supp/e1/bin/python study/check_latency_serving.py",
        "PYTHONPATH=study:vllm-rlt:/tmp/lr-supp/par /tmp/lr-supp/e1/bin/python study/run_latency_serving.py --gpus 0,1,4,5,6,7 --models ouro-1.4b,ouro-2.6b,dory1.0-4b-bf16,huginn-0125,parcae-770m,tml-d24-varloop-research",
        "PYTHONPATH=study:vllm-rlt:/tmp/lr-supp/par /tmp/lr-supp/e1/bin/python study/run_latency_recovery.py --out study/results/serving_latency/amendments/inkling_pack_i64 --gpu 5",
        "PYTHONPATH=study /tmp/lr-supp/e1/bin/python study/score_latency_serving.py","```",""]
    (out/"README.md").write_text("\n".join(lines))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=OUT)
    ap.add_argument("--partial",action="store_true")
    ap.add_argument("--weights",type=Path,default=Path("/tmp/lr-supp/models"))
    a=ap.parse_args()
    raw={}
    metrics=statistics(raw,a.out,a.partial,a.weights)
    pairs=paired(metrics,raw,a.out)
    across=across_loads(metrics,a.out)
    figures(metrics,pairs,a.out)
    documents(metrics,pairs,a.out,a.partial,across)
    analysis_source=Path(__file__).read_bytes()
    (a.out/"score_latency_serving_snapshot.py").write_bytes(analysis_source)
    write(a.out/"audit.json",dict(complete=not a.partial,points=len(metrics),paired_points=len(pairs),
        latency_requests=sum(r["latency_requests"] for r in metrics),
        models_with_data=sorted({r["model"] for r in metrics}),
        analysis_source_sha256=hashlib.sha256(analysis_source).hexdigest(),
        protocol_hash=digest(read(a.out/"protocol.json")),
        protocol_amendments=read(a.out/"protocol_amendments.json") if (a.out/"protocol_amendments.json").exists() else {},
        numpy=np.__version__,matplotlib=matplotlib.__version__))
    print(len(metrics),"measured points;",len(pairs),"matched comparisons")


if __name__ == "__main__":
    main()
