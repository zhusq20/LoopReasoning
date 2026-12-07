"""Audit measured request timelines and plot seven-model latency/throughput curves."""

import argparse
import csv
import hashlib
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
    dataset=(out/"source/data/gsm8k_test.jsonl").read_bytes()
    assert hashlib.sha256(dataset).hexdigest()==protocol["workload"]["dataset_sha256"]
    import json
    gold=[json.loads(line)["answer"].rsplit("####",1)[1].strip().replace(",", "")
          for line in dataset.splitlines()]
    metrics,requests,failures=[],[],[]
    for model in MODELS:
        directory=out/"measurements"/model
        tokenizer=Tokenizer.from_file(str(weights/model/"tokenizer.json"))
        if not partial:
            assert (directory/"done.json").exists(),model
            done=read(directory/"done.json")
            assert done["protocol_hash"]==digest(protocol)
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
            audit(r,protocol)
            cards.add(r["gpu"])
            a=r["answers"]
            for answer in a:
                parsed=score(tokenizer.decode(answer["tokens"],skip_special_tokens=False),answer["reason"])
                assert parsed==answer["answer"]
                assert answer["correct"]==(parsed==gold[answer["item"]])
            point=dict(model=model,budget_GiB=r["budget_gib"],arm=r["arm"],concurrency=r["batch"],
                output_tokens_s=r["tokens"]/r["seconds"],requests_s=r["requests"]/r["seconds"],
                seconds=r["seconds"],latency_requests=len(a),
                accuracy_pct=100*np.mean([x["correct"] for x in a]),
                capped_requests=sum(x["reason"]=="limit" for x in a),
                mean_output_tokens=np.mean([x["length"] for x in a]),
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
                    tpot_p50_speedup=left["tpot_p50_ms"]/right["tpot_p50_ms"],
                    tpot_p95_speedup=left["tpot_p95_ms"]/right["tpot_p95_ms"],
                    accuracy_difference_pp=right["accuracy_pct"]-left["accuracy_pct"],
                    mean_length_ratio=right["mean_output_tokens"]/left["mean_output_tokens"],
                    identical_outputs=sum(x["tokens"]==y["tokens"] for x,y in zip(la,ra)),
                    requests=len(la)))
    save_csv(out/"paired.csv",pairs)
    return pairs


def layout(ncols=2):
    fig,axes=plt.subplots(7,ncols,figsize=(7.2,9.0))
    fig.subplots_adjust(left=.14,right=.965,bottom=.06,top=.945,hspace=.48,wspace=.35)
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(color="#e0e3e6",lw=.45)
        ax.tick_params(length=2,pad=2)
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.xaxis.set_major_locator(MaxNLocator(4))
    return fig,axes


def save_figure(fig,out,name):
    for ext in ("pdf","png"):
        fig.savefig(out/f"{name}.{ext}",dpi=240)
    plt.close(fig)


def concurrency_axis(ax,maximum):
    ticks=[b for b in (1,4,16,64,256) if b<=maximum]
    if maximum/ticks[-1]>1.7:
        ticks.append(maximum)
    ax.set_xscale("log",base=2)
    ax.set_xticks(ticks,labels=list(map(str,ticks)))
    ax.set_xlim(.85,max(1.3,maximum*1.12))


def figures(metrics,pairs,out):
    plt.rcParams.update({"font.size":8.5,"axes.labelsize":8.8,"xtick.labelsize":8.2,
                         "ytick.labelsize":8.2,"legend.fontsize":8.5,"pdf.fonttype":42})
    handles=[Line2D([],[],label=n,color=c,marker=m,ls=l,mfc="white") for n,c,m,l in STYLE.values()]
    for name,fields in (("latency_throughput",(("latency_p50_s","Median latency (s)"),("latency_p95_s","P95 latency (s)"))),
                        ("decode_throughput",(("tpot_p50_ms","Median TPOT (ms)"),("tpot_p95_ms","P95 TPOT (ms)"))),
                        ("load_curves",(("output_tokens_s","Output (token/s)"),("tpot_p50_ms","Median TPOT (ms)"))),
                        ("first_token_latency",(("ttft_p50_ms","Median TTFT (ms)"),("ttft_p95_ms","P95 TTFT (ms)")))):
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
                axes[i,j].set_ylim(bottom=0)
                if load:
                    concurrency_axis(axes[i,j],max((r["concurrency"] for r in metrics if r["model"]==model),default=1))
        for ax in axes[-1]:
            ax.set_xlabel("Concurrent requests" if load else "Output throughput (token/s)")
        fig.legend(handles=handles,loc="upper center",ncol=4,frameon=False,bbox_to_anchor=(.54,.992))
        save_figure(fig,out,name)
    fig,axes=layout(3)
    fig.subplots_adjust(left=.12,wspace=.48)
    fields=(("throughput_ratio","Throughput ratio"),("tpot_p50_speedup","TPOT speedup"),("latency_p95_speedup","P95 latency speedup"))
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


def documents(metrics,pairs,out,partial):
    protocol=read(out/"protocol.json")
    conditions=("A token is one piece of text processed by the model, sometimes a digit or part of a word. "
        "Seven released checkpoints each use a 120 GiB single-GPU memory budget to include high load beyond the previous model-specific budgets. "
        "Four methods use the same GPU, frozen runtime, question order, greedy full-depth verification and 256-output-token cap. "
        "Prompts retain per-pass KV; shared methods reuse only generated-history KV. "
        "Concurrency is a closed-loop client count with zero think time. Arrival is when a replacement request becomes ready, "
        "before serialized replacement prefills; this is not an externally imposed arrival rate or a network service. "
        "TTFT includes that internal wait and prefill. Request latency ends when the final token is host-visible. "
        "TPOT for each request is (last-token time minus first-token time)/(output length minus one); single-token answers have no TPOT. "
        "Quantiles use linear interpolation over the same 128 newly admitted evaluation questions at every point. "
        "All 128 finish while replacements continue, so slow unfinished answers are not omitted. "
        "The workload cycles through a frozen permutation of 512 independent held-out GSM8K questions. "
        "The timed window lasts at least 60 seconds and 128 scheduler ticks and includes replacement prompt processing, "
        "drafting, verification, rejected-proposal repair and host stopping. Throughput counts all emitted output in that window, "
        "including first and emitted stop tokens, and excludes prompts, padding and rejected guesses. "
        "Loading, graph capture, warm-up, tokenization and retrospective answer scoring are outside timing. "
        "One measurement per point follows the existing reduced-repeat policy; small differences are not repeat-stable evidence. "
        "No p95 service-level capacity or online goodput is inferred from these closed-loop curves.")
    captions={
        "latency_throughput":"Request latency versus simultaneously measured output throughput. Left and right panels show median and 95th-percentile request latency. Curves connect increasing concurrency, which need not increase throughput monotonically.",
        "decode_throughput":"Per-request average time per output token versus simultaneously measured output throughput. Left and right panels show the median and 95th percentile across requests, excluding the first token from the interval denominator.",
        "load_curves":"Output throughput and median per-request time per output token versus the number of concurrent requests. The concurrency axis uses a base-two logarithmic scale.",
        "first_token_latency":"Median and 95th-percentile time to the first output token versus concurrency. The measurements include serialized prompt-admission waiting after a slot becomes available.",
        "spec_load_benefit":"The effect of enabling speculation at matched concurrency under full KV and shared generated-history KV. Ratios above one favor speculation: throughput is speculative divided by reference; time speedups are reference divided by speculative. The dotted reference line is one."}
    prefix="study/results/serving_latency"
    for name,caption in captions.items():
        (out/f"{name}.md").write_text(f"# {caption.split('.')[0]}\n\n{caption}\n\n{conditions}\n\n"
            "Solid-filled markers on the four-method curves indicate one request; other markers are hollow. "
            "Memory-infeasible points are omitted and retained in the failure records. "
            "At a 6.75-inch printed width the 7.2-inch PDF uses approximately 8.25-point axis labels and 7.7-point ticks.\n\n"
            f"[PDF]({name}.pdf) · [LaTeX]({name}.tex) · [Measurements](metrics.csv) · [Request records](requests.csv)\n")
        (out/f"{name}.tex").write_text("\\begin{figure*}[t]\n  \\centering\n"
            f"  \\includegraphics[width=\\textwidth]{{{prefix}/{name}.pdf}}\n"
            f"  \\caption{{{caption}}}\n  \\label{{fig:{name.replace('_','-')}}}\n\\end{{figure*}}\n")
    lines=["# Latency and throughput from one request to capacity", "",
           "Status: "+("partial; some model sweeps are still running." if partial else "all seven four-method sweeps completed and audited."),"",conditions,"",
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
    lines += ["","## Artifacts and reproduction","",
        "[All metrics](metrics.csv) · [Paired comparisons](paired.csv) · [Request records](requests.csv) · [Protocol and frozen source hashes](protocol.json) · [Audit](audit.json)","",
        "[Latency–throughput PDF](latency_throughput.pdf) · [Per-token latency PDF](decode_throughput.pdf) · [Load curves](load_curves.pdf) · [First-token latency](first_token_latency.pdf) · [Speculation benefits](spec_load_benefit.pdf)","",
        "```sh","PYTHONPATH=study:vllm-rlt:/tmp/lr-supp/par /tmp/lr-supp/e1/bin/python study/check_latency_serving.py",
        "PYTHONPATH=study:vllm-rlt:/tmp/lr-supp/par /tmp/lr-supp/e1/bin/python study/run_latency_serving.py",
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
    figures(metrics,pairs,a.out)
    documents(metrics,pairs,a.out,a.partial)
    write(a.out/"audit.json",dict(complete=not a.partial,points=len(metrics),paired_points=len(pairs),
        latency_requests=sum(r["latency_requests"] for r in metrics),
        models_with_data=sorted({r["model"] for r in metrics})))
    print(len(metrics),"measured points;",len(pairs),"matched comparisons")


if __name__ == "__main__":
    main()
