"""Summarize endpoint agreement, local refinements, and ordered numeric alternatives."""
import argparse
import csv
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from token_positions import DEPTH, DEST, ROOT, input_dir, records


def write(name, rows):
    with (DEST/name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


FIELDS = ["n", "same", "constant", "sampled_same", "collision", "first_hit", "last_hit",
          "new_hit", "lost_hit", "sharpened", "tv", "same_tv_sum", "same_wrong", "entropy_change"]


def measures(t):
    a,b = t["top"][0],t["top"][-1]
    y = t["target"]
    stable = all(z==a for z in t["top"])
    refine = stable and a==y and t["target_p"][-1]>t["target_p"][0] and t["entropyR"]<t["entropy1"]
    return np.array([1,a==b,stable,t["draws"][0]==t["draws"][1],t["collision"],a==y,b==y,
                     a!=y and b==y,a==y and b!=y,refine,t["tv"],(a==b)*t["tv"],
                     a==b and a!=y,t["entropyR"]-t["entropy1"]])


def bounds(nums,den,weights):
    a,b=weights@nums,weights@den
    return np.quantile(a[b>0]/b[b>0],[.025,.975]).tolist()


def summary(name,rows):
    ids=sorted({r["id"] for r in rows})
    assert len(rows)==2*len(ids)==528
    weights=np.random.default_rng(8572).multinomial(len(ids),np.full(len(ids),1/len(ids)),size=2500)
    matrix=defaultdict(lambda:np.zeros((len(ids),len(FIELDS))))
    seen=set()
    for r in rows:
        assert (r["mode"],r["id"]) not in seen
        seen.add((r["mode"],r["id"]))
        j=ids.index(r["id"])
        positions=[t["at"] for t in r["targets"]]
        assert positions==sorted(set(positions))
        first_roles=set()
        for t in r["targets"]:
            assert len(t["top"])==len(t["target_p"])==DEPTH[name]
            assert 0<=t["collision"]<=1.00001 and 0<=t["tv"]<=1.00001
            role=t["role"]
            groups=[role]
            if r["mode"]=="worked":
                groups+=["all_worked","question_all" if role.startswith("question_") else "solution_all"]
                if role in ("mid_result","final_result") and role not in first_roles:
                    groups.append(role+"_first")
            first_roles.add(role)
            values=measures(t)
            for group in groups:
                matrix[group][j]+=values
    stats=[]
    for label,arr in sorted(matrix.items()):
        total=arr.sum(axis=0)
        lo,hi=bounds(arr[:,1],arr[:,0],weights)
        c_lo,c_hi=bounds(arr[:,4],arr[:,0],weights)
        counts=dict(zip(FIELDS,total))
        n=counts["n"]
        stats.append(dict(model=name,R=DEPTH[name],role=label,questions=(arr[:,0]>0).sum(),positions=int(n),
                          same=int(counts["same"]),same_rate=counts["same"]/n,lo=lo,hi=hi,
                          constant=int(counts["constant"]),sampled_same=int(counts["sampled_same"]),
                          expected_sampled_same=counts["collision"]/n,collision_lo=c_lo,collision_hi=c_hi,
                          first_hit=int(counts["first_hit"]),last_hit=int(counts["last_hit"]),
                          new_hit=int(counts["new_hit"]),lost_hit=int(counts["lost_hit"]),
                          sharpened=int(counts["sharpened"]),same_wrong=int(counts["same_wrong"]),
                          mean_tv=counts["tv"]/n,same_mean_tv=counts["same_tv_sum"]/max(1,counts["same"]),
                          mean_entropy_change=counts["entropy_change"]/n))
    return stats


def readout(name,rows,source):
    path = ROOT.parent.parent/"models"/name
    if name=="parcae-770m":
        path=Path("/tmp/lk_parcae")
    if name=="inkling-2-mini":
        path=Path("/dev/shm/siqizhu4-loopstudy/inkling-2-mini")
    tk=Tokenizer.from_file(str(path/"tokenizer.json"))
    bos=int(name.startswith(("parcae","huginn")))
    trials=[]
    for r in rows:
        orig=source[r["id"]]
        if r["mode"]=="direct":
            probes=[("direct_answer",len(r["text"])-len(r["final"]))]
        else:
            shift=len(r["text"])-len(orig["solution"])
            probes=[(label,shift+span[0]) for label,span in zip(("mid_result","final_result"),orig["result_spans"])]
        for role,at in probes:
            t=next(t for t in r["targets"] if t["role"]==role)
            left=r["ids"][:t["at"]+1-bos]
            alternatives=[tk.encode(r["text"][:at]+r[k],add_special_tokens=False).ids for k in ("mid","final")]
            if not t["whole"] or not all(s[:-1]==left for s in alternatives):
                continue
            mid,final=[s[-1] for s in alternatives]
            assert mid!=final and t["target"]==(mid if role=="mid_result" else final)
            top=t["top"]
            first_mid=next((i+1 for i,k in enumerate(top) if k==mid),0)
            first_final=next((i+1 for i,k in enumerate(top) if k==final),0)
            # A matched competing label from the very same second-step expression.
            operands=set(re.findall(r"\d+(?:\.\d+)?",orig["equations"][1].rsplit("=",1)[0]))
            others=operands-{r["mid"],r["final"]}
            other=next(iter(others)) if len(others)==1 else None
            control=None
            if other is not None:
                alt=tk.encode(r["text"][:at]+other,add_special_tokens=False).ids
                if alt[:-1]==left and alt[-1] not in (mid,final):
                    control=int(first_final>0 and alt[-1] in top[:first_final-1])
            trials.append(dict(model=name,role=role,id=r["id"],mid=r["mid"],final=r["final"],
                               other_operand=other,other_ordered=control,
                               first_mid=first_mid,first_final=first_final,ordered=int(0<first_mid<first_final),
                               prior_mid=int(r["mid"] in re.findall(r"\d+(?:\.\d+)?",r["text"][:at])),
                               top1=top[0],topR=top[-1],target=t["target"],sharpened=int(measures(t)[9])))
    return trials


def lexical_semantics(name,rows,trials):
    # Limit the vocabulary diagnostic to questions with two independently validated
    # single-token numbers at the direct answer. At text sites compare decoded numbers.
    eligible={s["id"] for s in trials if s["role"]=="direct_answer"}
    vocab=json.loads((input_dir(name)/(name+"_tokens.json")).read_text())
    numbers={int(k):v.strip() for k,v in vocab.items() if re.fullmatch(r"[0-9]+",v.strip())}
    out=[]
    for r in rows:
        if r["mode"]!="worked" or r["id"] not in eligible:
            continue
        acc=defaultdict(lambda: np.zeros(6,dtype=int))
        for t in r["targets"]:
            role=t["role"]
            if not role.startswith(("question_","solution_")):
                continue
            top=t["top"]
            vals=[numbers.get(k) for k in top]
            mid=vals.index(r["mid"]) if r["mid"] in vals else len(vals)
            final=vals.index(r["final"]) if r["final"] in vals else len(vals)
            target=top.index(t["target"]) if t["target"] in top else len(vals)
            acc[role]+=np.array([1,mid<len(top),final<len(top),mid<final<len(top),
                                 mid<target<len(top),int(measures(t)[9])])
        for role,(n,m,f,ordered,repair,sharp) in acc.items():
            out.append(dict(model=name,id=r["id"],role=role,positions=n,mid_ever=m,final_ever=f,
                            mid_then_final=ordered,mid_then_reference=repair,sharpened=sharp))
    return out


def rollout(name):
    rr=[json.loads(l) for l in (input_dir(name)/(name+"_rollout.jsonl")).read_text().splitlines()]
    assert len({r["id"] for r in rr})==len(rr)==32
    weights=np.random.default_rng(994).multinomial(32,np.full(32,1/32),size=5000)
    arr=[]
    for r in rr:
        steps=r["steps"]
        assert 1<=len(steps)<=32 and not any(s["stop"] for s in steps[:-1])
        arr.append([len(steps),sum(s["top"][0]==s["top"][1] for s in steps),
                    sum(s["draws"][0]==s["draws"][1] for s in steps),sum(s["collision"] for s in steps)])
    data=np.array(arr)
    n,top,draw,exp=data.sum(0)
    lo,hi=bounds(data[:,1],data[:,0],weights)
    clo,chi=bounds(data[:,3],data[:,0],weights)
    classes=defaultdict(list)
    for r in rr:
        for step in r["steps"]:
            word=step["text"].strip()
            kind=("stop_or_marker" if step["stop"] or re.fullmatch(r"<\|.*?\|>",word) else
                  "word" if word.isalpha() else "number" if word.isdecimal() else
                  "whitespace" if not word else "other")
            classes[kind].append(step)
    groups=[dict(model=name,emitted_class=k,steps=len(v),
                 greedy_same=sum(s["top"][0]==s["top"][1] for s in v),
                 draw_same=sum(s["draws"][0]==s["draws"][1] for s in v)) for k,v in sorted(classes.items())]
    return groups,dict(model=name,R=DEPTH[name],questions=len(rr),steps=int(n),stops=sum(r["steps"][-1]["stop"] for r in rr),
                greedy_same=int(top),greedy_rate=top/n,greedy_lo=lo,greedy_hi=hi,
                draw_same=int(draw),draw_rate=draw/n,expected_collision=exp/n,sampling_lo=clo,sampling_hi=chi)


def archived():
    rows=[]
    for name in DEPTH:
        path=ROOT/"results/arithmetic_transfer"/(name+".jsonl")
        if path.exists():
            trials=[json.loads(l) for l in path.read_text().splitlines()]
            d=DEPTH[name]
            for last in sorted(map(int,trials[0]["scores"])):
                if last>1:
                    same=sum(r["scores"]["1"]["clean"]["top_id"]==r["scores"][str(last)]["clean"]["top_id"] for r in trials)
                    rows.append(dict(model=name,task="SVAMP_variants_clean",last=last,reference=d,n=len(trials),same=same,rate=same/len(trials)))
        path=ROOT/"results/coda_trajectory"/(name+".jsonl")
        if path.exists():
            trials=[json.loads(l) for l in path.read_text().splitlines()]
            for task in ("GSM8K","MQuAKE"):
                group=[r for r in trials if r["task"]==task]
                for last in (DEPTH[name],len(group[0]["scores"])):
                    same=sum(r["scores"][0]["top_id"]==r["scores"][last-1]["top_id"] for r in group)
                    rows.append(dict(model=name,task=task,last=last,reference=DEPTH[name],n=len(group),same=same,rate=same/len(group)))
    return rows


def plot(stats,sampled):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names={"ouro-1.4b":"Ouro-1.4B","ouro-2.6b":"Ouro-2.6B","huginn-0125":"Huginn",
           "parcae-770m":"Parcae","dory1.0-4b-bf16":"Dory-4B","inkling-2-mini":"Inkling fixed",
           "tml-d24-varloop-research":"Inkling varloop"}
    by_model={r["model"]:r for r in sampled}
    order=("parcae-770m","ouro-1.4b","ouro-2.6b","huginn-0125","dory1.0-4b-bf16","inkling-2-mini","tml-d24-varloop-research")
    sampled=[by_model[m] for m in order if m in by_model]
    roles=["question_word","solution_word","solution_math_word","solution_operator","mid_result_first",
           "final_result_first","direct_answer"]
    labels=["模型自己写\n解题过程","题干的\n一般用词","题库解法的\n一般用词","解法中表示\n数量关系的词","算式中的\n运算符号","开始写\n第一步结果","开始写\n第二步结果","只问最终答案\n开始写数字"]
    font = "Noto Sans CJK JP"
    lookup={(r["model"],r["role"]):r for r in stats}
    fig,axes=plt.subplots(2,1,figsize=(11,8),layout="constrained")
    for ax,title,gkey,key in zip(axes,["第一轮和最后一轮最看好的词相同的位置占比","两轮各按自己的概率抽一次，按词的概率计算的平均重复机会"],
                                 ["greedy_rate","expected_collision"],["same_rate","expected_sampled_same"]):
        values=np.array([[s[gkey]]+[lookup[s["model"],role][key] for role in roles] for s in sampled])
        ax.imshow(values,aspect="auto",vmin=0,vmax=1,cmap="Blues")
        ax.set_xticks(range(len(labels)),labels,fontsize=9,fontfamily=font)
        ax.set_yticks(range(len(sampled)),[names[r["model"]]+"（末轮为第"+str(r["R"])+"轮）" for r in sampled],fontfamily=font)
        ax.set_title(title+"（%）",loc="left",fontfamily=font)
        for (i,j),v in np.ndenumerate(values):
            ax.text(j,i,f"{100*v:.1f}",ha="center",va="center",fontsize=9,color="white" if v>.58 else "#121c27")
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.savefig(DEST/"overlap_by_position.png",dpi=175)
    plt.close(fig)


def main(models):
    stats,anchors,sampled,counts,lexical=[],[],[],[],[]
    examples=[]
    archive_checks=[]
    generated_classes=[]
    source={r["id"]:r for r in records()}
    for name in models:
        with gzip.open(input_dir(name)/(name+".jsonl.gz"),"rt") as f:
            rows=list(map(json.loads,f))
        assert {r["id"] for r in rows}==source.keys()
        stats.extend(summary(name,rows))
        vocab=json.loads((input_dir(name)/(name+"_tokens.json")).read_text())
        for r in rows:
            if r["id"]==1:
                for t in r["targets"]:
                    examples.append(dict(model=name,id=r["id"],mode=r["mode"],read_position=t["at"],
                                         role=t["role"],reference_piece=t["token"],
                                         top_by_loop=json.dumps([vocab[str(k)] for k in t["top"]],ensure_ascii=False),
                                         reference_p_by_loop=json.dumps(t["target_p"])))
        archive=ROOT/"results/coda_trajectory"/(name+".jsonl")
        if archive.exists():
            old=[r for l in archive.read_text().splitlines() if (r:=json.loads(l))["task"]=="GSM8K"]
            now={r["id"]:r["targets"][0] for r in rows if r["mode"]=="direct"}
            for d in (1,DEPTH[name]):
                pairs=[]
                for r in old:
                    t=now[r["id"]]
                    assert t["at"]==r["position"] and t["target"]==r["target_ids"][1]
                    pairs.append(t["top"][d-1]==r["scores"][d-1]["top_id"])
                archive_checks.append(dict(model=name,loop=d,n=len(pairs),agree=sum(pairs)))
        trials=readout(name,rows,source)
        anchors.extend(trials)
        lexical.extend(lexical_semantics(name,rows,trials))
        for role in ("direct_answer","mid_result","final_result"):
            group=[t for t in trials if t["role"]==role]
            counts.append(dict(model=name,role=role,eligible=len(group),ordered=sum(t["ordered"] for t in group),
                               sharpened=sum(t["sharpened"] for t in group),
                               final_at_loop1=sum(t["first_final"]==1 for t in group),
                               late_first_final=sum(t["first_final"]>1 for t in group),
                               paired_n=sum(t["other_ordered"] is not None for t in group),
                               paired_mid=sum(t["ordered"] for t in group if t["other_ordered"] is not None),
                               paired_other=sum(t["other_ordered"] for t in group if t["other_ordered"] is not None)))
        classes,roll=rollout(name)
        sampled.append(roll)
        generated_classes.extend(classes)
    write("by_position.csv",stats)
    write("robe_example.csv",examples)
    write("semantic_items.csv",anchors)
    write("lexical_semantics.csv",lexical)
    write("semantic_summary.csv",counts)
    common=set.intersection(*[{t["id"] for t in anchors if t["model"]==name and t["role"]==role}
                               for name in models for role in ("direct_answer","mid_result","final_result")])
    paired=[]
    for row in counts:
        group=[t for t in anchors if t["model"]==row["model"] and t["role"]==row["role"] and t["id"] in common]
        paired.append(dict(model=row["model"],role=row["role"],n=len(group),ordered=sum(t["ordered"] for t in group),
                           sharpened=sum(t["sharpened"] for t in group)))
    write("semantic_common.csv",paired)
    write("sampled_generation.csv",sampled)
    write("generation_by_token.csv",generated_classes)
    write("archived_endpoints.csv",archived())
    if archive_checks:
        write("archive_check.csv",archive_checks)
    plot(stats,sampled)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--models",nargs="+",default=list(DEPTH),choices=DEPTH)
    main(p.parse_args().models)
