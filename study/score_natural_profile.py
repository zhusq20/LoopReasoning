"""Aggregate generated positions, recurrent layers, and same-prefix predictions by question."""
import argparse
import csv
import gzip
import json
import re
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from tokenizers import Tokenizer
from latent_positions import DEPTH, DEST, ROOT, COUNT
from paper_depths import VAR
from natural_roles import generated_number_starts, number_value, output_stages

NAMES={"inkling-2-mini-base":"Inkling 2 Mini Base","ouro-1.4b":"Ouro-1.4B","ouro-2.6b":"Ouro-2.6B","huginn-0125":"Huginn","parcae-770m":"Parcae",
       "dory1.0-4b-bf16":"Dory","inkling-2-mini":"Inkling 固定版","tml-d24-varloop-research":"Inkling varloop"}
GROUP={"word":"一般词","connective":"推理连接词","unit":"单位词","math_word":"数量关系词","operand":"算式操作数",
       "equation_result":"等号后数字","asserted_number":"明确报答案","closing_number":"收尾数字","other_number":"其他数字",
       "operator":"运算符号","punct_other":"标点及其他","format":"格式符","byte_fragment":"字节片段",
       "newline":"换行","space":"空格","stop":"停止符","prompt_format":"提示格式"}


def readable_role(key):
    extra={"all_generated":"模型写出的全部位置","all_question":"用户题目中的全部位置",
           "written_mid_value":"模型写出等于题库中间数的数字","written_final_value":"模型写出等于题库最终数的数字",
           "written_given_value":"模型写出题中给定的数字（排除前两类）","stage_thinking":"模型标明的思考阶段",
           "stage_response":"答复或普通续写阶段","stage_new_user":"模型开始新用户回合",
           "equation_result_number_start_including_markdown":"等号结果的首片段（含粗体等格式）"}
    if key.startswith("q_"):
        return "题中"+({"number":"数字",**GROUP}[key[2:]])
    return extra[key] if key in extra else GROUP[key]


def write(path,rows):
    if not rows:
        return
    with path.open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_batch(path,name):
    with np.load(path/"online.npz") as f:
        live=dict(f)
    with np.load(path/"replay.npz") as f:
        replay=dict(f)
    order=np.lexsort((live["pos"],live["qid"]))
    ridx=np.flatnonzero(replay["pos"]>=0)
    ridx=ridx[np.lexsort((replay["pos"][ridx],replay["qid"][ridx]))]
    for k in ("qid","pos","emitted"):
        np.testing.assert_array_equal(live[k][order],replay[k][ridx])
    for k in live:
        live[k]=live[k][order]
    for k in ("role","channel"):
        live[k]=replay[k][ridx]
    check=dict(top_equal=(live["top"]==replay["top"][ridx,:DEPTH[name]]).sum(),
               comparisons=live["top"].size,
               abs_step=np.abs(replay["step"][ridx,:DEPTH[name]-1]-live["step"]).ravel())
    return live,replay,check


def change(a):
    flip=a["top"][:,1:]!=a["top"][:,:-1]
    gain=np.diff(a["top_p"])>0
    sharpen=~flip & gain & (np.diff(a["entropy"])<0)
    return flip,sharpen


def strata(a):
    yield "all_generated",a["pos"]>=0
    if np.any(a["pos"]<0):
        yield "all_question",(a["pos"]<0)&(a["role"]!="prompt_format")
    for role in sorted(set(a["role"])):
        yield role,a["role"]==role
    if "equation_start" in a:
        yield "equation_result_number_start_including_markdown",a["equation_start"]
    if "stage" in a:
        for stage in ("thinking","response","new_user"):
            yield "stage_"+stage,(a["pos"]>=0)&(a["stage"]==stage)
    for tag,role in (("mid","written_mid_value"),("final","written_final_value"),("given","written_given_value")):
        yield role,(a["pos"]>=0)&(a["channel"]==tag)


def metrics(name,source,a):
    flip,sharp=change(a)
    gain=np.diff(a["top_p"])
    for label,ix in strata(a):
        n=ix.sum()
        if not n:
            continue
        step=a["step"][ix]
        lo,med,hi=np.quantile(step,[.1,.5,.9],axis=0)
        for j in range(step.shape[1]):
            yield dict(model=name,source=source,role=label,loop=j+2,
                questions=len(np.unique(a["qid"][ix])),positions=n,step_p10=lo[j],step_median=med[j],step_p90=hi[j],
                step_abs_median=np.median(a["absolute"][ix,j]),cos_median=np.median(a["cosine"][ix,j]),
                norm_median=np.median(a["norm"][ix,j+1]),change_n=flip[ix,j].sum(),change_rate=flip[ix,j].mean(),
                sharpen_n=sharp[ix,j].sum(),sharpen_rate=sharp[ix,j].mean(),
                sharpen_1pp=(sharp[ix,j]&(gain[ix,j]>=.01)).mean(),
                sharpen_5pp=(sharp[ix,j]&(gain[ix,j]>=.05)).mean(),
                stable_soften_1pp=(~flip[ix,j]&(gain[ix,j]<=-.01)).mean(),
                stable_wrong_for_emission=((~flip[ix,j])&(a["top"][ix,j+1]!=a["emitted"][ix])).mean(),
                mean_emitted_probability=a["emitted_p"][ix,j+1].mean(),
                median_previous_lead=np.median(a["margin"][ix,j]))


def bootstrap(nums,dens):
    rng=np.random.default_rng(526)
    w=rng.multinomial(len(nums),np.full(len(nums),1/len(nums)),size=2000)
    n,d=w@nums,w@dens
    return np.divide(n,d,out=np.full(n.shape,np.nan),where=d>0)


def local_association(name,a):
    flip,_=change(a)
    ids,qidx=np.unique(a["qid"],return_inverse=True)
    for adjust in (False,True):
        acc=np.zeros((len(ids),4))
        for _,ix in [(r,np.flatnonzero(a["role"]==r)) for r in np.unique(a["role"])]:
            if len(ix)<16:
                continue
            for j in range(flip.shape[1]):
                if adjust:
                    cuts=np.unique(np.quantile(a["margin"][ix,j],[.25,.5,.75]))
                    bins=np.searchsorted(cuts,a["margin"][ix,j])
                else:
                    bins=np.zeros(len(ix),int)
                for b in np.unique(bins):
                    indices=ix[bins==b]
                    if len(indices)<12:
                        continue
                    lo,hi=np.quantile(a["step"][indices,j],[.25,.75])
                    if lo>=hi:
                        continue
                    for k,pick in enumerate((a["step"][indices,j]<=lo,a["step"][indices,j]>=hi)):
                        sel=indices[pick]
                        np.add.at(acc[:,2*k],qidx[sel],flip[sel,j])
                        np.add.at(acc[:,2*k+1],qidx[sel],1)
        counts=acc.sum(0)
        low,high=counts[0]/counts[1],counts[2]/counts[3]
        samples=bootstrap(acc[:,[0,2]],acc[:,[1,3]])
        ci=np.nanquantile(samples[:,1]-samples[:,0],[.025,.975])
        yield dict(model=name,also_match_previous_lead=adjust,low_positions=int(counts[1]),high_positions=int(counts[3]),
                   low_change=low,high_change=high,difference=high-low,lo=ci[0],hi=ci[1])


def early_late(name,a):
    flip,sharp=change(a)
    for role,ix in strata(a):
        if not ix.any():
            continue
        ids,index=np.unique(a["qid"][ix],return_inverse=True)
        counts=np.bincount(index)
        value=flip[ix,-1].astype(float)-flip[ix,0]
        ci=np.nanquantile(bootstrap(np.bincount(index,weights=value),counts),[.025,.975])
        yield dict(model=name,role=role,positions=ix.sum(),questions=len(ids),R=DEPTH[name],
                   first_step=np.median(a["step"][ix,0]),last_step=np.median(a["step"][ix,-1]),
                   first_change=flip[ix,0].mean(),last_change=flip[ix,-1].mean(),delta_lo=ci[0],delta_hi=ci[1],
                   first_sharpen=sharp[ix,0].mean(),last_sharpen=sharp[ix,-1].mean())


def extended(name,a):
    ix=a["pos"]>=0
    flip,sharp=change(a)
    tail=a["step"][ix,-4:]
    return dict(model=name,n=ix.sum(),questions=len(np.unique(a["qid"][ix])),early_step=np.median(a["step"][ix,0]),
                late_step=np.median(tail),late_change=flip[ix,-4:].mean(),late_sharpen=sharp[ix,-4:].mean(),
                late_sharpen_1pp=(sharp[ix,-4:]&(np.diff(a["top_p"][ix])[:,-4:]>=.01)).mean(),
                late_quiet=(~flip[ix,-4:]&(np.abs(np.diff(a["top_p"][ix])[:,-4:])<.01)).mean(),
                sustained_5=(tail.max(1)<.05).mean(),sustained_1=(tail.max(1)<.01).mean(),
                early_abs=np.median(a["absolute"][ix,0]),late_abs=np.median(a["absolute"][ix,-4:]),
                norm_growth=np.median(a["norm"][ix,-1]/a["norm"][ix,0]),
                cos_late=np.median(a["cosine"][ix,-4:]))


def cross(long):
    xx=rankdata([r["late_step"] for r in long]); yy=rankdata([r["late_change"] for r in long])
    rho=np.corrcoef(xx,yy)[0,1]
    perm=np.asarray(list(permutations(yy)))
    null=(perm-perm.mean(axis=1,keepdims=True))@(xx-xx.mean())/(np.linalg.norm(xx-xx.mean())*np.linalg.norm(yy-yy.mean()))
    return dict(models=len(xx),rho=rho,p_two_sided=np.mean(np.abs(null)>=abs(rho)-1e-12))


def score_one(root,name,tk):
    if root == DEST and name == VAR:
        root = DEST.parent / "varloop3/natural_profile"
    rows,checks,lives,replays,layers=[],[],[],[],[]
    for d in sorted((root/name).glob("batch_*")):
        if not (d/"layers.npz").exists():
            raise RuntimeError(f"missing layer profile: {d}")
        rows.extend(json.loads(s) for s in (d/"responses.jsonl").read_text().splitlines())
        live,replay,check=read_batch(d,name)
        checks.append(check)
        lives.append(live); replays.append(replay)
        with np.load(d/"layers.npz") as f:
            layers.append(f["step"])
    assert len(rows)==len({r["id"] for r in rows})==COUNT
    a={k:np.concatenate([r[k] for r in lives]) for k in lives[0]}
    b={k:np.concatenate([r[k] for r in replays]) for k in replays[0] if k!="keep"}
    byid={r["id"]:r for r in rows}
    stage={r["id"]:list(output_stages(r)) for r in rows}
    equation_starts=set()
    if tk is not None:
        for r in rows:
            for pos,_,left,_ in generated_number_starts(r,tk):
                normalized=re.sub(r"[*$`£€\s]","",left)
                if normalized.endswith(("=","≈",r"\approx")):
                    equation_starts.add((r["id"],pos))
    for arr in (a,b):
        arr["equation_start"]=np.array([(q,i) in equation_starts for q,i in zip(arr["qid"],arr["pos"])])
        arr["stage"]=np.array(["prompt" if i<0 else stage[q][i] for q,i in zip(arr["qid"],arr["pos"])])
    if tk is not None:
        with gzip.open(root/(name+"_positions.csv.gz"),"wt") as f:
            w=csv.writer(f)
            w.writerow(["id","position_relative_to_generated_start","token_id","piece","role","numeric_match","stage","starts_number_after_equals_including_markdown"])
            for q,i,t,role,tag,phase in zip(*(b[k] for k in ("qid","pos","emitted","role","channel","stage")),strict=True):
                piece=byid[q]["pieces"][i] if i>=0 else tk.decode([int(t)],skip_special_tokens=False)
                w.writerow([q,i,t,piece,role,tag,phase,int((q,i) in equation_starts)])
    z=np.concatenate(layers)
    assert z.shape[:2]==b["step"].shape and np.isfinite(z).all()
    layer_rows=[]
    for role,ix in strata(b):
        if not ix.any():
            continue
        med=np.median(z[ix],axis=0)
        for j in range(med.shape[0]):
            for l,v in enumerate(med[j]):
                layer_rows.append(dict(model=name,role=role,loop=j+2,layer_in_loop=l+1,positions=ix.sum(),relative_step=v))
    diffs=np.concatenate([c["abs_step"] for c in checks])
    audit=dict(model=name,positions=len(a["qid"]),questions=len(rows),stopped=sum(r["stopped"] for r in rows),
               limit_reached=sum(not r["stopped"] for r in rows),top_agreement=sum(c["top_equal"] for c in checks)/sum(c["comparisons"] for c in checks),
               step_error_median=np.median(diffs),step_error_p95=np.quantile(diffs,.95),layers=z.shape[-1],
               state_width=np.load(d/"states.npy",mmap_mode="r").shape[-1])
    return a,b,rows,audit,layer_rows


def numeric_semantics(name,a,rows,tk,examples=None):
    lookup={r["id"]:r for r in rows}
    # One decoded token must be capable of displaying each complete reference integer.
    def possible(value):
        return any(any(tk.decode([i],skip_special_tokens=False).strip()==value
                       for i in tk.encode(prefix+value,add_special_tokens=False).ids) for prefix in (""," "))
    ids={i for i,r in lookup.items() if all(possible(r[k]) for k in ("mid","final"))}
    vocab={i:tk.decode([int(i)],skip_special_tokens=False).strip() for i in np.unique(a["top"])}
    out=[]
    for role,ix in strata(a):
        if role.startswith("q_") or role=="all_question":
            continue
        sel=np.flatnonzero(ix&np.isin(a["qid"],list(ids)))
        hits=[]; eligible_q=set(); transitions=[]
        for i in sel:
            r=lookup[a["qid"][i]]
            vals=[vocab[t] for t in a["top"][i]]
            eligible_q.add(r["id"])
            fm=next((j for j,v in enumerate(vals) if v==r["mid"]),len(vals))
            ff=next((j for j,v in enumerate(vals) if v==r["final"]),len(vals))
            if fm<ff<len(vals):
                hits.append(r["id"]); transitions.append(a["step"][i,ff-1])
                if examples is not None and role==a["role"][i]:
                    pos=int(a["pos"][i])
                    prefix=r["ids"][:r["prompt_len"]+pos]
                    examples.append(dict(model=name,id=r["id"],pos=pos,role=role,
                        stage=a["stage"][i],before=tk.decode(prefix,skip_special_tokens=False)[-95:],
                        emitted=r["pieces"][pos],reference_mid=r["mid"],reference_final=r["final"],
                        first_mid_loop=fm+1,first_final_loop=ff+1,step_entering_final=a["step"][i,ff-1],
                        tops=json.dumps(vals,ensure_ascii=False),top_p=json.dumps(a["top_p"][i].tolist())))
        out.append(dict(model=name,role=role,eligible_questions=len(eligible_q),positions=len(sel),
                        ordered_positions=len(hits),ordered_questions=len(set(hits)),
                        entering_final_step_median=np.median(transitions) if hits else None))
    return out


def answer_updates(name,a,rows,tk):
    index={(qid,pos):i for i,(qid,pos) in enumerate(zip(a["qid"],a["pos"],strict=True))}
    vocab={t:tk.decode([int(t)],skip_special_tokens=False).strip() for t in np.unique(a["top"])}
    accum=defaultdict(list)
    examples=[]
    for r in rows:
        for pos,value,left,right in generated_number_starts(r,tk):
            i=index[r["id"],pos]
            role=a["role"][i]
            if role not in ("asserted_number","closing_number","equation_result"):
                continue
            examples.append(dict(model=name,id=r["id"],pos=pos,role=role,stage=a["stage"][i],left=left,printed=value,right=right,
                                 correct_final=r["final"],reference_mid=r["mid"]))
            if role=="equation_result":
                continue
            # Check for at least one token that can display the entire correct integer.
            target=r["final"]
            emitted=tk.decode([int(a["emitted"][i])],skip_special_tokens=False)
            if not any(tk.decode([k],skip_special_tokens=False).strip()==target for variant in (""," ")
                       for k in tk.encode(variant+target,add_special_tokens=False).ids):
                continue
            # Disallow token/number fusions (e.g. a currency symbol merged with the digit).
            if not emitted.strip() or not emitted.strip().replace(",","").isdigit():
                continue
            # Token decoding is compared by printed numeric value. Distinct whitespace-prefixed
            # IDs can display the same integer. The denominator is always a numeric start.
            top=np.array([vocab[t]==target for t in a["top"][i]])
            same=a["top"][i,1:]==a["top"][i,:-1]
            sharpen=top[1:]&top[:-1]&same&(np.diff(a["top_p"][i])>0)&(np.diff(a["entropy"][i])<0)
            item=(r["id"],top,sharpen,number_value(value)==number_value(target),sharpen&(np.diff(a["top_p"][i])>=.01))
            accum[role].append(item)
            accum[role+"_"+a["stage"][i]].append(item)
    result=[]
    for role,items in accum.items():
        good=np.array([r[1] for r in items]);refine=np.array([r[2] for r in items])
        for j in range(good.shape[1]-1):
            result.append(dict(model=name,role=role,loop=j+2,positions=len(items),questions=len({r[0] for r in items}),
                        printed_correct=sum(r[3] for r in items),initial_top_correct=good[:,j].sum(),
                        next_top_correct=good[:,j+1].sum(),changed_to_correct=(~good[:,j]&good[:,j+1]).sum(),
                        lost_correct=(good[:,j]&~good[:,j+1]).sum(),same_correct_more_confident=refine[:,j].sum(),
                        same_correct_gain_1pp=sum(r[4][j] for r in items)))
    return result,examples


def main(root):
    acc=defaultdict(list)
    for name in NAMES:
        path=(Path("/tmp/lk_parcae") if name.startswith("parcae") else Path("/dev/shm/siqizhu4-loopstudy")/name
              if name=="inkling-2-mini" else ROOT.parent.parent/"models"/name)
        tk=Tokenizer.from_file(str(path/"tokenizer.json"))
        a,b,rows,audit,layer_rows=score_one(root,name,tk)
        updates,examples=answer_updates(name,a,rows,tk)
        acc["answer_updates"].extend(updates)
        acc["numeric_contexts"].extend(examples)
        acc["coverage"].append(audit)
        acc["by_loop"].extend(metrics(name,"live",a))
        acc["by_loop"].extend(metrics(name,"replay32",b))
        acc["layers"].extend(layer_rows)
        acc["within_model"].extend(local_association(name,a))
        acc["early_late"].extend(early_late(name,a))
        acc["long_window"].append(extended(name,b))
        for group,subset in (("all",b["pos"]>=0),("first",b["pos"]==0),("word",b["role"]=="word"),
                             ("equation_result",b["role"]=="equation_result")):
            if subset.any():
                acc["cross_inputs"].append(dict(group=group,**extended(name,{k:v[subset] for k,v in b.items()})))
        acc["semantic_order"].extend(numeric_semantics(name,a,rows,tk,acc["ordered_examples"]))
        print("summarized",name,flush=True)
    acc["between_models"]=[cross(acc["long_window"])]
    families=lambda n: ("ouro" if n.startswith("ouro") else "inkling" if n.startswith(("inkling","tml")) else n)
    for group in ("all","first","word","equation_result"):
        items=[r for r in acc["cross_inputs"] if r["group"]==group]
        for exclude in ["none"]+sorted({families(r["model"]) for r in items}):
            selected=[r for r in items if families(r["model"])!=exclude]
            acc["cross_sensitivity"].append(dict(group=group,omitted_family=exclude,**cross(selected)))
    for k,v in acc.items():
        write(root/(k+".csv"),v)
    readable=[]
    for r in acc["by_loop"]:
        readable.append({"模型":NAMES[r["model"]],"数据来自":"实际逐词生成" if r["source"]=="live" else "重放模型自己的文字到32轮",
                         "词位功能":readable_role(r["role"]),"起始轮":r["loop"]-1,"到达轮":r["loop"],"题数":r["questions"],"位置数":r["positions"],
                         "相对位移第10百分位(%)":100*r["step_p10"],"相对位移中位数(%)":100*r["step_median"],
                         "相对位移第90百分位(%)":100*r["step_p90"],"换词位置数":r["change_n"],"换词位置占比(%)":100*r["change_rate"],
                         "首选相同且明显增强的位置占比(%)":100*r["sharpen_1pp"],"首选相同且概率降低至少1个百分点的位置占比(%)":100*r["stable_soften_1pp"]})
    write(root/"by_loop_zh.csv",readable)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=DEST)
    main(p.parse_args().root)
