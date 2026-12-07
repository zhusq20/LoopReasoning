"""Chinese research figures for natural generation and the full-dimensional recurrent measurements."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from score_natural_profile import NAMES, GROUP, DEPTH, DEST, write, read_batch

plt.rcParams.update({"font.family":"Noto Sans CJK JP","font.size":10,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.unicode_minus":False,"savefig.facecolor":"white"})
ORDER=list(NAMES)
ROLES=["word","connective","math_word","unit","operand","equation_result","asserted_number",
       "closing_number","other_number","operator","punct_other","newline","space","format","stop"]
COLORS=["#177578","#c65332","#7867a4"]
NUM={"operand","other_number","equation_result","asserted_number","closing_number"}
def save(fig,root,name):
    fig.savefig(root/(name+".png"),dpi=175,bbox_inches="tight")
    plt.close(fig)


def role_panels(root,all_rows):
    for name,label in NAMES.items():
        d=all_rows.query("model==@name and source=='live'").set_index(["role","loop"])
        roles=[r for r in ROLES if r in d.index.get_level_values(0)]
        counts=[int(d.loc[(r,2),"positions"]) for r in roles]
        fig,axes=plt.subplots(1,2,figsize=(11,max(5.4,.34*len(roles)+1.8)),layout="constrained")
        for ax,col,title,cmap,scale in zip(axes,["step_median","change_rate"],["隐藏状态移动了多远","最看好的下一个片段改变了多少"],
                             ["viridis","YlOrRd"],[LogNorm(.003,1.5),Normalize(0,.75)]):
            ys=d[col].unstack().loc[roles]
            im=ax.imshow(ys,aspect="auto",cmap=cmap,norm=scale,interpolation="nearest")
            if ys.shape[1]<=8:
                for i,row in enumerate(ys.to_numpy()):
                    for j,x in enumerate(row):
                        color="white" if (col=="step_median" and scale(x)<.52) or (col=="change_rate" and x>.4) else "#17232b"
                        ax.text(j,i,f"{100*x:.0f}",ha="center",va="center",fontsize=8,color=color)
            axes_ticks(ax,ys.shape[1])
            ax.set_yticks(range(len(roles)),[f"{GROUP[r]}  ·  {n:,}" for r,n in zip(roles,counts)] if ax==axes[0] else [])
            ax.set_title(title,fontsize=13)
            cb=fig.colorbar(im,ax=ax,shrink=.68,pad=.025)
            values=[.005,.02,.1,.5,1] if col=="step_median" else [0,.25,.5,.75]
            cb.set_ticks(values,labels=[f"{v:.1%}".replace(".0%","%") for v in values])
        fig.suptitle(f"{label} 自己生成回答时，各类位置怎样随轮数变化\n行名后的数字为实际生成的位置数，格内数字为百分比",fontsize=15)
        save(fig,root,"roles_"+name)


def axes_ticks(ax,n):
    ds=np.arange(2,n+2)
    labels=[d for d in ds if n<10 or d in (2,4,8,12,16,20,24,28,32)]
    ax.set_xticks([d-2 for d in labels],labels)
    ax.set_xlabel("本次更新到达的轮数")


def late_plot(root,all_rows):
    fig,axes=plt.subplots(2,4,figsize=(15.5,7.1),layout="constrained")
    for ax,(name,label) in zip(axes.flat,NAMES.items()):
        d=all_rows.query("model==@name and source=='replay32' and role=='all_generated'").sort_values("loop")
        x=d.loop.to_numpy()
        ax.fill_between(x,d.step_p10*100,d.step_p90*100,color=COLORS[0],alpha=.12,linewidth=0)
        ax.plot(x,d.step_median*100,color=COLORS[0],lw=2.1)
        ax.plot(x,d.change_rate*100,color=COLORS[1],lw=1.8)
        ax.axvline(DEPTH[name],ls=":",color="#785a3c",lw=1.4)
        ax.set(title=label,yscale="symlog",ylim=(-.03,250),xlim=(1.5,32.5))
        ax.set_yticks([0,1,5,20,100],["0","1","5","20","100"])
        ax.set_xticks([2,8,16,24,32])
        ax.grid(axis="y",alpha=.18)
        ax.set_xlabel("更新到达的轮数")
    for ax in axes[:,0]:
        ax.set_ylabel("百分比（非等距刻度）")
    key=axes.flat[-1];key.axis("off")
    key.legend(handles=[Line2D([0],[0],color=COLORS[0],lw=3,label="状态移动幅度的中位数"),
                        Line2D([0],[0],color=COLORS[0],lw=9,alpha=.18,label="位置之间的第 10–90 百分位"),
                        Line2D([0],[0],color=COLORS[1],lw=3,label="最看好的片段改变的比例"),
                        Line2D([0],[0],color="#785a3c",ls=":",label="实际生成采用的轮数")],loc="center",frameon=False)
    fig.suptitle("模型读到自己写下的同一段文字，再多算一轮会有什么变化？\n48 道题，每个实际生成位置都重新计算到第 32 轮",fontsize=16)
    save(fig,root,"movement_and_change")


def layer_plot(root):
    data=pd.read_csv(root/"layers.csv").query("role=='all_generated'")
    fig,axes=plt.subplots(2,4,figsize=(15.3,7.4),layout="constrained")
    for ax,(name,label) in zip(axes.flat,NAMES.items()):
        arr=data[data.model==name].pivot(index="layer_in_loop",columns="loop",values="relative_step")
        im=ax.imshow(arr,origin="lower",aspect="auto",interpolation="nearest",norm=LogNorm(.003,1.5),cmap="viridis")
        ax.set_title(f"{label} · {len(arr)} 层")
        ax.set_yticks([0,len(arr)-1],[1,len(arr)])
        axes_ticks(ax,31);ax.axvline(DEPTH[name]-2,color="white",lw=1,ls=":")
    for ax in axes[:,0]:
        ax.set_ylabel("循环块内的物理层序号")
    key=axes.flat[-1];key.axis("off")
    cb=fig.colorbar(im,ax=key,location="bottom",shrink=.9,aspect=18)
    ticks=[.005,.02,.1,.5,1];cb.set_ticks(ticks,labels=["0.5%","2%","10%","50%","100%"])
    key.text(.02,.5,"每个格子比较同一层在相邻两轮\n的输出。颜色表示所有生成位置\n的移动幅度中位数。\n白虚线标出实际生成轮数。",va="center",transform=key.transAxes)
    fig.suptitle("循环块内部，哪些层在后续轮次还会移动？",fontsize=16)
    save(fig,root,"physical_layers")


def balanced_paths(root,name):
    groups=[[],[],[]]
    for p in sorted((root/name).glob("batch_*")):
        with np.load(p/"replay.npz") as f:
            ix=f["keep"];role=f["role"][ix];pos=f["pos"][ix];qid=f["qid"][ix]
        raw=np.load(p/"states.npy",mmap_mode="r")
        for j,mask in enumerate(((role=="word")&(pos>=0),np.isin(role,list(NUM)),role=="operator")):
            for k in np.where(mask)[0]:
                groups[j].append((str(p),k,int(qid[k]),int(pos[k])))
    rng=np.random.default_rng(552)
    paths=[];labels=[];meta=[]
    for j,g in enumerate(groups):
        for k in rng.choice(len(g),min(64,len(g)),replace=False):
            p,i,q,pos=g[k]
            v=np.load(Path(p)/"states.npy",mmap_mode="r")[i]
            paths.append((v.view(np.uint16).astype(np.uint32)<<16).view(np.float32))
            labels.append(j);meta.append((q,pos))
    return np.stack(paths),np.asarray(labels),meta


def pca(x):
    # Block power iteration estimates the leading subspace without building a width-by-width covariance.
    arr=x.reshape(-1,x.shape[-1]).copy()
    arr-=arr.mean(0)
    rng=np.random.default_rng(882)
    basis=rng.standard_normal((arr.shape[1],12),dtype=np.float32)
    for _ in range(6):
        q=np.linalg.qr(arr@basis,mode="reduced")[0]
        basis=np.linalg.qr(arr.T@q,mode="reduced")[0]
    _,_,vt=np.linalg.svd(arr@basis,full_matrices=False)
    xy=arr@(basis@vt[:2].T)
    fraction=(xy**2).sum(0)/(np.linalg.norm(arr)**2)
    return xy.reshape(x.shape[:2]+(2,)),fraction


def pca_plots(root):
    axes_sets=[];figs=[]
    for _ in range(2):
        fig,axes=plt.subplots(2,4,figsize=(16,8.0),layout="constrained")
        figs.append(fig);axes_sets.append(axes)
    rows=[]; metadata=[]; distances=[]
    for n,(name,label) in enumerate(NAMES.items()):
        full,classes,sites=balanced_paths(root,name)
        dist=np.linalg.norm(full-full[:,-1:],axis=2)/np.maximum(np.linalg.norm(full,axis=2),1e-12)
        for group,pick in [("all",np.ones(len(full),dtype=bool))]+[(g,classes==i) for i,g in enumerate(("word","number","operator"))]:
            if pick.any():
                for d in range(32):
                    distances.append(dict(model=name,group=group,positions=pick.sum(),loop=d+1,
                        median=np.median(dist[pick,d]),p90=np.quantile(dist[pick,d],.9)))
        for view,depth in enumerate((DEPTH[name],32)):
            h=full[:,:depth]
            if view:
                h=h/np.maximum(np.linalg.norm(h[:,0],axis=1)[:,None,None],1e-12)
                h=h-h.mean(axis=1,keepdims=True)
            xy,var=pca(h)
            ax=axes_sets[view].flat[n]
            for role in range(3):
                subset=xy[classes==role];color=COLORS[role]
                if not len(subset):
                    continue
                center=subset.mean(0)
                for k in (0,-1):
                    ax.scatter(*subset[:,k].T,s=11,alpha=.23,marker="o" if k==0 else "x",
                               linewidths=.65,facecolors="none" if k==0 else color,edgecolors=color if k==0 else None)
                ax.plot(*center.T,c=color,lw=1.9)
                ax.scatter(*center[0],facecolors="white",edgecolors=color,s=31,zorder=3)
                ax.scatter(*center[-1],marker="X",color=color,s=46,zorder=4)
            ax.set_title(label)
            ax.set_xlabel(f"PC1（{var[0]:.0%}）");ax.set_ylabel(f"PC2（{var[1]:.0%}）")
            ax.set_aspect("equal",adjustable="datalim")
            ax.grid(alpha=.12)
            for i,(qid,pos) in enumerate(sites):
                for j,(v,w) in enumerate(xy[i]):
                    rows.append(dict(model=name,view=view,group=["word","number","operator"][classes[i]],id=qid,pos=pos,loop=j+1,pc1=v,pc2=w))
            metadata.append(dict(model=name,view=view,depth=depth,word=(classes==0).sum(),number=(classes==1).sum(),
                                 operator=(classes==2).sum(),pc1=var[0],pc2=var[1]))
    for j,axes in enumerate(axes_sets):
        key=axes.flat[-1];key.axis("off")
        key.legend(handles=[Line2D([0],[0],c=c,lw=2,label=t) for c,t in zip(COLORS,["一般词","数字","运算符号"])]+
                   [Line2D([0],[0],color="#425360",marker="o",mfc="white",ls="",label="第 1 轮"),
                    Line2D([0],[0],color="#425360",marker="X",ls="",label="最后一轮")],loc="center",frameon=False)
        titles=["模型写词、写数字和写运算符时，隐藏状态分布在哪里？\n重放自然回答，取实际采用的轮数，两轴百分比为保留的方差",
                "去掉每个位置自身的平均状态后，32 轮的移动方向如何？\n先除以第 1 轮状态长度，再对每个位置单独居中"]
        figs[j].suptitle(titles[j]+"  ·  细点为位置，粗线连接各轮类别均值",fontsize=15)
        save(figs[j],root,["pca_native","pca_movement32"][j])
    write(root/"pca_variance.csv",metadata)
    write(root/"pca_coordinates.csv",rows)
    write(root/"distance_to_32.csv",distances)


def early_plot(root):
    df=pd.read_csv(root/"early_late.csv")
    df=df[df.role=="all_generated"].set_index("model").loc[ORDER]
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.6),layout="constrained",sharey=True)
    y=np.arange(len(df))
    for ax,metric,title in zip(axes,["step","change"],["完整隐藏状态相对移动了多远（中位数，%）","最看好的下一个片段改变的位置占比（%）"]):
        first=df["first_"+metric]*100;last=df["last_"+metric]*100
        for i,(a,b) in enumerate(zip(first,last)):
            ax.plot([a,b],[i,i],c="#adbcc4",lw=2)
        ax.scatter(first,y,c=COLORS[0],s=66,label="第 1 → 2 轮",zorder=3)
        ax.scatter(last,y,marker="D",facecolors="none",edgecolors=COLORS[1],linewidths=1.8,s=59,
                   label="最后两轮",zorder=4)
        ax.set_xlabel(title);ax.grid(axis="x",alpha=.17);ax.set_xlim(left=-3)
    axes[0].set_yticks(y,[f"{NAMES[n]}（{DEPTH[n]} 轮）" for n in ORDER]);axes[0].invert_yaxis()
    axes[0].legend(loc="upper center",bbox_to_anchor=(.5,-.16),ncol=2,frameon=False)
    fig.suptitle("模型自己写回答时，第一次更新和最后一次更新有什么差别？\n每个模型回答相同的 48 道原题。Dory 共两轮，两个标记重合。",fontsize=15)
    save(fig,root,"native_early_late")


def association_plot(root):
    d=pd.read_csv(root/"within_model.csv")
    d=d[d.also_match_previous_lead].set_index("model").loc[ORDER]
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11.7,5.0),sharey=True,layout="constrained")
    y=np.arange(len(d))
    for i,row in enumerate(d.itertuples()):
        ax.plot([100*row.low_change,100*row.high_change],[i,i],c="#b7c3c8",lw=2)
        bx.plot([100*row.lo,100*row.hi],[i,i],c="#396778",lw=2)
    ax.scatter(d.low_change*100,y,c=COLORS[0],s=53,label="移动最小的四分之一",zorder=3)
    ax.scatter(d.high_change*100,y,c=COLORS[1],s=53,label="移动最大的四分之一",zorder=3)
    bx.scatter(d.difference*100,y,c="#183c4b",s=39,zorder=3)
    ax.set_yticks(y,[NAMES[n] for n in ORDER]);ax.invert_yaxis()
    ax.grid(axis="x",alpha=.17);bx.grid(axis="x",alpha=.17)
    bx.axvline(0,ls=":",c="0.4")
    ax.set_xlabel("下一轮换词的位置占比（%）");bx.set_xlabel("大幅移动组减去小幅移动组（百分点）")
    ax.set_title("两组各有多少位置换词");bx.set_title("差值及按题重采样的 95% 区间")
    ax.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.16),ncol=2)
    fig.suptitle("同一模型、同一轮、同类位置，移动较大的位置更常换词吗？\n同时按上一轮第一名领先第二名多少分组；只统计实际生成时的更新",fontsize=15)
    save(fig,root,"change_by_movement")


def atlas(root,data):
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(root/"model_atlas.pdf") as pdf:
        for name,label in NAMES.items():
            d=data.query("model==@name and source=='replay32'").set_index(["role","loop"])
            roles=[r for r in list(ROLES)+["q_word","q_number","q_unit","q_math_word","q_connective","q_operator",
                       "q_punct_other","q_newline","q_space","prompt_format"] if (r,2) in d.index]
            titles=[]
            for r in roles:
                nick="题目 · "+GROUP.get(r[2:],r) if r.startswith("q_") else GROUP.get(r,r)
                row=d.loc[(r,2)]
                titles.append(f"{nick}    {int(row.questions)} / {int(row.positions):,}")
            fig,axes=plt.subplots(1,2,figsize=(14.3,8.3),layout="constrained")
            for ax,key,title,cmap,norm in zip(axes,["step_median","change_rate"],["状态移动幅度的中位数","最看好的下一个片段改变的比例"],
                                        ["viridis","YlOrRd"],[LogNorm(.003,1.5),Normalize(0,.75)]):
                arr=d[key].unstack().loc[roles]
                im=ax.imshow(arr,aspect="auto",cmap=cmap,norm=norm,interpolation="nearest")
                ax.set_title(title,fontsize=13)
                ax.set_yticks(range(len(roles)),titles if ax==axes[0] else [])
                axes_ticks(ax,31)
                ax.axvline(DEPTH[name]-2,ls=":",color="white",lw=1.3)
                cb=fig.colorbar(im,ax=ax,location="bottom",shrink=.75,aspect=36)
                ticks=[.005,.02,.1,.5,1] if key=="step_median" else [0,.25,.5,.75]
                cb.set_ticks(ticks,labels=[f"{t*100:g}%" for t in ticks])
            fig.suptitle(f"{label} · 每类位置从第 1 轮到第 32 轮的变化\n行名后为题数 / 片段数。白虚线为生成时采用的轮数。题目只含用户原文。",fontsize=16)
            pdf.savefig(fig);plt.close(fig)


def balloon_example(root):
    import json
    from tokenizers import Tokenizer
    n="inkling-2-mini"; d=root/n/"batch_00"
    a,_,_=read_batch(d,n)
    tk=Tokenizer.from_file("/dev/shm/siqizhu4-loopstudy/inkling-2-mini/tokenizer.json")
    row=next(r for r in map(json.loads,(d/"responses.jsonl").read_text().splitlines()) if r["id"]==1210)
    positions=[25,26,28,31,37,42]
    labels=["第一步的结果 300","一般词 balloon","数量词 total","减号 −","第二步的结果 288","一般词 verify"]
    loc=[np.where((a["qid"]==1210)&(a["pos"]==p))[0].item() for p in positions]
    original=[row["pieces"][p].strip() for p in positions]
    assert original==["300","balloon","total","-","288","verify"]
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10.5,4.8),gridspec_kw={"width_ratios":[3,2]},layout="constrained")
    prob=a["top_p"][loc]
    ax.imshow(prob,cmap="Blues",vmin=0,vmax=1,aspect="auto")
    for i,k in enumerate(loc):
        for j,t in enumerate(a["top"][k]):
            word=tk.decode([int(t)],skip_special_tokens=False).strip()
            ax.text(j,i,f"{word}   {prob[i,j]:.1%}",ha="center",va="center",color="white" if prob[i,j]>.61 else "#123848")
    ax.set_xticks(range(3),["第 1 轮","第 2 轮","第 3 轮"]);ax.set_yticks(range(len(loc)),labels)
    ax.set_title("这一轮最看好的片段及其概率")
    motion=a["step"][loc];bx.imshow(motion,cmap="YlGn",vmin=0,vmax=1.6,aspect="auto")
    for i,j in np.ndindex(motion.shape):
        bx.text(j,i,f"{motion[i,j]:.1%}",ha="center",va="center",color="white" if motion[i,j]>1.05 else "#14352d")
    bx.set_xticks([0,1],["第 1 → 2 轮","第 2 → 3 轮"]);bx.set_yticks([])
    bx.set_title("完整隐藏状态的相对位移")
    fig.suptitle("同一道水球题中，移动后有时改数字，有时继续选同一个词\n固定版 Inkling 自己写下 10 × 30 = 300，再写 300 − 12 = 288。行名为实际写出的片段。",fontsize=14)
    save(fig,root,"balloon_example")


def main(root):
    data=pd.read_csv(root/"by_loop.csv")
    role_panels(root,data)
    atlas(root,data)
    association_plot(root)
    early_plot(root)
    late_plot(root,data)
    layer_plot(root)
    pca_plots(root)
    balloon_example(root)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=DEST)
    main(p.parse_args().root)
