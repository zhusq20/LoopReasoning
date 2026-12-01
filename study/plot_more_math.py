"""Render the open-answer math panels as standalone figures and one vector PDF."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np

from score_more_math import GROUPS, INK, OUT, load

LABEL = {"GSM2":"GSM8K · 2 式（前次）","SVAMP2":"SVAMP · 2 步","GSM3":"GSM8K · 3 式","GSM4+":"GSM8K · 4–6 式"}
COL = {"GSM2":"#8b909b","SVAMP2":"#007a80","GSM3":"#3958aa","GSM4+":"#b26225"}
MC = {INK:"#3159a2","parcae-770m":"#ae5d24"}
MN = {INK:"Inkling varloop","parcae-770m":"Parcae-770M"}
plt.rcParams.update({"font.family":["Noto Sans CJK JP","DejaVu Sans"], "font.size":11,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#8f9ba6",
                     "axes.labelcolor":"#243346","text.color":"#172a3e","xtick.color":"#354959","ytick.color":"#354959",
                     "pdf.fonttype":42,"figure.facecolor":"white","axes.facecolor":"white"})
TEAL="#007a80"


def read(file):
    with (OUT/file).open() as f:
        return list(csv.DictReader(f))


def heading(fig,title,sub):
    fig.text(.055,.955,title,fontsize=21,weight="bold",va="top")
    fig.text(.055,.885,sub,fontsize=12,color="#435566",va="top")


def grid(ax):
    ax.grid(axis="y",color="#e0e5ea",lw=.8)
    ax.set_axisbelow(True)


def overview():
    fig=plt.figure(figsize=(14,7.2))
    heading(fig,"循环加深后，有多少题先显出中间量，再显出终答？",
            "Inkling varloop  ·  相同答案位置，全词表首选  ·  四组共 714 道数学题")
    gs=fig.add_gridspec(1,2,left=.074,right=.94,bottom=.22,top=.745,width_ratios=(1,1.13),wspace=.45)
    a,b=[fig.add_subplot(x) for x in gs]
    stats={r["group"]:r for r in read("group_summary.csv") if r["model"]==INK}
    curves=read("accuracy_by_loop.csv")
    for group in GROUPS:
        rows=[r for r in curves if r["model"]==INK and r["group"]==group]
        a.plot([int(r["loop"]) for r in rows],[int(r["correct"])/int(r["total"]) for r in rows],
               color=COL[group],lw=2.2,ls="--" if group=="GSM2" else "-",marker="o",ms=4,
               label=LABEL[group]+"   n="+stats[group]["n"])
    a.axvline(5,ls=":",color="#87919b",zorder=0)
    a.set_title("A   各轮首选为终答的题目比例",loc="left",pad=11,weight="bold")
    a.set(ylim=(0,1.02),xlim=(.8,10.2),xticks=list(range(1,11)),xlabel="循环轮数",ylabel="终答首选率")
    a.yaxis.set_major_formatter(mtick.PercentFormatter(1,decimals=0))
    grid(a)
    a.legend(loc="upper left",bbox_to_anchor=(-.03,-.12),fontsize=9,ncol=2,frameon=False,columnspacing=.9)
    max_x=0
    for i,group in enumerate(GROUPS):
        r=stats[group];n=int(r["n"])
        for key,marker,offset in ([("any","o",0)] if i<2 else [("any","o",.13),("all","D",-.13)]):
            y=3-i+offset
            pct=lambda k:100*float(r[k])/n
            lo,hi=pct(key+"_lo"),pct(key+"_hi")
            b.hlines(y,lo,hi,color="#b5c0c9",lw=6,zorder=1)
            b.plot(pct(key+"_null"),y,"|",color="#455264",markersize=10)
            b.scatter(pct(key),y,s=50,marker=marker,color=COL[group],edgecolor="white",zorder=3)
            xpos=max(hi,pct(key))+.35
            b.text(xpos,y,f"{r[key]}/{n}",va="center",fontsize=10)
            max_x=max(max_x,xpos)
    b.set_title("B   前 5 轮内的有序读出",loc="left",pad=11,weight="bold")
    b.set(yticks=[3,2,1,0],yticklabels=[LABEL[g] for g in GROUPS],ylim=(-.55,3.5),xlim=(-.5,max_x+2.5),
          xlabel="占该组全部题目的比例")
    b.xaxis.set_major_formatter(mtick.PercentFormatter(100,decimals=0))
    b.grid(axis="x",color="#e0e5ea");b.set_axisbelow(True)
    handles=[Line2D([],[],marker="o",color="none",markerfacecolor="#344c65",markeredgecolor="none",label="任一中间量在先"),
             Line2D([],[],marker="D",color="none",markerfacecolor="#344c65",markeredgecolor="none",label="全部中间量依次在先"),
             Line2D([],[],color="#b5c0c9",lw=5,marker="|",markeredgecolor="#455264",label="置换分布 95% 范围及均值")]
    b.legend(handles=handles,loc="upper left",bbox_to_anchor=(-.12,-.12),frameon=False,ncol=2,fontsize=9)
    fig.text(.055,.045,"每题按参考算式标注中间量。“在先”要求它早于终答首次成为首选。两步题只有一个中间量，两项判据相同。",fontsize=10,color="#435566")
    return fig


def dynamics():
    records=read("matched_dynamics.csv")
    n=records[0]["n"]
    fig,axes=plt.subplots(1,3,figsize=(14,6.5))
    fig.subplots_adjust(left=.07,right=.975,top=.72,bottom=.24,wspace=.34)
    heading(fig,"在同一批数学题上，状态趋稳时答案如何变化？",
            f"Inkling varloop 与 Parcae-770M  ·  两个模型均能逐值读出的 {n} 道新增原题")
    for m,color in MC.items():
        rr=[r for r in records if r["model"]==m]
        d=np.array([int(r["loop"]) for r in rr])
        for ax,metric in zip(axes[:2],["prefix_step","tv"]):
            q=np.array([[float(r[metric+"_"+k]) for r in rr[1:]] for k in ("q25","median","q75")])
            ax.fill_between(d[1:],q[0],q[2],color=color,alpha=.13)
            ax.plot(d[1:],q[1],color=color,marker="o",ms=3.4,label=MN[m])
        axes[2].plot(d,[int(r["correct"])/int(r["n"]) for r in rr],marker="o",ms=4,color=color,label=MN[m])
    for ax,title in zip(axes,["A   全前缀状态相对步长","B   相邻词表分布的总变差","C   终答首选率"]):
        ax.set_title(title,loc="left",weight="bold",pad=11)
        ax.set(xlabel="循环轮数",xticks=[2,5,8,10,13,16])
        grid(ax)
    for ax in axes[:2]:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v,pos:f"{v*100:g}%"))
    axes[0].set_xticks([2,5,8,10,13,16])
    axes[2].set(ylim=(0,1),xticks=[1,5,8,10,13,16]);axes[2].yaxis.set_major_formatter(mtick.PercentFormatter(1))
    axes[2].legend(frameon=False,loc="upper right")
    fig.text(.055,.095,"A、B 采用对数纵轴。实线为逐题中位数，阴影为四分位区间。B 衡量全词表上重新分配的概率质量；C 为全体题目比例。",fontsize=10)
    fig.text(.055,.052,"两个检查点的参考轮数分别为 5 和 8；各自测至两倍参考深度。跨模型比较使用相同题目，单轮计算量不同。",fontsize=10,color="#435566")
    return fig


def examples(cases):
    rows={(r["dataset"],r["id"]):r for r in load(INK)}
    fig=plt.figure(figsize=(15,10.4))
    heading(fig,"同一答案位置，哪一个数在哪一轮浮现？",
            "六道新增原题  ·  每格为原生 coda 对该数的全词表概率（%），方框标出全词表首选")
    gs=fig.add_gridspec(3,2,left=.104,right=.976,bottom=.105,top=.8,hspace=1.08,wspace=.33)
    cmap=LinearSegmentedColormap.from_list("prob",["#f5f7f6","#b7dbd5","#539c98","#145762"])
    for grid_cell,(ds,item,title,desc,roles) in zip(gs,cases):
        ax=fig.add_subplot(grid_cell)
        r=rows[ds,item]
        p=np.array([s["p"] for s in r["scores"]]).T
        assert len(roles)==p.shape[0]
        ax.imshow(p,cmap=cmap,vmin=0,vmax=1,aspect="auto",interpolation="nearest")
        for i,row in enumerate(p):
            for j,v in enumerate(row):
                hit=r["scores"][j]["top_id"]==r["target_ids"][i]
                if hit:
                    ax.add_patch(plt.Rectangle((j-.46,i-.45),.92,.9,fill=False,edgecolor="#173b48",lw=1.6))
                ax.text(j,i,"<1" if v<.01 else str(round(100*v)),ha="center",va="center",
                        color="white" if v>.55 else "#1b3746",fontsize=9,weight="bold" if hit else "normal")
        ax.set(yticks=range(len(roles)),yticklabels=[f"{s}  {v}" for s,v in zip(roles,r["values"])],
               xticks=range(10),xticklabels=range(1,11))
        ax.tick_params(length=0,labelsize=9)
        ax.set_title(title,loc="left",fontsize=13,weight="bold",pad=19)
        ax.text(0,1.045,f"{desc}    ·    {ds} {item}",transform=ax.transAxes,color="#4d6271",fontsize=8.6)
        ax.text(0,-.34,"首选   "+" → ".join(s["top"].strip() or "空格" for s in r["scores"]),
                transform=ax.transAxes,fontsize=9,color="#2f4f61")
        ax.axvline(4.5,color="#687887",ls=":",lw=1.2)
        for spine in ax.spines.values():spine.set_visible(False)
    fig.text(.052,.03,"横向为第 1–10 轮，虚线在参考深度 5 之后。每题最后一行是终答。有些轮次的首选落在所有标注数值之外。",fontsize=10,color="#435566")
    return fig


def atlas():
    rows=load(INK)
    fig,axes=plt.subplots(1,3,figsize=(14,8))
    fig.subplots_adjust(left=.068,right=.975,bottom=.24,top=.77,wspace=.22)
    heading(fig,"450 道新增原题，每道题的首选怎样跨轮改变？",
            "Inkling varloop  ·  每条横线是一道题，每列是一轮。组内按前五轮的轨迹排序，同一题始终占据同一行。")
    colors=["#e2e7eb","#d98c43","#26768a"]
    cmap=ListedColormap(colors)
    for ax,group in zip(axes,GROUPS[1:]):
        entries=[]
        sharp=always=0
        for r in rows:
            if r["group"]!=group:continue
            scores=r["scores"]
            targets=r["target_ids"]
            labels=[2 if s["top_id"]==targets[-1] else 1 if s["top_id"] in targets[:-1] else 0 for s in scores]
            first=next((i for i,v in enumerate(labels[:5]) if v==2),5)
            if labels[:5]==[2]*5:
                mode=0
                always+=1
                sharp+=scores[4]["p"][-1]>scores[0]["p"][-1] and scores[4]["entropy"]<scores[0]["entropy"]
            elif first<5 and 1 in labels[:first]:
                mode=1
            elif first<5:
                mode=2
            else:
                mode=3
            entries.append((mode,first,labels))
        entries.sort(key=lambda e:(e[0],e[1],e[2][:5]))
        matrix=np.array([e[2] for e in entries])
        sizes=np.bincount([e[0] for e in entries],minlength=4)
        ax.imshow(matrix,aspect="auto",interpolation="nearest",cmap=cmap,vmin=0,vmax=2)
        for c in sizes.cumsum()[:-1]:
            ax.axhline(c-.5,color="white",lw=.9)
        ax.axvline(4.5,color="#192e3e",ls=":",lw=1.35)
        ax.set(xticks=range(10),xticklabels=range(1,11),yticks=[],xlabel="循环轮数")
        ax.set_title(f"{LABEL[group]}   ·   {len(entries)} 题",weight="bold",fontsize=13,loc="left",pad=9)
        ax.text(0,-.14,"前五轮四组题数："+ " / ".join(str(int(i)) for i in sizes),transform=ax.transAxes,fontsize=9.6)
        ax.text(0,-.205,f"持续答对且概率升、熵降：{sharp}/{always}",transform=ax.transAxes,fontsize=9.6)
        for spine in ax.spines.values():spine.set_visible(False)
    fig.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(colors,["其他首选","标注中间量","正确终答"])],
               loc="upper left",bbox_to_anchor=(.062,.855),ncol=3,frameon=False)
    fig.text(.062,.052,"各栏从上至下：持续答对 ｜ 先中间量后首次答对 ｜ 其余曾答对 ｜ 始终未答对。分组只用前五轮，因此右半栏可见转归或退化。",fontsize=10)
    return fig


def render(cases):
    with PdfPages(OUT/"math_coda_figures.pdf") as pdf:
        for name,fig in [("01_population",overview()),("02_examples",examples(cases)),("03_dynamics",dynamics()),("04_all_items",atlas())]:
            fig.savefig(OUT/(name+".png"),dpi=175)
            pdf.savefig(fig)
            plt.close(fig)


if __name__=="__main__":
    render([
        ("SVAMP","chal-240","俯卧撑：先算 David 的次数，再减 4","51 次，加 22 次，再减 4 次。",["David 的次数","John 的次数"]),
        ("GSM8K",790,"捡贝壳：先显出参与人数，再显出总数","90 人每 9 人一组，3/5 的组每人捡 2 个。",["总组数","参与组数","参与人数","贝壳总数"]),
        ("GSM8K",49,"公寓空置：第一轮已选中剩余户数","15 层，每层 8 户，3/4 已入住。",["全部户数","入住户数","空置户数"]),
        ("GSM8K",30,"年龄题：十轮都选中 Allen 现在的年龄","两人年龄比 7∶11，合计 162 岁，问十年后。",["比例份数","现在年龄","十年后年龄"]),
        ("SVAMP","chal-406","台风倒树：先算幸存数，答对差值后又返回","原有 13 棵，倒了 6 棵，问幸存比倒下多几棵。",["幸存棵数","比倒树多"]),
        ("GSM8K",80,"分水：第 3–7 轮答对，第 8 轮改错","24 升，两人各拿 1/6，另一人拿 6 升。",["每人所得","两人所得","共取水量","剩余水量"]),
    ])
