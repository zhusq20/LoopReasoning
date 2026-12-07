"""Original, unedited MQuAKE two-hop chains. Matched predicates, distinct subjects and outcomes."""
from collections import defaultdict
import json
import random
import re
from data import ROOT,item


def build():
    source=ROOT.parent.parent/"LoopKnowledge/data/mquake/MQuAKE-CF-3k-v2.json"
    data=json.loads(source.read_text())
    rng=random.Random(271135)
    rng.shuffle(data)
    pools=defaultdict(dict)
    by_rel=defaultdict(list)
    seen=set()
    for r in data:
        triples=r["orig"]["triples"]
        labelled=r["orig"]["triples_labeled"]
        for (_,rel,end),(_,_,text) in zip(triples,labelled):
            pools[rel][end]=text
        if len(triples)!=2 or triples[0][2]!=triples[1][0]:continue
        key=tuple(tuple(v) for v in triples)
        if key in seen:continue
        seen.add(key)
        q=r["questions"][0]
        if any(re.search(r"\b"+re.escape(entity)+r"\b",q,re.I) for entity in [labelled[0][2],labelled[1][2]]):continue
        if triples[1][1] in ("P35","P6","P39","P54"):continue
        by_rel[(triples[0][1],triples[1][1])].append(r)
    used=set();pairs=[]
    for key,rs in sorted(by_rel.items(),key=lambda x:len(x[1])):
        if any(len(set(pools[rel].values()))<5 for rel in key):continue
        for i,a in enumerate(rs):
            def endpoint(r):return tuple(r["orig"]["triples"][1])
            if endpoint(a) in used:continue
            for b in rs[i+1:]:
                ta,tb=a["orig"]["triples"],b["orig"]["triples"]
                if endpoint(b) in used or any(ta[step][col]==tb[step][col] for step,col in ((0,0),(0,2),(1,2))):continue
                pairs.append((key,a,b))
                used.update((endpoint(a),endpoint(b)));break
    rng.shuffle(pairs)
    result=[]
    for rel,a,b in pairs[:128]:
        opts=[]
        for j in range(2):
            gold=[v["single_hops"][j]["answer"] for v in (a,b)]
            if len(set(gold))<2:break
            aliases={v.casefold() for r in (a,b) for v in [r["single_hops"][j]["answer"],*r["single_hops"][j]["answer_alias"]]}
            other=sorted(set(pools[rel[j]].values())-set(gold))
            other=[v for v in other if v.casefold() not in aliases]
            if len(other)<3:break
            opts.append(rng.sample(gold+rng.sample(other,3),5))
        if len(opts)!=2:continue
        for r in (a,b):
            gold=[q["answer"] for q in r["single_hops"]]
            assert r["answer"]==gold[1]
            meta=dict(case_id=r["case_id"],pair=[a["case_id"],b["case_id"]],relations=rel,chain=r["orig"]["triples_labeled"],k=2)
            qs=[r["single_hops"][0]["question"],r["single_hops"][1]["question"],r["questions"][0],
                r["single_hops"][0]["cloze"]+" "+gold[0]+".\n"+r["questions"][0]]
            for arm,j,q in zip(("fact1","fact2","composed","bridge_given"),(0,1,1,1),qs):
                result.append(item("natural_chain",f"{a['case_id']}-{b['case_id']}",q,opts[j],gold[j],arm=arm,id=len(result),query_end=len(q),**meta))
    (ROOT/"data/natural_chains.jsonl").write_text("".join(json.dumps(r)+"\n" for r in result))
    print(len(result)//8,"matched chain pairs")


if __name__=="__main__":build()
