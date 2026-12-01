"""Fresh fictional pools for an original-style lookup reimplementation."""
import json
import random
from pathlib import Path
from data import ROOT, item

KINDS = ("name","mineral","color","city","tree","bird","currency","flower","star","island","gem")
ONSETS = "v z k f m l r t n p".split()
CODAS = "en or al im es".split()


def question(k,g):
    rng=random.Random(391411+10000*k+g)
    kinds=["name",*rng.sample(KINDS[1:],k)]
    # Distinct suffix per type and 50 names per pool, fresh randomized tables.
    suffix=dict(zip(KINDS,("na","ith","el","on","ar","ik","um","ia","os","un","et")))
    def domain(kind):
        return [a+b+suffix[kind] for a in ONSETS for b in CODAS]
    pools=[rng.sample(domain(kind),5) for kind in kinds]
    lines=[]
    chain=[rng.choice(pools[0])]
    for a,b,src,dst in zip(pools,pools[1:],kinds,kinds[1:]):
        rows=list(zip(a,rng.sample(b,len(b))))
        rng.shuffle(rows)
        chain.append(dict(rows)[chain[-1]])
        lines.append(f"{src} to {dst}: "+", ".join(f"{x} -> {y}" for x,y in rows))
    z=chain[0]
    for l in lines:
        z=dict(row.split(" -> ") for row in l.split(": ")[1].split(", "))[z]
    assert z==chain[-1]
    question="\n".join(lines)+f"\nWhich {kinds[-1]} corresponds to the name {chain[0]}?"
    r=item("fictional",f"{k}-{g}",question,rng.sample(pools[-1],5),z,k=k,seed=391411+10000*k+g,chain=chain,query_end=len(question))
    r["id"]=10*g+k-1
    return r

if __name__=="__main__":
    path=ROOT/"data/fictional1000.jsonl"
    path.write_text("".join(json.dumps(question(k,g))+"\n" for g in range(100) for k in range(1,11)))
