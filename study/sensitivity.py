"""Matched order/prefill diagnostics and fixed-table-budget lookup."""
import json
import random
from data import ROOT,item
from original_style import question


def build(confirm=False):
    rows=[]
    for g in range(0 if confirm else 100):
        for k in range(1,11):
            src=question(k,g)
            lines=src["prompt"].splitlines()
            rev="\n".join(lines[:k][::-1]+lines[k:])
            rows.append(dict(src,prompt=rev,arm="reverse",original_id=src["id"]))
            if g<30:
                rows.append(dict(src,arm="prefill",original_id=src["id"],answer_lead="The answer is"))
    for g in (range(50,250) if confirm else range(50)):
        # All six questions share exactly the same six tables, options and row order.
        base=question(6,10000+g)
        tables=base["prompt"].splitlines()[:6]
        maps=[dict(s.split(" -> ") for s in l.split(": ")[1].split(", ")) for l in tables]
        dest=tables[-1].split(":")[0].split(" to ")[1]
        for k in range(1,7):
            start=random.Random(633111+100*g+k).choice(sorted(maps[-k]))
            chain=[start]
            for m in maps[-k:]:chain.append(m[chain[-1]])
            q="\n".join(tables)+f"\nWhich {dest} corresponds to {start}?"
            rows.append(item("fixed_budget",f"budget{g}",q,base["options"],chain[-1],chain=chain,k=k,arm="budget",query_end=len(q)))
    file="fixed_budget_confirm" if confirm else "sensitivity"
    with (ROOT/"data"/(file+".jsonl")).open("w") as f:
        for i,r in enumerate(rows):
            r["id"]=i
            f.write(json.dumps(r)+"\n")


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--confirm",action="store_true")
    build(p.parse_args().confirm)
