"""Second natural benchmark, an independent random validation subset."""
import json
import random
import pyarrow.parquet as pq
from data import ROOT, SEED, item

if __name__=="__main__":
    rows=pq.read_table(ROOT/"data/csqa_validation.parquet").to_pylist()
    sample=random.Random(SEED).sample(rows,128)
    with (ROOT/"data/csqa.jsonl").open("w") as f:
        for i,r in enumerate(sample):
            opts=r["choices"]["text"]
            rr=item("csqa",r["id"],r["question"],opts,opts[r["choices"]["label"].index(r["answerKey"])],k=0,id=i,query_end=len(r["question"]))
            f.write(json.dumps(rr)+"\n")
    train=pq.read_table(ROOT/"data/csqa_train.parquet").to_pylist()
    demos=[]
    for r in random.Random(17119).sample(train,5):
        opts=r["choices"]["text"]
        rr=item("demo",r["id"],r["question"],opts,opts[r["choices"]["label"].index(r["answerKey"])])
        demos.append(rr["prompt"]+" "+chr(65+rr["gold"]))
    prefix="\n\n".join(demos)+"\n\n"
    with (ROOT/"data/csqa5.jsonl").open("w") as f:
        for line in (ROOT/"data/csqa.jsonl").read_text().splitlines():
            rr=json.loads(line)
            rr["prompt"]=prefix+rr["prompt"]
            rr["query_end"]+=len(prefix)
            f.write(json.dumps(rr)+"\n")
