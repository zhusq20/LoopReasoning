"""Common-knowledge support and batch-path checks for the cross-checkpoint analysis."""
import csv
import numpy as np
from analyze import dump
from depth_association import MODELS,REF,OUT,ROOT,lines,predictions,rho


def main():
    OUT.mkdir(exist_ok=True)
    chains=lines(ROOT/"data/natural_chains.jsonl")
    truth=np.array([r["gold"] for r in chains])
    cells=[];models=[]
    for m,ref in zip(MODELS,REF):
        raw=predictions(m,"chain",chains,[ref])[ref]
        v=(raw==truth).reshape(256,4)
        models.append(v)
        known=v[:,:2].sum(1)
        for k in range(3):
            ix=known==k
            cells.append(dict(model=m,subset=f"{k}_facts_correct",n=ix.sum(),composed_accuracy=v[ix,2].mean() if ix.any() else None))
    both=np.stack([v[:,:2].all(1) for v in models]).all(0)
    for m,v in zip(MODELS,models):
        cells.append(dict(model=m,subset="both_correct_all_six",n=both.sum(),composed_accuracy=v[both,2].mean() if both.any() else None))
    dump(OUT/"knowledge_support.csv",cells)
    arc=lines(ROOT/"data/pilot.jsonl")[:128];csqa=lines(ROOT/"data/csqa.jsonl")
    gold=np.array([r["gold"] for r in arc+csqa])
    dest=ROOT/"results/inkling-2-mini/depth_association"
    def get(file):
        rows=sorted(lines(dest/file),key=lambda r:r["id"])
        return np.array([[np.argmax(r["scores"][str(d)]["option_logits"]) for r in rows] for d in (3,6)])
    # The regular_check dataset follows input-file order; CSQA source IDs need not be sorted.
    one=get("regular_check.jsonl")
    datasets=[predictions(MODELS[-1],t,data,[3,6]) for t,data in (("arc",arc),("csqa",csqa))]
    batched=np.hstack([np.stack([r[3],r[6]]) for r in datasets])
    assert one.shape==batched.shape==(2,256)
    rows=[]
    for mode,pred in [("batch12",batched),("batch1",one)]:
        for task,sl in (("regular",slice(None)),("arc",slice(128)),("csqa",slice(128,None))):
            a,b=pred[:,sl]==gold[sl]
            rows.append(dict(mode=mode,task=task,n=len(a),ref_acc=a.mean(),double_acc=b.mean(),delta=b.mean()-a.mean(),prediction_disagreements_ref=(one[0,sl]!=batched[0,sl]).sum(),prediction_disagreements_double=(one[1,sl]!=batched[1,sl]).sum()))
    dump(OUT/"fixed_precision.csv",rows)
    with (OUT/"model_metrics.csv").open() as f:metrics=list(csv.DictReader(f))
    check=[]
    for mode in ("batch12","batch1"):
        gain=np.array([float(r["regular_gain"]) for r in metrics])
        gain[-1]=next(r["delta"] for r in rows if r["mode"]==mode and r["task"]=="regular")
        check.append(dict(mode=mode,fixed_delta=gain[-1],**{k:rho([float(r[k]) for r in metrics],gain) for k in ("early","t05")}))
    dump(OUT/"fixed_precision_correlations.csv",check)


if __name__=="__main__":main()
