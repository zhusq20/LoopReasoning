"""Separate visible numeric conclusions from Dory's generated thinking after the common 128-token window."""
import argparse
import json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from natural_roles import number_value
from score_natural_profile import DEST, write, change

def run(root,tk):
    source=root/"dory_endings"
    rows=[];parts=[]
    for d in sorted(source.glob("batch_*")):
        rows.extend(json.loads(s) for s in (d/"responses.jsonl").read_text().splitlines())
        with np.load(d/"extra.npz") as f:
            parts.append(dict(f))
    assert len(rows)==48 and len(parts)==12
    a={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    flip,sharp=change(a)
    profile=[]
    for stage in ["all","response","thinking"]:
        for role in ["all"]+sorted(set(a["role"])):
            ix=np.ones(len(a["qid"]),bool)
            if stage!="all":ix &= a["stage"]==stage
            if role!="all":ix &= a["role"]==role
            if ix.any():
                profile.append(dict(stage=stage,role=role,questions=len(np.unique(a["qid"][ix])),positions=ix.sum(),
                          step_median=np.median(a["step"][ix]),change_rate=flip[ix].mean(),
                          sharpen_1pp=(sharp[ix]&(np.diff(a["top_p"][ix])>=.01)).mean(),
                          replay_top_agreement=(a["top"][ix,-1]==a["actual_top"][ix]).mean()))
    endings=[]
    for r in rows:
        text=r["text"]
        visible=text.split("</think>")[-1] if "</think>" in text else ""
        for t in r["stop_ids"]:
            visible=visible.replace(tk.decode([t],skip_special_tokens=False),"")
        ix=np.where((a["qid"]==r["id"])&(a["stage"]=="response")&(a["number"]!=""))[0]
        last=ix[-1] if len(ix) else None
        val="" if last is None else a["number"][last]
        rec=dict(id=r["id"],stopped=r["stopped"],output_tokens=len(r["pieces"]),reference=r["final"],
                 visible_text=visible.strip(),last_visible_number_after_128=val,
                 matches_reference=(number_value(val)==number_value(r["final"])) if val else None,
                 position=(int(a["pos"][last]) if val else None),step=(float(a["step"][last,0]) if val else None),
                 top_changed=(bool(flip[last,0]) if val else None),
                 correct_piece_sharpen_1pp=(bool(sharp[last,0] and a["top"][last,1]==a["emitted"][last] and a["top_p"][last,1]-a["top_p"][last,0]>=.01) if val else None),
                 top1=(tk.decode([int(a["top"][last,0])],skip_special_tokens=False) if val else None),
                 top2=(tk.decode([int(a["top"][last,1])],skip_special_tokens=False) if val else None),
                 emitted_piece=(tk.decode([int(a["emitted"][last])],skip_special_tokens=False) if val else None))
        endings.append(rec)
    write(source/"by_role.csv",profile)
    write(source/"visible_endings.csv",endings)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,default=DEST)
    ap.add_argument("--weights",type=Path,required=True)
    a=ap.parse_args()
    run(a.root,Tokenizer.from_file(str(a.weights/"tokenizer.json")))
