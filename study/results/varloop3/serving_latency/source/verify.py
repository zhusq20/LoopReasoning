"""Check that all reported cohorts and model/depth pairs have their expected records."""
import csv
import json
import re
from pathlib import Path
from data import ROOT
from combine import MODELS


def lines(p):
    return list(map(json.loads,p.read_text().splitlines()))


def main():
    result={}
    select=lambda x:len(set(x))==len(x)
    data=lines(ROOT/"data/pilot.jsonl")
    assert [r["id"] for r in data]==list(range(440))
    for model in MODELS:
        dest=ROOT/"results"/model
        grid=json.loads((dest/"manifest.json").read_text())["grid"]
        snapshots=[json.loads((dest/f"{i}.json").read_text()) for i in range(440)]
        assert all(r["id"]==i and list(map(int,r["scores"]))==grid for i,r in enumerate(snapshots))
        assert len(list(dest.glob("*.npz")))==192
        traces=list(dest.glob("stress_*.json"))
        assert len(traces)==14 and all(len(json.loads(p.read_text())["metrics"])==128 for p in traces)
        cohorts={}
        for file,count in [("fictional",1000),("csqa",128),("csqa5",128),("natural_chains",1024),("sensitivity",1600),("fixed_budget_confirm",1200)]:
            path=dest/(file+".jsonl")
            if not path.exists():continue
            rows=lines(path)
            assert len(rows)==count and select([r["id"] for r in rows]) and all(list(map(int,r["scores"]))==grid for r in rows)
            cohorts[file]=count
        result[model]=dict(pilot=len(snapshots),stress=len(traces),depths=grid,behavior=cohorts)
    var=ROOT/"results/tml-d24-varloop-research"
    greedy=[r for p in var.glob("fictional_greedy_*_of_3.jsonl") for r in lines(p)]
    assert len(greedy)==5000 and select([(r["id"],r["depth"]) for r in greedy])
    bank=var/"probe_bank"
    assert len(list(bank.glob("group_*.npz")))==375
    targeted=json.loads((bank/"patch200.json").read_text())["pairs"]
    edits=json.loads((bank/"map_edit.json").read_text())
    assert len(targeted)==len(edits)==200 and [r["ix"] for r in targeted]==[r["ix"] for r in edits]
    assert select([r["ix"]//2 for r in targeted])
    budget=lines(ROOT/"data/fixed_budget_confirm.jsonl")
    pilot_budget=[r for r in lines(ROOT/"data/sensitivity.jsonl") if r["arm"]=="budget"]
    assert {r["group"] for r in budget}.isdisjoint(r["group"] for r in pilot_budget)
    table_text=lambda r:r["prompt"].split("\nWhich ")[0]
    assert set(map(table_text,budget)).isdisjoint(map(table_text,pilot_budget))
    assert len(set(map(table_text,budget)))==200
    long=list(csv.DictReader((ROOT/"results/long_horizon.csv").open()))
    assert len(long)==18
    report=(ROOT/"RESULTS_zh.md").read_text()
    for target in re.findall(r"\]\(([^)]+)\)",report):
        if not target.startswith("https://"):assert (ROOT/target).is_file(),target
    assert not re.search(r"(?m)^(CONFIRM|DYNAMICS|MAPEDIT|FIXEDROW|MOTION_CROSS|GREEDY)$",report)
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
