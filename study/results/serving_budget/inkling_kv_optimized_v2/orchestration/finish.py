import json,subprocess,sys,time
from pathlib import Path
root=Path('/ossfs/workspace/LoopReasoning')
out=root/'study/results/serving_budget/inkling_kv_optimized_v2'
models=['inkling-2-mini','tml-d24-varloop-research'];arms=['full','spec','shared','joint']
jobs=[];profiles=[]
for model in models:
 budgets=json.loads((out/model/'budgets.json').read_text())['budgets_gib']
 jobs += [out/model/f'{b}GiB' for b in budgets]
 profiles += [out/'matched_original'/model/f'{budgets[1]}GiB'/'profile-summary.json']
while True:
 results=[];selections=[]
 for directory in jobs:
  for arm in arms:
   p=directory/f'result-{arm}.json'
   if p.exists():
    row=json.loads(p.read_text())
    if row.get('status')=='measured':results.append(str(p.relative_to(out)))
   if (directory/f'selection-{arm}.json').exists():selections.append(str((directory/f'selection-{arm}.json').relative_to(out)))
 status=dict(updated_unix=time.time(),selected_methods=len(selections),measured_methods=len(results),total_methods=24,
   matched_profiles=sum(p.exists() for p in profiles),results=results)
 (out/'progress.tmp').write_text(json.dumps(status,indent=2)+'\n');(out/'progress.tmp').replace(out/'progress.json')
 print(status['updated_unix'],len(selections),len(results),status['matched_profiles'],flush=True)
 if len(results)==24 and all(p.exists() for p in profiles):break
 time.sleep(45)
subprocess.check_call([sys.executable,'study/score_inkling_buffer_optimization.py'],cwd=root)
print('Report and audit complete.',flush=True)
