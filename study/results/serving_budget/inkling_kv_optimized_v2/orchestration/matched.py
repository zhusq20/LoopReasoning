import fcntl,os,subprocess,sys,threading,time
from pathlib import Path
root=Path('/ossfs/workspace/LoopReasoning');out=root/'study/results/serving_budget/inkling_kv_optimized_v2'
errors=[]
def run(model,budget,gpu):
 directory=out/model/f'{budget}GiB';dest=out/'matched_original'
 if (dest/model/f'{budget}GiB'/'profile-summary.json').exists():
  print(model,'already complete',flush=True);return
 attempts=0
 while attempts<5:
  ready=False
  with open(f'/tmp/lr-formal/card-{gpu}.lock','a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   ready=all((directory/f'result-{a}.json').exists() for a in ['full','spec','shared','joint'])
   if ready:
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu))
    with (out/'logs'/f'matched-{model}.log').open('a') as log:
     rc=subprocess.call([sys.executable,'-u','study/bench_peak_serving.py',model,f'/tmp/lr-supp/models/{model}',str(budget),'--profile','--out',str(dest)],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
  if not ready:
   time.sleep(1);continue
  attempts+=1
  print(model,rc,flush=True)
  if rc==0:return
  if rc!=75:break
  time.sleep(5)
 errors.append((model,rc))
threads=[threading.Thread(target=run,args=args) for args in [('inkling-2-mini',59,5),('tml-d24-varloop-research',61,4)]]
for thread in threads:thread.start()
for thread in threads:thread.join()
if errors:raise RuntimeError(errors)
