import json,os,signal,threading,time
from pathlib import Path
from serving_peak_protocol import ARMS,read,write
out=Path('/ossfs/workspace/LoopReasoning/study/results/serving_budget/model_budgets')
jobs=[(356595,'inkling-2-mini',59),(359439,'tml-d24-varloop-research',61),(383602,'huginn-0125',23),(400463,'ouro-1.4b',22)]
def worker(pid,model,budget):
 d=out/model/f'{budget}GiB'
 while Path(f'/proc/{pid}/cmdline').exists():
  if len(list(d.glob('result-*.json')))==4:return
  ready=True;selected={};runs={}
  for arm in ARMS:
   path=d/f'selection-{arm}.json'
   if not path.exists():ready=False;break
   choice=read(path)
   if choice['status']!='selected':ready=False;break
   path=d/f"confirm-{arm}-{choice['batch']}-0.json"
   if not path.exists():ready=False;break
   run=read(path)
   if not run['feasible']:ready=False;break
   selected[arm]=choice;runs[arm]=run
  if ready:
   args=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
   assert b'study/bench_peak_serving.py' in args and model.encode() in args
   os.kill(pid,signal.SIGTERM)
   while Path(f'/proc/{pid}/stat').exists():
    if Path(f'/proc/{pid}/stat').read_text().split()[2]=='Z':break
    time.sleep(.2)
   for arm in ARMS:
    r=runs[arm];speed=r['tokens']/r['seconds']
    write(d/f'result-{arm}.json',dict(selected[arm],status='measured',output_tokens_s=speed,min_tokens_s=speed,max_tokens_s=speed,confirmation_repeats=1,completion_mode='Stopped at completed first-evaluation boundary after user reduced repeats.'))
   print('completed first evaluation',model,budget,pid,flush=True)
   return
  time.sleep(1)
threads=[threading.Thread(target=worker,args=j) for j in jobs]
for t in threads:t.start()
for t in threads:t.join()
