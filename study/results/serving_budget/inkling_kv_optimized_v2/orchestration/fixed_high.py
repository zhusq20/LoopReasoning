import fcntl,json,os,subprocess,sys,threading,time
from pathlib import Path
root=Path('/ossfs/workspace/LoopReasoning')
out=root/'study/results/serving_budget/inkling_kv_optimized_v2'
directory=out/'inkling-2-mini/67GiB'
mutex=threading.Lock();finished=threading.Event();claimed=False;errors=[]
def read(p):return json.loads(p.read_text())
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
if all((directory/f'result-{a}.json').exists() and read(directory/f'result-{a}.json').get('status')=='measured' for a in ['full','spec','shared','joint']):
 print('Fixed 67 GiB already complete.');sys.exit(0)
def worker(gpu):
 global claimed
 try:
  while not finished.is_set():
   selected=False
   with open(f'/tmp/lr-formal/card-{gpu}.lock','a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    if finished.is_set():return
    used,uuid=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.used,uuid','--format=csv,noheader,nounits'],text=True).strip().split(', ')
    uuid=uuid.removeprefix('GPU-')
    if int(used)<=30:
     with mutex:
      previous=read(directory/'environment.json')['gpu'] if not claimed else None
      formal=any(read(p).get('feasible') for p in directory.glob('confirm-*.json')) if not claimed else False
      high_ready=all((out/'tml-d24-varloop-research/74GiB'/f'result-{a}.json').exists() for a in ['full','spec','shared','joint'])
      if not claimed and (gpu!=7 or high_ready) and (not formal or previous==uuid):
       claimed=True;selected=True
       if previous!=uuid:
        archive=out/'development'/f'abandoned_fixed67_{previous[:8]}_{int(time.time())}'
        directory.rename(archive);directory.mkdir()
        write(directory/'environment.json',dict(gpu=uuid,status='device reserved'))
        experiment=read(out/'experiment.json');record=experiment['device_exceptions'][0]
        record.setdefault('intermediate_planned_gpus',[]).append(previous)
        record['new_gpu']=uuid;record['reassigned_unix']=time.time()
        record.setdefault('archived_calibrations',[]).append(str(archive.relative_to(out)))
        record['reason']='The original device and subsequent candidates were occupied by other work. Before any formal confirmation, select an exclusive L20X and archive calibration from any earlier device. All four formal methods at 67 GiB use one physical GPU.'
        write(out/'experiment.json',experiment)
       print(time.time(),'start fixed 67 GiB on GPU',gpu,uuid,flush=True)
     if selected:
      env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu))
      with (out/'logs/inkling-2-mini-67.log').open('a') as log:
       rc=subprocess.call([sys.executable,'-u','study/bench_peak_serving.py','inkling-2-mini','/tmp/lr-supp/models/inkling-2-mini','67','--out',str(out)],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
      print(time.time(),'end fixed 67 GiB on GPU',gpu,rc,flush=True)
      with mutex:
       claimed=False
       if rc==0:finished.set()
       elif rc!=75:errors.append((gpu,rc));finished.set()
   if not finished.is_set():time.sleep(2)
 except BaseException as error:
  errors.append((gpu,repr(error)));finished.set()
for gpu in (0,1,2,3,7):
 threading.Thread(target=worker,args=(gpu,),daemon=True).start()
finished.wait()
if errors:raise RuntimeError(errors)
