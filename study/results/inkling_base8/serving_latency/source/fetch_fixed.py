"""Fetch the pinned fixed-pass reference checkpoint with size and SHA256 checks."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import sys
import time

import requests

REV="c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
REPO="thinkingmachines/Inkling-2-Mini"
BASE=f"https://huggingface.co/{REPO}/resolve/{REV}"
SHARD="model-00001-of-00001.safetensors"


def fetch(folder):
    folder.mkdir(parents=True,exist_ok=True)
    ls=requests.get(f"https://huggingface.co/api/models/{REPO}/tree/{REV}?expand=true",timeout=30)
    ls.raise_for_status()
    shard=next(r for r in ls.json() if r["path"]==SHARD)
    for name in ["config.json","model.safetensors.index.json","tokenizer.json","tokenizer_config.json","special_tokens_map.json","chat_template.jinja","processor_config.json","generation_config.json","hf_quant_config.json"]:
        r=requests.get(f"{BASE}/{name}",timeout=90)
        r.raise_for_status()
        (folder/name).write_bytes(r.content)
    final=folder/SHARD
    part=folder/(SHARD+".part")
    if final.exists():
        with final.open("rb") as existing:
            if hashlib.file_digest(existing,"sha256").hexdigest()==shard["lfs"]["oid"]:
                (folder/"REVISION").write_text(REV+"\n")
                return
    size=shard["size"]
    block=32<<20
    with part.open("wb") as out:
        out.truncate(size)
        def chunk(start):
            end=min(start+block,size)-1
            for attempt in range(4):
                try:
                    # Separate resolver URLs prevent CDN caches from reusing the wrong Range.
                    with requests.get(f"{BASE}/{SHARD}?part={start}",headers={"Range":f"bytes={start}-{end}"},stream=True,timeout=90) as res:
                        res.raise_for_status()
                        if res.headers.get("Content-Range")!=f"bytes {start}-{end}/{size}":raise ValueError(res.headers.get("Content-Range"))
                        offset=start
                        for buf in res.iter_content(1<<20):
                            assert os.pwrite(out.fileno(),buf,offset)==len(buf)
                            offset+=len(buf)
                        if offset!=end+1:raise IOError("short range")
                        return
                except (requests.RequestException,ValueError,IOError):
                    if attempt==3:raise
                    time.sleep(1+attempt)
        with ThreadPoolExecutor(6) as pool:
            for i,_ in enumerate(pool.map(chunk,range(0,size,block))):
                if i%32==0:print(i*block,size,flush=True)
    with part.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==shard["lfs"]["oid"]
    part.replace(final)
    (folder/"REVISION").write_text(REV+"\n")


if __name__=="__main__":fetch(Path(sys.argv[1]))
