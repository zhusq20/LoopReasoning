"""Record source revisions and checksums without rereading large checkpoint shards."""
from pathlib import Path
import hashlib
import importlib.metadata as metadata
import json
import subprocess
from data import ROOT


def checksum(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


if __name__=="__main__":
    models={}
    for n in ("ouro-1.4b","ouro-2.6b","huginn-0125","tml-d24-varloop-research"):
        directory=ROOT.parent.parent/"models"/n
        meta=directory/".cache/huggingface/download"
        models[n]={p.name.removesuffix(".metadata"):p.read_text().splitlines()[:2] for p in meta.glob("*.metadata") if p.name.endswith(("safetensors.metadata","config.json.metadata","tokenizer.json.metadata"))}
    fixed=Path("/dev/shm/siqizhu4-loopstudy/inkling-2-mini")
    if (fixed/"REVISION").exists():models["inkling-2-mini"]={"revision":(fixed/"REVISION").read_text().strip()}
    chain_source=ROOT.parent.parent/"LoopKnowledge/data/mquake/MQuAKE-CF-3k-v2.json"
    provenance=dict(models=models,mquake_source={"url":"https://github.com/princeton-nlp/MQuAKE","file":chain_source.name,"sha256":checksum(chain_source)},parcae_weights="SandyResearch/parcae-770m@86c1403b16941e746ecbfbcc35885f51d060892e",
                    parcae_tokenizer="SandyResearch/parcae-tokenizer@6247b5d0592876b73660f34c2dd16c9db9e9045c",
                    parcae_source="sandyresearch/parcae@4b86c2a34f6e8ca40d2f5e0bd3fc7925bf3db062",
                    data_sha256={p.name:checksum(p) for p in (ROOT/"data").iterdir() if p.is_file()},
                    local_runtime={k:metadata.version(k) for k in ["torch","triton","numpy","matplotlib","tokenizers","pyarrow","scipy"]},
                    inkling_transformers="5.24.1",rlt_commit=subprocess.check_output(["git","-C",str(ROOT.parent/"vllm-rlt"),"rev-parse","HEAD"],text=True).strip())
    (ROOT/"results/provenance.json").write_text(json.dumps(provenance,indent=2))
