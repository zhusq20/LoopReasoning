"""SM120 single-sequence full-prefill adapter. Reuse RLT pass/bank packing with
Transformers' eager decoder layers. No incremental KV, mixed rows or generation."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from transformers.models.inkling2_loop import modeling_inkling2_loop as hf
from data import ROOT

sys.path.insert(0,str(ROOT.parent/"vllm-rlt"))
from vllm_rlt.models.inkling2mini import Inkling2Config, Inkling2ForCausalLM


class LayerContext(dict):
    """RLT reads the packed row count before dispatching decoder layers."""


class FullPrompt(Inkling2ForCausalLM):
    def __init__(self, path):
        torch.nn.Module.__init__(self)
        self.config = Inkling2Config.from_dict(json.loads((path/"config.json").read_text()))
        self.lm, info = AutoModelForImageTextToText.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation="eager", output_loading_info=True,
            **({"device_map": "cuda", "experts_implementation": "grouped_mm"}
               if path.name == "inkling-2-mini-base" else {}))
        for key in ("missing_keys","mismatched_keys","error_msgs"):
            if info.get(key):
                raise RuntimeError(f"Incomplete checkpoint loading: {key} {str(info[key])[:500]}")
        self.lm.to("cuda").eval()
        self.tm = self.lm.model.language_model
        self.prelude_blocks = self.config.core_start // self.config.block_layers + 1
        self.recurrent_kv_layers = range(self.config.core_start,self.config.core_end)
        self.coda_kv_layers = range(self.config.core_end,self.config.num_hidden_layers)

    def batch_type(self, cache, metadata, config):
        context=LayerContext(self.context)
        context.positions=metadata.positions
        return context

    def prefill(self, ids):
        emb = self.tm.embed_tokens(ids[None])
        pos = torch.arange(len(ids),device=ids.device)[None]
        kw = dict(config=self.tm.config,inputs_embeds=emb,attention_mask=None,cache=None,position_ids=pos)
        masks = [hf.create_causal_mask(**kw),hf.create_sliding_window_causal_mask(**kw)]
        conv = hf.create_recurrent_attention_mask(**kw)
        self.context = {t: dict(attention_mask=m,relative_distance=hf.get_relative_distance(emb,None,is_sliding=sl),
                                conv_mask=conv,position_ids=pos,cache=None)
                        for t,m,sl in zip(("full_attention","sliding_attention"),masks,(False,True))}
        pre = self._run_layers(emb[0,:,None,:],range(self.config.core_start),self.context)
        return torch.nn.functional.pad(pre.flatten(1),(0,self.config.hidden_size-pre.shape[1]*pre.shape[2]))

    def _run_layers(self, blocks, indices, batch, bank=None, has_message=None, *, final=False):
        h, past = blocks[None,:,-1],blocks[None,:,:-1]
        for i in indices:
            layer = self.tm.layers[i]
            kw = batch[layer.attention_type]
            msg = () if bank is None else (self.tm.message_input(bank[None,:,:-1],bank[None,:,-1],i-self.config.core_start),)
            out = layer(h,past,*msg,**kw)
            if layer.is_block_boundary:
                past = torch.cat((past,h.unsqueeze(-2)),dim=-2)
            h = out
        if final:
            return self.tm.norm(self.tm.final_input(past,h)[0])[0].to(torch.bfloat16)
        return torch.cat((past,h.unsqueeze(-2)),dim=-2)[0]


@torch.inference_mode()
def experiment(name="tml-d24-varloop-research",path=None):
    path = path or ROOT.parent.parent/"models"/name
    dest = ROOT/"results"/name
    dest.mkdir(exist_ok=True)
    tk = AutoTokenizer.from_pretrained(path)
    model = FullPrompt(path)
    fixed=not model.config.is_varloop
    grid = [1,2,3,5,10,16] if fixed else [1,2,3,5,10]
    sels = [json.loads(l) for l in (ROOT/"data/pilot.jsonl").read_text().splitlines()]
    # Interleave tasks for monitoring. Use the same seeded dataset as the other models.
    sels.sort(key=lambda r:(r["id"]%8,r["id"]))
    for r in sels:
        i = r["id"]
        if (dest/f"{i}.json").exists(): continue
        question = r["prompt"].removesuffix("\nAnswer:")+"\nReply with the letter only."
        prompt = tk.apply_chat_template([dict(role="user",content=question)],tokenize=False,reasoning_effort="none")+"<|message_model|><|content_text|>"
        enc = tk(prompt,add_special_tokens=False,return_offsets_mapping=True)
        ids = enc.input_ids
        qend = prompt.index(question)+r["query_end"]
        qpos = max(j for j,(a,b) in enumerate(enc.offset_mapping) if 0 < b <= qend)
        letters = []
        for j in range(len(r["options"])):
            ex = tk.encode(prompt+chr(65+j),add_special_tokens=False)
            assert ex[:-1] == ids
            letters.append(ex[-1])
        tokens = torch.tensor(ids,device="cuda")
        h = model.prefill(tokens)
        begin = model.prelude_blocks*model.config.width
        def message(h): return h[:,begin:-1]
        states = [message(h)[[qpos,-1]].float().cpu().half().numpy()] if r["task"]=="probe" else []
        steps,scores,checks = [],{},{}
        for d in range(1,max(grid)+1):
            meta = SimpleNamespace(positions=ids,graph_variant="first" if d==1 else "later")
            prev = message(h).float()
            h,_ = model.recurrent_prepared(h,meta,None)
            cur = message(h).float()
            delta = cur-prev
            steps.append([None,None,None] if d==1 else [float(delta.norm()/prev.norm()),float(delta[-1].norm()/prev[-1].norm()),float(torch.nn.functional.cosine_similarity(cur[-1:],prev[-1:])[0])])
            if d not in grid: continue
            state = model.coda_hidden_prepared(h,meta,None)
            logits = model.lm.logit_softcap(model.lm.lm_head(state[-1:]).float())[0]
            if i == sels[0]["id"]:
                model.tm.config.loop_num_passes=d
                ref=model.lm(input_ids=tokens[None],use_cache=False).logits[0,-1].float()
                checks[d]=float((ref-logits).abs().max())
                # HF applies the head to all rows. Check equal-shape native logits.
                full=model.lm.logit_softcap(model.lm.lm_head(state[None]).float())[0,-1]
                torch.testing.assert_close(ref,full,rtol=1e-5,atol=1e-5)
            if states: states.append(cur[[qpos,-1]].cpu().half().numpy())
            top=int(logits.argmax())
            scores[d]=dict(option_logits=logits[letters].tolist(),argmax=top,top_text=tk.decode([top]),gold_logp=float(logits[letters[r["gold"]]]-logits.logsumexp(0)))
        if checks:
            (dest/"manifest.json").write_text(json.dumps(dict(grid=grid,checkpoint=((path/"REVISION") if fixed else (path/".cache/huggingface/download/config.json.metadata")).read_text().splitlines()[0],fixed_pass=fixed,native_passes=3,official_same_shape_tolerance=1e-5,precision="HF BF16 dequantized eager, RLT packed message pass on full prompt",single_row_head_max_diff=checks),indent=2))
        if states: np.savez_compressed(dest/f"{i}.npz",states=np.stack(states))
        tmp=dest/f"{i}.tmp"
        tmp.write_text(json.dumps(dict(id=i,tokens=ids,letter_ids=letters,query_pos=qpos,scores=scores,steps=steps),allow_nan=False))
        tmp.replace(dest/f"{i}.json")
        print(i,flush=True)


if __name__=="__main__":
    import argparse
    from pathlib import Path
    parser=argparse.ArgumentParser()
    parser.add_argument("--name",default="tml-d24-varloop-research")
    parser.add_argument("--path",type=Path)
    args=parser.parse_args()
    experiment(args.name,args.path)
