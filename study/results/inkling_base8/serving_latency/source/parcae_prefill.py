"""Parcae's checkpoint modules with RLT Triton paged KV, single-prompt prefill only."""
import json
from types import SimpleNamespace
from unittest.mock import patch

import torch
from parcae_lm.models.parcae.config import ParcaeConfig
from parcae_lm.modules import mixer


class ParcaePrefill(torch.nn.Module):
    def __init__(self,path,dtype=torch.bfloat16):
        super().__init__()
        raw=json.loads((path/"config.json").read_text())
        kw={k:v for k,v in raw.items() if k!="_class_name"}
        cfg=ParcaeConfig(**{**kw,"skip_initialization":True})
        m=cfg.construct_model()
        weights=torch.load(path/"pytorch_model.bin",weights_only=True,map_location="cpu",mmap=True)
        m.load_state_dict(weights,strict=True)
        self.m=m.to("cuda",dtype).eval()
        self.cfg=cfg
        self.config=SimpleNamespace(num_hidden_layers=18,num_key_value_heads=10,head_dim=128,n_embd=1280,bos_token_id=0,to_dict=lambda:raw)
        self.recurrent_kv_layers=tuple(range(6,12))
        self.checkpoint="86c1403b16941e746ecbfbcc35885f51d060892e"

    def blocks(self,h,modules,first,meta,cache):
        for j,layer in enumerate(modules,first):
            def attend(q,k,v,*,causal,window_size):
                assert causal and window_size==(-1,-1) and q.shape[0]==1
                cache._write_prepared(j,meta,k[0],v[0])
                return cache._attend_prepared(j,meta,q[0])[None]
            ve=self.m.value_embeds[str(j)](self.ids) if str(j) in self.m.value_embeds else None
            with patch.object(mixer.flash_attn,"flash_attn_func",attend):
                h=layer(h,self.freqs,None,ve=ve)
        return h

    def prelude_prepared(self,tokens,meta,cache):
        self.ids=tokens[None]
        self.freqs=self.m.freqs_cis.index_select(1,meta.position_ids.long())
        tr=self.m.transformer
        e=self.blocks(tr.wte(self.ids)*self.m.emb_scale,tr.prelude,0,meta,cache)
        e=tr.ln_prelude(e)
        return torch.cat((self.m.initialize_state(e),e),dim=-1)[0]

    def recurrent_prepared(self,h,meta,cache,*,compute_gate=False):
        s,e=h[None].chunk(2,dim=-1)
        tr=self.m.transformer
        s=self.blocks(tr.adapter(s,e),tr.core_block,6,meta,cache)
        return torch.cat((s,e),dim=-1)[0],None

    def coda_prepared(self,h,meta,cache):
        tr=self.m.transformer
        s=self.blocks(tr.C(h[None,:,:1280]),tr.coda,12,meta,cache)
        return self.m.lm_head(tr.ln_f(s))[0].float()*self.cfg.init.logit_scale
