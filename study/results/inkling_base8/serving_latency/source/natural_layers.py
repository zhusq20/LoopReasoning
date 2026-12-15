"""Relative displacement between consecutive visits to each physical layer of the recurrent core."""
from functools import partial
import numpy as np
import torch


class LayerMovement:
    def __init__(self,name,model,rows,indices):
        if name.startswith("ouro"):
            layers=model.model.layers
        elif name.startswith("huginn"):
            layers=model.transformer.core_block
        elif name.startswith("parcae"):
            layers=model.m.transformer.core_block
        elif name.startswith("dory"):
            cfg=model.model.config
            layers=model.model.layers[cfg.n_input_layers:cfg.n_input_layers+cfg.n_recurrent_layers]
        else:
            layers=model.tm.layers[model.config.core_start:model.config.core_end]
        if name.startswith(("inkling","tml","dory")):
            n=max(len(r["ids"]) for r in rows)
            valid=[j*n+k for j,r in enumerate(rows) for k in range(len(r["ids"]))]
            indices=torch.tensor(valid,device="cuda")[indices]
        self.indices=indices
        self.layers=layers
        self.previous=[None]*len(layers)
        self.values=[[] for _ in layers]
        self.hooks=[]

    def observe(self,i,module,args,output):
        h=output.reshape(-1,output.shape[-1])[self.indices]
        prev=self.previous[i]
        if prev is not None:
            delta=(h.float()-prev.float()).norm(dim=-1)/prev.float().norm(dim=-1).clamp_min(1e-12)
            self.values[i].append(delta)
        self.previous[i]=h

    def __enter__(self):
        self.hooks=[layer.register_forward_hook(partial(self.observe,i)) for i,layer in enumerate(self.layers)]
        return self

    def __exit__(self,*args):
        for hook in self.hooks:
            hook.remove()
        self.previous.clear()

    def save(self,path):
        assert all(len(x)==31 for x in self.values)
        array=torch.stack([torch.stack(x,dim=1) for x in self.values],dim=-1).cpu().numpy()
        assert np.isfinite(array).all()
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(f,step=array)
        path.with_suffix(".tmp").replace(path)
