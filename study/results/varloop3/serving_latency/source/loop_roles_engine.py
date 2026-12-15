"""Run one of eight frozen looped LMs to K loops and read each loop at chosen positions.

Every position runs the same number of loops, so the readout after loop k equals the output of a
k-loop run. Position p of a sequence means the distribution of token p+1. Steering adds a vector to
the loop state of one position right after a chosen loop; later loops and the exit see the edit.
"""
import math
import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import torch

from data import ROOT
from paper_depths import BASE, VAR_LOOPS

MODELS = ROOT.parent.parent/"models"
PATHS = {"parcae-770m": Path("/tmp/lk_parcae"),
         "inkling-2-mini": Path("/dev/shm/siqizhu4-loopstudy/inkling-2-mini")}
DEPTHS = {BASE: (3, 12), "ouro-1.4b": (4, 16), "ouro-2.6b": (4, 16), "huginn-0125": (32, 128),
          "parcae-770m": (8, 32), "dory1.0-4b-bf16": (2, 8),
          "tml-d24-varloop-research": (VAR_LOOPS, 20), "inkling-2-mini": (3, 12)}
INIT_ROWS = 1024


def path_of(name):
    if name == BASE:
        return Path(os.environ.get("INKLING_BASE_PATH", MODELS / BASE))
    return PATHS.get(name, MODELS/name)


class Engine:
    def __init__(self, name, weights=None, *, loaded=None):
        from token_positions import load
        self.name = name
        self.R, self.K = DEPTHS[name]
        if loaded is None:
            loaded = load(name, weights if weights is not None else path_of(name))
        self.model, self.tk = loaded
        self.backend = getattr(self.tk, "backend_tokenizer", self.tk)
        self.family = ("ink" if name.startswith(("tml", "inkling")) else
                       "dory" if name.startswith("dory") else "rlt")
        self.seeded = name.startswith(("huginn", "parcae"))
        self.bos = self.seeded
        self.pad = getattr(self.tk, "eos_token_id", None)
        self._inits = {}
        size = self.backend.get_vocab_size()
        texts = [self.backend.decode([i]) for i in range(size)]
        self.texts = texts
        self.digit_start = torch.tensor([t[:1].isdigit() for t in texts], device="cuda")
        self.first_digit = torch.tensor([t.lstrip()[:1].isdigit() for t in texts], device="cuda")

    # ---------- public API ----------
    def run(self, seqs, K, read, seeds=None, steer=None, state_at=None):
        """Yield (logits per sequence [len(read[i]), V] float32, state [B, d]) for k=1..K.

        steer: {k: [(i, position, vector)]}, applied after loop k.
        state_at: position per sequence whose loop state is returned (default: last position).
        """
        steer = steer or {}
        state_at = state_at or [len(s)-1 for s in seqs]
        state_at = [(i, p) for i, x in enumerate(state_at) for p in (x if isinstance(x, (list, tuple)) else [x])]
        if self.family == "rlt":
            yield from self._rlt(seqs, K, read, seeds, steer, state_at)
        elif self.family == "ink":
            yield from self._ink(seqs, K, read, steer, state_at)
        else:
            yield from self._dory(seqs, K, read, steer, state_at)

    def exit_grad(self, seq, k, seed, tok_a, tok_b, position=None):
        """Gradient of log p(tok_b) - log p(tok_a) at the exit after loop k w.r.t. that loop's state."""
        position = len(seq)-1 if position is None else position
        with torch.inference_mode(False), torch.no_grad():
            if self.family == "rlt":
                return self._rlt_grad(seq, k, seed, tok_a, tok_b, position)
            if self.family == "ink":
                return self._ink_grad(seq, k, tok_a, tok_b, position)
            return self._dory_grad(seq, k, tok_a, tok_b, position)

    # ---------- shared helpers ----------
    def _init(self, seed, n, d, device):
        """Seeded initial recurrent state for one sequence, identical for every prefix length."""
        if seed not in self._inits:
            g = torch.Generator().manual_seed(int(seed))
            if self.name.startswith("huginn"):
                std = self.model.config.initializer_range
                x = torch.empty(INIT_ROWS, d)
                torch.nn.init.trunc_normal_(x, std=std, a=-3*std, b=3*std, generator=g)
                x = x * math.sqrt(self.model.config.n_embd)
            else:
                cfg = self.model.cfg
                assert cfg.state_init == "like-init", cfg.state_init
                std = cfg.init.get_std("embedding")
                x = torch.empty(INIT_ROWS, d)
                torch.nn.init.trunc_normal_(x, std=std, a=-3*std, b=3*std, generator=g)
                if self.model.m.emb_scale != 1:
                    x = x * self.model.m.emb_scale
            self._inits[seed] = x.to(torch.bfloat16)
        assert n <= INIT_ROWS
        return self._inits[seed][:n].to(device)

    # ---------- RLT family: Ouro, Huginn, Parcae ----------
    def _rlt_setup(self, seqs, seeds, backend="triton"):
        from run import KVCacheManager
        m = self.model
        cfg = m.config
        ids = [([cfg.bos_token_id] if self.bos else [])+list(s) for s in seqs]
        lens = [len(x) for x in ids]
        cache = KVCacheManager(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim,
                               sum(math.ceil(n/16) for n in lens)+1, 16, 1, device="cuda",
                               dtype=torch.bfloat16, backend=backend,
                               recurrent_layers=getattr(m, "recurrent_kv_layers", None))
        req, positions = [], []
        for i, n in enumerate(lens):
            assert cache.allocate(str(i), n)
            req.extend([str(i)]*n)
            positions.extend(range(n))
        tokens = torch.tensor([t for x in ids for t in x], device="cuda")
        meta = cache._prepare_batch(req, [0]*len(req), positions)
        offsets = [0]
        for n in lens[:-1]:
            offsets.append(offsets[-1]+n)
        if self.seeded:
            h = m.prelude_prepared(tokens, meta, cache)
            d = cfg.n_embd
            h[:, :d] = torch.cat([self._init(s, n, d, h.device) for s, n in zip(seeds, lens)])
        else:
            h = m.prelude(tokens)
            d = h.shape[1]
        return cache, meta, h, d, offsets, lens

    def _rlt_exit(self, h, meta, cache, rows):
        if self.seeded:
            return self.model.coda_prepared(h, meta, cache)[rows].float()
        return self.model.coda(h[rows]).float()

    def _rlt(self, seqs, K, read, seeds, steer, state_at):
        cache, meta, h, d, offsets, lens = self._rlt_setup(seqs, seeds)
        b = int(self.bos)
        rows = torch.tensor([offsets[i]+b+p for i, r in enumerate(read) for p in r], device="cuda")
        ends = torch.tensor([offsets[i]+b+p for i, p in state_at], device="cuda")
        sizes = [len(r) for r in read]
        for k in range(1, K+1):
            h, _ = self.model.recurrent_prepared(h, meta, cache, compute_gate=False)
            for i, p, vec, *mode in steer.get(k, ()):
                if mode and mode[0] == "set":
                    h[offsets[i]+b+p, :d] = vec.to(h.dtype)
                else:
                    h[offsets[i]+b+p, :d] += vec.to(h.dtype)
            z = self._rlt_exit(h, meta, cache, rows)
            yield list(z.split(sizes)), h[ends, :d].float()

    def _rlt_grad(self, seq, k, seed, tok_a, tok_b, position):
        backend = "torch" if self.seeded else "triton"
        cache, meta, h, d, offsets, lens = self._rlt_setup([seq], [seed], backend)
        row = int(self.bos)+position
        for _ in range(k):
            h, _ = self.model.recurrent_prepared(h, meta, cache, compute_gate=False)
        delta = torch.zeros(d, device=h.device, dtype=torch.float32, requires_grad=True)
        with torch.enable_grad():
            x = h.clone()
            x[row, :d] = x[row, :d]+delta.to(x.dtype)
            z = self._rlt_exit(x, meta, cache, torch.tensor([row], device="cuda"))[0]
            (z[tok_b]-z[tok_a]).backward()
        return delta.grad.detach().clone(), h[row, :d].float()

    # ---------- Inkling family ----------
    def _ink_setup(self, seqs):
        m = self.model
        n = max(len(s) for s in seqs)
        ids = torch.tensor([list(s)+[self.pad]*(n-len(s)) for s in seqs], device="cuda")
        h = m.prefill(ids)
        begin = m.prelude_blocks*m.config.width
        return ids, n, h, begin

    def _ink_exit(self, h, meta, rows):
        hidden = self.model.coda_hidden_prepared(h, meta, None)
        return self.model.lm.logit_softcap(self.model.lm.lm_head(hidden[rows]).float())

    def _ink(self, seqs, K, read, steer, state_at):
        ids, n, h, begin = self._ink_setup(seqs)
        rows = torch.tensor([i*n+p for i, r in enumerate(read) for p in r], device="cuda")
        ends = torch.tensor([i*n+p for i, p in state_at], device="cuda")
        sizes = [len(r) for r in read]
        for k in range(1, K+1):
            meta = SimpleNamespace(positions=range(ids.numel()), graph_variant="first" if k == 1 else "later")
            h, _ = self.model.recurrent_prepared(h, meta, None)
            for i, p, vec, *mode in steer.get(k, ()):
                if mode and mode[0] == "set":
                    h[i*n+p, begin:-1] = vec.to(h.dtype)
                else:
                    h[i*n+p, begin:-1] += vec.to(h.dtype)
            z = self._ink_exit(h, meta, rows)
            yield list(z.split(sizes)), h[ends, begin:-1].float()

    def _ink_grad(self, seq, k, tok_a, tok_b, position):
        ids, n, h, begin = self._ink_setup([seq])
        for j in range(1, k+1):
            meta = SimpleNamespace(positions=range(ids.numel()), graph_variant="first" if j == 1 else "later")
            h, _ = self.model.recurrent_prepared(h, meta, None)
        d = h.shape[1]-1-begin
        delta = torch.zeros(d, device=h.device, dtype=torch.float32, requires_grad=True)
        with torch.enable_grad():
            x = h.clone()
            x[position, begin:-1] = x[position, begin:-1]+delta.to(x.dtype)
            z = self._ink_exit(x, meta, torch.tensor([position], device="cuda"))[0]
            (z[tok_b]-z[tok_a]).backward()
        return delta.grad.detach().clone(), h[position, begin:-1].float()

    def verify_ink(self, seqs, k):
        """Compare the adapter exit after k loops with the official whole-model forward."""
        ids, n, h, begin = self._ink_setup(seqs)
        for j in range(1, k+1):
            meta = SimpleNamespace(positions=range(ids.numel()), graph_variant="first" if j == 1 else "later")
            h, _ = self.model.recurrent_prepared(h, meta, None)
        mine = self._ink_exit(h, meta, torch.arange(ids.numel(), device="cuda")).view(len(seqs), n, -1)
        self.model.tm.config.loop_num_passes = k
        ref = self.model.lm(input_ids=ids, use_cache=False).logits.float()
        mask = torch.tensor([[j < len(s) for j in range(n)] for s in seqs], device="cuda")
        return (mine[mask]-ref[mask]).abs().max().item()

    # ---------- Dory ----------
    @contextmanager
    def _dory_hooks(self, steer, lens):
        base = self.model.model
        cfg = base.config
        layers = base.layers[-cfg.n_output_layers:]
        boundary = base.layers[cfg.n_input_layers+cfg.n_recurrent_layers-1]
        states, contexts = [], []

        def save_state(module, args, output):
            out = output[0] if isinstance(output, tuple) else output
            k = len(states)+1
            if k in steer:
                out = out.clone()
                for i, p, vec, *mode in steer[k]:
                    if mode and mode[0] == "set":
                        out[i, p] = vec.to(out.dtype)
                    else:
                        out[i, p] += vec.to(out.dtype)
            states.append(out)
            return (out, *output[1:]) if isinstance(output, tuple) else out

        def save_context(module, args, kwargs):
            contexts.append(dict(kwargs))
        hooks = [boundary.register_forward_hook(save_state)]
        hooks += [layer.register_forward_pre_hook(save_context, with_kwargs=True) for layer in layers]
        try:
            yield states, contexts, layers
        finally:
            for hook in hooks:
                hook.remove()

    def _dory_forward(self, seqs, K, steer):
        n = max(len(s) for s in seqs)
        ids = torch.tensor([list(s)+[self.pad]*(n-len(s)) for s in seqs], device="cuda")
        self.model.model.config.n_recurrent_loops = K
        hooks = self._dory_hooks(steer, [len(s) for s in seqs])
        states, contexts, layers = hooks.__enter__()
        try:
            final = self.model(input_ids=ids, use_cache=False).logits
        finally:
            hooks.__exit__(None, None, None)
        assert len(states) == K
        return ids, states, contexts, layers, final

    def _dory_exit(self, state, contexts, layers):
        x = state
        for layer, context in zip(layers, contexts, strict=True):
            x = layer(x, **context)
            x = x[0] if isinstance(x, tuple) else x
        return self.model.lm_head(self.model.model.norm(x))

    def _dory(self, seqs, K, read, steer, state_at):
        ids, states, contexts, layers, final = self._dory_forward(seqs, K, steer)
        bi = torch.tensor([i for i, r in enumerate(read) for p in r], device="cuda")
        pi = torch.tensor([p for r in read for p in r], device="cuda")
        si = torch.tensor([i for i, p in state_at], device="cuda")
        last = torch.tensor([p for i, p in state_at], device="cuda")
        sizes = [len(r) for r in read]
        for k, state in enumerate(states, 1):
            z = self._dory_exit(state, contexts, layers)
            if k == K:
                assert torch.equal(z, final)
            yield list(z[bi, pi].float().split(sizes)), state[si, last].float()

    def _dory_grad(self, seq, k, tok_a, tok_b, position):
        ids, states, contexts, layers, _ = self._dory_forward([seq], k, {})
        state = states[k-1]
        delta = torch.zeros(state.shape[-1], device=state.device, dtype=torch.float32, requires_grad=True)
        with torch.enable_grad():
            x = state.clone()
            x[0, position] = x[0, position]+delta.to(x.dtype)
            z = self._dory_exit(x, contexts, layers)[0, position].float()
            (z[tok_b]-z[tok_a]).backward()
        return delta.grad.detach().clone(), state[0, position].float()
