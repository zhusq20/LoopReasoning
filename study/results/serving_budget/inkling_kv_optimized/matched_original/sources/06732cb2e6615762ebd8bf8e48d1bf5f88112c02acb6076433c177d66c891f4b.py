"""Batched one-token lookahead with full-depth verification and row-local repair."""

from types import SimpleNamespace

import torch

from continuous_kv_decode import ContinuousBatch
from ouro_serving import PairedVisits, ServingDecode


class NativeStages:
    def __init__(self, engine):
        self.engine = engine
        self.m = engine.r.model
        self.paired = PairedVisits(engine)
        assert engine.depth % 2 == 0
        self.shallow = engine.depth // 2
        self.hidden = self.m.prelude_prepared(
            engine.first, SimpleNamespace(position_ids=engine.lengths), engine
        )
        self.previous_tokens = engine.first.clone()

    def propose_and_verify(self, tokens, guess, ready):
        e, m, lanes = self.engine, self.m, self.paired
        low = lanes.lower
        low.ages.copy_(e.ages + ready)
        candidate = torch.where(ready, guess, tokens)
        low_meta = SimpleNamespace(position_ids=e.lengths + low.ages)
        lower = m.prelude_prepared(candidate, low_meta, low)
        if e.initial is not None:
            lower[:, : e.initial.size(2)] = e.initial[e.rows, low.ages]
        hidden = torch.cat((self.hidden, lower))
        meta = SimpleNamespace(
            position_ids=torch.cat((e.lengths + e.ages, low_meta.position_ids))
        )
        if e.r.name == "parcae-770m":
            m.ids = torch.cat((self.previous_tokens, candidate))[None]
            m.freqs = m.m.freqs_cis.index_select(1, meta.position_ids)
        for visit in range(self.shallow):
            lanes.upper.loop, low.loop = self.shallow + visit, visit
            hidden, _ = m.recurrent_prepared(hidden, meta, lanes, compute_gate=False)
        logits = m.coda_prepared(hidden, meta, lanes)
        self.hidden.copy_(hidden[e.b :])
        self.previous_tokens.copy_(candidate)
        return logits.argmax(-1).chunk(2)


class RecurrentServing(ServingDecode):
    def __init__(
        self, runner, prompt, item, size, shared, speculate, width, cap, *, depth, donor
    ):
        self.engine = ContinuousBatch(
            runner,
            [prompt] * size,
            [item] * size,
            depth,
            donor if shared else None,
            width,
            cap,
        )
        self.tokens = self.engine.first.clone()
        self.speculate = speculate
        self.stages = None
        ink = self.engine.cache is not None
        if speculate:
            # A later donor would be unpublished when the next token first attends.
            assert not shared or donor <= (depth + 1) // 2 + 1
            self.ready = torch.zeros_like(self.tokens, dtype=torch.bool)
            self.guess = self.tokens.clone()
            if ink:
                from inkling_continuous_stages import InklingStages

                self.engine.ink_max_rows = 2 * size
                self.stages = InklingStages(self.engine)
            else:
                self.stages = NativeStages(self.engine)
        for _ in range(2):
            self.tick()
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output = self.tick()

    def tick(self):
        e = self.engine
        e.ages.clamp_(max=e.cap - 2)
        if not self.speculate:
            self.tokens.copy_(e.step(self.tokens, e.cap - 1).argmax(-1))
            return self.tokens
        verdict, following = self.stages.propose_and_verify(
            self.tokens, self.guess, self.ready
        )
        hit = self.ready & (verdict == self.guess)
        output = torch.stack((torch.where(self.ready, verdict, -1), hit.long()))
        self.tokens.copy_(torch.where(self.ready, verdict, self.tokens))
        self.guess.copy_(following)
        e.ages.add_(self.ready)
        self.ready.copy_(hit | ~self.ready)
        return output

    def admit(self, row, prompt, item):
        first = super().admit(row, prompt, item)
        if self.stages is not None and self.engine.cache is not None:
            self.stages.reset_conv(row)
        return first
