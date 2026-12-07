"""Four-pass Ouro decode with one physical slot per live request."""

from copy import copy
from types import SimpleNamespace

import torch

from continuous_kv_decode import ContinuousBatch


class PairedVisits:
    """Run the upper half for the current token alongside the lower half for the guess."""

    def __init__(self, engine):
        self.size = engine.b
        self.upper = copy(engine)
        self.lower = copy(engine)
        self.lower.ages = torch.empty_like(engine.ages)

    def _write_prepared(self, layer, meta, k, v):
        for lane, keys, values in zip(
            (self.upper, self.lower),
            k.split(self.size),
            v.split(self.size),
            strict=True,
        ):
            lane._write_prepared(layer, meta, keys, values)

    def _attend_prepared(self, layer, meta, q, window=None):
        return torch.cat(
            [
                lane._attend_prepared(layer, meta, query, window)
                for lane, query in zip(
                    (self.upper, self.lower), q.split(self.size), strict=True
                )
            ]
        )


class ServingDecode:
    def __init__(self, runner, prompt, item, size, shared, speculate, width, cap):
        self.engine = ContinuousBatch(
            runner, [prompt] * size, [item] * size, 4, 2 if shared else None, width, cap
        )
        self.tokens = self.engine.first.clone()
        self.graph = torch.cuda.CUDAGraph()
        self.speculate = speculate
        if speculate:
            self.lanes = PairedVisits(self.engine)
            self.ready = torch.zeros_like(self.tokens, dtype=torch.bool)
            self.guess = self.tokens.clone()
            self.hidden = runner.model.prelude(self.tokens)
        for _ in range(3):
            self.tick()
        torch.cuda.synchronize()
        with torch.cuda.graph(self.graph):
            self.output = self.tick()

    def tick(self):
        engine = self.engine
        # Only padding rows can run beyond the final output position.
        engine.ages.clamp_(max=engine.cap - 2)
        if not self.speculate:
            self.tokens.copy_(engine.step(self.tokens, 0).argmax(-1))
            return self.tokens
        lanes, model = self.lanes, engine.r.model
        # A miss consumes the verifier's correction. The following tick rebuilds
        # its lower-half state in the same KV slot, overwriting the rejected guess.
        lanes.lower.ages.copy_(engine.ages + self.ready)
        low_token = torch.where(self.ready, self.guess, self.tokens)
        h = torch.cat((self.hidden, model.prelude(low_token)))
        meta = SimpleNamespace(
            position_ids=torch.cat(
                (engine.lengths + engine.ages, engine.lengths + lanes.lower.ages)
            )
        )
        for visit in range(2):
            lanes.upper.loop, lanes.lower.loop = visit + 2, visit
            h, _ = model.recurrent_prepared(h, meta, lanes, compute_gate=False)
        verdict, following = model.coda(h).argmax(-1).chunk(2)
        hit = self.ready & (verdict == self.guess)
        # Negative sentinels identify repair ticks. Each nonnegative verdict
        # corresponds to exactly one committed token and one tested proposal.
        output = torch.stack((torch.where(self.ready, verdict, -1), hit.long()))
        self.hidden.copy_(h[engine.b :])
        self.tokens.copy_(torch.where(self.ready, verdict, self.tokens))
        self.guess.copy_(following)
        engine.ages.add_(self.ready)
        self.ready.copy_(hit | ~self.ready)
        return output

    def admit(self, row, prompt, item):
        first = self.engine.replace(row, prompt, item)
        self.tokens[row] = first
        if self.speculate:
            self.ready[row] = False
        return first

    def replay(self):
        self.graph.replay()
        values = self.output.tolist()
        return values if self.speculate else (values, None)
