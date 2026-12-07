"""Retain loop-specific KV for native RLT layers; rows can be at different depths."""

from types import SimpleNamespace
from contextlib import ExitStack
from unittest.mock import patch

import torch
from convergence_infra_engine import AttentionCache


class RowCache(AttentionCache):
    def _write_prepared(self, layer, meta, k, v):
        if not hasattr(meta, "row_starts"):
            return super()._write_prepared(layer, meta, k, v)
        self.row_kv = []
        for j, (pos, loop) in enumerate(zip(meta.row_starts, self.rounds)):
            slot = loop if layer in self.runner.core else 0
            bank = self.tensor((layer, slot), k, self.capacity)
            bank[0, pos].copy_(k[j])
            bank[1, pos].copy_(v[j])
            self.row_kv.append((bank[0, : pos + 1], bank[1, : pos + 1]))

    def _attend_prepared(self, layer, meta, q, window=None):
        if not hasattr(meta, "row_starts"):
            return super()._attend_prepared(layer, meta, q, window)
        out = []
        for query, pos, (self.keys, self.values) in zip(
            q.split(1), meta.row_starts, self.row_kv
        ):
            single = SimpleNamespace(start=pos, mask=None)
            out.append(super()._attend_prepared(layer, single, query, window))
        return torch.cat(out)


class NativeWave:
    def __init__(self, runner, ids, depth, draft, capacity):
        self.runner = runner
        self.model = runner.model
        self.prompt = len(ids)
        self.full = RowCache(runner, depth, len(ids), capacity, None)
        self.first = self.full.step(ids, last=True)[0]
        self.shallow = self.full
        if runner.boundary:
            self.shallow = RowCache(runner, draft, len(ids), capacity, None)
            self.shallow.step(ids, last=True)
        self.ids = torch.empty(capacity, dtype=torch.long, device="cuda")
        self.positions = torch.arange(capacity, device="cuda")

    def decode_context(self):
        stack = ExitStack()
        if self.runner.name in ("parcae-770m", "huginn-0125", "ouro-2.6b"):
            # The default RMS reduction can change rounding when a second position
            # is present. Preserve the serial reduction shape; linear layers stay packed.
            for layer in self.model.modules():
                if type(layer).__name__ == "RMSNorm":

                    def row_norm(x, forward=layer.forward):
                        if x.size(-2) == 1:
                            return forward(x)
                        return torch.cat(
                            [forward(row) for row in x.split(1, dim=-2)], dim=-2
                        )

                    stack.enter_context(patch.object(layer, "forward", row_norm))
        return stack

    def meta(self, positions):
        positions = [self.prompt + p for p in positions]
        indices = self.positions[positions]
        if self.runner.name == "parcae-770m":
            self.model.ids = self.ids[indices][None]
            self.model.freqs = self.model.m.freqs_cis.index_select(1, indices)
        return SimpleNamespace(position_ids=indices, row_starts=positions)

    def start(self, token, pos):
        self.ids[self.prompt + pos] = token
        meta = self.meta([pos])
        ids = self.ids[self.prompt + pos : self.prompt + pos + 1]
        self.full.rounds = [0]
        if self.runner.boundary:
            h = self.model.prelude_prepared(ids, meta, self.full)
            if self.runner.init is not None:
                h[:, : self.runner.init.shape[1]] = self.runner.init[meta.row_starts]
            return h
        return self.model.prelude(ids)

    def advance(self, live, rounds, positions, span):
        meta = self.meta(positions)
        hidden = torch.cat(live)
        for offset in range(span):
            self.full.rounds = [r + offset for r in rounds]
            hidden, _ = self.model.recurrent_prepared(
                hidden, meta, self.full, compute_gate=False
            )
        return list(hidden.split(1))

    def top(self, hidden, pos, shallow):
        if self.runner.boundary:
            meta = self.meta([pos])
            cache = self.shallow if shallow else self.full
            cache.rounds = [0]
            logits = self.model.coda_prepared(hidden, meta, cache)
        else:
            logits = self.model.coda(hidden)
        return int(logits.argmax().item())

    def rollback(self, pos):
        # All reads end at the row's current position. A replay overwrites stale suffix slots.
        pass
