"""Pack Inkling positions across passes while retaining per-pass KV and convolution inputs."""

import torch
import torch.nn.functional as F


class PackedHistory:
    def __init__(self, cache, cfg, prompt, capacity, layer_ids):
        self.prompt = prompt
        self.cfg = cfg
        self.banks = {}
        self.conv = {}
        self.min_pos = {}
        for idx in layer_ids:
            layer = cache.layers[idx]
            past = layer.keys.shape[-2]
            self.min_pos[idx] = prompt - past
            kv = layer.keys.new_empty(
                2, layer.keys.size(1), past + capacity - prompt, layer.keys.size(-1)
            )
            kv[0, :, :past].copy_(layer.keys[0])
            kv[1, :, :past].copy_(layer.values[0])
            self.banks[idx] = kv
            for state, values in layer.conv_states.items():
                if values is None:
                    continue
                width = values.size(-1)
                bank = values.new_empty(values.size(1), width + capacity - prompt)
                bank[:, :width].copy_(values[0])
                self.conv[idx, state] = bank

    def bind(self, rounds, positions):
        self.positions = positions
        n = self.cfg.loop_layer_index_end - self.cfg.loop_layer_index_start
        self.offsets = [
            0
            if r == 0
            else self.cfg.num_hidden_layers
            + (r - 1) * n
            - self.cfg.loop_layer_index_start
            for r in rounds
        ]
        self.pos_ids = torch.tensor(positions, device="cuda")[:, None] + self.prompt
        self.kwargs = {}
        for sliding, kind in [(False, "full_attention"), (True, "sliding_attention")]:
            maxlen = max(positions) + self.prompt + 1
            if sliding:
                maxlen = min(maxlen, self.cfg.sliding_window)
            rel = torch.arange(maxlen - 1, -1, -1, device="cuda").view(1, -1)
            pad = (rel > self.pos_ids).unsqueeze(1).unsqueeze(1)
            mask = torch.zeros_like(pad, dtype=torch.bfloat16).masked_fill_(
                pad, -torch.inf
            )
            self.kwargs[kind] = dict(
                cache=self,
                position_ids=self.pos_ids,
                attention_mask=mask,
                relative_distance=rel,
                conv_mask=None,
            )

    def get_conv_state(self, layer_idx, state_idx=0):
        # The official layer requests its window from update_conv_state on this path.
        return None

    def update_conv_state(self, values, layer_idx, state_idx, conv_kernel_size):
        contexts = []
        for j, (offset, pos) in enumerate(zip(self.offsets, self.positions)):
            bank = self.conv[layer_idx + offset, state_idx]
            bank[:, pos + conv_kernel_size].copy_(values[j, :, 0])
            contexts.append(bank[:, pos : pos + conv_kernel_size + 1])
        return torch.stack(contexts)

    def update(self, keys, values, layer_idx, **kwargs):
        is_sliding = self.cfg.layer_types[layer_idx] == "hybrid_sliding"
        length = max(self.positions) + self.prompt + 1
        if is_sliding:
            length = min(length, self.cfg.sliding_window)
        rows = []
        for j, (offset, pos) in enumerate(zip(self.offsets, self.positions)):
            idx = layer_idx + offset
            bank = self.banks[idx]
            at = self.prompt + pos - self.min_pos[idx]
            bank[0, :, at].copy_(keys[j, :, 0])
            bank[1, :, at].copy_(values[j, :, 0])
            view = bank[:, :, max(0, at - length + 1) : at + 1]
            rows.append(
                F.pad(view, (0, 0, length - view.size(-2), 0))
                if view.size(-2) < length
                else view
            )
        kv = torch.stack(rows, dim=1)
        return kv.unbind(0)


class InklingWave:
    def __init__(self, runner, ids, depth, draft, capacity):
        self.model = runner.model
        self.tm = runner.model.model.language_model
        self.cfg = runner.cfg
        self.begin, self.end = (
            self.cfg.loop_layer_index_start,
            self.cfg.loop_layer_index_end,
        )
        target = runner.stream(depth, len(ids), capacity)
        self.first = target.step(ids, last=True)[0]
        self.full = PackedHistory(
            target.cache, self.cfg, len(ids), capacity, range(len(target.cache.layers))
        )
        del target
        shallow = runner.stream(draft, len(ids), capacity)
        shallow.step(ids, last=True)
        self.shallow = PackedHistory(
            shallow.cache,
            self.cfg,
            len(ids),
            capacity,
            range(self.end, self.cfg.num_hidden_layers),
        )
        self.cfg.loop_num_passes = depth

    def layers(self, h, past, start, end, cache, previous=None):
        for i in range(start, end):
            layer = self.tm.layers[i]
            kw = (
                {}
                if previous is None
                else dict(messages=self.tm.message_input(*previous, i - self.begin))
            )
            out = layer(h, past, **kw, **cache.kwargs[layer.attention_type])
            if layer.is_block_boundary:
                past = torch.cat((past, h.unsqueeze(-2)), dim=-2)
            h = out
        return h, past

    def before_experts(self, layer, h, past, messages, kw):
        """Run the release's per-position attention and router at their serial shapes."""
        if layer.attention_type == "sliding_attention":
            q = k = v = layer.attention_input(past, h)[0]
            norms = [layer.input_layernorm] * 3
        else:
            q, k, v = layer.attention_input(past, h)
            norms = [
                layer.q_input_layernorm,
                layer.k_input_layernorm,
                layer.v_input_layernorm,
            ]
        if messages is not None:
            qm, km, vm, mm = messages.unbind(-2)
            q, k, v = (
                layer.q_message_gate(q, qm),
                layer.k_message_gate(k, km),
                layer.v_message_gate(v, vm),
            )
        q, k, v = (norm(x).to(h.dtype) for norm, x in zip(norms, (q, k, v)))
        attn, _ = layer.self_attn(
            hidden_states=q, key_hidden_states=k, value_hidden_states=v, **kw
        )
        residual = layer.post_attention_convolution(attn, **kw).float()
        if layer.is_block_boundary:
            past = torch.cat((past, h.unsqueeze(-2)), dim=-2)
        else:
            residual = h.float() + residual
        x = layer.mlp_input(past, residual)[0]
        if messages is not None:
            x = layer.mlp_message_gate(x, mm)
        x = layer.post_attention_layernorm(x).to(h.dtype).view(1, -1)
        _, weights, indices = layer.mlp.gate(x)
        return residual, past, x, weights, indices

    def start(self, token, pos):
        h = self.tm.embed_tokens(torch.tensor([[token]], device="cuda"))
        past = h.new_empty(1, 1, 0, h.shape[-1])
        self.full.bind([0], [pos])
        h, past = self.layers(h, past, 0, self.begin, self.full)
        return (h, past, None, None)

    def advance(self, live, rounds, positions, span):
        for off in range(span):
            loops = [r + off for r in rounds]
            if len(live) == 1:
                pre, base, prev_h, prev_bank = live[0]
                self.full.bind(loops, positions)
                prior = (prev_bank, prev_h) if loops[0] else None
                h, past = self.layers(pre, base, self.begin, self.end, self.full, prior)
                live = [(pre, base, h, past[..., base.size(-2) + 1 :, :])]
                continue
            # A different GEMM shape in the small dense projections changes tied
            # BF16 predictions. Batch the expensive expert projections across all
            # active positions, while each attention, gate and convolution uses its
            # own history and the release's single-position reduction order.
            rows = [(r[0], r[1]) for r in live]
            context = []
            for loop, pos in zip(loops, positions):
                self.full.bind([loop], [pos])
                context.append(
                    (self.full.offsets, self.full.positions, self.full.kwargs)
                )
            for i in range(self.begin, self.end):
                layer = self.tm.layers[i]
                pending = []
                for j, (h, past) in enumerate(rows):
                    self.full.offsets, self.full.positions, kw = context[j]
                    msg = (
                        self.tm.message_input(live[j][3], live[j][2], i - self.begin)
                        if loops[j]
                        else None
                    )
                    pending.append(
                        self.before_experts(
                            layer, h, past, msg, kw[layer.attention_type]
                        )
                    )
                xs, ws, ix = (torch.cat([r[k] for r in pending]) for k in (2, 3, 4))
                expert = layer.mlp.experts(xs, ix, ws)
                rows = []
                for j, (residual, past, _, _, _) in enumerate(pending):
                    self.full.offsets, self.full.positions, kw = context[j]
                    out = layer.post_mlp_convolution(
                        expert[j : j + 1, None], **kw[layer.attention_type]
                    )
                    rows.append(((residual + out).to(live[j][0].dtype), past))
            live = [
                (r[0], r[1], h, past[..., r[1].size(-2) + 1 :, :])
                for r, (h, past) in zip(live, rows)
            ]
        return live

    def top(self, state, pos, shallow):
        pre, base, h, bank = state
        past = torch.cat([base, pre.unsqueeze(-2), bank], dim=-2)
        cache = self.shallow if shallow else self.full
        cache.bind([0], [pos])
        h, past = self.layers(h, past, self.end, self.cfg.num_hidden_layers, cache)
        h = self.tm.norm(self.tm.final_input(past, h)[0]).to(pre.dtype)
        return int(self.model.logit_softcap(self.model.lm_head(h).float()).argmax())

    def rollback(self, pos):
        # Both KV and conv banks use absolute generated positions. Replacing a
        # rejected token overwrites it; no read can include abandoned future inputs.
        pass
