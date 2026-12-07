"""Position-indexed Inkling history with a batched scatter and causal gather for each layer."""

import torch
import triton
import triton.language as tl


@triton.jit
def _kv(
    history,
    keys,
    values,
    slots,
    packed,
    first,
    prompt_start,
    n: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    CAP: tl.constexpr,
    length,
    sk0,
    sk1,
    sv0,
    sv1,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1)
    side = tl.program_id(2)
    slot = tl.load(slots + row)
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    head = idx // (length * D)
    offset = idx // D % length
    col = idx % D
    end = prompt_start + first + row
    pos = end - length + 1 + offset
    bank = history + (((slot * 2 + side) * H + head) * CAP + pos) * D + col
    src = tl.where(
        side == 0,
        keys + row * sk0 + head * sk1 + col,
        values + row * sv0 + head * sv1 + col,
    )
    latest = offset == length - 1
    valid = head < H
    old = tl.load(bank, valid & (pos >= 0) & ~latest, 0)
    new = tl.load(src, valid & latest, 0)
    tl.store(bank, new, valid & latest)
    tl.store(
        packed + (side * n + row) * H * length * D + idx,
        tl.where(latest, new, old),
        valid,
    )


@triton.jit
def _conv(
    history,
    current,
    slots,
    out,
    first,
    C: tl.constexpr,
    W: tl.constexpr,
    CAP: tl.constexpr,
    s0,
    s1,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1)
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    channel = idx // (W + 1)
    lag = idx % (W + 1)
    slot = tl.load(slots + row)
    bank = history + (slot * C + channel) * CAP + first + row + lag
    valid = channel < C
    latest = lag == W
    old = tl.load(bank, valid & ~latest, 0)
    new = tl.load(current + row * s0 + channel * s1, valid & latest, 0)
    tl.store(bank, new, valid & latest)
    tl.store(out + row * C * (W + 1) + idx, tl.where(latest, new, old), valid)


class PackedHistory:
    def __init__(self, cache, cfg, prompt, capacity, layer_ids):
        self.prompt = prompt
        self.cfg = cfg
        self.pos_table = torch.arange(prompt, capacity, device="cuda")
        self.distances = torch.arange(capacity - 1, -1, -1, device="cuda")
        self.slot_vectors = {}
        self.banks = {}
        self.conv = {}
        self.prefill_length = {}
        groups = {}
        n = cfg.loop_layer_index_end - cfg.loop_layer_index_start
        for idx in layer_ids:
            physical = (
                idx
                if idx < cfg.num_hidden_layers
                else cfg.loop_layer_index_start + (idx - cfg.num_hidden_layers) % n
            )
            groups.setdefault(physical, []).append(cache.layers[idx])
        for physical, layers in groups.items():
            first = layers[0]
            _, heads, past, dim = first.keys.shape
            self.prefill_length[physical] = past
            bank = first.keys.new_empty(
                len(layers), 2, heads, past + capacity - prompt, dim
            )
            self.banks[physical] = bank
            for slot, layer in enumerate(layers):
                bank[slot, 0, :, :past].copy_(layer.keys[0])
                bank[slot, 1, :, :past].copy_(layer.values[0])
                for state, values in layer.conv_states.items():
                    if values is None:
                        continue
                    _, channels, width = values.shape
                    if slot == 0:
                        self.conv[physical, state] = values.new_empty(
                            len(layers), channels, width + capacity - prompt
                        )
                    self.conv[physical, state][slot, :, :width].copy_(values[0])

    def bind(self, rounds, positions):
        self.positions = positions
        # A live suffix is contiguous. KV for different rows belongs to distinct
        # recurrent slots. Any new token overwrites its abandoned predecessor.
        assert positions[-1] - positions[0] + 1 == len(positions)
        key = tuple(rounds)
        if key not in self.slot_vectors:
            self.slot_vectors[key] = torch.tensor(rounds, device="cuda")
        self.slots = self.slot_vectors[key]
        pos_ids = self.pos_table[positions[0] : positions[-1] + 1, None]
        self.kwargs = {}
        for kind in ("full_attention", "sliding_attention"):
            length = self.prompt + positions[-1] + 1
            if kind == "sliding_attention":
                length = min(length, self.cfg.sliding_window)
            rel = self.distances[-length:][None]
            mask = None
            if self.prompt + positions[0] + 1 < length:
                pad = (rel > pos_ids)[:, None, None]
                mask = torch.zeros_like(pad, dtype=torch.bfloat16).masked_fill_(
                    pad, -torch.inf
                )
            self.kwargs[kind] = dict(
                cache=self,
                position_ids=pos_ids,
                attention_mask=mask,
                relative_distance=rel,
                conv_mask=None,
            )

    def get_conv_state(self, layer_idx, state_idx=0):
        return None

    def update_conv_state(self, values, layer_idx, state_idx, conv_kernel_size):
        bank = self.conv[layer_idx, state_idx]
        n, channels, _ = values.shape
        width = conv_kernel_size
        out = bank.new_empty(n, channels, width + 1)
        _conv[(triton.cdiv(channels * (width + 1), 256), n)](
            bank,
            values,
            self.slots,
            out,
            self.positions[0],
            channels,
            width,
            bank.size(-1),
            values.stride(0),
            values.stride(1),
            256,
        )
        return out

    def update(self, keys, values, layer_idx, **kwargs):
        bank = self.banks[layer_idx]
        n, heads, _, dim = keys.shape
        length = self.prompt + self.positions[-1] + 1
        if self.cfg.layer_types[layer_idx] == "hybrid_sliding":
            length = min(length, self.cfg.sliding_window)
        out = keys.new_empty(2, n, heads, length, dim)
        _kv[(triton.cdiv(heads * length * dim, 256), n, 2)](
            bank,
            keys,
            values,
            self.slots,
            out,
            self.positions[0],
            self.prefill_length[layer_idx],
            n,
            heads,
            dim,
            bank.size(-2),
            length,
            keys.stride(0),
            keys.stride(1),
            values.stride(0),
            values.stride(1),
            256,
        )
        return out.unbind(0)
