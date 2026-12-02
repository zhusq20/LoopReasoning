"""Place frozen experts across GPUs without changing recurrent computation.

Set INKLING_EXPERT_DEVICES to visible CUDA indices, e.g. 0,1,2. Other
parameters, the recurrent state, and all returned activations stay on cuda:0.
Cross-device activations go through host memory: direct peer copies on this
host failed the forward/backward equivalence check. Both copies are
differentiable so gradients still reach the trainable gates.
"""
import os

import torch


def place_model(model):
    requested = os.environ.get("INKLING_EXPERT_DEVICES")
    if not requested:
        return model.to("cuda")
    devices = [torch.device(f"cuda:{int(i)}") for i in requested.split(",")]
    primary = torch.device("cuda:0")
    experts = [(name, module) for name, module in model.named_modules()
               if name.endswith(".mlp.experts")]
    if not experts:
        raise ValueError("No expert modules found; refusing an unverified placement")
    destinations = {name: devices[i % len(devices)] for i, (name, _) in enumerate(experts)}
    for name, module in model.named_modules():
        device = next((d for prefix, d in destinations.items()
                       if name == prefix or name.startswith(prefix + ".")), primary)
        # Move only tensors owned by this module, preserving Parameter identity.
        for param in module.parameters(recurse=False):
            param.data = param.data.to(device)
        for key, value in module._buffers.items():
            if value is not None:
                module._buffers[key] = value.to(device)

    def move(value, device):
        if isinstance(value, torch.Tensor):
            if value.device.type == "cuda" and device.type == "cuda" and value.device != device:
                return value.cpu().to(device)
            return value.to(device)
        if isinstance(value, tuple):
            return tuple(move(v, device) for v in value)
        if isinstance(value, list):
            return [move(v, device) for v in value]
        if isinstance(value, dict):
            return {k: move(v, device) for k, v in value.items()}
        return value

    for name, module in experts:
        device = destinations[name]
        if device == primary:
            continue

        def before(module, args, kwargs, device=device):
            return move(args, device), move(kwargs, device)

        def after(module, args, output):
            return move(output, primary)

        module.register_forward_pre_hook(before, with_kwargs=True)
        module.register_forward_hook(after)
    print("Expert placement:", {str(d): sum(x == d for x in destinations.values())
                                for d in devices}, flush=True)
    return model
