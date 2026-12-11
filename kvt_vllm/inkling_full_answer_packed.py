"""Frozen mixed NVFP4/MXFP8 experts with native Inkling2 input gradients.

Packed expert banks stay on their assigned device or in CPU mmap storage. Each
linear operation materializes one expert and releases its dense weight after
forward. Backward reconstructs that expert for the input gradient. Model weights
are frozen throughout. Native HF attention, convolution, routing, and expert
activation implement the rest of the receiver.
"""

from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

from scripts.inkling_checkpoint_convert import SUFFIXES, header, plan


class PackedMatrix(nn.Module):
    def __init__(self, tensors, *, interleave=False):
        super().__init__()
        self.interleave = interleave
        for name, suffix in zip(("weight", "scale", "amax", "denominator"), SUFFIXES, strict=True):
            self.register_buffer(name, tensors.get(suffix))
        self.num_experts = self.weight.shape[0]

    def dequantize(self, expert, device):
        from transformers.core_model_loading import Inkling2LoopDequantizeExperts

        names = ["weight", "scale", "amax", "denominator"]
        tensors = {
            name: (tensor if name == "denominator" else tensor[expert:expert + 1]).to(device, torch.bfloat16)
            for name in names if (tensor := getattr(self, name)) is not None
        }
        weight = Inkling2LoopDequantizeExperts().convert(tensors, names, ["dense"])["dense"][0]
        if self.interleave:
            rows, columns = weight.shape
            weight = weight.reshape(rows // 2, 2, columns).transpose(0, 1).reshape(rows, columns).contiguous()
        return weight


class _PackedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, packed, expert):
        ctx.packed, ctx.expert = packed, expert
        weight = packed.dequantize(expert, inputs.device).to(inputs.dtype)
        return F.linear(inputs, weight)

    @staticmethod
    def backward(ctx, grad_output):
        weight = ctx.packed.dequantize(ctx.expert, grad_output.device).to(grad_output.dtype)
        return grad_output @ weight, None, None


class PackedExperts(nn.Module):
    def __init__(self, gate_up, down, act_fn):
        super().__init__()
        if gate_up.num_experts != down.num_experts:
            raise ValueError("packed expert counts differ")
        self.gate_up, self.down, self.act_fn = gate_up, down, act_fn
        self.num_experts = gate_up.num_experts

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            active = mask.sum(dim=(-1, -2)).nonzero().flatten().tolist()
        for expert in active:
            if expert == self.num_experts:
                continue
            slot, token = torch.where(mask[expert])
            gate, up = _PackedLinear.apply(hidden_states[token], self.gate_up, expert).chunk(2, dim=-1)
            output = _PackedLinear.apply(self.act_fn(gate, up), self.down, expert)
            weighted = output * top_k_weights[token, slot, None]
            final.index_add_(0, token, weighted.float())
        return final.to(hidden_states.dtype)


def _input_hook(device):
    def hook(module, args, kwargs):
        # Cache objects deliberately stay intact. Each cache layer is placed by
        # NativeAnswerReceiver, and replacing its K/V keeps the mapper edge.
        args = tuple(x.to(device) if isinstance(x, torch.Tensor) else x for x in args)
        kwargs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in kwargs.items()}
        return args, kwargs
    return hook


def _module_device(name, layers, devices):
    if name.startswith("model.layers."):
        return layers[int(name.split(".")[2])]
    return devices[0] if name.startswith("model.embed_tokens.") else devices[-1]


def balanced_layer_ranges(layer_bytes, fixed_bytes, devices, limits, reserve_bytes):
    """Minimize peak resident bytes over contiguous, nonempty decoder ranges.

    Fixed endpoint weights count against their actual device. Every candidate
    also respects that device's available bytes after the activation reserve.
    Dynamic programming is exact for this small ordered partition problem.
    """
    count, shards = len(layer_bytes), len(devices)
    if not 1 <= shards <= count or any(value < 0 for value in layer_bytes):
        raise ValueError("receiver needs one or more decoder layers per device")
    prefix = [0]
    for value in layer_bytes:
        prefix.append(prefix[-1] + value)
    previous = {0: (0, ())}
    for index, device in enumerate(devices):
        current = {}
        available = limits.get(str(device), float("inf")) - reserve_bytes
        for end in range(index + 1, count - (shards - index - 1) + 1):
            for begin, (peak, cuts) in previous.items():
                if begin >= end:
                    continue
                size = fixed_bytes[str(device)] + prefix[end] - prefix[begin]
                if size > available:
                    continue
                candidate = (max(peak, size), (*cuts, end))
                if end not in current or candidate < current[end]:
                    current[end] = candidate
        previous = current
    if count not in previous:
        raise ValueError("receiver weight budget cannot fit contiguous layers plus fixed weights and reserve")
    cuts = (0, *previous[count][1])
    return {str(device): (cuts[i], cuts[i + 1]) for i, device in enumerate(devices)}


def load_packed_receiver(path, *, devices, expert_storage="cpu", max_memory=None, reserve_bytes=8 * 1024**3):
    """Load a local released Small checkpoint without a dense expert checkpoint.

    `expert_storage='device'` keeps each packed bank on its decoder's device.
    The weight budget is checked before allocation and leaves `reserve_bytes`
    per GPU for cache, activations and per-expert dequantization. The report on
    `model.packed_load_report` records that budget; it is not a peak-memory test.
    """
    from transformers import AutoConfig
    from transformers.conversion_mapping import get_checkpoint_conversion_mapping
    from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key
    from transformers.models.inkling2.modeling_inkling2 import Inkling2ForCausalLM

    path = Path(path)
    devices = tuple(torch.device(d) for d in devices)
    if not devices or len(set(devices)) != len(devices) or any(d.type not in {"cpu", "cuda"} for d in devices):
        raise ValueError("receiver devices must be distinct CPU/CUDA devices")
    if expert_storage not in {"cpu", "device"} or reserve_bytes < 0:
        raise ValueError("invalid expert storage or memory reserve")
    config = AutoConfig.from_pretrained(path, local_files_only=True).get_text_config()
    if config.model_type != "inkling2_text":
        raise ValueError("this packed receiver loader supports Inkling2 Small")
    config._attn_implementation = "eager"
    config.quantization_config = None
    with torch.device("meta"):
        model = Inkling2ForCausalLM(config)
    mapping, items = plan(path)
    headers = {name: header(path / name) for name in set(mapping.values())}
    transforms = get_checkpoint_conversion_mapping("inkling2_text")
    renames = [t for t in transforms if isinstance(t, WeightRenaming)]
    converters = [t for t in transforms if isinstance(t, WeightConverter)]
    layer_bytes = [0] * len(model.model.layers)
    expected = model.state_dict()
    fp32 = model._keep_in_fp32_modules_strict
    dense, expert_items, seen = [], {}, set()
    fixed_bytes = dict.fromkeys(map(str, devices), 0)
    packed_bytes = 0
    for item in items:
        if item["expert"]:
            layer = int(item["key"].split(".")[3])
            if not 0 <= layer < len(layer_bytes):
                raise ValueError("checkpoint expert layer is outside Small")
            kind = "gate_up" if item["key"].endswith("w13_weight") else "down"
            target = f"model.layers.{layer}.mlp.experts." + ("gate_up_proj" if kind == "gate_up" else "down_proj")
            if target in seen or tuple(item["shape"]) != tuple(expected[target].shape):
                raise ValueError(f"native expert weight shape differs or repeats for {target}")
            expert_items[layer, kind] = item
            for source in item["sources"]:
                info = headers[mapping[source]][source]
                size = info["data_offsets"][1] - info["data_offsets"][0]
                packed_bytes += size
                if expert_storage == "device":
                    layer_bytes[layer] += size
                elif "cpu" in fixed_bytes:
                    fixed_bytes["cpu"] += size
            seen.add(target)
            continue
        target, matched = rename_source_key(item["key"], renames, converters)
        if target not in expected or target in seen:
            raise ValueError(f"unexpected or repeated native parameter {item['key']} -> {target}")
        if matched is not None and target != "lm_head.weight":
            raise ValueError(f"unhandled dense weight conversion for {target}")
        dtype = torch.float32 if any(part in target for part in fp32) else torch.bfloat16
        size = expected[target].numel() * torch.empty((), dtype=dtype).element_size()
        if target.startswith("model.layers."):
            layer_bytes[int(target.split(".")[2])] += size
        else:
            fixed_bytes[str(_module_device(target, {}, devices))] += size
        dense.append((item["key"], target, dtype))
        seen.add(target)
    if seen != set(expected) or set(expert_items) != {(i, k) for i in range(len(layer_bytes)) for k in ("gate_up", "down")}:
        raise ValueError(f"checkpoint does not cover the native text model; missing {sorted(set(expected) - seen)[:8]}")
    limits = {str(torch.device(k)): v for k, v in (max_memory or {}).items()}
    for device in devices:
        key = str(device)
        if key not in limits and device.type == "cuda":
            limits[key] = torch.cuda.mem_get_info(device)[0]
    ranges = balanced_layer_ranges(layer_bytes, fixed_bytes, devices, limits, reserve_bytes)
    layers = {i: device for device in devices for i in range(*ranges[str(device)])}
    resident = {str(device): fixed_bytes[str(device)] + sum(layer_bytes[slice(*ranges[str(device)])]) for device in devices}
    with ExitStack() as stack:
        files = {name: stack.enter_context(safe_open(path / name, framework="pt", device="cpu"))
                 for name in sorted({mapping[x] for item in items for x in item["sources"]})}
        for source, target, dtype in dense:
            device = _module_device(target, layers, devices)
            tensor = files[mapping[source]].get_tensor(source)
            if target == "lm_head.weight":
                tensor = tensor[:config.unpadded_vocab_size]
            if tensor.shape != expected[target].shape:
                raise ValueError(f"native dense weight shape differs for {target}")
            owner, leaf = target.rsplit(".", 1)
            module = model.get_submodule(owner)
            value = tensor.to(device=device, dtype=dtype)
            if leaf in module._parameters:
                setattr(module, leaf, nn.Parameter(value, requires_grad=False))
            else:
                setattr(module, leaf, value)
        for layer in layers:
            banks = {}
            for kind in ("gate_up", "down"):
                item = expert_items[layer, kind]
                tensors = {name[len(item["key"]):]: files[mapping[name]].get_tensor(name) for name in item["sources"]}
                bank = PackedMatrix(tensors, interleave=kind == "gate_up")
                if expert_storage == "device":
                    bank.to(device=layers[layer])
                banks[kind] = bank
            prior = model.model.layers[layer].mlp.experts
            model.model.layers[layer].mlp.experts = PackedExperts(banks["gate_up"], banks["down"], prior.act_fn)
    if any(t.device.type == "meta" for t in [*model.parameters(), *model.buffers()]):
        raise ValueError("native receiver has unmaterialized parameters or buffers")
    for index, layer in enumerate(model.model.layers):
        layer.register_forward_pre_hook(_input_hook(layers[index]), with_kwargs=True)
    for module in (model.model.final_input, model.model.norm, model.lm_head):
        module.register_forward_pre_hook(_input_hook(devices[-1]), with_kwargs=True)
    model.hf_device_map = {**{f"model.layers.{i}": str(d) for i, d in layers.items()},
                           "model.embed_tokens": str(devices[0]), "model.final_input": str(devices[-1]),
                           "model.norm": str(devices[-1]), "lm_head": str(devices[-1])}
    model.packed_load_report = {
        "format": "inkling-packed-frozen-input-gradient-v1", "expert_storage": expert_storage,
        "resident_weight_bytes": resident, "packed_expert_bytes": packed_bytes, "reserve_bytes": reserve_bytes,
        "layer_ranges": ranges, "layer_weight_bytes": layer_bytes, "fixed_weight_bytes": fixed_bytes,
        "memory_limits": limits,
        "cpu_offloaded_packed_bytes": packed_bytes if expert_storage == "cpu" else 0,
        "dense_expert_weight_bytes_saved_for_backward": 0,
        "largest_dense_expert_bytes": max(item["bytes"] // item["shape"][0] for item in items if item["expert"]),
        "device_map": model.hf_device_map,
    }
    return model.eval().requires_grad_(False)
