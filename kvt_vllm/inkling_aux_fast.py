"""Alternative exact auxiliary overlay, gated against the original device mapper."""

import math
from pathlib import Path

import torch

from kvt_vllm.inkling_aux_scatter_kernel import gather_auxiliary, scatter_auxiliary
from kvt_vllm.inkling_peer_scatter import enable_peer_writes
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import digest, file_digest
from kvt_vllm.inkling_worker import _require


def implementation_digest():
    return digest([file_digest(Path(__file__)),
                   file_digest(Path(__file__).with_name('inkling_aux_scatter_kernel.py'))])


@torch.inference_mode()
def apply_auxiliary_fast(arena, aux_arena, weights, head_length, capture):
    """Preserve exact 512-row GEMMs; group peer writes and defer finite synchronization."""
    c = aux_arena.config
    n, device = c["length"], weights.w.device
    _require(c["anchor"] == weights.anchor and weights.temporal is None, "different native auxiliary checkpoint")
    _require(getattr(weights, 'global_conv_policy', 'mapped') == 'mapped',
             'fast auxiliary overlay requires the mapped convolution policy')
    _require(c["prefix_sha256"] == arena.config["prefix_sha256"] == capture["prompt_sha256"], "mixed prefixes")
    _require(arena.config["length"] == capture["tokens"] == n and 0 <= head_length <= n, "mixed lengths")
    _require(c["identity"] == arena.config["target"]["identity"], "different auxiliary model")
    _require(
        capture["anchor_visit"] == c["anchor"] and capture["capture_early"] == c["early"], "different auxiliary policy"
    )
    ranks = sorted(capture["ranks"], key=lambda r: r["rank"])
    _require(
        [r["rank"] for r in ranks] == list(range(8))
        and all(
            r["generation"] == c["generation"]
            and r["input_ids_sha256"] == c["prefix_sha256"]
            and r["copied_groups"] == len(aux_arena.slots)
            for r in ranks
        ),
        "CUDA auxiliary worker receipt changed",
    )
    for rank in range(8):
        for visit, state in aux_arena.slots:
            arena.tensor(f"target/{rank}/{visit}/{state}").copy_(aux_arena.tensor(rank, visit, state))
    embeddings = arena.tensor("embeddings").flatten(1)
    _require(embeddings.is_contiguous() and tuple(embeddings.shape) == (n, 4608),
             'native paired embedding extent changed')
    enable_peer_writes(device, [arena.buffers[f"target/{r}"].device.index for r in range(8)])
    inputs = torch.tensor([[aux_arena.tensor(r, v, s).data_ptr() for r in range(8)]
                           for v in weights.exact for s in STATES[:2]], dtype=torch.int64, device=device)
    pointers = torch.tensor([[arena.tensor(f"target/{r}/{name.replace('.', '/')}").data_ptr()
                              for r in range(8)] for name in weights.order], dtype=torch.int64, device=device)
    finite = torch.ones((), device=device, dtype=torch.bool)
    for lo in range(head_length, n, 512):
        hi = min(n, lo + 512)
        x = torch.empty((hi-lo, weights.w.shape[0]), dtype=torch.bfloat16, device=device)
        with torch.cuda.device(device):
            gather_auxiliary[(math.ceil(x.numel()/1024),)](inputs, embeddings.data_ptr(), x, rows=hi-lo,
                banks=2*len(weights.exact), row_offset=lo, BLOCK=1024, num_warps=4)
        predicted = (x @ weights.w + weights.bias).view(-1, len(weights.order), 1024)
        finite.logical_and_(torch.isfinite(predicted).all())
        _require(predicted.is_contiguous() and tuple(predicted.shape) == (hi-lo, len(weights.order), 1024),
                 'auxiliary prediction extent changed')
        with torch.cuda.device(device):
            scatter_auxiliary[(math.ceil((hi-lo)*128/1024), len(weights.order), 8)](
                predicted, pointers, rows=hi-lo, groups=len(weights.order), row_offset=lo,
                BLOCK=1024, num_warps=4)
    _require(bool(finite), 'nonfinite auxiliary prediction')
    torch.cuda.synchronize(device)
    for d in {arena.buffers[f"target/{r}"].device for r in range(8)}:
        torch.cuda.synchronize(d)
    return dict(
        checkpoint_index_sha256=weights.sha256,
        exact_global_visit=weights.anchor,
        exact_global_visits=list(weights.exact),
        exact_early_state_tensors=weights.anchor * 6 * 8 if c["early"] else 0,
        predicted_global_visits=list(range(weights.anchor + 6, 48, 6)),
        native_head_tokens=head_length,
        all_original_positions=True,
        capture_record_sha256=digest(capture),
        dtype=str(weights.w.dtype),
        implementation_sha256=implementation_digest(),
        tensor_transport="cuda-ipc-grouped-peer-scatter",
        auxiliary_map_batch_rows=512,
        finite_checks_deferred=True,
        all_position_feature_staging=False,
    )
