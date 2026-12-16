"""Collate + per-modality view + GPU move helpers."""

from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from src.constants import (
    CONTINUOUS_BEHAVIOR,
    DISCRETE_BEHAVIOR,
    METADATA_KEYS,
    MODALITY_INFO,
)


# ---------------------------------------------------------------------------
# Per-modality view of the collated batch for ``BrainWide.forward``
# ---------------------------------------------------------------------------

def prepare_model_input(batch: dict[str, Any], modalities: list[str] | None = None) -> dict[str, dict]:
    """Per-modality sub-dicts.  Spikes get the full batch (model also reads
    ``cluster_regions``, ``subject``, ``eid``); every other modality gets just
    its own tensor.  Tensors are shared as views, not copied."""
    if modalities is None:
        modalities = [m for m in MODALITY_INFO if m in batch]
    return {
        m: dict(batch.items()) if m == "spikes" else {m: batch[m]}
        for m in modalities
    }


# ---------------------------------------------------------------------------
# Move-to-device helper (replaces the old BatchWrapper class)
# ---------------------------------------------------------------------------

def to_device(batch: dict[str, Any], device: torch.device, dtype: torch.dtype | None = None) -> dict[str, Any]:
    """Move every Tensor in ``batch`` to ``device`` (and cast to ``dtype`` if given).
    Lists / strings / numpy arrays pass through.  Mutates and returns ``batch``."""
    for k, v in batch.items():
        if isinstance(v, Tensor):
            batch[k] = v.to(device=device, dtype=dtype) if dtype else v.to(device=device)
    return batch


# ---------------------------------------------------------------------------
# Padding + collate
# ---------------------------------------------------------------------------

def _stack_spikes(arrays: list[np.ndarray], T_pad: int, N_pad: int, pad_value: float) -> Tensor:
    """Single-pass: allocate ``(B, T_pad, N_pad)`` once, copy each sample in.

    Replaces the old two-pass (pad time, restack, pad space, restack) round-trip
    through numpy ↔ torch.  Uses ``torch.from_numpy`` which shares memory.
    """
    B = len(arrays)
    out = torch.full((B, T_pad, N_pad), pad_value, dtype=torch.float32)
    for i, a in enumerate(arrays):
        T, N = a.shape
        T = min(T, T_pad)
        N = min(N, N_pad)
        out[i, :T, :N] = torch.from_numpy(np.ascontiguousarray(a[:T, :N]))
    return out


def _pad_1d(arrays: list[np.ndarray], T_pad: int, pad_value: float) -> Tensor:
    """1-D pad+stack via ``pad_sequence`` (C-level)."""
    tensors = [torch.as_tensor(a[:T_pad]) for a in arrays]
    out = pad_sequence(tensors, batch_first=True, padding_value=pad_value)
    if out.shape[1] < T_pad:
        out = torch.nn.functional.pad(out, (0, T_pad - out.shape[1]), value=pad_value)
    return out


def custom_collate_fn(
    batch: list[dict[str, Any]],
    max_time_len: int,
    max_space_len: int,
    pad_value: float,
) -> dict[str, Any]:
    """Pad+stack a batch.  Spikes pad to ``min(max actual N, max_space_len)``;
    behaviors and video_latents stack as-is; metadata lists pass through."""
    collated: dict[str, Any] = {}
    sample = batch[0]
    behavior_keys = [k for k in CONTINUOUS_BEHAVIOR + DISCRETE_BEHAVIOR if k in sample]

    if "spikes" in sample:
        spikes_arrays = [b["spikes"] for b in batch]
        N_pad = min(max(a.shape[1] for a in spikes_arrays), max_space_len)
        collated["spikes"] = _stack_spikes(spikes_arrays, max_time_len, N_pad, pad_value)
        if "time_attn_mask" in sample:
            collated["time_attn_mask"] = _pad_1d(
                [b["time_attn_mask"] for b in batch], max_time_len, pad_value=0,
            )
        if "timestamps" in sample:
            collated["timestamps"] = _pad_1d(
                [b["timestamps"] for b in batch], max_time_len, pad_value=pad_value,
            )

    if any(k in sample for k in METADATA_KEYS):
        for k in METADATA_KEYS:
            collated[k] = [b.get(k) for b in batch]

    for k in behavior_keys:
        collated[k] = torch.stack([torch.as_tensor(b[k]) for b in batch])

    # Per-row trial/ITI flag (BaseDataset stamps a python int).  Handled here
    # rather than by the generic passthrough below, which would leave it a list of
    # ints — consumers want a (B,) tensor that ``to_device`` can move.
    if "is_trial" in sample:
        collated["is_trial"] = torch.as_tensor(
            [int(b["is_trial"]) for b in batch], dtype=torch.long,
        )

    # Generic passthrough for anything else (e.g. video_latents views).
    known = set(collated)
    for k in set(sample) - known:
        vs = [b[k] for b in batch]
        if isinstance(vs[0], (np.ndarray, Tensor)):
            # Raw video frames (uint8) and their integer bin->frame index keep their dtype: float32 would quadruple the
            # host batch (B x 66 x 120 x 112 per camera) and the model converts on the GPU anyway.
            if isinstance(vs[0], np.ndarray) and vs[0].dtype.kind in "ui":
                collated[k] = torch.stack([torch.as_tensor(v) for v in vs])
            else:
                collated[k] = torch.stack([torch.as_tensor(v, dtype=torch.float32) for v in vs])
        else:
            collated[k] = vs
    return collated
