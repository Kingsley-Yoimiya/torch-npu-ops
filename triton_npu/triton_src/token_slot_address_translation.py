# Copyright 2026 The xLLM Authors.
# SPDX-License-Identifier: Apache-2.0
"""Token slot to flattened page address translation for Ascend NPUs."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

INT32_MAX = 2**31 - 1
LARGE_ELEMENTS = 32768
BLOCK = 1024


@triton.jit(do_not_specialize=["tokens", "blocks", "page", "shift"])
def token_slot_translate_kernel(
    slots,
    mapping,
    output,
    tokens,
    blocks,
    page,
    shift,
    BLOCK: tl.constexpr,
):
    """Fused path: one program covers BLOCK tokens of one layer.

    ``page`` and ``shift`` stay runtime scalars so a single compiled binary
    serves every block size; only BLOCK is a compile-time constant.
    """
    pid = tl.program_id(0)
    layer = tl.program_id(1)
    index = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = index < tokens
    slot = tl.load(slots + index, valid, other=-1)
    safe = tl.maximum(slot, 0)
    logical = safe >> shift
    offset = safe & (page - 1)
    page_id = tl.load(
        mapping + layer.to(tl.int64) * blocks + logical,
        valid & (slot >= 0),
        other=0,
    )
    tl.store(
        output + layer.to(tl.int64) * tokens + index,
        tl.where(slot < 0, -1, page_id * page + offset),
        valid,
    )


@triton.jit(do_not_specialize=["tokens", "shift"])
def token_slot_indices_kernel(
    slots,
    indices,
    tokens,
    shift,
    BLOCK: tl.constexpr,
):
    """Emit INT64 logical page indices for the native gather path."""
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = index < tokens
    slot = tl.load(slots + index, valid, other=0)
    # Use an explicit shift: do not rely on approximate integer division lowering.
    logical = tl.maximum(slot, 0) >> shift
    tl.store(indices + index, logical.to(tl.int64), valid)


def validate(
    slots: torch.Tensor, mapping: torch.Tensor, block_size: int
) -> tuple[int, int, bool]:
    """Check the operator contract once, before any device work."""
    if not isinstance(slots, torch.Tensor) or not isinstance(mapping, torch.Tensor):
        raise TypeError("slots and mapping must be torch tensors")
    if type(block_size) is not int or block_size < 1 or block_size > INT32_MAX:
        raise ValueError("block_size must be an int in [1, INT32_MAX]")
    for name, tensor in (("slots", slots), ("mapping", mapping)):
        if tensor.dtype != torch.int32:
            raise TypeError(f"{name} must be int32")
        if tensor.device.type != "npu":
            raise ValueError(f"{name} must be on NPU")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if tensor.device != slots.device:
            raise ValueError("slots and mapping must be on the same device")
        if tensor.numel() > INT32_MAX:
            raise ValueError(f"{name} must be int32-indexable")
    if slots.dim() != 1:
        raise ValueError("slots must be 1-D")
    if mapping.dim() not in (1, 2) or mapping.shape[-1] < 1:
        raise ValueError("mapping must be [B] or [L, B] with B >= 1")
    layers = 1 if mapping.dim() == 1 else mapping.shape[0]
    blocks = mapping.shape[-1]
    if layers < 1:
        raise ValueError("layer count must be at least 1")
    slot_values = slots.cpu().tolist()
    rows = [mapping.cpu().tolist()] if mapping.dim() == 1 else mapping.cpu().tolist()
    if any(value < 0 for row in rows for value in row):
        raise ValueError("mapping must be non-negative")
    if max(value for row in rows for value in row) * block_size + block_size - 1 > INT32_MAX:
        raise ValueError("mapping values must satisfy M * block_size + block_size - 1 <= INT32_MAX")
    if any((value // block_size) >= blocks for value in slot_values if value >= 0):
        raise ValueError("slots must stay inside the mapping")
    return layers, blocks, mapping.dim() == 1


def token_slot_address_translation(
    slots: torch.Tensor, mapping: torch.Tensor, block_size: int
) -> torch.Tensor:
    """Translate packed token slots into flattened KV cache page addresses."""
    layers, blocks, single = validate(slots, mapping, block_size)
    tokens = slots.numel()
    shape = (tokens,) if single else (layers, tokens)
    if tokens == 0:
        return torch.empty(shape, dtype=torch.int32, device=slots.device)
    power_of_two = (block_size & (block_size - 1)) == 0
    shift = block_size.bit_length() - 1
    table = mapping.reshape(layers, blocks)
    if not power_of_two:
        flat = slots.to(torch.int64)
        safe = flat.clamp_min(0)
        logical = safe // block_size
        output = table.index_select(1, logical) * block_size
        output = output + (safe % block_size).reshape(1, -1)
        output = torch.where(flat.reshape(1, -1) < 0, -1, output).to(torch.int32)
        return output.reshape(shape)
    grid = (triton.cdiv(tokens, BLOCK),)
    if tokens * layers >= LARGE_ELEMENTS:
        indices = torch.empty((tokens,), dtype=torch.int64, device=slots.device)
        token_slot_indices_kernel[grid](slots, indices, tokens, shift, BLOCK=BLOCK)
        output = table.index_select(1, indices)
        output.mul_(block_size).add_(torch.bitwise_and(slots, block_size - 1).reshape(1, -1))
        output.masked_fill_(slots.reshape(1, -1) < 0, -1)
        return output.reshape(shape) if single else output
    output = torch.empty(shape, dtype=torch.int32, device=slots.device)
    token_slot_translate_kernel[(grid[0], layers)](
        slots, mapping, output, tokens, blocks, block_size, shift, BLOCK=BLOCK
    )
    return output
