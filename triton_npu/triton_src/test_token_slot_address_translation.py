# Copyright 2026 The xLLM Authors.
# SPDX-License-Identifier: Apache-2.0
"""Parity tests for the token slot address translation kernels."""

from __future__ import annotations

import pytest
import torch

import token_slot_address_translation as ts


def _npu_available() -> bool:
    return hasattr(torch, "npu") and torch.npu.is_available()


pytestmark = pytest.mark.skipif(not _npu_available(), reason="NPU is required")


def _reference(slots: torch.Tensor, mapping: torch.Tensor, block_size: int) -> torch.Tensor:
    """Independent CPU reference: integer division and remainder, no floats."""
    ids = slots.tolist()
    tables = mapping.tolist()
    rows = [tables] if mapping.dim() == 1 else tables
    result = []
    for table in rows:
        row = []
        for slot in ids:
            if slot < 0:
                row.append(-1)
            else:
                row.append(table[slot // block_size] * block_size + slot % block_size)
        result.append(row)
    tensor = torch.tensor(result, dtype=torch.int32)
    return tensor.reshape(-1) if mapping.dim() == 1 else tensor


def _inputs(tokens: int, layers: int, blocks: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    slots = torch.randint(-3, blocks * 4, (tokens,), generator=generator, dtype=torch.int32)
    slots = torch.where(slots < 0, torch.full_like(slots, -1), slots.clamp(0, blocks - 1))
    mapping = torch.randint(0, blocks, (layers, blocks), generator=generator, dtype=torch.int32)
    return slots, mapping


CASES = [
    (8, 1, 4, 4),
    (3, 1, 4, 4),
    (0, 2, 4, 4),
    (33, 3, 17, 1),
    (257, 3, 129, 17),
    (2, 2, 4, 128),
    (257, 1, 257, 128),
    (512, 8, 4096, 16),
    (8192, 4, 1024, 32),
]


@pytest.mark.parametrize("tokens,layers,blocks,block_size", CASES)
def test_matches_reference(tokens: int, layers: int, blocks: int, block_size: int) -> None:
    slots, mapping = _inputs(tokens, layers, blocks, seed=tokens + block_size)
    if layers == 1:
        mapping = mapping.reshape(blocks)
    expected = _reference(slots, mapping, block_size)
    actual = ts.token_slot_address_translation(slots.npu(), mapping.npu(), block_size).cpu()
    assert actual.shape == expected.shape
    assert torch.equal(actual, expected)


def test_high_int32_mapping_stays_exact() -> None:
    slots = torch.tensor([0, 1, -1], dtype=torch.int32, device="npu")
    mapping = torch.tensor([2147483646, 2147483647], dtype=torch.int32, device="npu")
    out = ts.token_slot_address_translation(slots, mapping, 1).cpu().tolist()
    assert out == [2147483646, 2147483647, -1]


def test_rejects_bad_arguments() -> None:
    slots = torch.zeros(4, dtype=torch.int32, device="npu")
    mapping = torch.zeros(8, dtype=torch.int32, device="npu")
    with pytest.raises(TypeError):
        ts.token_slot_address_translation(slots.to(torch.int64), mapping, 4)
    with pytest.raises(ValueError):
        ts.token_slot_address_translation(slots.cpu(), mapping, 4)
    with pytest.raises(ValueError):
        ts.token_slot_address_translation(slots, mapping, 0)
    with pytest.raises(ValueError):
        ts.token_slot_address_translation(slots, mapping, True)


def test_rejects_mapping_value_overflow() -> None:
    slots = torch.tensor([0], dtype=torch.int32, device="npu")
    mapping = torch.tensor([1073741824], dtype=torch.int32, device="npu")
    with pytest.raises(ValueError):
        ts.token_slot_address_translation(slots, mapping, 4)
