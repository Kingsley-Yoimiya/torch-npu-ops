# Copyright 2026 The xLLM Authors.
# SPDX-License-Identifier: Apache-2.0
"""Check shared launch constants without requiring an NPU."""

import ast
import re
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "python_name, cpp_name",
    [("_TILE", "kTile"), ("_GATHER_ELEMENTS", "kGatherElements")],
)
def test_dispatch_constants(python_name: str, cpp_name: str) -> None:
    # A grid computed with a larger tile than the compiled one loses tail rows.
    root = Path(__file__).resolve().parents[1]
    source = (root / "triton_src/dense_block_table.py").read_text()
    wrapper = (root / "torch_api/npu_triton_dense_block_table.cpp").read_text()
    assignments = {
        node.targets[0].id: node.value
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }
    value = ast.literal_eval(assignments[python_name])
    match = re.search(rf"constexpr\s+int\d+_t\s+{cpp_name}\s*=\s*(\d+);", wrapper)
    assert match is not None, f"Missing C++ dispatch constant {cpp_name}"
    assert value == int(match.group(1)), f"{python_name} differs from {cpp_name}"
