# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Numerical regression tests for the uni-ops INT8/NZ boundary."""

import pytest
import torch

pytest.importorskip("torch_npu")
from tokenspeed_kernel.ops.gemm.int8 import prepare_int8_linear, prepare_weight_nz


@pytest.mark.parametrize("rows", [0, 5])
def test_prequantized_linear_matches_integer_reference(rows):
    torch.manual_seed(11)
    codes = torch.randint(-20, 20, (rows, 64), dtype=torch.int8)
    weights = torch.randint(-20, 20, (32, 64), dtype=torch.int8)
    scales = torch.full((rows,), 0.125, dtype=torch.float32)
    weight_scales = torch.full((32, 1), 0.25, dtype=torch.float32)
    layer = prepare_int8_linear(
        weights.npu(), weight_scales.npu(), output_dtype=torch.bfloat16
    )
    result = layer((codes.npu(), scales.npu()))
    expected = ((codes.int() @ weights.int().T).float() * 0.03125).to(torch.bfloat16)
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
    deferred, returned_scales = layer((codes.npu(), scales.npu()), defer_dequant=True)
    torch.testing.assert_close(
        deferred.cpu(), codes.int() @ weights.int().T, rtol=0, atol=0
    )
    torch.testing.assert_close(returned_scales.cpu(), scales, rtol=0, atol=0)


def test_nz_transpose_preserves_values():
    import torch_npu

    logical = torch.arange(33 * 65, dtype=torch.int32).reshape(33, 65)
    prepared = prepare_weight_nz(logical.npu(), transpose=True)
    restored = torch_npu.npu_format_cast(prepared, 2)
    torch.testing.assert_close(restored.cpu(), logical.T.contiguous(), rtol=0, atol=0)


@pytest.mark.parametrize("offset", [0.0, 1.0])
def test_qk_adapter_preserves_weight_offset(offset):
    from tokenspeed_kernel.ops.layernorm.ascend import qk_rmsnorm

    q = torch.ones((2, 32), device="npu", dtype=torch.bfloat16)
    k = torch.ones((2, 48), device="npu", dtype=torch.bfloat16)
    weight = torch.ones(16, device="npu", dtype=torch.bfloat16)
    result = qk_rmsnorm(q, k, weight, weight, 1e-6, weight_offset=offset)
    for actual, source in zip(result, (q, k)):
        torch.testing.assert_close(
            actual.cpu(),
            torch.full(source.shape, 1 + offset, dtype=source.dtype),
            rtol=0,
            atol=0,
        )
