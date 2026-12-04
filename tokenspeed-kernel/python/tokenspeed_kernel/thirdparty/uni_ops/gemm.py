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

"""TokenSpeed module ownership for the uni-ops INT8 linear interface."""

import torch
import uni_ops
from uni_ops import prepare_weight_nz


class PreparedInt8Linear(torch.nn.Module):
    """Own prepared buffers while uni-ops prepares and computes their values."""

    def __init__(self, weight, weight_scale, *, output_dtype):
        super().__init__()
        if output_dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("INT8 linear output must be BF16 or FP16")
        self.output_dtype = output_dtype
        prepared, scales = uni_ops.prepare_int8_linear_weights(weight, weight_scale)
        self.register_buffer("weight", prepared, persistent=False)
        self.register_buffer("weight_scale", scales, persistent=False)

    def forward(self, x, *, bias=None, defer_dequant=False):
        return uni_ops.int8_linear(
            x,
            self.weight,
            self.weight_scale,
            output_dtype=self.output_dtype,
            bias=bias,
            defer_dequant=defer_dequant,
        )
