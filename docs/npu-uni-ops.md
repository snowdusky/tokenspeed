# DeepSeek V4.1 uni-ops deployment

This branch targets DeepSeek V4.1 on Ascend 910B with the model plugin's
`auto` numerical envelope and compact sampling. It retains the existing
8-rank prefill and 32-rank decode topology.

The kernel boundary uses uni-ops for NZ preparation, INT8 linear operations,
and normalization. Model-specific attention, MoE and sampling registrations
remain owned by the model plugin; retired generic Ascend registrations are
not installed into its registry. Other Ascend models and `ascend_full` sampling
are outside this branch's validated scope. GPU registrations are unchanged.

The NPU Triton import shim is under `thirdparty/triton_ascend` so common metadata
kernels do not import the retired NPU kernel distribution. The shim concerns
Triton-Ascend compatibility, not model arithmetic.

Validate INT8 codes, deferred INT32 results, empty inputs, and NZ transpose
using `tokenspeed-kernel/test/npu/test_uni_ops_linear.py`. Validate the final
model on a fresh server with legacy imports blocked. End-to-end responses do
not establish trainer alignment or bitwise equivalence for other envelopes.

This change targets the Ascend host revision `d4e5a123`. Install the matching
uni-ops provider exposing the prepared INT8 and Q/K normalization APIs.

NZ preparation, INT8 input quantization/matmul and per-head Q/K normalization
are implemented and tested in uni-ops. TokenSpeed's third-party adapter only
owns prepared module buffers and forwards arguments. The Triton-Ascend shim
remains a TokenSpeed compatibility boundary; importing uni-ops does not apply
its global Triton patches.

NPU request positions and fused decode input preparation dispatch to
`uni_ops.ops.ds_v41.execution_metadata`. The host retains buffer allocation and
calling conventions; device arithmetic and Triton launches belong to uni-ops.
This applies to eager execution and captured NPU graphs.
