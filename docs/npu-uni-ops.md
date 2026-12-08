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

This branch integrates `snowdusky/tokenspeed`'s
`feat/v41-910b-qcp-main-1207` through `2338c621`, while retaining the uni-ops
provider boundary. Install the matching uni-ops provider exposing the prepared
INT8 and Q/K normalization APIs.

NZ preparation, INT8 input quantization/matmul and per-head Q/K normalization
are implemented and tested in uni-ops. TokenSpeed's third-party adapter only
owns prepared module buffers and forwards arguments. The Triton-Ascend shim
remains a TokenSpeed compatibility boundary; importing uni-ops does not apply
its global Triton patches.

NPU request positions and fused decode input preparation dispatch to
`uni_ops.ops.ds_v41.execution_metadata`. The host retains buffer allocation and
calling conventions; device arithmetic and Triton launches belong to uni-ops.
This applies to eager execution and captured NPU graphs.

## QCP integration

The integrated workspace recipe reserves per-query scratch for the maximum
local zigzag shard, including the remainder from every live request. Cache-write
metadata and gathered history remain sized for the complete span. See
[context parallelism](design/deepseek-v41-context-parallelism.md) for the ownership
contract and `test_model_qcp_workspace_shards_per_query_buffers` for the memory
and skewed-request regression cases.

Captured NPU graph updates retain inference mode and skip updates only when
TorchNPU explicitly reports an empty callback list. The existing uni-ops decode
input preparation and request-position paths remain in place.

NPU CPU affinity is host launch policy, independent of the operator provider.
Its implementation lives in `tokenspeed_kernel.cpu_affinity_npu`, including the
disposable ACL/DCMI probe, so enabling the upstream affinity policy does not
import the retired operator package. The host-planner tests run without an NPU;
real affinity inheritance requires Linux. `torch-npu-memory-saver` remains a
separate runtime dependency alongside uni-ops.

Generic legacy Ascend MHA and native decode-table registrations remain excluded,
as with the other retired registrations above. The model plugin owns its
attention and metadata registrations; this integration does not enable generic
legacy kernels for other Ascend models. The upstream batch-invariant portable
MHA implementation is retained for supported GPU platforms.
