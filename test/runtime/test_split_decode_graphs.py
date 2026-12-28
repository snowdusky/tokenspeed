"""CPU-level contracts for split target/draft decode graphs."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

try:
    from tokenspeed.runtime.execution.context import ForwardOutputLayout
    from tokenspeed.runtime.execution.drafter.base import BaseDrafter
    from tokenspeed.runtime.execution.forward_step import ForwardStepRunner
    from tokenspeed.runtime.moe.source_rows import MoESourceRows
except ImportError as exc:  # pragma: no cover - optional runtime dependencies
    pytest.skip(f"tokenspeed runtime dependencies unavailable: {exc}", allow_module_level=True)


class _SplitDrafter(BaseDrafter):
    def __init__(self, width: int = 6, block_size: int = 5):
        super().__init__(width, block_size)
        self.block_size = block_size
        self.capture_bs = None
        self.replayed = []
        self.marked_rows = []
        self.replay_raises = False
        self.events = []

    @property
    def supports_split_decode_graphs(self) -> bool:
        return True

    @property
    def draft_tokens_per_req(self) -> int:
        return self.block_size

    def set_decode_capture_batch_sizes(self, batch_sizes: tuple[int, ...]) -> None:
        self.capture_bs = tuple(batch_sizes)

    def decode_graph_target_query_capacities(self, variant, max_bs):
        if variant == "sharded":
            return (6, 12, 16, 18, 20, 24, 30, 32, 36, 40, 42, 48, 54, 56, 60)
        return (6, 12, 24, 36, 48, 60)

    def prepare_split_decode_layout(self, ctx, *, actual_bs, draft_bs, max_target_bs):
        self.events.append("prepare_split_decode_layout")
        return draft_bs * self.spec_num_tokens, min(
            draft_bs * self.spec_num_tokens, max_target_bs
        )

    def mark_packed_verify_rows(self, rows_buf, *, bs):
        self.marked_rows.append((rows_buf.shape[0], bs))

    def replay_split_decode_graphs(
        self,
        target_graph,
        draft_graph,
        *,
        bs,
        graph_bs,
        target_req_bs,
        query_tokens,
    ):
        self.replayed.append((bs, graph_bs, target_req_bs, query_tokens))
        if self.replay_raises:
            raise RuntimeError("injected replay error")
        target_graph.replay()
        draft_graph.replay()

    def run(self, *args, **kwargs):
        raise AssertionError("legacy draft path is not used by these tests")

    def draft(self, *args, **kwargs):
        raise AssertionError


class _PlainDrafter(BaseDrafter):
    def run(self, *args, **kwargs):
        return torch.empty(0, dtype=torch.int32)

    def draft(self, *args, **kwargs):
        return None


class _RecordingGraph:
    def __init__(self, name: str):
        self.name = name
        self.updates = []
        self.replays = 0

    def update(self, *, cpu_update_input):
        self.updates.append(cpu_update_input)

    def replay(self):
        self.replays += 1


class _RecordingSourceRows:
    def __init__(self):
        self.uploads = []

    def upload_scattered(self, padded_tokens, global_num_tokens):
        self.uploads.append((padded_tokens, list(global_num_tokens)))


def _runner_for_plan(max_bs=10, width=6):
    runner = ForwardStepRunner.__new__(ForwardStepRunner)
    runner.disable = False
    runner.max_capture_bs = max_bs
    runner.capture_bs = list(range(1, max_bs + 1))
    runner.max_tokens_per_req = width
    runner.drafter = _SplitDrafter(width)
    runner.sampling_backend = SimpleNamespace(
        cuda_graph_capture_variants=lambda _width: ("sharded", "default"),
        cuda_graph_replay_variant=lambda _width: "sharded",
    )
    runner.split_decode_graphs = True
    return runner


def _split_runtime_runner(*, device: str = "npu", replay_variant: str = "sharded"):
    runner = _runner_for_plan(max_bs=10, width=6)
    runner.drafter.events = []
    runner.capture_bs = [1, 2, 4, 6, 8, 10]
    runner.device = device
    runner._graph_debug = False
    runner.device_module = SimpleNamespace(synchronize=lambda _dev: None)
    runner.dp_size = 1
    runner.dp_local_graph = False
    runner.world_size = 2
    runner.config = SimpleNamespace(max_req_pool_size=64)
    runner.attn_backend = SimpleNamespace(requires_npu_graph_update=True)
    runner.runtime_states = None
    runner.input_buffers = SimpleNamespace(
        req_pool_indices_buf=torch.arange(16, dtype=torch.int64),
        state_write_req_pool_indices_buf=torch.arange(16, dtype=torch.int64),
        seq_lens_buf=torch.arange(100, 116, dtype=torch.int32),
    )
    runner.target_moe_source_rows = (_RecordingSourceRows(),)
    runner.draft_moe_source_rows = (_RecordingSourceRows(),)
    runner.moe_source_rows = runner.target_moe_source_rows + runner.draft_moe_source_rows
    runner._expert_load_rows = SimpleNamespace(
        rows=lambda q: torch.empty(q, dtype=torch.int32),
        cleared=0,
        clear=lambda: None,
    )
    runner.deepep_adapter = SimpleNamespace(replay=lambda: None)
    def prepare_decode_metadata(*args, **kwargs):
        runner.drafter.events.append("_prepare_decode_metadata")

    runner._prepare_decode_metadata = prepare_decode_metadata
    runner._prepare_request_token_history_graph_inputs = lambda **kwargs: None
    runner._prepare_sampling_capture = lambda **kwargs: None
    runner._init_capture_metadata = lambda *args, **kwargs: None
    runner.sampling_backend = SimpleNamespace(
        cuda_graph_capture_variants=lambda _width: ("sharded", "default"),
        cuda_graph_replay_variant=lambda _width: replay_variant,
    )
    t_graph = _RecordingGraph("target")
    d_graph = _RecordingGraph("draft")
    runner.target_graphs = {("sharded", 24): t_graph}
    runner.target_output_buffers = {
        ("sharded", 24): (
            torch.arange(60, dtype=torch.int32),
            torch.ones(10, dtype=torch.int32),
            None,
            None,
            None,
        )
    }
    runner.draft_graphs = {4: d_graph}
    runner.last_graph_bs = None
    return runner, t_graph, d_graph


def test_capture_plan_has_hardware_target_buckets_and_draft_ladder():
    runner = _runner_for_plan()
    plan = runner.capture_plan
    assert len(plan["sharded"]) == 15
    assert len(plan["default"]) == 6
    assert len(plan["draft"]) == 10
    assert sum(map(len, plan.values())) == 31


def test_capture_plan_generalizes_verify_width():
    runner = _runner_for_plan(width=4)
    runner.drafter = _SplitDrafter(4, block_size=3)
    runner.max_tokens_per_req = 4
    runner.drafter.decode_graph_target_query_capacities = lambda variant, max_bs: (
        tuple(range(4, max_bs * 4 + 1, 4))
        if variant == "default"
        else (4, 8, 16, 20, 24, 28, 32, 36, 40)
    )
    assert runner.capture_plan["default"][0] == 40
    assert runner.capture_plan["default"][-1] == 4
    assert all(q % 4 == 0 for q in runner.capture_plan["default"])


def test_base_drafter_defaults_preserve_monolithic_compatibility():
    drafter = _SplitDrafter()
    assert drafter.supports_split_decode_graphs is True
    assert drafter.draft_tokens_per_req == 5
    plain = _PlainDrafter(6)
    assert plain.supports_split_decode_graphs is False
    assert plain.draft_tokens_per_req == 5
    assert plain.decode_graph_target_request_capacity(24, 10) == 10


def test_run_split_decode_graph_updates_npu_lengths_and_source_rows():
    runner, t_graph, d_graph = _split_runtime_runner(device="npu", replay_variant="sharded")
    live_layout = ForwardOutputLayout(0, 0, 3, 6)
    ctx = SimpleNamespace(
        bs=3,
        input_num_tokens=18,
        output_layout=live_layout,
        forward_mode=SimpleNamespace(is_idle=lambda: False),
    )

    def settle():
        runner.drafter.events.append("settle")

    out = runner._run_split_decode_graph(3, ctx, block_tables={}, settle=settle)
    assert t_graph.replays == 1
    assert d_graph.replays == 1
    assert len(t_graph.updates) == 1
    assert len(d_graph.updates) == 1
    assert len(t_graph.updates[0][0]["actual_seq_lengths_kv"]) == 10
    assert len(d_graph.updates[0][0]["actual_seq_lengths_kv"]) == 4
    assert runner.target_moe_source_rows[0].uploads == [(24, [24, 24])]
    assert runner.draft_moe_source_rows[0].uploads == [(20, [20, 20])]
    # Padded slots [3:10] must be set to sentinel=64, seq_lens=1.
    assert runner.input_buffers.req_pool_indices_buf[3:10].tolist() == [64] * 7
    assert runner.input_buffers.state_write_req_pool_indices_buf[3:10].tolist() == [64] * 7
    assert runner.input_buffers.seq_lens_buf[3:10].tolist() == [1] * 7
    # Context must be restored after replay.
    assert ctx.bs == 3
    assert ctx.output_layout is live_layout
    assert runner.last_graph_bs == 4
    assert out[1].shape == (3,)
    assert runner.drafter.events[:3] == [
        "settle",
        "prepare_split_decode_layout",
        "_prepare_decode_metadata",
    ]


def test_run_split_decode_graph_rejects_missing_variant_and_restores_ctx():
    runner, _, _ = _split_runtime_runner(device="cpu", replay_variant="default")
    live_layout = ForwardOutputLayout(0, 0, 3, 6)
    ctx = SimpleNamespace(
        bs=3,
        input_num_tokens=18,
        output_layout=live_layout,
        forward_mode=SimpleNamespace(is_idle=lambda: False),
    )
    with pytest.raises(RuntimeError, match="variant='default'"):
        runner._run_split_decode_graph(3, ctx, block_tables={}, settle=lambda: None)
    assert ctx.bs == 3
    assert ctx.output_layout is live_layout


def test_run_split_decode_graph_restores_ctx_on_replay_exception():
    runner, _, _ = _split_runtime_runner(device="cpu", replay_variant="sharded")
    runner.drafter.replay_raises = True
    live_layout = ForwardOutputLayout(0, 0, 3, 6)
    ctx = SimpleNamespace(
        bs=3,
        input_num_tokens=18,
        output_layout=live_layout,
        forward_mode=SimpleNamespace(is_idle=lambda: False),
    )
    with pytest.raises(RuntimeError, match="injected replay error"):
        runner._run_split_decode_graph(3, ctx, block_tables={}, settle=lambda: None)
    assert ctx.bs == 3
    assert ctx.output_layout is live_layout


def test_profile_metadata_updates_npu_graph_lengths():
    runner, t_graph, d_graph = _split_runtime_runner(device="npu", replay_variant="sharded")
    with runner.decode_target_profile_metadata(
        target_req_bs=10, query_tokens=24, variant="sharded", block_tables={}
    ) as prepare:
        prepare()
    with runner.decode_draft_profile_metadata(bs=4, block_tables={}) as prepare:
        prepare()
    assert len(t_graph.updates) == 1
    assert len(d_graph.updates) == 1


def test_moe_source_rows_publish_overwrites_external_device_mutation():
    mapping = SimpleNamespace(
        world_size=2,
        moe=SimpleNamespace(tp_ep_group=(0, 1)),
    )
    rows = MoESourceRows(mapping, device="cpu", max_rows_per_rank=64)
    rows.publish((12, 12))
    assert rows.source_token_counts.tolist() == [12, 12]
    # Simulate an external calibration path mutating device storage then
    # restoring Python-side counts without restoring the tensor.
    saved = rows.counts
    rows.source_token_counts.fill_(60)
    rows.counts = saved
    rows.publish((12, 12))
    assert rows.source_token_counts.tolist() == [12, 12]


def test_split_capture_ladders_include_split_round_series():
    from tokenspeed.runtime.execution.cudagraph_memory import estimate_cudagraph_memory

    runner = _runner_for_plan()
    ladders = runner.capture_ladders(entries=5)
    assert "decode:split-round" in ladders
    assert ladders["decode:split-round"].widths == (1,)
    assert ladders["decode:split-round"].sampled == (0,)
    samples = {
        name: [1024] * len(ladder.sampled) for name, ladder in ladders.items()
    }
    estimate = estimate_cudagraph_memory(samples, ladders)
    assert "decode:split-round" in estimate.series
    assert estimate.series["decode:split-round"].measured == 1024
    assert estimate.series["decode:split-round"].unsampled == 0
