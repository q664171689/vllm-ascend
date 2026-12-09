# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from vllm.v1.core.sched.output import SchedulerOutput


@pytest.fixture
def auto_profile_worker(monkeypatch):
    from vllm_ascend.profiler.torch_npu_profiler import TorchNPUProfilerWrapper
    from vllm_ascend.worker import worker as workers

    worker = object.__new__(workers.NPUWorker)
    worker.rank = 0
    worker.profiler_config = SimpleNamespace(profiler="torch")
    worker.profiler = worker._auto_capture = worker._auto_profile_rank = None
    worker._pp_send_work = []
    worker.use_v2_model_runner = False
    worker.log_memory_stats = Mock()
    worker.model_runner = Mock(is_pooling_model=False)
    worker.model_runner.execute_model.return_value = None
    monkeypatch.setattr(workers, "get_ascend_config", lambda: SimpleNamespace(msmonitor_use_daemon=False))
    monkeypatch.setattr(workers, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True))
    monkeypatch.setattr(workers, "_attach_profiling_chunk_execution_time", Mock())
    monkeypatch.setattr("vllm.distributed.utils.get_worker_rank_suffix", lambda global_rank: "rank0")
    captures = []

    def make_profiler(config, name):
        capture = Mock()
        captures.append((name.split("_")[0], capture))
        return capture

    monkeypatch.setattr(TorchNPUProfilerWrapper, "_create_profiler", staticmethod(make_profiler))

    def step(*, new=False, cached_outputs=None, context=16, draft=3):
        batch = SchedulerOutput.make_empty()
        if new:
            batch.scheduled_new_reqs.append(SimpleNamespace(req_id="p", num_computed_tokens=1, prompt_len=2))
            batch.num_scheduled_tokens["p"] = 1
        if cached_outputs is not None:
            batch.scheduled_cached_reqs.req_ids.append("c")
            batch.scheduled_cached_reqs.num_output_tokens.append(cached_outputs)
            batch.scheduled_cached_reqs.num_computed_tokens.append(context)
            batch.num_scheduled_tokens["c"] = 4
            batch.scheduled_spec_decode_tokens["c"] = list(range(draft))
        batch.total_num_scheduled_tokens = sum(batch.num_scheduled_tokens.values())
        worker.execute_model(batch)
        if batch.total_num_scheduled_tokens:
            worker.sample_tokens(None)

    return worker, step, captures


def test_phase_budget_and_rearm(auto_profile_worker):
    worker, step, captures = auto_profile_worker
    worker.set_auto_profile(True, 3)
    step()
    step(cached_outputs=0)
    step(new=True, cached_outputs=1)
    worker.set_auto_profile(True, 10)
    step(cached_outputs=2)
    step(cached_outputs=3)
    assert [phase for phase, _ in captures] == ["prefill", "mixed", "decode"]
    worker.set_auto_profile(False)
    step(new=True)
    worker.set_auto_profile(True, 1)
    step(new=True)
    step(cached_outputs=1)
    assert [phase for phase, _ in captures] == ["prefill", "mixed", "decode", "prefill"]
    for _, capture in captures:
        capture.start.assert_called_once_with()
        capture.stop.assert_called_once_with()


@pytest.mark.parametrize("phase", ["prefill", "decode", "mixed"])
def test_exact_phase_filter(auto_profile_worker, phase):
    worker, step, captures = auto_profile_worker
    worker.set_auto_profile(True, 1, phase)
    # A repeated enable leaves the armed filter and budget in place.
    worker.set_auto_profile(True, 0)
    step()
    for _ in range(2):
        step(new=True, cached_outputs=1)
        step(cached_outputs=0)
        step(cached_outputs=1)
    assert [name for name, _ in captures] == [phase]
    captures[0][1].stop.assert_called_once_with()

    worker.set_auto_profile(False)
    worker.set_auto_profile(True, 0, "decode")
    step(new=True)
    step(cached_outputs=1)
    step(cached_outputs=2)
    assert [name for name, _ in captures] == [phase, "decode", "decode"]


def test_exact_scheduler_shape(auto_profile_worker):
    worker, step, captures = auto_profile_worker
    # Reference shape includes a new request and a cached speculative request.
    shape = [{"count": 1, "q": 1, "context": 1, "draft": 0}, {"count": 1, "q": 4, "context": 16, "draft": 3}]
    worker.set_auto_profile(True, 1, phase="mixed", batch_size=2, shape=shape)
    step(cached_outputs=2)
    step(new=True, cached_outputs=2, context=15)
    step(new=True, cached_outputs=2, draft=2)
    assert captures == []
    step(new=True, cached_outputs=2)
    step(new=True, cached_outputs=2)
    assert [name for name, _ in captures] == ["mixed"]


def test_replay_shape_on_second_worker(monkeypatch):
    from vllm_ascend.profiler import torch_npu_profiler as prof

    create = Mock()
    log = Mock()
    monkeypatch.setattr(prof.TorchNPUProfilerWrapper, "_create_profiler", staticmethod(create))
    monkeypatch.setattr(prof, "logger", log)

    def batch(ids, contexts):
        output = SchedulerOutput.make_empty()
        cached = output.scheduled_cached_reqs
        cached.req_ids.extend(ids)
        cached.num_computed_tokens.extend(contexts)
        cached.num_output_tokens.extend([1] * len(ids))
        output.num_scheduled_tokens = dict.fromkeys(ids, 4)
        output.scheduled_spec_decode_tokens = {rid: [1, 2, 3] for rid in ids}
        return output

    capture = prof.TorchNPUProfilerWrapper.for_scheduled_step
    assert capture(None, batch(["a", "b"], [304, 304]), "rank0", "decode", 2) is create.return_value
    replay = json.loads(log.info.call_args.args[-1])
    assert replay["phase"] == "decode"
    assert replay["shape"] == [{"count": 2, "q": 4, "context": 304, "draft": 3}]
    assert capture(None, batch(["x", "y"], [303, 305]), "rank0", replay["phase"], shape=replay["shape"]) is None
    assert (
        capture(None, batch(["x", "y"], [304, 304]), "rank0", replay["phase"], shape=replay["shape"])
        is create.return_value
    )
    assert create.call_count == 2


def test_attention_sidecar_tracks_execute_and_sample(auto_profile_worker, tmp_path):
    from vllm_ascend.profiler.attention_lengths import ACTIVE_AUDIT

    worker, step, captures = auto_profile_worker
    worker.use_v2_model_runner = True
    worker.profiler_config.torch_profiler_dir = str(tmp_path)
    worker.model_runner.prepare_attention_audit.side_effect = lambda audit: audit.main_layers.add("main")

    def execute(*args):
        audit = ACTIVE_AUDIT.get()
        assert audit is not None
        audit.main_ids = ("c",)
        audit.record(
            "main",
            0,
            {"actual_seq_lengths": [4], "actual_seq_lengths_kv": [20], "input_layout": "TND", "block_table": True},
            "eager",
        )

    def sample(*args):
        audit = ACTIVE_AUDIT.get()
        assert audit is not None and len(audit.events) == 1
        audit.draft_layers = {"mtp"}
        audit.draft_batch(["c"], 1)
        audit.record(
            "mtp",
            1,
            {"actual_seq_lengths": [4], "actual_seq_lengths_kv": [20], "input_layout": "TND", "block_table": True},
            "eager",
        )

    worker.model_runner.execute_model.side_effect = execute
    worker.model_runner.sample_tokens.side_effect = sample
    worker.set_auto_profile(True, 1, phase="decode", verify_attention=True)
    step(cached_outputs=2)
    assert ACTIVE_AUDIT.get() is None
    [path] = list(tmp_path.glob("*.attention.json"))
    doc = json.loads(path.read_text())
    assert doc["trace"] + ".attention.json" == path.name
    assert doc["errors"] == [] and [c["round"] for c in doc["calls"]] == [0, 1]
    captures[0][1].stop.assert_called_once_with()
