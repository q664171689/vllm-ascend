# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

from vllm.v1.core.sched.output import SchedulerOutput


def test_phase_budget_and_rearm(monkeypatch):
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

    def step(*, new=False, cached_outputs=None):
        batch = SchedulerOutput.make_empty()
        if new:
            batch.scheduled_new_reqs.append(SimpleNamespace(req_id="p", num_computed_tokens=1, prompt_len=2))
            batch.num_scheduled_tokens["p"] = 1
        if cached_outputs is not None:
            batch.scheduled_cached_reqs.req_ids.append("c")
            batch.scheduled_cached_reqs.num_output_tokens.append(cached_outputs)
            batch.num_scheduled_tokens["c"] = 4
        batch.total_num_scheduled_tokens = sum(batch.num_scheduled_tokens.values())
        worker.execute_model(batch)
        if batch.total_num_scheduled_tokens:
            worker.sample_tokens(None)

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
