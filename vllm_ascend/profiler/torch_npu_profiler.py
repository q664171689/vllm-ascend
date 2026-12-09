#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

import json
from contextlib import suppress
from itertools import groupby
from time import time_ns
from typing import Any

import torch_npu
from vllm.config import ProfilerConfig
from vllm.logger import logger
from vllm.profiler.wrapper import WorkerProfiler

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.profiler.attention_lengths import AttentionLengths, AuditedProfile


class TorchNPUProfilerWrapper(WorkerProfiler):
    """Subclass of vLLM ``WorkerProfiler`` that wires in ``torch_npu.profiler``."""

    def __init__(self, profiler_config: ProfilerConfig, trace_name: str) -> None:
        super().__init__(profiler_config)
        self.profiler: Any = self._create_profiler(profiler_config, trace_name)

    @staticmethod
    def _create_profiler(profiler_config: ProfilerConfig, trace_name: str) -> Any:
        if profiler_config.profiler != "torch":
            raise RuntimeError(f"Unrecognized profiler: {profiler_config.profiler}")
        if not profiler_config.torch_profiler_dir:
            raise RuntimeError("torch_profiler_dir cannot be empty.")
        msmonitor_use_daemon = False
        with suppress(RuntimeError):
            msmonitor_use_daemon = get_ascend_config().msmonitor_use_daemon
        if msmonitor_use_daemon:
            raise RuntimeError(
                "additional_config.msmonitor_use_daemon and torch profiler cannot be enabled at the same time."
            )

        experimental_config = torch_npu.profiler._ExperimentalConfig(
            export_type=torch_npu.profiler.ExportType.Text,
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
            msprof_tx=False,
            aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
            l2_cache=False,
            op_attr=False,
            data_simplification=True,
            record_op_args=False,
            gc_detect_threshold=None,
        )

        return torch_npu.profiler.profile(
            activities=[
                torch_npu.profiler.ProfilerActivity.CPU,
                torch_npu.profiler.ProfilerActivity.NPU,
            ],
            with_stack=False,
            profile_memory=profiler_config.torch_profiler_with_memory,
            # NOTE: torch_npu.profiler.with_modules is equivalent to torch.profiler.with_stack.
            # The with_stack option in torch_npu.profiler introduces significant time overhead.
            with_modules=profiler_config.torch_profiler_with_stack,
            experimental_config=experimental_config,
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
                profiler_config.torch_profiler_dir,
                worker_name=trace_name,
            ),
        )

    @property
    def session_active(self) -> bool:
        return self._active

    @classmethod
    def for_scheduled_step(
        cls,
        config,
        scheduler_output,
        rank_suffix,
        phase_filter=None,
        batch_size=None,
        shape=None,
        verify_attention=False,
    ):
        """Construct a capture only for a nonempty batch matching the requested phase."""
        cached = scheduler_output.scheduled_cached_reqs
        new = {req.req_id: req for req in scheduler_output.scheduled_new_reqs}
        scheduled = [(req_id, q) for req_id, q in scheduler_output.num_scheduled_tokens.items() if q > 0]
        if not scheduled or (batch_size is not None and len(scheduled) != batch_size):
            return None
        phases = set()
        for req_id, _ in scheduled:
            if req_id in new:
                req = new[req_id]
                prefill = req.num_computed_tokens < req.prompt_len
            else:
                prefill = cached.is_context_phase(req_id)
            phases.add("prefill" if prefill else "decode")
        phase = "mixed" if len(phases) == 2 else phases.pop()
        if phase_filter is not None and phase != phase_filter:
            return None
        context = dict(zip(cached.req_ids, cached.num_computed_tokens))
        context.update((req_id, req.num_computed_tokens) for req_id, req in new.items())
        drafts = scheduler_output.scheduled_spec_decode_tokens
        dimensions = ((q, context[req_id], len(drafts.get(req_id, ()))) for req_id, q in scheduled)
        observed = [
            {"count": sum(1 for _ in group), "q": q, "context": ctx, "draft": draft}
            for (q, ctx, draft), group in groupby(dimensions)
        ]
        if shape is not None and observed != shape:
            return None
        name = f"{phase}_{time_ns()}_{rank_suffix}"
        replay = {"enabled": True, "phase": phase, "max_captures": 1, "shape": observed}
        if verify_attention:
            replay["verify_attention"] = True
        logger.info("Auto-profile matched %s replay_json=%s", name, json.dumps(replay, separators=(",", ":")))
        profiler = cls._create_profiler(config, name)
        if verify_attention:
            audit = AttentionLengths(name, rank_suffix, phase, observed, (rid for rid, _ in scheduled))
            return AuditedProfile(profiler, audit, config.torch_profiler_dir)
        return profiler

    def _start(self) -> None:
        self.profiler.start()

    def _stop(self) -> None:
        self.profiler.stop()

    def _profiler_step(self) -> bool:
        return True
