# SPDX-License-Identifier: Apache-2.0
"""Host-only snapshots of Qwen FIA inputs for one automatic profiling step."""

import json
from contextlib import contextmanager
from contextvars import ContextVar
from numbers import Integral
from pathlib import Path

# Scoped separately around execute_model and sample_tokens; RPCs need not
# share a Python context. Only an explicitly audited capture installs a value.
ACTIVE_AUDIT: ContextVar["AttentionLengths | None"] = ContextVar("attention_lengths", default=None)


class AttentionLengths:
    def __init__(self, trace, rank, phase, shape, scheduled_ids):
        self.trace = trace
        self.rank = rank
        self.phase = phase
        self.shape = shape
        self.scheduled_ids = frozenset(scheduled_ids)
        self.main_ids = ()
        self.draft_ids = ()
        self.main_layers = set()
        self.draft_layers = set()
        self.rounds = 0
        self.eager_round = 0
        self.events = []
        self.errors = []

    @contextmanager
    def activate(self):
        token = ACTIVE_AUDIT.set(self)
        try:
            yield
        finally:
            ACTIVE_AUDIT.reset(token)

    def draft_batch(self, ids, rounds):
        if self.draft_ids:
            self.errors.append("Multiple draft proposals in one capture")
        self.draft_ids = tuple(ids)
        # Even a zero-token proposal in the AR loop runs the draft-prefill forward.
        self.rounds = max(1, rounds)
        self.eager_round = 1

    def graph(self, tasks, first_round):
        for task in tasks:
            layer = getattr(task.provider, "layer_name", None)
            if layer in self.main_layers or layer in self.draft_layers:
                self.record(layer, first_round + task.provider_index, task.kwargs, "graph_update")
            elif any(key in task.kwargs for key in ("actual_seq_lengths_kv", "actual_seq_kvlen", "context_lens")):
                self.errors.append(f"Graph contains an unregistered attention layer: {layer}")

    def record(self, layer, draft_round, kwargs, path):
        ids = self.draft_ids if draft_round else self.main_ids
        q = kwargs.get("actual_seq_lengths", kwargs.get("actual_seq_qlen"))
        kv = kwargs.get("actual_seq_lengths_kv", kwargs.get("actual_seq_kvlen"))
        if (
            kwargs.get("input_layout") != "TND"
            or "block_table" not in kwargs
            or not isinstance(q, (list, tuple))
            or not isinstance(kv, (list, tuple))
        ):
            self.errors.append(f"Unsupported FIA length source or layout: {layer}, round {draft_round}")
            return
        # Freeze mutable host arrays before another forward reuses them.
        # Only live request rows participate. Differences, validation, JSON
        # and all filesystem work happen after the native profiler has stopped.
        n = len(ids)
        self.events.append((layer, draft_round, path, tuple(q[:n]), tuple(kv[:n]), kwargs["block_table"] is None))

    def report(self, completed):
        errors = list(self.errors)
        if not completed:
            errors.append("Worker step or profiler export did not complete")
        if not self.main_layers or not self.main_ids or self.rounds is None:
            errors.append("Missing target batch, target attention layers or draft proposal")
        if self.rounds and not self.draft_layers:
            errors.append("No draft attention layer registered")
        for ids in (self.main_ids, self.draft_ids) if self.rounds else (self.main_ids,):
            if len(ids) != len(self.scheduled_ids) or set(ids) != self.scheduled_ids:
                errors.append("Runner request IDs do not match the scheduled requests")
        expected = {(layer, 0) for layer in self.main_layers}
        expected.update((layer, i) for layer in self.draft_layers for i in range(1, (self.rounds or 0) + 1))
        seen = set()
        calls = []
        for layer, stage, path, q, kv, dense_kv in self.events:
            ids = self.draft_ids if stage else self.main_ids
            key = (layer, stage)
            if key not in expected or key in seen:
                errors.append(f"Unexpected or duplicate attention call: {key}")
            seen.add(key)
            if len(q) != len(ids) or len(kv) != len(ids):
                errors.append(f"Missing real request rows: {key}")
                continue
            if any(isinstance(v, bool) or not isinstance(v, Integral) for vector in (q, kv) for v in vector):
                errors.append(f"Length is not a host integer: {key}")
                continue
            rows = {}
            for i, rid in enumerate(ids):
                q_len = int(q[i]) - (int(q[i - 1]) if i else 0)
                kv_len = int(kv[i]) - (int(kv[i - 1]) if i and dense_kv else 0)
                if not 0 < q_len <= kv_len:
                    errors.append(f"Invalid Q/KV lengths: {key}, request {rid}")
                rows[rid] = [q_len, kv_len]
            calls.append({"round": stage, "layer": layer, "source": path, "requests": rows})
        for key in sorted(expected - seen):
            errors.append(f"Missing attention call: {key}")
        return {
            "schema": 1,
            "trace": self.trace,
            "rank": self.rank,
            "phase": self.phase,
            "shape": self.shape,
            "length_fields": ["q_len", "kv_len"],
            "request_ids": self.main_ids,
            "main_layers": sorted(self.main_layers),
            "draft_layers": sorted(self.draft_layers),
            "mtp_rounds": self.rounds,
            "calls": calls,
            "errors": errors,
        }


class AuditedProfile:
    def __init__(self, profiler, audit, directory):
        self.profiler = profiler
        self.audit = audit
        self.path = Path(directory) / (audit.trace + ".attention.json")

    def start(self):
        self.profiler.start()

    def stop(self, completed):
        self.profiler.stop()
        report = self.audit.report(completed)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)
