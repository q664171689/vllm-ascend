# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from examples.qwen35_profiling.compare_attention import compare, main
from vllm_ascend.profiler.attention_lengths import ACTIVE_AUDIT, AttentionLengths, AuditedProfile


def fia(q, kv, paged=True):
    return {
        "actual_seq_lengths": q,
        "actual_seq_lengths_kv": kv,
        "input_layout": "TND",
        "block_table": object() if paged else None,
    }


def task(layer, index, kwargs):
    return SimpleNamespace(provider=SimpleNamespace(layer_name=layer), provider_index=index, kwargs=kwargs)


def profile(ids=("a", "b"), reverse=False, change=0):
    a, b = ids
    audit = AttentionLengths("trace", "rank0", "decode", [], ids)
    audit.main_layers = {"main.attn"}
    audit.draft_layers = {"mtp.attn"}
    audit.main_ids = (b, a) if reverse else (a, b)
    q, kv = ([1, 5, 9], [51, 105, 0]) if reverse else ([4, 5, 9], [105, 51, 0])
    audit.graph([task("main.attn", 0, fia(q, kv))], 0)
    q.clear()
    kv.clear()
    # Draft batch order may differ from target order.
    audit.draft_batch((a, b), 3)
    audit.record("mtp.attn", 1, fia([4, 5], [105, 51]), "eager")
    audit.graph([task("mtp.attn", 0, fia([1, 2], [106, 52])), task("mtp.attn", 1, fia([1, 2], [107, 53 + change]))], 2)
    return audit


def test_compare_every_request_layer_round(capsys):
    left = profile().report(True)
    assert not left["errors"]
    right = profile(reverse=True).report(True)
    assert compare(left, right) == 0
    assert compare(left, profile(reverse=True, change=1).report(True)) == 1
    assert "mtp_3  mtp.attn  b  A(Q,KV)=(1, 53)  B(Q,KV)=(1, 54)" in capsys.readouterr().out


def test_dense_prefill_and_cache_hit():
    audit = AttentionLengths("p", "rank0", "prefill", [], ["a", "b"])
    audit.main_ids = ("a", "b")
    audit.main_layers = {"attn"}
    audit.record("attn", 0, fia([3, 10, 16], [3, 10, 16], False), "eager")
    dense = audit.report(True)
    assert dense["calls"][0]["requests"] == {"a": [3, 3], "b": [7, 7]}
    audit.events.clear()
    audit.record("attn", 0, fia([3, 10], [3, 7]), "eager")
    assert compare(dense, audit.report(True)) == 0


@pytest.mark.parametrize(
    "problem", ["missing", "duplicate", "device_only", "aborted", "wrong_ids", "short", "no_target"]
)
def test_incomplete_never_matches(problem):
    audit = profile()
    if problem == "missing":
        audit.events.pop()
    if problem == "duplicate":
        audit.events.append(audit.events[-1])
    if problem == "device_only":

        class DeviceOnly:
            def tolist(self):
                pytest.fail("device read in capture")

        audit.events.pop()
        audit.record("mtp.attn", 3, fia([1, 2], DeviceOnly()), "eager")
    if problem == "wrong_ids":
        audit.draft_ids = ("a", "c")
    if problem == "short":
        audit.events.pop()
        audit.record("mtp.attn", 3, fia([1], [101]), "eager")
    if problem == "no_target":
        audit.main_layers.clear()
    doc = audit.report(problem != "aborted")
    assert doc["errors"]
    with pytest.raises(ValueError):
        compare(doc, doc)


def test_identity():
    left = profile(("client-a-cafefeed", "client-b-01234567")).report(True)
    right = profile(("client-a-deadbeef", "client-b-76543210"), reverse=True).report(True)
    with pytest.raises(ValueError):
        compare(left, right)
    assert compare(left, right, strip_suffix=True) == 0
    assert compare(left, right, id_map=dict(zip(left["request_ids"], reversed(right["request_ids"])))) == 0
    ambiguous = profile(("dup-deadbeef", "dup-76543210")).report(True)
    with pytest.raises(ValueError, match="ambiguous"):
        compare(ambiguous, ambiguous, strip_suffix=True)


def test_sidecar_after_stop(tmp_path, monkeypatch):
    audit = profile()
    native = Mock()
    capture = AuditedProfile(native, audit, tmp_path)
    capture.start()
    with audit.activate():
        assert ACTIVE_AUDIT.get() is audit
    assert ACTIVE_AUDIT.get() is None
    assert not capture.path.exists()

    def on_stop():
        assert not list(tmp_path.iterdir())

    native.stop.side_effect = on_stop
    capture.stop(True)
    assert json.loads(capture.path.read_text())["trace"] == "trace"
    monkeypatch.setattr("sys.argv", ["compare", str(capture.path), str(capture.path)])
    assert main() == 0
    capture.path.write_text("{}")
    assert main() == 2


def test_unexpected_graph_attention_is_not_ignored():
    audit = profile()
    audit.graph([task("another.attn", 0, fia([4, 5], [105, 51]))], 0)
    assert "unregistered attention" in audit.report(True)["errors"][0]
