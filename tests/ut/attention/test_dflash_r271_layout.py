# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU layout checks for the r271 DFlash replay path."""

from dataclasses import dataclass

import pytest
import torch

from vllm_ascend.attention.attention_v1 import _draft_fia_read_views
from vllm_ascend.core.kv_cache_config_builder import _regroup_dflash_pages


@dataclass(frozen=True)
class Spec:
    family: str
    is_draft: bool
    page_size_bytes: int = 1024


@dataclass
class Group:
    kv_cache_spec: Spec
    layer_names: list[str]


def _groups():
    buckets = [(Spec("full", False), 15), (Spec("window", True), 5), (Spec("full", True), 1), (Spec("gdn", False), 45)]
    return [Group(spec, [f"{spec.family}.{spec.is_draft}.{i}"]) for spec, count in buckets for i in range(count)]


def test_dflash_grouping_preserves_layers_and_specs():
    groups = _groups()
    merged = _regroup_dflash_pages(groups)
    assert len(merged) == 14
    assert len(groups) == 66
    assert sum(len(g.layer_names) for g in merged) == len(groups)
    assert {name: g.kv_cache_spec for g in merged for name in g.layer_names} == {
        g.layer_names[0]: g.kv_cache_spec for g in groups
    }
    assert _regroup_dflash_pages(merged) is merged


def test_skip_incompatible_pages():
    groups = _groups()
    groups[-1].kv_cache_spec = Spec("gdn", False, 2048)
    assert _regroup_dflash_pages(groups) is groups
    incomplete = _groups()[:-1]
    assert _regroup_dflash_pages(incomplete) is incomplete
    assert _regroup_dflash_pages([]) == []


@pytest.mark.parametrize("pitch", [2, 3])
def test_draft_fia_views_preserve_storage_and_logical_pages(pitch):
    storage = torch.arange(4 * pitch * 8).view(4, pitch, 2, 2, 2)
    table = torch.tensor([[3, 0, 1]], dtype=torch.int32)
    key, value, indices = _draft_fia_read_views(storage[:, 0], storage[:, 1], table)
    assert key.is_contiguous() and value.is_contiguous()
    assert key.data_ptr() == storage.data_ptr()
    assert value.data_ptr() == storage[:, 1].data_ptr()
    assert table.tolist() == [[3, 0, 1]]
    assert torch.equal(key[indices], storage[:, 0][table])
    assert torch.equal(value[indices], storage[:, 1][table])


def test_draft_fia_rejects_unexpected_layout():
    storage = torch.empty(3, 4, 2, 2, 2)
    with pytest.raises(RuntimeError, match="Unexpected DFlash"):
        _draft_fia_read_views(storage[:, 0], storage[:, 1], torch.tensor([0]))
