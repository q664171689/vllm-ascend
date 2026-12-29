# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

from vllm_ascend.ops.mega_gdn_aot import supports_mega_gdn_geometry


@pytest.mark.parametrize(
    "hidden,heads,tp,expected",
    [(4096, 64, 2, True), (4096, 64, 1, False), (4096, 64, 4, False), (2048, 32, 4, True), (4096, 32, 2, False)],
)
def test_projection_contract(hidden, heads, tp, expected):
    layer = SimpleNamespace(hidden_size=hidden, num_k_heads=16, num_v_heads=heads, tp_size=tp)
    assert supports_mega_gdn_geometry(layer) is expected
