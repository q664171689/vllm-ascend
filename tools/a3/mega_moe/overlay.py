# SPDX-License-Identifier: Apache-2.0
"""Prepare a process-private CANN OPP tree. Never write through symlinks."""

import hashlib
import json
import shutil
import sys
from pathlib import Path

base = Path("/usr/local/Ascend/cann/opp").resolve()
build = Path(sys.argv[1]).resolve()
root = build / "opp"
root.mkdir()
rel = Path("built-in/op_impl/ai_core/tbe/kernel/ascend910_93/ops_transformer/mega_moe")
src, target = base, root
for component in rel.parts:
    for child in src.iterdir():
        if child.name != component:
            (target / child.name).symlink_to(child)
    src = src / component
    target = target / component
    target.mkdir()
kernel = "MegaMoe_0571806af2505f97714a1e388fa82aba"
for suffix in (".json", ".o"):
    if not (build / "bin" / (kernel + suffix)).is_file() or not (src / (kernel + suffix)).is_file():
        raise RuntimeError(f"Missing MegaMoE kernel artifact {kernel}{suffix}")
for child in src.iterdir():
    candidate = build / "bin" / child.name
    if child.stem == kernel and child.suffix in (".o", ".json"):
        if not candidate.stat().st_size:
            raise ValueError(f"Empty file {candidate}")
        if child.suffix == ".json":
            new, old = [json.loads(p.read_bytes()) for p in (candidate, child)]
            for key in ["binFileName", "magic", "coreType", "taskRation"]:
                if new[key] != old[key]:
                    raise ValueError(f"Incompatible kernel metadata: {key}")
            if {e["tilingKey"] for e in old["kernelList"]} != {e["tilingKey"] for e in new["kernelList"]}:
                raise ValueError("Incompatible tiling keys")
            old.update(sha256=new["sha256"], kernelList=new["kernelList"])
            (target / child.name).write_text(json.dumps(old, indent=2))
        else:
            shutil.copy(candidate, target / child.name)
    else:
        (target / child.name).symlink_to(child)
digest = hashlib.sha256((target / (kernel + ".o")).read_bytes()).hexdigest()
(root / "packed-megamoe-v1.sha256").write_text(digest + "\n")
print(root)
