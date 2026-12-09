# SPDX-License-Identifier: Apache-2.0
"""Compare one pair of rank-local auto-profile attention sidecars (stdlib only)."""

import argparse
import json
import re
import sys
from pathlib import Path


def read_json(path):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError(f"{path}: duplicate JSON key")
        return obj

    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)


def index(doc, request_key):
    if doc["schema"] != 1 or doc["errors"]:
        raise ValueError(f"{doc['trace']}: {doc['errors'] or 'unknown schema'}")
    if doc["length_fields"] != ["q_len", "kv_len"]:
        raise ValueError(f"{doc['trace']}: unknown length fields")
    ids = doc["request_ids"]
    if not ids or not all(isinstance(rid, str) for rid in ids) or len({request_key(rid) for rid in ids}) != len(ids):
        raise ValueError(f"{doc['trace']}: empty batch or ambiguous request identities")
    rounds = doc["mtp_rounds"]
    if type(rounds) is not int or rounds < 0 or not doc["main_layers"] or (rounds and not doc["draft_layers"]):
        raise ValueError(f"{doc['trace']}: invalid layer or MTP inventory")
    stages = {(0, layer) for layer in doc["main_layers"]}
    stages.update((i, layer) for i in range(1, rounds + 1) for layer in doc["draft_layers"])
    values = {}
    for call in doc["calls"]:
        stage = (call["round"], call["layer"])
        if stage not in stages or set(call["requests"]) != set(ids):
            raise ValueError(f"{doc['trace']}: incomplete or unexpected {stage}")
        stages.remove(stage)
        for rid, lens in call["requests"].items():
            if (
                not isinstance(lens, list)
                or len(lens) != 2
                or any(type(x) is not int for x in lens)
                or not 0 < lens[0] <= lens[1]
            ):
                raise ValueError(f"{doc['trace']}: invalid Q/KV pair at {stage}, {rid}")
            values[(*stage, request_key(rid))] = tuple(lens)
    if stages:
        raise ValueError(f"{doc['trace']}: missing calls {sorted(stages)}")
    return values


def compare(left, right, *, id_map=None, strip_suffix=False, show_all=False):
    def key(rid):
        if strip_suffix:
            match = re.fullmatch(r"(.+)-[0-9a-fA-F]{8}", rid)
            if not match:
                raise ValueError(f"{rid}: missing vLLM random suffix")
            return match[1]
        return rid

    if (left["rank"], left["phase"]) != (right["rank"], right["phase"]):
        raise ValueError("Select traces from the same rank and phase")
    if id_map is not None:
        if (
            not isinstance(id_map, dict)
            or set(id_map) != set(left["request_ids"])
            or set(id_map.values()) != set(right["request_ids"])
        ):
            raise ValueError("--id-map must map every left request ID to its corresponding right request ID")
    a = index(left, id_map.__getitem__ if id_map is not None else key)
    b = index(right, key)
    if a.keys() != b.keys():
        raise ValueError(
            "Request IDs, attention layers or rounds differ: "
            f"left only {sorted(a.keys() - b.keys())[:4]}, right only {sorted(b.keys() - a.keys())[:4]}"
        )
    different = 0
    for (stage, layer, rid), a_lens in sorted(a.items()):
        b_lens = b[stage, layer, rid]
        different += a_lens != b_lens
        if show_all or a_lens != b_lens:
            label = f"mtp_{stage}" if stage else "main"
            print(f"{label}  {layer}  {rid}  A(Q,KV)={a_lens}  B(Q,KV)={b_lens}")
    print(
        f"{'MISMATCH' if different else 'MATCH'}  {left['rank']}  {left['phase']}  "
        f"{len(left['request_ids'])} requests, {left['mtp_rounds']} MTP rounds, "
        f"{different}/{len(a)} request-layer-round pairs differ"
    )
    return int(bool(different))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("machine_a")
    parser.add_argument("machine_b")
    keys = parser.add_mutually_exclusive_group()
    keys.add_argument("--id-map", help="JSON object mapping original A IDs to original B IDs")
    keys.add_argument(
        "--strip-vllm-suffix",
        action="store_true",
        help="match unique client IDs after removing vLLM's eight random hex digits",
    )
    parser.add_argument("--all", action="store_true", help="also print matching request rows")
    args = parser.parse_args()
    try:
        return compare(
            read_json(args.machine_a),
            read_json(args.machine_b),
            id_map=read_json(args.id_map) if args.id_map else None,
            strip_suffix=args.strip_vllm_suffix,
            show_all=args.all,
        )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"INCONCLUSIVE  {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
