"""Partition a filtered CP2 bank using the CP3 diagnosis split."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from crashhunter.eval.cp2_bank import read_bank
from crashhunter.eval.metrics import write_metrics_json


def stratify(arrays, count):
    ids = arrays["scenario_id"].tolist()
    n = len(ids)
    if not 0 < count < n:
        raise ValueError("Holdout must leave both groups nonempty")
    strata = defaultdict(list)
    for name, category, step in zip(
        ids, arrays["category"], arrays["first_collision_step"], strict=True
    ):
        strata[category, int(step) // 10].append(name)
    quotas = {k: divmod(count * len(group), n) for k, group in strata.items()}
    remaining = count - sum(q for q, _ in quotas.values())
    order = sorted(quotas, key=lambda k: (-quotas[k][1], k))
    held = set()
    for rank, k in enumerate(order):
        size = quotas[k][0] + (rank < remaining)
        ranked = sorted(strata[k], key=lambda name: hashlib.sha256(name.encode()).digest())
        held.update(ranked[:size])
    return dict(
        train=sorted(set(ids) - held),
        held_out_bank=sorted(held),
        method="Category x floor(seconds), largest remainder, lowest SHA256(scenario_id)",
    )


def split_bank(bank, split, output, held_out_count=None, split_output=None):
    index, arrays = read_bank(bank)
    groups = (
        json.loads(split.read_text())
        if held_out_count is None
        else stratify(arrays, held_out_count)
    )
    train, held = groups["train"], groups["held_out_bank"]
    ids = arrays["scenario_id"].tolist()
    if not train or not held or sorted(train + held) != sorted(ids) or len(set(ids)) != len(ids):
        raise ValueError("Expected a disjoint, complete bank split")
    if split_output or held_out_count is not None:
        write_metrics_json(split_output or output / "bank_split.json", groups)
    keep = np.isin(ids, train)
    data = {k: v[keep] for k, v in arrays.items()}
    index.update(
        count=len(train),
        entries=[r for r, ok in zip(index["entries"], keep, strict=True) if ok],
        fields={k: dict(shape=list(v.shape), dtype=str(v.dtype)) for k, v in data.items()},
    )
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "cp3_bank_train.npz", **data)
    write_metrics_json(output / "cp3_bank_train.json", index)
    write_metrics_json(output / "held_out_bank.json", held)
    print(f"train={len(train)} held_out_bank={len(held)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("--split", type=Path, default=Path("runs/cp3-diag/bank_split.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/cp3-diag/bank"))
    parser.add_argument("--held-out-count", type=int)
    parser.add_argument("--split-output", type=Path)
    args = parser.parse_args()
    split_bank(args.bank, args.split, args.output, args.held_out_count, args.split_output)
