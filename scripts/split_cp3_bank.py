"""Partition a filtered CP2 bank using the CP3 diagnosis split."""

import argparse
import json
from pathlib import Path

import numpy as np

from crashhunter.eval.cp2_bank import read_bank
from crashhunter.eval.metrics import write_metrics_json


def split_bank(bank, split, output):
    index, arrays = read_bank(bank)
    groups = json.loads(split.read_text())
    train, held = groups["train"], groups["held_out_bank"]
    ids = arrays["scenario_id"].tolist()
    if not train or not held or sorted(train + held) != sorted(ids) or len(set(ids)) != len(ids):
        raise ValueError("Expected a disjoint, complete bank split")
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
    args = parser.parse_args()
    split_bank(args.bank, args.split, args.output)
