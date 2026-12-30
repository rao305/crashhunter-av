"""Filter a CP2 archive, extracted directory or NPZ and sidecar for CP3."""

import argparse
from pathlib import Path

from crashhunter.eval.cp2_bank import filter_bank

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=Path("mining/cp2_bank_filtered.npz"))
    args = parser.parse_args()
    print(filter_bank(args.source, args.output))
