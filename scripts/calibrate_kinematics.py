"""Calibrate provisional CP2 limits on an existing validation cache."""

import argparse
import os
from pathlib import Path

from crashhunter.config import cp2_real_config
from crashhunter.eval.calibration import calibrate

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path(os.getenv("CP2_CACHE", "/workspace/cache/cp2")) / "validation",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/cp2_kinematics.json"))
    args = parser.parse_args()
    print(calibrate(args.cache, args.output, cp2_real_config()))
