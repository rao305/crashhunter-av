"""Fixture sanity checks only. Output is for local debugging and must never be reported."""

import argparse
from pathlib import Path

from crashhunter.env.rollout import rollout
from crashhunter.eval.metrics import compute_metrics, write_metrics_json
from crashhunter.fixtures.synthetic_scenes import SCENES, make_scene
from crashhunter.viz.render import render_mp4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=SCENES, nargs="?", default="straight")
    parser.add_argument("--json", type=Path, nargs="?", const=Path("runs/fixture.json"))
    parser.add_argument("--mp4", type=Path, nargs="?", const=Path("runs/fixture.mp4"))
    args = parser.parse_args()
    scene = make_scene(args.scene)
    final = rollout(scene)
    start = int(scene.timestep) + 1
    metrics = compute_metrics(final, start)
    print("Local fixture check only", metrics)
    if args.json:
        write_metrics_json(args.json, metrics)
    if args.mp4:
        render_mp4(final, args.mp4, start_step=start)


if __name__ == "__main__":
    main()
