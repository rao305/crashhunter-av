"""Local fixture sanity tool for CP2 scaffolding. This is not an experiment."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from flax import serialization

from crashhunter.config import fixture_sanity_config
from crashhunter.fixtures.synthetic_scenes import SCENES, batch_scenes, make_scene
from crashhunter.train.ppo import evaluate, initialize, train

RUNS = Path(__file__).resolve().parents[1] / "runs"


def main():
    defaults = fixture_sanity_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENES, default="straight")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--steps",
        type=int,
        default=defaults.total_steps,
        help="Simulator frames, rounded up to whole rollout batches",
    )
    parser.add_argument("--num-envs", "--num_envs", type=int, default=defaults.num_envs)
    parser.add_argument(
        "--decision-interval",
        type=int,
        default=defaults.decision_interval,
        help="Simulator frames per policy decision",
    )
    parser.add_argument("--eval-n", type=int, default=32)
    parser.add_argument("--output-dir", type=Path, default=RUNS / "cp2")
    parser.add_argument(
        "--save", action="store_true", help="Save local parameters and fixture diagnostics"
    )
    args = parser.parse_args()
    if (
        min(args.steps, args.num_envs, args.eval_n, args.decision_interval) < 1
        or min(args.seeds) < 0
    ):
        parser.error("Use positive counts and nonnegative seeds")
    out = args.output_dir.resolve()
    if not out.is_relative_to(RUNS):
        parser.error("Output must be under the repository runs/ directory")
    if args.save:
        out.mkdir(parents=True, exist_ok=True)

    def save(filename, content):
        path = out / filename
        if path.is_symlink():
            parser.error("Refusing to write through a symlink")
        path.write_bytes(content)

    c = replace(
        defaults,
        total_steps=args.steps,
        num_envs=args.num_envs,
        decision_interval=args.decision_interval,
    )
    rows = []
    for seed in args.seeds:
        params, _ = train(c, args.scene, seed)
        n = args.eval_n
        scenes = batch_scenes(
            *(make_scene(args.scene, seed=2**48 + seed * n + i, jitter=c.jitter) for i in range(n))
        )
        trained = evaluate(params, scenes, config=c)
        replay = int(evaluate("replay", scenes, config=c)["ego_collision"].sum())
        untrained = int(evaluate(initialize(seed), scenes, config=c)["ego_collision"].sum())
        hits = int(trained["ego_collision"].sum())
        realism = float(trained["realism_penalty"].mean())
        fault = int(trained["adversary_at_fault"].sum()) / max(hits, 1)
        cuts = int((trained["cut_in"] & ~trained["adversary_at_fault"]).sum()) / max(hits, 1)
        print(
            f"seed {seed} trained {hits}/{n}, replay {replay}/{n}, untrained {untrained}/{n}, realism penalty {realism:.1%}, at-fault share {fault:.1%}, cut-in share {cuts:.1%}",
            flush=True,
        )
        if args.save:
            save(f"{args.scene}-{seed}.msgpack", serialization.to_bytes(params))
            rows.append(
                dict(
                    seed=seed,
                    n=n,
                    trained=hits,
                    replay=replay,
                    untrained=untrained,
                    cut_in_share=cuts,
                    realism_rate=realism,
                    at_fault_share=fault,
                )
            )
    if args.save:
        summary = dict(fixture_only=True, scene=args.scene, config=c.to_dict(), diagnostics=rows)
        save("summary.json", (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode())


if __name__ == "__main__":
    main()
