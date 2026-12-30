"""Inspect CP1 failures offline, including runs predating attribution."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def analyze(scenarios, limit):
    replay = scenarios["log_replay"]
    reference = {
        metric: {r["scenario_id"] for r in replay if r[metric]}
        for metric in ("collision", "offroad")
    }
    for planner, rows in scenarios.items():
        print(f"{planner} N={len(rows)}")
        groups = defaultdict(list)
        for row in rows:
            key = row["scenario_id"]
            if row["collision"]:
                groups[row.get("collision_detail", {}).get("category", "unattributed")].append(key)
            if row["offroad"]:
                groups["offroad"].append(key)
            if row["progress"] < 0.9:
                groups["progress<0.9"].append(key)
        for label, ids in sorted(groups.items()):
            shown = ids[:limit]
            print(f"  {label} {len(ids)}", *shown, "..." if len(shown) < len(ids) else "")
        print("  event       total  replay_collision  replay_offroad  both_here")
        both = sum(r["collision"] and r["offroad"] for r in rows)
        for metric in reference:
            ids = {r["scenario_id"] for r in rows if r[metric]}
            print(
                f"  {metric:<10} {len(ids):5} {len(ids & reference['collision']):17} {len(ids & reference['offroad']):15} {both:10}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=Path("results/cp1_baselines.json"))
    parser.add_argument(
        "--all", action="store_true", help="Print every ID instead of the first five per group"
    )
    args = parser.parse_args()
    analyze(json.loads(args.path.read_text())["scenarios"], None if args.all else 5)
