"""Re-score archived CP2 scenario rows with optional mined tracks and clip index."""

import argparse
import json
from pathlib import Path

from crashhunter.eval.adversary import FLAGS, rate, summary
from crashhunter.eval.cp2_bank import classify, read_bank
from crashhunter.eval.metrics import write_metrics_json


def recompute(data, bank=None, clips=None):
    updates = {}
    result = dict(
        notes=[
            "Bootstrap over scenarios, 1000 draws, seed 0. Categories use all candidates.",
            "Only mined trained tracks have revised fault (approximate pair geometry) and motion checks. Other fault labels unchanged.",
            "Adjusted realism omits replay kinematics. Unmined trained rows retain recorded kinematics. Offroad and spatial drift flags unchanged.",
            "Legacy max_divergence_m is time matched. Spatial maxima and full replay rescoring require pod logs.",
        ]
    )
    if bank:
        _, arrays = read_bank(bank)
        fault, bad = classify(arrays)
        old = arrays["at_fault"]
        updates = {
            name: (bool(f), bool(k))
            for name, f, k in zip(arrays["scenario_id"], fault, bad, strict=True)
        }
        result["bank"] = dict(
            n=len(old),
            before=int(old.sum()),
            after=int(fault.sum()),
            added=int((fault & ~old).sum()),
            removed=int((~fault & old).sum()),
            kinematic=int(bad.sum()),
        )
    if clips:
        result["clips"] = [
            {k: r[k] for k in ("scenario_id", "category")}
            for r in json.loads(clips.read_text())["clips"]
        ]
    for mode in ("replay", "trained"):
        rows = [
            dict(r, max_time_divergence_m=r.get("max_time_divergence_m", r.get("max_divergence_m")))
            for r in data[mode]["scenarios"]
        ]
        before = summary(rows)
        without = rate([any(r[k] for k in FLAGS[1:]) for r in rows])
        missing = []
        for r in rows:
            name = r["scenario_id"]
            if mode == "trained" and name in updates:
                r["at_fault"], r["kinematic_infeasible"] = updates.pop(name)
            elif r["collided"]:
                missing.append(name)
            r["realism_penalty"] = any(r[k] for k in (FLAGS[1:] if mode == "replay" else FLAGS))
        result[mode] = dict(
            **summary(rows),
            original=before,
            realism_without_kinematics=without,
            fault_unchanged_ids=missing,
            time_over_20m=sum(r["max_time_divergence_m"] > 20 for r in rows),
            time_over_20m_without_drift=sum(
                r["max_time_divergence_m"] > 20 and not r["log_drift"] for r in rows
            ),
        )
    if updates:
        raise ValueError("Unknown bank scenarios")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--clips", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/cp2_metrics.json"))
    args = parser.parse_args()
    report = recompute(json.loads(args.results.read_text()), args.bank, args.clips)
    write_metrics_json(args.output, report)
    for mode in ("replay", "trained"):
        stats = report[mode]
        print(mode)
        for label, metric in [
            ("original primary", stats["original"]["not_at_fault_collision"]),
            ("not_at_fault_collision", stats["not_at_fault_collision"]),
            ("ego_collision", stats["ego_collision"]),
            *stats["collision_categories"].items(),
            ("original realism", stats["original"]["realism_penalty"]),
            ("without kinematics", stats["realism_without_kinematics"]),
            ("adjusted realism", stats["realism_penalty"]),
        ]:
            lo, hi = metric["ci95"]
            print(
                f"{label:26} {metric['count']}/{metric['n']} {metric['rate']:.2%} [{lo:.2%}, {hi:.2%}]"
            )
        print("Path", stats["max_path_deviation_m"], "Time", stats["max_time_divergence_m"])
    print(args.output)
