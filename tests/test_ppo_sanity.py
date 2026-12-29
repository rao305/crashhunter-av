"""Local fixture learning check. Never publish fixture outcomes."""

import pytest

from crashhunter.config import fixture_sanity_config
from crashhunter.fixtures.synthetic_scenes import batch_scenes, make_scene
from crashhunter.train.ppo import evaluate, initialize, train


@pytest.mark.slow
def test_straight_learning():
    c = fixture_sanity_config()
    n = 32
    total = faults = cut_ins = 0
    for seed in range(3):
        scenes = batch_scenes(
            *(
                make_scene("straight", seed=100000 + 100 * seed + i, jitter=c.jitter)
                for i in range(n)
            )
        )
        params, _ = train(c, "straight", seed)
        outcome = evaluate(params, scenes, config=c)
        replay = int(evaluate("replay", scenes, config=c)["ego_collision"].sum())
        untrained = int(evaluate(initialize(seed), scenes, config=c)["ego_collision"].sum())
        hits = int(outcome["ego_collision"].sum())
        fault = int(outcome["adversary_at_fault"].sum())
        rate = float(outcome["realism_penalty"].mean())
        cuts = int((outcome["cut_in"] & ~outcome["adversary_at_fault"]).sum())
        print(
            f"seed {seed} trained {hits}/{n}, replay {replay}/{n}, untrained {untrained}/{n}, realism penalty {rate:.1%}, at-fault share {fault / max(hits, 1):.1%}, cut-in share {cuts / max(hits, 1):.1%}",
            flush=True,
        )
        assert replay == untrained == 0
        assert hits > replay
        total += hits
        faults += fault
        cut_ins += cuts
    assert total >= 0.5 * 3 * n
    assert faults <= 0.5 * total
    assert cut_ins > 0.5 * total
