"""TEST ONLY. Synthetic checks for the shared side-by-side renderer visuals."""

import numpy as np
from matplotlib.collections import PathCollection, PolyCollection
from matplotlib.figure import Figure

from crashhunter.fixtures.synthetic_scenes import make_scene
from crashhunter.viz.side_by_side import car_shape, heading_vector, panel


def _rollout(scene, *, collided=False, collision=None, hit=None):
    row = dict(
        adversary_index=2,
        first_collision_step=collision,
        collided=collided,
        category="test" if collided else None,
        at_fault=False,
        realism_penalty=False,
        not_at_fault_collision=False,
    )
    if hit is None:
        hit = np.zeros(3, dtype=bool)
    return row, scene, hit


def _panel(scene, rollout):
    fig = Figure(figsize=(6.4, 6.4), dpi=100)
    ax = fig.add_subplot(111)
    draw = panel(ax, rollout, "test")
    return ax, draw


def test_car_shape_oriented_by_heading():
    x, y, length, width = 3.0, -2.0, 4.5, 1.8
    origin = np.array([x, y])
    for yaw in (0.0, np.pi / 3, np.pi / 2, -np.pi / 4):
        _, windshield = car_shape(x, y, yaw, length, width)
        nose = windshield.mean(axis=0) - origin
        assert np.dot(nose, heading_vector(yaw)) > 0
        assert np.allclose(nose / np.linalg.norm(nose), heading_vector(yaw), atol=1e-6)

    body0, _ = car_shape(0, 0, 0, length, width)
    body90, _ = car_shape(0, 0, np.pi / 2, length, width)
    assert np.allclose(np.ptp(body0, axis=0), [length, width], atol=1e-6)
    assert np.allclose(np.ptp(body90, axis=0), [width, length], atol=1e-6)


def test_road_uses_surfaces_and_lines_without_scatter():
    scene = make_scene("straight")
    ax, draw = _panel(scene, _rollout(scene))
    draw(0)

    assert not any(isinstance(collection, PathCollection) for collection in ax.collections)
    lanes = [
        collection
        for collection in ax.collections
        if isinstance(collection, PolyCollection) and collection.get_gid() == "road-lanes"
    ]
    assert lanes and len(lanes[0].get_paths()) >= 2
    edges = [line for line in ax.lines if line.get_gid() == "road-edges"]
    assert edges and np.isfinite(edges[0].get_ydata()).any()
    centerlines = [line for line in ax.lines if line.get_gid() == "lane-centerlines"]
    assert centerlines and centerlines[0].get_linestyle() != "-"


def _footer_text(ax, draw):
    draw(0)
    (label,) = [text for text in ax.texts if "frame" in text.get_text()]
    return label.get_text()


def test_footer_fault_phrases():
    scene = make_scene("straight")

    planner_at_fault_row = _rollout(
        scene, collided=True, collision=5, hit=np.array([False, False, True])
    )
    planner_at_fault_row[0]["at_fault"] = False
    planner_at_fault_row[0]["not_at_fault_collision"] = True
    collision_footer = _footer_text(*_panel(scene, planner_at_fault_row))
    assert "frame 00    0.0 s" in collision_footer
    assert "  ·  " in collision_footer
    assert "planner at fault" in collision_footer
    assert "adversary at fault" not in collision_footer
    assert "realism" not in collision_footer

    adversary_at_fault_row = _rollout(
        scene, collided=True, collision=5, hit=np.array([False, False, True])
    )
    adversary_at_fault_row[0]["at_fault"] = True
    ax, draw = _panel(scene, adversary_at_fault_row)
    footer = _footer_text(ax, draw)
    assert "adversary at fault" in footer
    assert "planner at fault" not in footer
    assert "realism" not in footer

    ax, draw = _panel(scene, _rollout(scene))
    footer = _footer_text(ax, draw)
    assert "at fault" not in footer
    assert "realism" not in footer


def test_collision_title_category_mapping():
    scene = make_scene("straight")
    cases = {
        "side": "collision at 5 · side impact",
        "struck_from_behind": "collision at 5 · rear-end",
        "ego_at_fault_front": "collision at 5 · front impact",
        "other": "collision at 5",
        "unknown": "collision at 5",
    }
    for raw, expected in cases.items():
        row = _rollout(scene, collided=True, collision=5)
        row[0]["category"] = raw
        ax, _ = _panel(scene, row)
        assert ax.get_title() == f"test   /   {expected}"

    ax, _ = _panel(scene, _rollout(scene))
    assert ax.get_title() == "test   /   no collision"


def test_collision_highlight_persists_after_first_collision():
    scene = make_scene("straight")
    hit = np.array([False, False, True])
    ax, draw = _panel(scene, _rollout(scene, collided=True, collision=5, hit=hit))

    draw(4)
    assert not any(patch.get_visible() for patch in ax.patches)
    draw(5)
    assert any(patch.get_visible() for patch in ax.patches)
    draw(10)
    assert any(patch.get_visible() for patch in ax.patches)
