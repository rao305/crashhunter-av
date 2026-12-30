"""Headless, synchronized CP2 comparisons at the native 10 Hz."""

import imageio.v2 as imageio
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure

from crashhunter.viz.render import check_ffmpeg

PANEL = 640
FPS = 10
EGO, ADV = "#4cd9ff", "#ffaf47"


def panel(ax, rollout, title, *, comparison=False):
    row, state, hit = rollout
    tr = state.sim_trajectory
    ego = np.argmax(state.object_metadata.is_sdc)
    adv = row["adversary_index"]
    road = state.roadgraph_points
    ax.set_facecolor("#122132")
    ax.set(xticks=[], yticks=[], aspect="equal")
    ax.scatter(road.x[road.valid], road.y[road.valid], s=2, color="#627589", linewidths=0)
    boxes = PolyCollection([], linewidths=2)
    ax.add_collection(boxes)
    collision = row["first_collision_step"]
    event = f"collision at {collision} · {row['category']}" if row["collided"] else "no collision"
    ax.set_title(f"{title}   /   {event}", color="white", fontsize=13, pad=12)
    flags = f"at-fault {row['at_fault']}    realism penalty {row['realism_penalty']}"
    if comparison:
        flags = (
            f"not-at-fault collision {row['not_at_fault_collision']}    at-fault {row['at_fault']}"
        )
    label = ax.text(0.5, -0.05, "", transform=ax.transAxes, ha="center", color="white")
    colors = np.full(len(hit), "#9aadc1")
    colors[ego], colors[adv] = EGO, ADV
    corners = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) / 2

    def draw(frame):
        t = min(frame, int(state.timestep))
        valid = tr.valid[:, t]
        yaw = tr.yaw[valid, t]
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, s], [-s, c]]).transpose(2, 0, 1)
        size = np.stack([tr.length[valid, t], tr.width[valid, t]], -1)
        xy = np.stack([tr.x[:, t], tr.y[:, t]], -1)
        boxes.set_verts((corners * size[:, None, :]) @ rotation + xy[valid, None, :])
        boxes.set_facecolor(colors[valid])
        contact = (hit | state.object_metadata.is_sdc) & (t == collision)
        boxes.set_edgecolor(np.where(contact[valid], "#ff334f", "#172231"))
        x, y = xy[ego]
        ax.set(xlim=(x - 30, x + 30), ylim=(y - 30, y + 30))
        label.set_text(f"frame {t:02d}    {t / FPS:.1f} s       {flags}")

    return draw


def render(left, right, path, seed, mismatch=False, *, adversary_label=None, save=False):
    check_ffmpeg()
    fig = Figure(figsize=(2 * PANEL / 100, 7.2), dpi=100, facecolor="#091321")
    canvas = FigureCanvasAgg(fig)
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.065, top=0.9, wspace=0.035)
    fig.text(0.02, 0.955, left[0]["scenario_id"], color="white", fontsize=14)
    fig.text(0.81, 0.955, "■ ego", color=EGO, fontsize=12)
    fig.text(0.88, 0.955, "■ adversary", color=ADV, fontsize=12)
    if mismatch:
        fig.text(0.5, 0.955, "MISMATCH", color="#ff5566", ha="center", weight="bold", fontsize=15)
    suffix = f" · stochastic seed {seed}" if seed else ""
    a, b = fig.subplots(1, 2)
    if adversary_label is None:
        draw_left = panel(a, left, "log replay")
        draw_right = panel(b, right, "adversary" + suffix)
    else:
        heading = ("SAVE · " if save else "") + adversary_label + suffix
        fig.text(
            0.5,
            0.955,
            heading,
            color="#69efa8" if save else "white",
            ha="center",
            weight="bold",
            fontsize=14,
        )
        draw_left = panel(a, left, "BC", comparison=True)
        draw_right = panel(b, right, "robust", comparison=True)
    frames = 1 + max(int(left[1].timestep), int(right[1].timestep))
    with imageio.get_writer(path, format="FFMPEG", fps=FPS, codec="libx264") as writer:
        for t in range(frames):
            draw_left(t)
            draw_right(t)
            canvas.draw()
            rgb = np.asarray(canvas.buffer_rgba())[:, :, :3]
            writer.append_data(rgb)
        for _ in range(FPS):
            writer.append_data(rgb)
    return frames + FPS
