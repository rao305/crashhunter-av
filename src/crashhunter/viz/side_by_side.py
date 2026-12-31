"""Headless, synchronized CP2 comparisons at the native 10 Hz."""

import imageio.v2 as imageio
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Polygon

from crashhunter.viz.render import check_ffmpeg

PANEL = 640
FPS = 10
EGO, ADV, OTHER = "#4cd9ff", "#ffaf47", "#9aadc1"
BACKGROUND = "#122132"
LANE_SURFACE = "#1d3448"
ROAD_EDGE = "#a9bccb"
LANE_LINE = "#7f96aa"
ROAD_LINE_WHITE = "#d4dfe8"
ROAD_LINE_YELLOW = "#d9b968"
CROSSWALK = "#8aa0b3"
OUTLINE = "#0a141f"
COLLISION = "#ff334f"
LANE_HALF_WIDTH = 1.8
TRAIL_STEPS = 12

LANE_TYPES = frozenset({1, 2, 3})
EDGE_TYPES = frozenset({14, 15, 16})
ROAD_LINE_TYPES = frozenset(range(5, 14))
BROKEN_ROAD_LINES = frozenset({6, 9, 10, 13})
YELLOW_ROAD_LINES = frozenset({9, 10, 11, 12, 13})
CROSSWALK_TYPE = 18
CATEGORY_LABELS = {
    "side": "side impact",
    "struck_from_behind": "rear-end",
    "ego_at_fault_front": "front impact",
}


def heading_vector(yaw):
    """Unit forward vector in world coordinates for a yaw in radians."""
    return np.array([np.cos(yaw), np.sin(yaw)], dtype=float)


def rounded_box(length, width, *, radius_frac=0.22, arc_points=5):
    """CCW rounded rectangle centered at the origin with local +x forward."""
    length, width = float(length), float(width)
    radius = min(radius_frac * min(length, width), 0.5 * length, 0.5 * width)
    hx, hy = 0.5 * length, 0.5 * width
    cx, cy = hx - radius, hy - radius
    arcs = (
        (cx, -cy, -0.5 * np.pi, 0.0),
        (cx, cy, 0.0, 0.5 * np.pi),
        (-cx, cy, 0.5 * np.pi, np.pi),
        (-cx, -cy, np.pi, 1.5 * np.pi),
    )
    parts = []
    for ox, oy, start, stop in arcs:
        angle = np.linspace(start, stop, arc_points + 1)
        parts.append(np.column_stack((ox + radius * np.cos(angle), oy + radius * np.sin(angle))))
    return np.concatenate(parts)


def windshield_polygon(length, width):
    """Local-frame windshield band near the front of the car."""
    length, width = float(length), float(width)
    x0, x1 = 0.05 * length, 0.25 * length
    h0, h1 = 0.35 * width, 0.27 * width
    return np.array([[x0, -h0], [x1, -h1], [x1, h1], [x0, h0]], dtype=float)


def _transform(points, x, y, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, -s], [s, c]])
    return points @ rotation.T + np.array([x, y], dtype=float)


def car_shape(x, y, yaw, length, width, *, arc_points=5):
    """Return (body, windshield) world polygons; the nose points along +heading."""
    body = _transform(rounded_box(length, width, arc_points=arc_points), x, y, yaw)
    windshield = _transform(windshield_polygon(length, width), x, y, yaw)
    return body, windshield


def _shade(color, factor=0.5):
    r, g, b, _ = to_rgba(color)
    return (r * factor, g * factor, b * factor, 1.0)


def _road_polylines(road):
    """Group valid roadgraph points by id, preserving order along each polyline."""
    valid = np.asarray(road.valid, dtype=bool)
    x = np.asarray(road.x, dtype=float)
    y = np.asarray(road.y, dtype=float)
    dx = np.asarray(road.dir_x, dtype=float)
    dy = np.asarray(road.dir_y, dtype=float)
    types = np.asarray(road.types)
    ids = np.asarray(road.ids)
    mask = valid & np.isfinite(x) & np.isfinite(y)
    if not mask.any():
        return []
    x, y, dx, dy, types, ids = (values[mask] for values in (x, y, dx, dy, types, ids))
    order = np.argsort(ids, kind="stable")
    sorted_ids = ids[order]
    cuts = np.flatnonzero(np.diff(sorted_ids) != 0) + 1
    bounds = np.concatenate(([0], cuts, [len(order)]))
    polylines = []
    for start, stop in zip(bounds[:-1], bounds[1:], strict=True):
        index = order[start:stop]
        xy = np.column_stack((x[index], y[index]))
        directions = np.column_stack((dx[index], dy[index]))
        polylines.append((int(types[index[0]]), xy, directions))
    return polylines


def _lane_surface(xy, directions, half_width=LANE_HALF_WIDTH):
    lengths = np.linalg.norm(directions, axis=1)
    tangents = np.zeros_like(xy)
    good = lengths > 1e-6
    tangents[good] = directions[good] / lengths[good, None]
    if not good.all():
        gradient = np.gradient(xy, axis=0)
        norm = np.linalg.norm(gradient, axis=1)
        fallback = (~good) & (norm > 1e-6)
        tangents[fallback] = gradient[fallback] / norm[fallback, None]
    normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    left = xy + normals * half_width
    right = xy - normals * half_width
    return np.vstack((left, right[::-1]))


def _plot_joined(ax, polylines, **kwargs):
    if not polylines:
        return None
    xs, ys = [], []
    for xy in polylines:
        xs.extend((xy[:, 0], np.array([np.nan])))
        ys.extend((xy[:, 1], np.array([np.nan])))
    (line,) = ax.plot(np.concatenate(xs), np.concatenate(ys), **kwargs)
    return line


def _draw_road(ax, road):
    surfaces, lane_centers, edges, crosswalks, other = [], [], [], [], []
    road_lines = {}
    for kind, xy, directions in _road_polylines(road):
        if len(xy) < 2:
            continue
        if kind in LANE_TYPES:
            surfaces.append(_lane_surface(xy, directions))
            lane_centers.append(xy)
        elif kind in EDGE_TYPES:
            edges.append(xy)
        elif kind in ROAD_LINE_TYPES:
            color = ROAD_LINE_YELLOW if kind in YELLOW_ROAD_LINES else ROAD_LINE_WHITE
            style = (0, (4, 3)) if kind in BROKEN_ROAD_LINES else "-"
            road_lines.setdefault((color, style), []).append(xy)
        elif kind == CROSSWALK_TYPE:
            crosswalks.append(xy)
        else:
            other.append(xy)
    if surfaces:
        lanes = PolyCollection(
            surfaces, facecolors=LANE_SURFACE, edgecolors="none", zorder=1, gid="road-lanes"
        )
        ax.add_collection(lanes)
    if lane_centers:
        line = _plot_joined(
            ax,
            lane_centers,
            color=LANE_LINE,
            linewidth=1.0,
            linestyle=(0, (5, 5)),
            alpha=0.85,
            zorder=2,
        )
        if line is not None:
            line.set_gid("lane-centerlines")
    if edges:
        line = _plot_joined(
            ax, edges, color=ROAD_EDGE, linewidth=1.6, solid_capstyle="round", zorder=3
        )
        if line is not None:
            line.set_gid("road-edges")
    for (color, style), polylines in road_lines.items():
        _plot_joined(
            ax,
            polylines,
            color=color,
            linewidth=1.0,
            linestyle=style,
            alpha=0.85,
            zorder=3,
        )
    if crosswalks:
        _plot_joined(ax, crosswalks, color=CROSSWALK, linewidth=1.4, alpha=0.75, zorder=2.5)
    if other:
        _plot_joined(ax, other, color="#6f8496", linewidth=1.0, alpha=0.6, zorder=2.5)


def _legend_swatch(fig, cx, cy, color):
    width, height = 0.024, 0.0164
    body = rounded_box(3.0, 1.15, arc_points=4)
    body = body / np.array([3.0, 1.15]) * np.array([width, height]) + np.array([cx, cy])
    windshield = windshield_polygon(3.0, 1.15)
    windshield = windshield / np.array([3.0, 1.15]) * np.array([width, height]) + np.array([cx, cy])
    fig.add_artist(
        Polygon(
            body,
            closed=True,
            transform=fig.transFigure,
            facecolor=color,
            edgecolor=OUTLINE,
            linewidth=0.7,
            clip_on=False,
        )
    )
    fig.add_artist(
        Polygon(
            windshield,
            closed=True,
            transform=fig.transFigure,
            facecolor=_shade(color),
            edgecolor="none",
            clip_on=False,
        )
    )


def _figure_legend(fig):
    for cx, color, name, text_x in (
        (0.782, EGO, "ego", 0.795),
        (0.855, ADV, "adversary", 0.868),
    ):
        _legend_swatch(fig, cx, 0.964, color)
        fig.text(text_x, 0.955, name, color=color, fontsize=12)


def panel(ax, rollout, title, *, comparison=False):
    row, state, hit = rollout
    hit = np.asarray(hit, dtype=bool)
    tr = state.sim_trajectory
    tr_x = np.asarray(tr.x, dtype=float)
    tr_y = np.asarray(tr.y, dtype=float)
    tr_yaw = np.asarray(tr.yaw, dtype=float)
    tr_valid = np.asarray(tr.valid, dtype=bool)
    tr_length = np.asarray(tr.length, dtype=float)
    tr_width = np.asarray(tr.width, dtype=float)
    is_sdc = np.asarray(state.object_metadata.is_sdc, dtype=bool)
    ego = int(np.argmax(is_sdc))
    adv = int(row["adversary_index"])
    timestep = int(state.timestep)

    ax.set_facecolor(BACKGROUND)
    ax.set(xticks=[], yticks=[], aspect="equal")
    _draw_road(ax, state.roadgraph_points)

    colors = np.full(len(hit), OTHER)
    colors[ego], colors[adv] = EGO, ADV
    shaded = np.array([_shade(color) for color in colors])

    trail = LineCollection([], linewidths=2.2, capstyle="round", zorder=4, gid="trails")
    ax.add_collection(trail)
    bodies = PolyCollection([], edgecolors=OUTLINE, linewidths=1.1, zorder=5, gid="cars")
    windshields = PolyCollection([], edgecolors="none", zorder=6, gid="windshields")
    ax.add_collection(bodies)
    ax.add_collection(windshields)

    collision_raw = row["first_collision_step"]
    collided = bool(row["collided"]) and collision_raw is not None
    collision = int(collision_raw) if collided else None
    highlight_mask = hit | is_sdc
    highlight_indices = np.flatnonzero(highlight_mask)
    rings = []
    for _ in highlight_indices:
        ring = Circle((0.0, 0.0), 1.0, fill=False, edgecolor=COLLISION, linewidth=2.6, zorder=8)
        ring.set_visible(False)
        ax.add_patch(ring)
        rings.append(ring)
    burst = LineCollection([], colors="#ff8a95", linewidths=1.8, zorder=8)
    burst.set_visible(False)
    ax.add_collection(burst)

    if row["collided"]:
        category = CATEGORY_LABELS.get(row["category"])
        event = f"collision at {row['first_collision_step']}"
        if category:
            event += f" · {category}"
    else:
        event = "no collision"
    ax.set_title(f"{title}   /   {event}", color="white", fontsize=13, pad=12)
    fault = None
    if collided:
        fault = "adversary at fault" if bool(row["at_fault"]) else "planner at fault"
    label = ax.text(
        0.5,
        -0.05,
        "",
        transform=ax.transAxes,
        ha="center",
        va="center",
        color="white",
        fontsize=10.5,
        bbox=dict(facecolor="#091321", edgecolor="none", pad=2.5),
    )

    def draw(frame):
        t = min(int(frame), timestep)
        valid = tr_valid[:, t]
        xy = np.column_stack((tr_x[:, t], tr_y[:, t]))

        segments, segment_colors = [], []
        trail_start = max(0, t - TRAIL_STEPS)
        times = np.arange(trail_start, t + 1)
        for i in np.flatnonzero(valid):
            path = np.column_stack((tr_x[i, times], tr_y[i, times]))
            ok = tr_valid[i, times]
            r, g, b, _ = to_rgba(colors[i])
            for k in range(len(times) - 1):
                if not (ok[k] and ok[k + 1]):
                    continue
                age = (t - times[k]) / TRAIL_STEPS
                alpha = 0.08 + 0.52 * max(0.0, 1.0 - age)
                segments.append([path[k], path[k + 1]])
                segment_colors.append((r, g, b, alpha))
        if segments:
            trail.set_segments(segments)
            trail.set_color(segment_colors)
            trail.set_visible(True)
        else:
            trail.set_visible(False)

        body_polys, windshield_polys = [], []
        for i in np.flatnonzero(valid):
            body, windshield = car_shape(
                tr_x[i, t], tr_y[i, t], tr_yaw[i, t], tr_length[i, t], tr_width[i, t]
            )
            body_polys.append(body)
            windshield_polys.append(windshield)
        bodies.set_verts(body_polys)
        windshields.set_verts(windshield_polys)
        bodies.set_facecolor(colors[valid])
        windshields.set_facecolor(shaded[valid])

        active_highlight = collided and collision is not None and t >= collision
        outlined = highlight_mask & valid if active_highlight else np.zeros(len(colors), bool)
        bodies.set_edgecolor(np.where(outlined[valid], COLLISION, OUTLINE))
        bodies.set_linewidths(np.where(outlined[valid], 2.6, 1.1))

        burst_segments = []
        for ring, i in zip(rings, highlight_indices, strict=True):
            visible = active_highlight and bool(valid[i])
            ring.set_visible(visible)
            if not visible:
                continue
            cx, cy = tr_x[i, t], tr_y[i, t]
            radius = 0.55 * float(np.hypot(tr_length[i, t], tr_width[i, t])) + 0.9
            ring.center = (cx, cy)
            ring.set_radius(radius)
            for angle in np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False):
                direction = np.array([np.cos(angle), np.sin(angle)])
                center = np.array([cx, cy])
                burst_segments.append(
                    [center + direction * (radius + 0.15), center + direction * (radius + 0.85)]
                )
        if burst_segments:
            burst.set_segments(burst_segments)
            burst.set_visible(True)
        else:
            burst.set_visible(False)

        x, y = xy[ego]
        ax.set(xlim=(x - 30, x + 30), ylim=(y - 30, y + 30))
        footer = f"frame {t:02d}    {t / FPS:.1f} s"
        if fault:
            footer += f"  ·  {fault}"
        label.set_text(footer)

    return draw


def render(left, right, path, seed, mismatch=False, *, adversary_label=None, save=False):
    check_ffmpeg()
    fig = Figure(figsize=(2 * PANEL / 100, 7.2), dpi=100, facecolor="#091321")
    canvas = FigureCanvasAgg(fig)
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.065, top=0.9, wspace=0.035)
    fig.text(0.02, 0.955, left[0]["scenario_id"], color="white", fontsize=14)
    _figure_legend(fig)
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
