"""Render a simulated history as a top-down MP4."""

import shutil
from pathlib import Path

import imageio.v2 as imageio
import imageio_ffmpeg
from waymax import visualization


def check_ffmpeg():
    try:
        executable = imageio_ffmpeg.get_ffmpeg_exe()
    except RuntimeError as exc:
        raise RuntimeError("MP4 rendering requires ffmpeg") from exc
    if not shutil.which(executable):
        raise RuntimeError("MP4 rendering requires an executable ffmpeg")


def render_mp4(state, path, fps=10, start_step=0):
    check_ffmpeg()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    config = dict(front_x=48, back_x=48, front_y=48, back_y=48, px_per_meter=4)
    with imageio.get_writer(path, format="FFMPEG", fps=fps, codec="libx264") as writer:
        for t in range(start_step, int(state.timestep) + 1):
            frame = visualization.plot_simulator_state(
                state.replace(timestep=t), use_log_traj=False, viz_config=config
            )
            writer.append_data(frame)
