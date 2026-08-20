from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image


def load_generator(monkeypatch: pytest.MonkeyPatch) -> Any:
    graph_dir = Path(__file__).resolve().parents[1] / "graphs"
    monkeypatch.syspath_prepend(str(graph_dir))
    sys.modules.pop("generate_qwen_animations", None)
    return importlib.import_module("generate_qwen_animations")


def probe_video(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,pix_fmt,avg_frame_rate,nb_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)["streams"][0]


def test_motion_curve_and_progressive_line_are_continuous(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load_generator(monkeypatch)

    assert module.time_source.TARGET_LABEL == (
        "Current Inference Providers: prefill 32B model"
    )
    assert module.time_source.DIRECT_LABEL == "Use small model: copy 8B's cache"

    samples = [module.cubic_bezier_ease(value / 20) for value in range(21)]
    assert samples[0] == 0.0
    assert samples[-1] == 1.0
    assert samples == sorted(samples)
    assert samples[10] > 0.5
    assert module.phase(0.1, 0.2, 0.6) == 0.0
    assert module.phase(0.7, 0.2, 0.6) == 1.0

    x_values = np.arange(6, dtype=float)
    y_values = np.array([0.0, 10.0, 20.0, 40.0, 80.0, 160.0])
    start_x, start_y = module.progressive_series(x_values, y_values, 0.0)
    mid_x, mid_y = module.progressive_series(x_values, y_values, 0.5)
    end_x, end_y = module.progressive_series(x_values, y_values, 1.0)

    assert start_x.size == start_y.size == 0
    assert mid_x.tolist() == [0.0, 1.0, 2.0, 2.5]
    assert mid_y.tolist() == [0.0, 10.0, 20.0, 30.0]
    assert np.array_equal(end_x, x_values)
    assert np.array_equal(end_y, y_values)


def test_cli_renders_both_h264_video_workflows(tmp_path: Path) -> None:
    script = (
        Path(__file__).resolve().parents[1] / "graphs" / "generate_qwen_animations.py"
    )
    output_dir = tmp_path / "videos"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--output-dir",
            str(output_dir),
            "--fps",
            "2",
            "--line-duration",
            "1",
            "--summary-duration",
            "1",
            "--width",
            "320",
            "--height",
            "180",
            "--dpi",
            "60",
            "--bitrate",
            "300",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    outputs = [
        output_dir / "qwen8b_32btime_animated.mp4",
        output_dir / "qwen32b_projection_summary_animated.mp4",
    ]
    assert result.stdout.splitlines() == [str(path) for path in outputs]
    for output in outputs:
        assert output.exists()
        assert output.stat().st_size > 5_000
        stream = probe_video(output)
        assert stream == {
            "codec_name": "h264",
            "width": 320,
            "height": 180,
            "pix_fmt": "yuv420p",
            "avg_frame_rate": "2/1",
            "nb_frames": "2",
        }

    first_frame = tmp_path / "line-first.png"
    final_frame = tmp_path / "line-final.png"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(outputs[0]),
            "-vf",
            "select=eq(n\\,0)",
            "-frames:v",
            "1",
            str(first_frame),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(outputs[0]),
            "-vf",
            "select=eq(n\\,1)",
            "-frames:v",
            "1",
            str(final_frame),
        ],
        check=True,
    )
    first_pixels = np.asarray(Image.open(first_frame).convert("RGB"))
    final_pixels = np.asarray(Image.open(final_frame).convert("RGB"))

    def red_callout_pixels(pixels: np.ndarray) -> int:
        plot_area = pixels[:, : int(pixels.shape[1] * 0.89)]
        red, green, blue = (plot_area[..., channel] for channel in range(3))
        return int(np.count_nonzero((red > 150) & (green < 130) & (blue < 130)))

    assert red_callout_pixels(first_pixels) == 0
    assert red_callout_pixels(final_pixels) > 20


@pytest.mark.parametrize(
    ("filename", "fps", "duration", "width", "height", "message"),
    [
        ("video.gif", 30, 1.0, 320, 180, r"\.mp4 extension"),
        ("video.mp4", 0, 1.0, 320, 180, "fps and duration"),
        ("video.mp4", 30, 0.0, 320, 180, "fps and duration"),
        ("video.mp4", 30, 1.0, 321, 180, "positive even integers"),
        ("video.mp4", 30, 1.0, 320, 181, "positive even integers"),
    ],
)
def test_video_validation_rejects_unplayable_settings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    filename: str,
    fps: int,
    duration: float,
    width: int,
    height: int,
    message: str,
) -> None:
    module = load_generator(monkeypatch)
    with pytest.raises(ValueError, match=message):
        module._validate_video_settings(
            tmp_path / filename, fps, duration, width, height
        )
