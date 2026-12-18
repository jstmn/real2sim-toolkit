import dataclasses
import json
import pathlib
from typing import Literal

import h5py
import numpy as np
import tyro

from r2st.stereo_depth import cached_s2m2_depth_m
from r2st.utils import validate_stereo_depth_camera_group

"""
Write S2M2 stereo depth into a stereo-layout h5 as `obs/sensor_data/<cam>/left/depth_s2m2`, next to the camera's own
depth (`left/depth_noisy`, which is left untouched).

For each camera with a stereo pair (`left/rgb` + `right/rgb`):
  - S2M2 depth is computed from the pair (disparity cached under `<h5 dir>/<h5 stem>/s2m2_disparity/`, as in
    Examples 5 and 6), using fx and the baseline from the `<cam>_camera_info.json` saved next to the h5, so they are
    exactly the rectification the recording used.
  - Cameras that already have `left/depth_s2m2` are skipped (pass --overwrite to recompute them).
  - `left/depth_s2m2` is written in the same format as `left/depth_noisy`: uint16 mm (0 = no return),
    aligned to `left/rgb`, unprojected with the left K. Its attrs are `s2m2_model` and `s2m2_refine_iter`.
    `left/depth_s2m2_timestamp_ms` is the `left/rgb` capture time.

The h5 is modified in place.

# Example usage:
    uv run python examples/write_s2m2_depth_to_h5.py \
        --h5-filepath /home/jm/Desktop/data/Dec16_calibration_ZED__12-16-2026__15-05-43/traj_0__VGA.h5 \
        --s2m2-model XL
"""

S2M2_DEPTH = "left/depth_s2m2"


@dataclasses.dataclass
class Args:
    h5_filepath: pathlib.Path
    """Stereo-layout h5 (`obs/sensor_data/<cam>/left/rgb`, `.../right/rgb`), modified in place."""

    s2m2_model: Literal["S", "M", "L", "XL"]
    """S2M2 model size."""

    cameras: list[str] | None = None
    """Cameras to write. Default: every camera in the h5 with a stereo pair."""

    s2m2_refine_iter: int = 3
    """S2M2 local refinement iterations."""

    overwrite: bool = False
    """Recompute and overwrite `left/depth_s2m2` for cameras that already have it, instead of skipping them."""


def stereo_cameras(f: h5py.File) -> list[str]:
    group = f["obs/sensor_data"]
    return [cam for cam in group if "left/rgb" in group[cam] and "right/rgb" in group[cam]]


def fx_and_baseline_m(h5_filepath: pathlib.Path, camera: str, image_hw: tuple[int, int]) -> tuple[float, float]:
    """fx and baseline of the rectified pair, from the `<cam>_camera_info.json` panda_utils saves next to the h5."""
    info_path = h5_filepath.parent / f"{camera}_camera_info.json"
    assert info_path.is_file(), f"{info_path} not found: need it for {camera}'s fx and stereo baseline"
    info = json.loads(info_path.read_text())
    left, right = info["left"], info["right"]
    assert (left["height"], left["width"]) == image_hw, (
        f"{info_path}: left is {left['height']}x{left['width']}, but {camera} left/rgb is {image_hw[0]}x{image_hw[1]}"
    )
    fx = float(left["k"][0])
    # Rectified right projection: p[3] = -fx * baseline
    baseline_m = -float(right["p"][3]) / float(right["p"][0])
    assert fx > 0 and baseline_m > 0, f"{info_path}: fx={fx}, baseline_m={baseline_m}"
    return fx, baseline_m


def write_camera(args: Args, camera: str) -> None:
    with h5py.File(args.h5_filepath, "r") as f:
        if not args.overwrite and S2M2_DEPTH in f[f"obs/sensor_data/{camera}"]:
            existing = f[f"obs/sensor_data/{camera}/{S2M2_DEPTH}"]
            print(
                f"[info] {camera}: {S2M2_DEPTH} already present (s2m2_model={existing.attrs.get('s2m2_model')}, "
                f"s2m2_refine_iter={existing.attrs.get('s2m2_refine_iter')}), skipping. Pass --overwrite to recompute"
            )
            return
        validate_stereo_depth_camera_group(f, args.h5_filepath, camera)
        group = f[f"obs/sensor_data/{camera}"]
        left_rgb = group["left/rgb"][:]
        right_rgb = group["right/rgb"][:]
        rgb_timestamp_ms = group["left/rgb_timestamp_ms"][:]

    T, H, W = left_rgb.shape[:3]
    fx, baseline_m = fx_and_baseline_m(args.h5_filepath, camera, (H, W))
    print(f"[info] {camera}: {T} frames {H}x{W}, fx={fx:.3f}, baseline={baseline_m * 1000:.2f} mm")

    depth_m = cached_s2m2_depth_m(
        args.h5_filepath, camera, left_rgb, right_rgb, fx, baseline_m, args.s2m2_model, args.s2m2_refine_iter
    )
    assert depth_m.shape == (T, H, W), f"S2M2 depth is {depth_m.shape}, expected {(T, H, W)}"
    depth_mm = np.round(depth_m * 1000.0).clip(0, np.iinfo(np.uint16).max).astype(np.uint16)
    valid = depth_mm > 0
    print(
        f"[info] {camera}: S2M2 depth {valid.mean():.1%} valid, "
        f"median {np.median(depth_mm[valid]) / 1000.0 if valid.any() else float('nan'):.3f} m"
    )

    with h5py.File(args.h5_filepath, "a") as f:
        group = f[f"obs/sensor_data/{camera}"]
        for name in (S2M2_DEPTH, f"{S2M2_DEPTH}_timestamp_ms"):
            if name in group:
                del group[name]
        dataset = group.create_dataset(
            S2M2_DEPTH, data=depth_mm, chunks=(1, H, W), compression="gzip", compression_opts=1
        )
        dataset.attrs["s2m2_model"] = args.s2m2_model
        dataset.attrs["s2m2_refine_iter"] = args.s2m2_refine_iter
        group.create_dataset(f"{S2M2_DEPTH}_timestamp_ms", data=rgb_timestamp_ms)
    print(f"[info] {camera}: wrote S2M2 depth to obs/sensor_data/{camera}/{S2M2_DEPTH}")


def main() -> None:
    args = tyro.cli(Args)
    assert args.h5_filepath.is_file(), f"{args.h5_filepath} not found"
    with h5py.File(args.h5_filepath, "r") as f:
        available = stereo_cameras(f)
    cameras = args.cameras if args.cameras is not None else available
    assert cameras, f"{args.h5_filepath} has no camera with left/rgb + right/rgb"
    missing = sorted(set(cameras) - set(available))
    assert not missing, f"{missing} have no stereo pair in {args.h5_filepath}; available: {available}"
    for camera in cameras:
        write_camera(args, camera)


if __name__ == "__main__":
    main()
