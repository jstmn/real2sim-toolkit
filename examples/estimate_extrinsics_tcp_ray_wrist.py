import dataclasses
import hashlib
import json
import pathlib
import time

import cv2
import numpy as np
import tyro

# The fingertip version of this script; its helpers are shared (`python examples/<script>.py` puts examples/ on
# sys.path)
from estimate_extrinsics_tcp_ray import (
    _BLUE_BGR,
    _GREEN_BGR,
    _px,
    _write_dropped_overlay,
    camera_rays,
    codex_reply,
    load_rgb_qpos,
    parse_codex_model_id,
    pnp_seed,
    project,
    ray_residuals,
)
from PIL import Image
from scipy.optimize import least_squares
from termcolor import colored
from transforms3d.quaternions import mat2quat

from r2st.constants import get_color_intrinsics
from r2st.extrinsics import T_to_vec, log_elapsed, vec_to_T, write_extrinsics_yaml
from r2st.geometry import depth_mm_to_meters, depth_rgb_to_pointcloud
from r2st.utils import farthest_point_sample_naive

"""
Estimate a wrist camera's extrinsics (--camera-link T camera, e.g. panda_hand T zedm) from a fixed point on the
robot's base, as a regression on rays. The same idea as estimate_extrinsics_tcp_ray.py, with the roles swapped: there
the camera is fixed and the gripper's TCP moves; here the camera moves with --camera-link and the base stays put.

The point is where the grey cable plugs into the connector on the +y side of the Panda's base (`panda_link0`):
BASE_CONNECTOR_LINK0, the centre of the connector's outer face in link0.dae (the `Shell009` / `Shell010` parts).

1. Loads `left/rgb` (or `rgb`) and `obs/qpos` of --camera from the h5.
2. Farthest-point samples --n-timesteps joint configurations (circular distance), as the other extrinsics scripts do.
   Point the wrist camera at the base from many arm poses while recording; frames that don't show the connector are
   dropped.
3. For each sampled frame, asks a VLM (through the Codex CLI, --vlm-model) for the connector's pixel. The VLM gets two
   images: --example-image, a frame with the connector circled in red, then the frame to label. Answers are cached as
   `frame_<i>.json` under `<h5_dir>/<h5_stem>/base_connector_vlm/<camera>__model=<vlm_model>__query=<hash>/` (the hash
   covers the prompt, schema and example image), next to `frame_<i>.png`: the frame with the answer drawn on it (or the
   reason it was dropped).
4. Forward kinematics (Jrl2) gives the connector in the --camera-link frame at each frame's joint configuration.
5. Optimizes the 6-DoF pose of the camera in --camera-link so that each frame's connector lies on the camera ray
   through its observed pixel: the residual is the connector's perpendicular distance (m) to that ray, with a soft-L1
   robust loss (--robust-scale-m). It starts from a RANSAC PnP fit of the same pairs (in the camera-link frame, the
   connector moves from frame to frame, so the pairs are spread out as PnP needs).
6. Writes the extrinsics YAML (parent_frame: --camera-link, child_frame: `<camera>_optical`, plus per-frame residuals)
   to --output-path.
7. With --visualize, shows the result in viser (robot-base frame) until Ctrl-C, one used frame at a time (dropdown):
   the robot, the camera at camera_link(q) T camera showing that frame's fit overlay, that frame's depth
   (--visualize-depth-dataset) placed with it, the connector (red sphere), the ray from the camera through the VLM's
   connector pixel (orange) and a red segment from that ray to the connector: its residual.

Fit overlays, rewritten on each run: `<h5_dir>/<h5_stem>/optimization_frames__base_connector_ray/<camera>__frame_<i>.png`.
The RGB frame, the VLM's connector pixel (green dot, with its confidence) and the connector projected with the estimated
extrinsics (blue cross) with its ray distance.

Needs the Codex CLI (`codex`) on PATH, logged in.

# Example usage:
    uv run python examples/estimate_extrinsics_tcp_ray_wrist.py \
        --h5-path /home/jm/Desktop/data/Dec17_calibration_ZEDm__12-17-2026__14-17-34/traj_0__VGA.h5 \
        --robot-id panda_zed_wrist_cam__panda_gripper \
        --camera zedm \
        --camera-model-id zedm_vga \
        --camera-link panda_hand \
        --n-timesteps 30 \
        --ignore-frame-idx 398 344 364 \
        --output-path /home/jm/Desktop/data/Dec17_calibration_ZEDm__12-17-2026__14-17-34/extrinsics_zedm.base_connector_ray.yaml \
        --visualize
"""

BASE_LINK = "panda_link0"
# Centre of the outer face of the connector on the +y side of the base, where the cable plugs in, in the panda_link0
# frame (m). From example-robot-data's meshes/visual/link0.dae: the connector parts Shell009 / Shell010 have bounding
# box centre x -0.024, z 0.037, and their outer face is at y 0.0766.
BASE_CONNECTOR_LINK0 = np.array([-0.0243, 0.0766, 0.037])
EXAMPLE_IMAGE = (
    pathlib.Path(__file__).resolve().parents[1] / "media" / "combined_rgb__traj_0__070__cable_connection.png"
)

_VLM_PROMPT = """You get two images of the base of a robot arm, seen from a camera mounted on the arm's wrist.

Image 1 is an example. Its red circle marks the point to find: where the thin grey cable plugs into the connector on
the side of the robot's white base.

Image 2 is a {width}x{height} pixel image. Find the same point in it: the end of the connector where the grey cable
plugs into the base. Answer with pixel coordinates in image 2: x from 0 (left edge) to {width_max} (right edge), y from
0 (top edge) to {height_max} (bottom edge). If the connector is not in image 2, or you cannot see where the cable plugs
in, set visible to false.
Give your confidence from 0 (a guess) to 1 (certain) that the point is on the connector."""

_VLM_SCHEMA = {
    "type": "object",
    "properties": {
        "visible": {"type": "boolean"},
        "connector_xy": {"type": "array", "items": {"type": "number"}},
        "confidence": {"type": "number"},
    },
    "required": ["visible", "connector_xy", "confidence"],
    "additionalProperties": False,
}


@dataclasses.dataclass
class Args:
    h5_path: pathlib.Path
    """Path to a demo h5 with `obs/qpos` and `obs/sensor_data/<camera>/left/rgb` (or `.../rgb`)."""

    robot_id: str
    """Jrl2 robot name, e.g. 'panda_zed_wrist_cam__panda_gripper'. See the README `{robot}__{eef}` table."""

    camera: str
    """Camera name in the h5, e.g. 'zedm'."""

    camera_model_id: str
    """Camera model id for the color K, e.g. 'zedm_vga'. See the README camera-model table."""

    camera_link: str
    """Jrl2 link the camera is rigidly attached to, e.g. 'panda_hand'. The extrinsics are camera_link T camera."""

    output_path: pathlib.Path
    """YAML path to write the estimated 4x4 camera extrinsics (camera_link T camera)."""

    n_timesteps: int = 30
    """Number of furthest-apart joint configurations to label with the VLM."""

    ignore_frame_idx: tuple[int, ...] = ()
    """FPS-sampled frames to leave out (e.g. a bad VLM answer). Each must be one of the sampled frames."""

    vlm_model: str = "codex:gpt-6.3-astra"
    """VLM that marks the connector: `codex:<model>` or `codex:<model>:<reasoning effort>`, run with `codex exec`."""

    example_image: pathlib.Path = EXAMPLE_IMAGE
    """Image with the connector circled in red, shown to the VLM before each frame."""

    robust_scale_m: float = 0.01
    """Soft-L1 scale (m): ray distances well above this count roughly linearly instead of squared."""

    pnp_ransac_reprojection_px: float = 15.0
    """RANSAC inlier threshold (px) for the PnP fit that starts the optimization."""

    visualize: bool = False
    """After the fit, show one used frame at a time in viser (robot-base frame) until Ctrl-C: the robot, the depth
    pointcloud placed with the estimated extrinsics, the camera, the connector and its ray."""

    visualize_depth_dataset: str = "left/depth_noisy"
    """Depth under `obs/sensor_data/<camera>/` that --visualize unprojects, e.g. `left/depth_s2m2`."""


def connector_in_camera_link(robot, qpos: np.ndarray, camera_link: str) -> np.ndarray:
    """(N, 3) BASE_CONNECTOR_LINK0 in the `camera_link` frame for each row of `qpos`. Columns of `qpos` are a prefix of
    the robot's actuated joints; any missing ones (e.g. fingers with --no-gripper) are set to 0."""
    names = list(robot.actuated_joint_names)
    assert qpos.shape[1] <= len(names), f"qpos has {qpos.shape[1]} columns, {robot.name} has {len(names)} joints"
    for link in (camera_link, BASE_LINK):
        assert link in robot.link_names, f"{link!r} is not a link of {robot.name}: {robot.link_names}"
    out = np.empty((qpos.shape[0], 3), dtype=np.float64)
    for i, q in enumerate(qpos):
        poses = link_poses(robot, q)
        T_link_base0 = np.linalg.inv(poses[camera_link]) @ poses[BASE_LINK]
        out[i] = T_link_base0[:3, :3] @ BASE_CONNECTOR_LINK0 + T_link_base0[:3, 3]
    return out


def vlm_cache_path(args: Args, query_id: str, frame_idx: int) -> pathlib.Path:
    folder = (
        args.h5_path.parent
        / args.h5_path.stem
        / "base_connector_vlm"
        / f"{args.camera}__model={args.vlm_model}__query={query_id}"
    )
    return folder / f"frame_{frame_idx:05d}.json"


def draw_connector(rgb: np.ndarray, xy: np.ndarray, confidence: float) -> np.ndarray:
    """BGR copy of `rgb` with the VLM's connector pixel as a green dot labelled with its coordinates and confidence."""
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    p = _px(xy)
    cv2.circle(img, p, 4, _GREEN_BGR, -1, cv2.LINE_AA)
    cv2.putText(
        img,
        f"({xy[0]:.0f}, {xy[1]:.0f}) conf {confidence:.2f}",
        (p[0] + 6, p[1] - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        _GREEN_BGR,
        1,
        cv2.LINE_AA,
    )
    return img


def connector_for_frame(
    args: Args, query_id: str, example_rgb: np.ndarray, frame_idx: int, rgb: np.ndarray
) -> tuple[np.ndarray, float] | None:
    """(connector_xy, confidence) for one frame, from the cache or the VLM. None if the connector is not visible."""
    cache_path = vlm_cache_path(args, query_id, frame_idx)
    if cache_path.is_file():
        answer = json.loads(cache_path.read_text())
    else:
        H, W = rgb.shape[:2]
        prompt = _VLM_PROMPT.format(width=W, height=H, width_max=W - 1, height_max=H - 1)
        answer = json.loads(codex_reply(args.vlm_model, prompt, [example_rgb, rgb], _VLM_SCHEMA))
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(answer, indent=2))
    overlay_path = cache_path.with_suffix(".png")
    H, W = rgb.shape[:2]
    if not answer["visible"]:
        _write_dropped_overlay(overlay_path, rgb, "VLM: connector not visible")
        return None
    xy = np.asarray(answer["connector_xy"], dtype=np.float64)
    if xy.shape != (2,) or not (0 <= xy[0] < W and 0 <= xy[1] < H):
        print(colored(f"[warn] frame {frame_idx}: VLM answered an invalid pixel {answer}, dropping it", "yellow"))
        _write_dropped_overlay(overlay_path, rgb, f"VLM: invalid pixel {xy.tolist()}")
        return None
    confidence = float(answer["confidence"])
    assert cv2.imwrite(str(overlay_path), draw_connector(rgb, xy, confidence)), f"Failed to write {overlay_path}"
    return xy, confidence


def link_poses(robot, q: np.ndarray) -> dict[str, np.ndarray]:
    """Every link's pose in the robot base frame at `q` (a prefix of the actuated joints; missing ones are 0)."""
    names = list(robot.actuated_joint_names)
    return robot.get_all_link_poses_non_batched(
        {name: (float(q[j]) if j < q.shape[0] else 0.0) for j, name in enumerate(names)}
    )


def visualize_result(
    args: Args,
    robot,
    K: np.ndarray,
    T_link_cam: np.ndarray,
    used_idx: np.ndarray,
    rgb_all: np.ndarray,
    qpos_all: np.ndarray,
    rays_cam: np.ndarray,
    overlays_rgb: list[np.ndarray],
) -> None:
    """Viser view of the final extrinsics in the robot-base frame, one used frame at a time (dropdown), until Ctrl-C:
    the robot at that frame's joints, the camera placed at camera_link(q) T camera showing the fit overlay, the depth
    pointcloud placed with it, the connector (red sphere), the ray from the camera through the VLM's connector pixel
    (orange), and a red segment from that ray to the connector (its residual). The depth's base and table should land
    on the robot's base and the grid."""
    import h5py
    import viser
    from viser.extras import ViserUrdf

    from r2st.extrinsics import MeshUtils

    depth_path = f"obs/sensor_data/{args.camera}/{args.visualize_depth_dataset}"
    with h5py.File(args.h5_path, "r") as f:
        assert depth_path in f, f"{args.h5_path}: missing {depth_path} (--visualize-depth-dataset)"
        depth_all = f[depth_path][:]
    H, W = rgb_all.shape[1:3]

    server = viser.ViserServer()
    MeshUtils.add_xy_grid(server)
    urdf_vis = ViserUrdf(server, robot._yourdfpy_model, root_node_name="/robot")
    frustum = server.scene.add_camera_frustum(
        "/camera", fov=float(2.0 * np.arctan(H / (2.0 * K[1, 1]))), aspect=W / H, scale=0.06, image=overlays_rgb[0]
    )
    pcd = server.scene.add_point_cloud("/pcd", points=np.zeros((1, 3), np.float32), colors=(0, 0, 0), point_size=0.003)
    connector = server.scene.add_icosphere("/connector", radius=0.006, color=(255, 0, 0))
    ray = server.scene.add_line_segments("/ray", np.zeros((1, 2, 3)), colors=(255, 160, 0), line_width=3.0)
    error = server.scene.add_line_segments("/ray_error", np.zeros((1, 2, 3)), colors=(255, 0, 0), line_width=4.0)
    frames = [str(f) for f in sorted(used_idx.tolist())]
    dropdown = server.gui.add_dropdown("frame", frames)
    play_button = server.gui.add_button("play sequence")
    playing = [False]

    @play_button.on_click
    def _(_) -> None:
        playing[0] = not playing[0]
        play_button.label = "pause" if playing[0] else "play sequence"

    def show(frame: int) -> None:
        i = int(np.flatnonzero(used_idx == frame)[0])
        q = qpos_all[frame]
        q_named = {name: float(q[j]) for j, name in enumerate(robot.actuated_joint_names) if j < q.shape[0]}
        urdf_vis.update_cfg(np.array([q_named.get(name, 0.0) for name in urdf_vis.get_actuated_joint_names()]))
        poses = link_poses(robot, q)
        T_base_cam = poses[args.camera_link] @ T_link_cam
        R, t = T_base_cam[:3, :3], T_base_cam[:3, 3]
        frustum.wxyz, frustum.position, frustum.image = mat2quat(R), t, overlays_rgb[i]
        pts_cam, colors = depth_rgb_to_pointcloud(depth_mm_to_meters(depth_all[frame]), rgb_all[frame], K)
        pcd.points, pcd.colors = (pts_cam @ R.T + t).astype(np.float32), colors
        p_conn = poses[BASE_LINK][:3, :3] @ BASE_CONNECTOR_LINK0 + poses[BASE_LINK][:3, 3]
        connector.position = p_conn
        # From the camera origin through the connector pixel, to 0.15 m past the point closest to the connector
        ray_world = R @ rays_cam[i]
        closest = t + max(float(np.dot(p_conn - t, ray_world)), 0.0) * ray_world
        ray.points = np.stack([t, closest + 0.15 * ray_world])[None]
        error.points = np.stack([closest, p_conn])[None]

    dropdown.on_update(lambda _: show(int(dropdown.value)))
    show(int(dropdown.value))
    print(f"[info] Viser view at http://{server.get_host()}:{server.get_port()} (Ctrl-C to quit)")
    while True:
        time.sleep(1.0)
        if playing[0]:
            dropdown.value = frames[(frames.index(dropdown.value) + 1) % len(frames)]


def main(args: Args) -> None:
    parse_codex_model_id(args.vlm_model)  # fail on a bad --vlm-model before any work
    assert args.h5_path.is_file(), f"{args.h5_path} not found"
    assert args.example_image.is_file(), f"--example-image {args.example_image} not found"
    assert args.n_timesteps >= 4, f"n_timesteps must be >= 4, got {args.n_timesteps}"
    from jrl2.robots import get_robot_by_name

    robot = get_robot_by_name(args.robot_id)
    color_intrinsics = get_color_intrinsics(args.camera_model_id)
    K = color_intrinsics.intrinsic_matrix.astype(np.float64)
    example_rgb = np.asarray(Image.open(args.example_image).convert("RGB"))
    query_id = hashlib.sha1(
        (_VLM_PROMPT + json.dumps(_VLM_SCHEMA, sort_keys=True)).encode() + example_rgb.tobytes()
    ).hexdigest()[:8]

    t0 = time.perf_counter()
    rgb_all, qpos_all = load_rgb_qpos(args.h5_path, args.camera)
    log_elapsed(f"Loaded rgb{rgb_all.shape} qpos{qpos_all.shape}", t0)
    n_frames, H, W = rgb_all.shape[:3]
    assert (H, W) == (color_intrinsics.height, color_intrinsics.width), (
        f"{args.camera} rgb is {H}x{W} but {args.camera_model_id} intrinsics are "
        f"{color_intrinsics.height}x{color_intrinsics.width}"
    )
    assert args.n_timesteps <= n_frames, f"n_timesteps={args.n_timesteps} > n_frames={n_frames}"

    fps_idx = np.asarray(farthest_point_sample_naive(qpos_all, args.n_timesteps, distance="circular"), dtype=np.int64)
    print(f"[info] FPS circular joint samples at RGB frames {fps_idx.tolist()}")
    for frame_idx in args.ignore_frame_idx:
        assert frame_idx in fps_idx, f"--ignore-frame-idx {frame_idx} is not an FPS-sampled frame: {fps_idx.tolist()}"
    fps_idx = np.asarray([i for i in fps_idx.tolist() if i not in args.ignore_frame_idx], dtype=np.int64)
    if args.ignore_frame_idx:
        print(f"[info] Ignoring frames {list(args.ignore_frame_idx)} (--ignore-frame-idx)")

    used, connector_px, confidences = [], [], []
    for frame_idx in fps_idx.tolist():
        found = connector_for_frame(args, query_id, example_rgb, frame_idx, rgb_all[frame_idx])
        if found is None:
            print(colored(f"[warn] frame {frame_idx}: VLM did not see the connector, skipping it", "yellow"))
            continue
        used.append(frame_idx)
        connector_px.append(found[0])
        confidences.append(found[1])
    print(f"[info] VLM connector on {len(used)}/{fps_idx.size} frames")
    assert len(used) >= 4, f"Need >= 4 frames with the connector, got {len(used)}"

    used_idx = np.asarray(used, dtype=np.int64)
    px_arr = np.asarray(connector_px, dtype=np.float64)
    connector_link = connector_in_camera_link(robot, qpos_all[used_idx], args.camera_link)
    rays_cam = camera_rays(K, px_arr)

    # The tcp_ray helpers take the points in a "world" frame and its T_world_cam: here that frame is --camera-link
    T_seed = pnp_seed(K, connector_link, px_arr, args.pnp_ransac_reprojection_px)
    seed_dist = np.linalg.norm(ray_residuals(T_seed, connector_link, rays_cam), axis=1)
    print(f"[info] Seed: median ray distance {np.median(seed_dist) * 1000:.1f} mm")

    result = least_squares(
        lambda x: ray_residuals(vec_to_T(x), connector_link, rays_cam).reshape(-1),
        T_to_vec(T_seed),
        loss="soft_l1",
        f_scale=args.robust_scale_m,
    )
    best_T = vec_to_T(result.x)
    dist = np.linalg.norm(ray_residuals(best_T, connector_link, rays_cam), axis=1)
    reproj = np.linalg.norm(project(K, best_T, connector_link) - px_arr, axis=1)
    print(f"[info] least_squares: {result.message} ({result.nfev} evaluations)")
    print(
        f"[info] {len(used)} frames: ray distance median {np.median(dist) * 1000:.1f} mm, max {dist.max() * 1000:.1f} mm"
        f" | reprojection median {np.median(reproj):.1f} px, max {reproj.max():.1f} px"
    )

    projected = project(K, best_T, connector_link)
    frames_dir = args.h5_path.parent / args.h5_path.stem / "optimization_frames__base_connector_ray"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob(f"{args.camera}__frame_*.png"):
        old.unlink()
    fit_overlays_rgb = []
    for i, frame_idx in enumerate(used):
        img = draw_connector(rgb_all[frame_idx], px_arr[i], confidences[i])
        cv2.drawMarker(img, _px(projected[i]), _BLUE_BGR, cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
        label = f"FK connector (blue): {dist[i] * 1000:.1f} mm from ray, {reproj[i]:.1f} px"
        cv2.putText(img, label, (8, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, _BLUE_BGR, 1, cv2.LINE_AA)
        out = frames_dir / f"{args.camera}__frame_{frame_idx:05d}.png"
        assert cv2.imwrite(str(out), img), f"Failed to write {out}"
        fit_overlays_rgb.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    print(f"[info] Fit overlays in {colored(str(frames_dir), 'blue')}")

    t, q_wxyz = best_T[:3, 3], mat2quat(best_T[:3, :3])
    payload = {
        "camera": args.camera,
        "robot_id": args.robot_id,
        "camera_model_id": args.camera_model_id,
        "parent_frame": args.camera_link,
        "child_frame": f"{args.camera}_optical",
        "h5_path": str(args.h5_path),
        "method": "base_connector_ray",
        "vlm_model": args.vlm_model,
        "example_image": str(args.example_image),
        "base_connector_link0": BASE_CONNECTOR_LINK0.tolist(),
        "n_timesteps": args.n_timesteps,
        "sampled_frame_indices": fps_idx.tolist(),
        "ignored_frame_indices": list(args.ignore_frame_idx),
        "used_frame_indices": used_idx.tolist(),
        "vlm_confidence": confidences,
        "ray_distance_m": [float(d) for d in dist],
        "reprojection_px": [float(r) for r in reproj],
        "cost": float(np.median(dist)),
        "translation": t.tolist(),
        "quaternion_wxyz": q_wxyz.tolist(),
        "matrix": best_T.tolist(),
    }
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    write_extrinsics_yaml(args.output_path, payload)
    print(
        f"✅ Estimated camera extrinsics ({args.camera_link} T {args.camera}) written to "
        f"{colored(str(args.output_path), 'blue')}"
    )
    print(f"[info] translation={t}")
    print(f"[info] quaternion_wxyz={q_wxyz}")
    if args.visualize:
        visualize_result(args, robot, K, best_T, used_idx, rgb_all, qpos_all, rays_cam, fit_overlays_rgb)


if __name__ == "__main__":
    main(tyro.cli(Args))
