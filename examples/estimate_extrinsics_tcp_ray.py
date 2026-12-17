import dataclasses
import hashlib
import json
import pathlib
import shutil
import subprocess
import tempfile
import time

import cv2
import h5py
import numpy as np
import tyro
from PIL import Image
from scipy.optimize import least_squares
from termcolor import colored
from transforms3d.quaternions import mat2quat

from r2st.constants import get_color_intrinsics
from r2st.extrinsics import (
    T_to_vec,
    log_elapsed,
    vec_to_T,
    write_extrinsics_yaml,
)
from r2st.geometry import depth_mm_to_meters, depth_rgb_to_pointcloud
from r2st.utils import farthest_point_sample_naive, rgb_depth_dataset_paths

"""
Estimate a camera's extrinsics (robot-base T camera) from the gripper's TCP, as a regression on rays.

1. Loads `left/rgb` (or `rgb`) and `obs/qpos` of --camera from the h5.
2. Farthest-point samples --n-timesteps joint configurations (circular distance), as the other extrinsics scripts do.
3. For each sampled frame, asks a VLM (through the Codex CLI, --vlm-model) for the pixel of the left and the right fingertip. The
   observed TCP pixel is their midpoint. Answers are cached as `frame_<i>.json` under
   `<h5_dir>/<h5_stem>/tcp_vlm/<camera>__model=<vlm_model>__query=<prompt hash>/`, so a rerun does not query again, next to
   `frame_<i>.png`: the frame with the answer drawn on it (or the reason it was dropped).
   Frames where the VLM can't see both fingertips are dropped.
4. Forward kinematics (Jrl2) gives the TCP (`--tcp-link`, default `panda_hand_tcp`) in the robot base frame.
5. Optimizes the 6-DoF camera pose so that each FK TCP lies on the camera ray through its observed TCP pixel: the
   residual is the TCP's perpendicular distance (m) to that ray, with a soft-L1 robust loss (--robust-scale-m). It
   starts from a RANSAC PnP fit of the same pairs. Every frame the VLM labelled is used.
6. Writes the extrinsics YAML (same fields as the other scripts, plus per-frame residuals) to --output-path.
7. With --visualize, shows the result in viser (robot-base frame) until Ctrl-C, one used frame at a time (dropdown):
   the robot, that frame's depth (--visualize-depth-dataset, colored by RGB) placed with the estimated extrinsics, the
   camera showing that frame's fit overlay (below), the ray from the camera origin through the VLM's TCP pixel (orange),
   and a red segment from that ray to the frame's FK TCP: its residual.
   Every used frame's FK TCP is shown at once, as red spheres.

Fit overlays, rewritten on each run: `<h5_dir>/<h5_stem>/optimization_frames__tcp_ray/<camera>__frame_<i>.png`. The RGB
frame, the VLM's fingertips as green dots with their pixel coordinates and confidence, the observed TCP (their
midpoint) as a red circle, and the FK TCP projected with the estimated extrinsics (blue cross) with its ray distance.

Needs the Codex CLI (`codex`) on PATH, logged in.

# Example usage:
    uv run python examples/estimate_extrinsics_tcp_ray.py \
        --h5-path /home/jm/Desktop/data/Dec16_calibration_ZED__12-16-2026__15-05-43/traj_0__VGA.h5 \
        --robot-id panda_zed_wrist_cam__panda_gripper \
        --camera zed \
        --camera-model-id zed_vga \
        --n-timesteps 20 \
        --output-path /home/jm/Desktop/data/Dec16_calibration_ZED__12-16-2026__15-05-43/extrinsics_zed.tcp_ray.yaml
"""

_GREEN_BGR = (0, 220, 0)
_RED_BGR = (0, 0, 255)
_BLUE_BGR = (255, 120, 0)

_VLM_PROMPT = """This is a {width}x{height} pixel image of a robot arm with a two-finger parallel gripper.
Find the tip of each of the gripper's two fingers: the center of the inner pad at the very end of each finger, where
it would touch an object it grasps. "left" is the finger on the left side of the image, "right" the one on the right.
Answer with pixel coordinates in this image: x from 0 (left edge) to {width_max} (right edge), y from 0 (top edge) to
{height_max} (bottom edge). If the gripper is not in the image, or you cannot see both fingertips, set visible to
false.
For each fingertip, give your confidence from 0 (a guess) to 1 (certain) that the point is on that finger's tip."""

_VLM_SCHEMA = {
    "type": "object",
    "properties": {
        "visible": {"type": "boolean"},
        "left_finger_xy": {"type": "array", "items": {"type": "number"}},
        "right_finger_xy": {"type": "array", "items": {"type": "number"}},
        "left_finger_confidence": {"type": "number"},
        "right_finger_confidence": {"type": "number"},
    },
    "required": ["visible", "left_finger_xy", "right_finger_xy", "left_finger_confidence", "right_finger_confidence"],
    "additionalProperties": False,
}

# Cached answers are keyed on the prompt and schema, so changing either re-queries the VLM
_VLM_QUERY_ID = hashlib.sha1((_VLM_PROMPT + json.dumps(_VLM_SCHEMA, sort_keys=True)).encode()).hexdigest()[:8]

CODEX_MODEL_PREFIX = "codex:"
CODEX_REASONING_EFFORTS = ("minimal", "low", "medium", "high", "xhigh")
_CODEX_STDERR_TAIL_CHARS = 4000


@dataclasses.dataclass
class Args:
    h5_path: pathlib.Path
    """Path to a demo h5 with `obs/qpos` and `obs/sensor_data/<camera>/left/rgb` (or `.../rgb`)."""

    robot_id: str
    """Jrl2 robot name, e.g. 'panda_zed_wrist_cam__panda_gripper'. See the README `{robot}__{eef}` table."""

    camera: str
    """Camera name in the h5, e.g. 'zed'."""

    camera_model_id: str
    """Camera model id for the color K, e.g. 'zed_vga'. See the README camera-model table."""

    output_path: pathlib.Path
    """YAML path to write the estimated 4x4 camera extrinsics (robot-base T camera)."""

    n_timesteps: int = 20
    """Number of furthest-apart joint configurations to label with the VLM."""

    ignore_frame_idx: tuple[int, ...] = ()
    """FPS-sampled frames to leave out (e.g. a bad VLM answer). Each must be one of the sampled frames."""

    vlm_model: str = "codex:gpt-6.3-astra"
    """VLM that marks the fingertips: `codex:<model>` or `codex:<model>:<reasoning effort>`, run with `codex exec`."""

    tcp_link: str = "panda_hand_tcp"
    """Jrl2 link whose origin is the point between the fingertips."""

    robust_scale_m: float = 0.01
    """Soft-L1 scale (m): ray distances well above this count roughly linearly instead of squared."""

    # Disabled outlier rejection, see the commented-out loop in main()
    # outlier_threshold_m: float = 0.02
    # """Frames whose TCP is farther than this from its ray after a fit are dropped, and the fit is rerun."""

    pnp_ransac_reprojection_px: float = 15.0
    """RANSAC inlier threshold (px) for the PnP fit that starts the optimization."""

    visualize: bool = False
    """After the fit, show one frame at a time in viser: robot, depth pointcloud, camera, TCP and its ray."""

    visualize_depth_dataset: str = "left/depth_noisy"
    """Depth under `obs/sensor_data/<camera>/` that --visualize unprojects, e.g. `left/depth_s2m2`."""


def load_rgb_qpos(h5_path: pathlib.Path, camera: str) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(h5_path, "r") as f:
        rgb_path, _ = rgb_depth_dataset_paths(f, h5_path, camera)
        assert "obs/qpos" in f, f"{h5_path}: missing obs/qpos"
        rgb = f[rgb_path][:]
        qpos = np.asarray(f["obs/qpos"][:], dtype=np.float64)
    assert qpos.ndim == 2 and qpos.shape[0] == rgb.shape[0], f"obs/qpos {qpos.shape} vs {camera} rgb {rgb.shape}"
    return rgb, qpos


def tcp_positions_base(robot, qpos: np.ndarray, tcp_link: str) -> np.ndarray:
    """(N, 3) position of `tcp_link` in the robot base frame for each row of `qpos`. Columns of `qpos` are a prefix of
    the robot's actuated joints; any missing ones (e.g. fingers with --no-gripper) are set to 0."""
    names = list(robot.actuated_joint_names)
    assert qpos.shape[1] <= len(names), f"qpos has {qpos.shape[1]} columns, {robot.name} has {len(names)} joints"
    assert tcp_link in robot.link_names, f"{tcp_link!r} is not a link of {robot.name}: {robot.link_names}"
    out = np.empty((qpos.shape[0], 3), dtype=np.float64)
    for i, q in enumerate(qpos):
        q_dict = {name: (float(q[j]) if j < q.shape[0] else 0.0) for j, name in enumerate(names)}
        out[i] = robot.get_all_link_poses_non_batched(q_dict)[tcp_link][:3, 3]
    return out


def vlm_cache_path(h5_path: pathlib.Path, camera: str, vlm_model: str, frame_idx: int) -> pathlib.Path:
    folder = h5_path.parent / h5_path.stem / "tcp_vlm" / f"{camera}__model={vlm_model}__query={_VLM_QUERY_ID}"
    return folder / f"frame_{frame_idx:05d}.json"


def parse_codex_model_id(model_id: str) -> tuple[str, str | None]:
    """`codex:<model>` or `codex:<model>:<effort>` -> (model, effort). Without an effort, codex uses
    `model_reasoning_effort` from ~/.codex/config.toml."""
    expected = f"expected {CODEX_MODEL_PREFIX}<model>[:<effort>], e.g. {CODEX_MODEL_PREFIX}gpt-6.3-astra"
    assert model_id.startswith(CODEX_MODEL_PREFIX), f"model_id={model_id!r}: {expected}"
    parts = model_id.removeprefix(CODEX_MODEL_PREFIX).split(":")
    assert len(parts) in (1, 2) and all(parts), f"model_id={model_id!r}: {expected}"
    effort = parts[1] if len(parts) == 2 else None
    assert (
        effort is None or effort in CODEX_REASONING_EFFORTS
    ), f"model_id={model_id!r}: effort {effort!r} is not one of {CODEX_REASONING_EFFORTS}"
    return parts[0], effort


def codex_reply(model_id: str, prompt: str, images: list[np.ndarray], output_schema: dict) -> str:
    """One `codex exec` turn (read-only sandbox, no saved session) on its ChatGPT login: `prompt` on stdin, `images`
    (each HxWx3 uint8 RGB) attached as PNGs, in order. Returns codex's final message, which follows `output_schema`
    (`--output-schema`, OpenAI strict structured outputs)."""
    model, reasoning_effort = parse_codex_model_id(model_id)
    assert shutil.which("codex") is not None, "the codex CLI is not on PATH"
    assert images, "codex_reply needs at least one image"
    for image in images:
        assert (
            image.ndim == 3 and image.shape[2] == 3 and image.dtype == np.uint8
        ), f"image: {image.shape} {image.dtype}"
    with tempfile.TemporaryDirectory(prefix="r2st_codex_") as tmp:
        folder = pathlib.Path(tmp)
        reply_path, schema_path = folder / "reply.txt", folder / "schema.json"
        image_paths = [folder / f"image_{i}.png" for i in range(len(images))]
        for image, image_path in zip(images, image_paths, strict=True):
            Image.fromarray(image).save(image_path)
        schema_path.write_text(json.dumps(output_schema))
        command = ["codex", "exec", "-m", model, "--sandbox", "read-only", "--skip-git-repo-check", "--ephemeral"]
        command += [f"--image={image_path}" for image_path in image_paths]
        command += ["-C", str(folder), "-o", str(reply_path)]
        command += ["--output-schema", str(schema_path)]
        if reasoning_effort is not None:
            command += ["-c", f'model_reasoning_effort="{reasoning_effort}"']
        t0 = time.perf_counter()
        process = subprocess.run(command, input=prompt, capture_output=True, text=True, check=False)
        assert process.returncode == 0, (
            f"codex exec ({model_id}) failed (exit {process.returncode}):\n"
            f"{process.stderr[-_CODEX_STDERR_TAIL_CHARS:]}"
        )
        reply = reply_path.read_text()
    assert reply.strip(), f"codex exec ({model_id}) returned an empty reply"
    print(f"  |__ codex exec ({model_id}) replied in {time.perf_counter() - t0:.1f}s")
    return reply


def query_fingertips(vlm_model: str, rgb: np.ndarray) -> dict:
    """The VLM's answer: {"visible": bool, "left_finger_xy": [x, y], "right_finger_xy": [x, y] (pixels),
    "left_finger_confidence": c, "right_finger_confidence": c (0 to 1)}."""
    H, W = rgb.shape[:2]
    prompt = _VLM_PROMPT.format(width=W, height=H, width_max=W - 1, height_max=H - 1)
    return json.loads(codex_reply(vlm_model, prompt, [rgb], _VLM_SCHEMA))


def fingertips_for_frame(
    args: Args, frame_idx: int, rgb: np.ndarray
) -> tuple[np.ndarray, np.ndarray, tuple[float, float]] | None:
    """(left_xy, right_xy, (left_confidence, right_confidence)) for one frame, from the cache or the VLM. None if not
    both are visible."""
    cache_path = vlm_cache_path(args.h5_path, args.camera, args.vlm_model, frame_idx)
    if cache_path.is_file():
        answer = json.loads(cache_path.read_text())
    else:
        answer = query_fingertips(args.vlm_model, rgb)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(answer, indent=2))
    overlay_path = cache_path.with_suffix(".png")
    H, W = rgb.shape[:2]
    if not answer["visible"]:
        _write_dropped_overlay(overlay_path, rgb, "VLM: fingertips not visible")
        return None
    left, right = (np.asarray(answer[k], dtype=np.float64) for k in ("left_finger_xy", "right_finger_xy"))
    for xy in (left, right):
        if xy.shape != (2,) or not (0 <= xy[0] < W and 0 <= xy[1] < H):
            print(colored(f"[warn] frame {frame_idx}: VLM answered an invalid pixel {answer}, dropping it", "yellow"))
            _write_dropped_overlay(overlay_path, rgb, f"VLM: invalid pixel {xy.tolist()}")
            return None
    confidence = (float(answer["left_finger_confidence"]), float(answer["right_finger_confidence"]))
    img = draw_fingertips(rgb, left, right, confidence, 0.5 * (left + right))
    assert cv2.imwrite(str(overlay_path), img), f"Failed to write {overlay_path}"
    return left, right, confidence


def _write_dropped_overlay(path: pathlib.Path, rgb: np.ndarray, reason: str) -> None:
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.putText(img, reason, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, _RED_BGR, 1, cv2.LINE_AA)
    assert cv2.imwrite(str(path), img), f"Failed to write {path}"


def _px(xy: np.ndarray) -> tuple[int, int]:
    return int(np.rint(xy[0])), int(np.rint(xy[1]))


def draw_fingertips(
    rgb: np.ndarray, left: np.ndarray, right: np.ndarray, confidence: tuple[float, float], tcp_px: np.ndarray
) -> np.ndarray:
    """BGR copy of `rgb` with the fingertips as green dots labelled with their pixel coordinates and the VLM's
    confidence, and the TCP pixel as a red circle."""
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for xy, conf in zip((left, right), confidence, strict=True):
        p = _px(xy)
        cv2.circle(img, p, 4, _GREEN_BGR, -1, cv2.LINE_AA)
        cv2.putText(
            img,
            f"({xy[0]:.0f}, {xy[1]:.0f}) conf {conf:.2f}",
            (p[0] + 6, p[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            _GREEN_BGR,
            1,
            cv2.LINE_AA,
        )
    cv2.circle(img, _px(tcp_px), 8, _RED_BGR, 2, cv2.LINE_AA)
    return img


def camera_rays(K: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """(N, 3) unit ray directions in the OpenCV camera frame through (N, 2) pixels."""
    homog = np.concatenate([pixels, np.ones((pixels.shape[0], 1))], axis=1)
    rays = homog @ np.linalg.inv(K).T
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def ray_residuals(T_world_cam: np.ndarray, tcp_world: np.ndarray, rays_cam: np.ndarray) -> np.ndarray:
    """(N, 3) component of each TCP (in the camera frame) perpendicular to its ray. Its norm is the distance to the
    ray (m). A TCP behind the camera gets its full distance from the camera center, so it can't sit on the ray's back
    half."""
    R, t = T_world_cam[:3, :3], T_world_cam[:3, 3]
    p_cam = (tcp_world - t) @ R  # R^T (p - t) for each row
    along = np.sum(p_cam * rays_cam, axis=1, keepdims=True)
    return np.where(along > 0, p_cam - along * rays_cam, p_cam)


def project(K: np.ndarray, T_world_cam: np.ndarray, pts_world: np.ndarray) -> np.ndarray:
    R, t = T_world_cam[:3, :3], T_world_cam[:3, 3]
    p_cam = (pts_world - t) @ R
    uvw = p_cam @ K.T
    return uvw[:, :2] / uvw[:, 2:3]


def pnp_seed(K: np.ndarray, tcp_world: np.ndarray, tcp_px: np.ndarray, reprojection_px: float) -> np.ndarray:
    """T_world_cam from RANSAC PnP (SQPnP) of the world TCPs and their pixels."""
    assert tcp_world.shape[0] >= 4, f"PnP needs >= 4 frames with fingertips, got {tcp_world.shape[0]}"
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        tcp_world, tcp_px, K, None, reprojectionError=reprojection_px, flags=cv2.SOLVEPNP_SQPNP
    )
    assert ok, "RANSAC PnP failed"
    print(f"[info] PnP seed: {0 if inliers is None else len(inliers)}/{tcp_world.shape[0]} inliers")
    R_cam_world, _ = cv2.Rodrigues(rvec)
    T_cam_world = np.eye(4)
    T_cam_world[:3, :3], T_cam_world[:3, 3] = R_cam_world, tvec.reshape(3)
    return np.linalg.inv(T_cam_world)


def visualize_result(
    args: Args,
    robot,
    K: np.ndarray,
    T_world_cam: np.ndarray,
    used_idx: np.ndarray,
    rgb_all: np.ndarray,
    qpos_all: np.ndarray,
    tcp_world: np.ndarray,
    rays_cam: np.ndarray,
    overlays_rgb: list[np.ndarray],
) -> None:
    """Viser view of the final extrinsics in the robot-base frame, one used frame at a time (dropdown), until Ctrl-C:
    the robot, the depth pointcloud, the camera, the ray from the camera origin through the VLM's TCP pixel, and a red
    segment from that ray to the frame's FK TCP (its residual). Every used frame's FK TCP is always shown, as red
    spheres."""
    import viser
    from viser.extras import ViserUrdf

    from r2st.extrinsics import MeshUtils

    depth_path = f"obs/sensor_data/{args.camera}/{args.visualize_depth_dataset}"
    with h5py.File(args.h5_path, "r") as f:
        assert depth_path in f, f"{args.h5_path}: missing {depth_path} (--visualize-depth-dataset)"
        depth_all = f[depth_path][:]
    H, W = rgb_all.shape[1:3]
    R, t = T_world_cam[:3, :3], T_world_cam[:3, 3]

    server = viser.ViserServer()
    MeshUtils.add_xy_grid(server)
    urdf_vis = ViserUrdf(server, robot._yourdfpy_model, root_node_name="/robot")
    frustum = server.scene.add_camera_frustum(
        "/camera",
        fov=float(2.0 * np.arctan(H / (2.0 * K[1, 1]))),
        aspect=W / H,
        scale=0.06,
        image=overlays_rgb[0],
        wxyz=mat2quat(R),
        position=t,
    )
    pcd = server.scene.add_point_cloud("/pcd", points=np.zeros((1, 3), np.float32), colors=(0, 0, 0), point_size=0.003)
    for i, frame in enumerate(used_idx.tolist()):
        server.scene.add_icosphere(f"/tcp/{frame}", radius=0.008, color=(255, 0, 0), position=tcp_world[i])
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
        pts_cam, colors = depth_rgb_to_pointcloud(depth_mm_to_meters(depth_all[frame]), rgb_all[frame], K)
        pcd.points, pcd.colors = (pts_cam @ R.T + t).astype(np.float32), colors
        frustum.image = overlays_rgb[i]
        # From the camera origin through the TCP pixel, to 0.15 m past the point closest to the FK TCP
        ray_world = R @ rays_cam[i]
        closest = t + max(float(np.dot(tcp_world[i] - t, ray_world)), 0.0) * ray_world
        ray.points = np.stack([t, closest + 0.15 * ray_world])[None]
        # The residual: from that closest ray point to the FK TCP
        error.points = np.stack([closest, tcp_world[i]])[None]

    dropdown.on_update(lambda _: show(int(dropdown.value)))
    show(int(dropdown.value))
    print(f"[info] Viser view at http://{server.get_host()}:{server.get_port()} (Ctrl-C to quit)")
    try:
        while True:
            time.sleep(1.0)
            if playing[0]:
                dropdown.value = frames[(frames.index(dropdown.value) + 1) % len(frames)]
    except KeyboardInterrupt:
        pass


def main(args: Args) -> None:
    parse_codex_model_id(args.vlm_model)  # fail on a bad --vlm-model before any work
    assert args.h5_path.is_file(), f"{args.h5_path} not found"
    assert args.n_timesteps >= 4, f"n_timesteps must be >= 4, got {args.n_timesteps}"
    from jrl2.robots import get_robot_by_name

    robot = get_robot_by_name(args.robot_id)
    color_intrinsics = get_color_intrinsics(args.camera_model_id)
    K = color_intrinsics.intrinsic_matrix.astype(np.float64)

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

    used, tcp_px, finger_px, confidences = [], [], [], []
    for frame_idx in fps_idx.tolist():
        tips = fingertips_for_frame(args, frame_idx, rgb_all[frame_idx])
        if tips is None:
            print(colored(f"[warn] frame {frame_idx}: VLM did not see both fingertips, skipping it", "yellow"))
            continue
        left, right, confidence = tips
        mid = 0.5 * (left + right)
        used.append(frame_idx)
        tcp_px.append(mid)
        finger_px.append((left, right))
        confidences.append(confidence)
    print(f"[info] VLM fingertips on {len(used)}/{fps_idx.size} frames")
    assert len(used) >= 4, f"Need >= 4 frames with both fingertips, got {len(used)}"

    used_idx = np.asarray(used, dtype=np.int64)
    tcp_px_arr = np.asarray(tcp_px, dtype=np.float64)
    tcp_world = tcp_positions_base(robot, qpos_all[used_idx], args.tcp_link)
    rays_cam = camera_rays(K, tcp_px_arr)

    T_seed = pnp_seed(K, tcp_world, tcp_px_arr, args.pnp_ransac_reprojection_px)
    seed_dist = np.linalg.norm(ray_residuals(T_seed, tcp_world, rays_cam), axis=1)
    print(f"[info] Seed: median ray distance {np.median(seed_dist) * 1000:.1f} mm")

    result = least_squares(
        lambda x: ray_residuals(vec_to_T(x), tcp_world, rays_cam).reshape(-1),
        T_to_vec(T_seed),
        loss="soft_l1",
        f_scale=args.robust_scale_m,
    )
    best_T = vec_to_T(result.x)
    dist = np.linalg.norm(ray_residuals(best_T, tcp_world, rays_cam), axis=1)
    reproj = np.linalg.norm(project(K, best_T, tcp_world) - tcp_px_arr, axis=1)
    print(f"[info] least_squares: {result.message} ({result.nfev} evaluations)")
    print(
        f"[info] {len(used)} frames: ray distance median {np.median(dist) * 1000:.1f} mm, max {dist.max() * 1000:.1f} mm"
        f" | reprojection median {np.median(reproj):.1f} px, max {reproj.max():.1f} px"
    )

    # Outlier rejection, disabled until we understand how the VLM answers go wrong: drop frames farther than
    # args.outlier_threshold_m from their ray and refit, until none are dropped.
    # best_T, inlier = T_seed, np.ones(len(used), dtype=bool)
    # for round_idx in range(len(used)):
    #     result = least_squares(
    #         lambda x, pts=tcp_world[inlier], rays=rays_cam[inlier]: ray_residuals(vec_to_T(x), pts, rays).reshape(-1),
    #         T_to_vec(best_T),
    #         loss="soft_l1",
    #         f_scale=args.robust_scale_m,
    #     )
    #     best_T = vec_to_T(result.x)
    #     dist = np.linalg.norm(ray_residuals(best_T, tcp_world, rays_cam), axis=1)
    #     new_inlier = dist <= args.outlier_threshold_m
    #     print(
    #         f"[info] Fit {round_idx}: {inlier.sum()} frames, {result.message} ({result.nfev} evaluations), "
    #         f"{new_inlier.sum()} within {args.outlier_threshold_m * 1000:.0f} mm of their ray"
    #     )
    #     if np.array_equal(new_inlier, inlier):
    #         break
    #     assert new_inlier.sum() >= 4, f"Only {new_inlier.sum()} frames are within {args.outlier_threshold_m} m"
    #     inlier = new_inlier

    projected = project(K, best_T, tcp_world)
    frames_dir = args.h5_path.parent / args.h5_path.stem / "optimization_frames__tcp_ray"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob(f"{args.camera}__frame_*.png"):
        old.unlink()
    fit_overlays_rgb = []
    for i, frame_idx in enumerate(used):
        left, right = finger_px[i]
        img = draw_fingertips(rgb_all[frame_idx], left, right, confidences[i], tcp_px_arr[i])
        p = _px(projected[i])
        cv2.drawMarker(img, p, _BLUE_BGR, cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
        label = f"FK TCP (blue): {dist[i] * 1000:.1f} mm from ray, {reproj[i]:.1f} px"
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
        "parent_frame": "robot_base",
        "child_frame": f"{args.camera}_optical",
        "h5_path": str(args.h5_path),
        "method": "tcp_ray",
        "vlm_model": args.vlm_model,
        "tcp_link": args.tcp_link,
        "n_timesteps": args.n_timesteps,
        "sampled_frame_indices": fps_idx.tolist(),
        "ignored_frame_indices": list(args.ignore_frame_idx),
        "used_frame_indices": used_idx.tolist(),
        "vlm_confidence_left_right": [list(c) for c in confidences],
        "ray_distance_m": [float(d) for d in dist],
        "reprojection_px": [float(r) for r in reproj],
        "cost": float(np.median(dist)),
        "translation": t.tolist(),
        "quaternion_wxyz": q_wxyz.tolist(),
        "matrix": best_T.tolist(),
    }
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    write_extrinsics_yaml(args.output_path, payload)
    print(f"✅ Estimated camera extrinsics written to {colored(str(args.output_path), 'blue')}")
    print(f"[info] translation={t}")
    print(f"[info] quaternion_wxyz={q_wxyz}")
    if args.visualize:
        visualize_result(args, robot, K, best_T, used_idx, rgb_all, qpos_all, tcp_world, rays_cam, fit_overlays_rgb)


if __name__ == "__main__":
    main(tyro.cli(Args))
