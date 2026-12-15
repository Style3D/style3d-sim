"""Time a driven chain with CUDA events and report a physical consistency check.

Run with python -m benchmarks.benchmark_joint_solver --worlds 1 128
"""

import argparse
import json
import statistics

import newton
import numpy as np
import warp as wp

import style3d_sim as s3d


@wp.kernel
def _reverse_targets(target: wp.array(dtype=wp.float32)):
    i = wp.tid()
    target[i] = -target[i]


def _chain(links: int, worlds: int):
    scene = newton.ModelBuilder(gravity=wp.vec3(0.0))
    parent = -1
    joints = []
    for index in range(links):
        child = scene.add_link(mass=1.0, inertia=wp.mat33(0.02, 0.0, 0.0, 0.0, 0.02, 0.0, 0.0, 0.0, 0.01), lock_inertia=True)
        joint = scene.add_joint_revolute(
            parent=parent,
            child=child,
            axis=(0.0, 1.0, 0.0) if index % 2 else (1.0, 0.0, 0.0),
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.05), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()),
            actuator_mode=newton.JointTargetMode.POSITION,
            target_ke=30.0,
            target_kd=1.0,
            target_pos=0.15 if index % 3 else -0.15,
            armature=0.01,
            limit_lower=-0.6,
            limit_upper=0.6,
            effort_limit=5.0,
        )
        joints.append(joint)
        parent = child
    scene.add_articulation(joints)
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    builder.replicate(scene, worlds)
    return builder.finalize(device="cuda:0")


def _rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    xyz = q[..., :3]
    return v + 2.0 * np.cross(xyz, np.cross(xyz, v) + q[..., 3:] * v)


def _check_state(state, axes: np.ndarray) -> tuple[float, float, float]:
    poses = state.body_q.numpy().reshape(*axes.shape[:2], 7)
    velocities = state.body_qd.numpy()
    if not (np.isfinite(poses).all() and np.isfinite(velocities).all()):
        raise RuntimeError("Non-finite body state")
    # Reconstruct the world-space joint anchors from the rigid output poses.
    q = poses[:, :, 3:]
    arm = np.array([0.0, 0.0, 0.05])
    offset = _rotate(q, arm)
    child = poses[:, :, :3] + offset
    parent = poses[:, :, :3] - offset
    parent[:, 1:] = parent[:, :-1].copy()
    parent[:, 0] = -arm
    gap = float(np.linalg.norm(child - parent, axis=-1).max())
    # Each joint's two local frames are unrotated. Compare the same axis on its two
    # links so free twist does not count as tilt. The first parent is the world.
    child_axis = _rotate(q, axes)
    parent_axis = axes.copy()
    parent_axis[:, 1:] = _rotate(q[:, :-1], axes[:, 1:])
    sine = np.linalg.norm(np.cross(parent_axis, child_axis), axis=-1)
    cosine = np.sum(parent_axis * child_axis, axis=-1)
    tilt = float(np.degrees(np.arctan2(sine, cosine)).max())
    speed = float(np.linalg.norm(velocities[:, 3:], axis=-1).max())
    return gap, tilt, speed


def measure(args: argparse.Namespace, worlds: int) -> dict:
    model = _chain(args.links, worlds)
    axes = model.joint_axis.numpy().reshape(worlds, args.links, 3).astype(np.float64)
    solver = s3d.NewtonSolver(model, joint_damping=0.0)
    solver.config.nonlinear_iterations = args.nonlinear
    solver.config.linear_iterations = args.linear
    states = [model.state(), model.state()]
    for state in states:
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        solver.sync_affine_body_state(state)
        state.clear_forces()
    control = model.control()
    wp.copy(control.joint_target_q, model.joint_target_q)

    def advance_pair():
        solver.step(states[0], states[1], control, None, args.dt)
        solver.step(states[1], states[0], control, None, args.dt)

    def reverse_targets():
        wp.launch(_reverse_targets, dim=model.joint_dof_count, inputs=[control.joint_target_q], device=model.device)

    advance_pair()
    reverse_targets()
    wp.synchronize_device(model.device)
    with wp.ScopedCapture(device=model.device) as capture:
        # Reversing the targets keeps every replay under load, even after warmup.
        reverse_targets()
        advance_pair()
    warmup_gap = 0.0
    warmup_tilt = 0.0
    for _ in range(10):
        wp.capture_launch(capture.graph)
        # Check both halves of each replay for alternating errors, outside the timed region.
        for state in states:
            gap, tilt, _ = _check_state(state, axes)
            warmup_gap = max(warmup_gap, gap)
            warmup_tilt = max(warmup_tilt, tilt)
    stream = wp.get_stream(model.device)
    start = wp.Event(device=model.device, enable_timing=True)
    end = wp.Event(device=model.device, enable_timing=True)
    times = []
    for _ in range(args.samples):
        stream.record_event(start)
        for _ in range(args.replays):
            wp.capture_launch(capture.graph)
        stream.record_event(end)
        times.append(wp.get_event_elapsed_time(start, end) / (2 * args.replays))

    final_gap, final_tilt, final_speed = _check_state(states[0], axes)
    return {
        "worlds": worlds,
        "links_per_world": args.links,
        "nonlinear": args.nonlinear,
        "linear": args.linear,
        "dt": args.dt,
        "samples": args.samples,
        "substeps_per_sample": 2 * args.replays,
        "median_ms": statistics.median(times),
        "warmup_max_anchor_gap_m": warmup_gap,
        "warmup_max_axis_tilt_deg": warmup_tilt,
        "max_anchor_gap_m": final_gap,
        "max_axis_tilt_deg": final_tilt,
        "max_angular_speed": final_speed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, nargs="+", default=[1, 128])
    parser.add_argument("--links", type=int, default=8)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--replays", type=int, default=20)
    parser.add_argument("--nonlinear", type=int, default=5)
    parser.add_argument("--linear", type=int, default=50)
    parser.add_argument("--dt", type=float, default=1.0 / 240.0)
    args = parser.parse_args()
    if min(*args.worlds, args.links, args.samples, args.replays, args.nonlinear, args.linear, args.dt) <= 0:
        parser.error("Counts and timestep must be positive")
    wp.config.quiet = True
    for worlds in args.worlds:
        print(json.dumps(measure(args, worlds)), flush=True)


if __name__ == "__main__":
    main()
