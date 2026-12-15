"""High-gain actuator regressions with an analytical one-coordinate reference."""

import numpy as np
import pytest

newton = pytest.importorskip("newton")
wp = pytest.importorskip("warp")

import style3d_sim as s3d  # noqa: E402


pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="NewtonSolver requires CUDA")
DT = 0.01
METHODS = (s3d.NonlinearSolver.NEWTON, s3d.NonlinearSolver.PD_NEWTON)


def _pendulum_model():
    scene = newton.ModelBuilder(gravity=wp.vec3(0.0))
    body = scene.add_link(
        mass=2.0, inertia=wp.mat33(np.diag([0.2, 0.6, 0.6]).astype(np.float32)), lock_inertia=True
    )
    joint = scene.add_joint_revolute(
        parent=-1, child=body, axis=(0.0, 1.0, 0.0),
        child_xform=wp.transform(wp.vec3(-1.0, 0.0, 0.0), wp.quat_identity()),
    )
    scene.add_articulation([joint])
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    builder.replicate(scene, 2)
    model = builder.finalize(device="cuda:0")
    newton.eval_fk(model, model.joint_q, model.joint_qd, model)
    gravity = np.zeros_like(model.gravity.numpy())
    gravity[0, 2] = -9.81
    model.gravity.assign(gravity)
    return model


def test_world_hinge_retains_swing_under_gravity_and_equivalent_body_force():
    model = _pendulum_model()
    solver = s3d.NewtonSolver(model)
    solver.config.affine_body_rigidity_model = s3d.AffineBodyRigidityModel.SO3_AUGMENTED_LAGRANGIAN
    solver.config.nonlinear_iterations = 10
    solver.config.linear_iterations = 12
    a, b, control = model.state(), model.state(), model.control()
    for state in (a, b):
        forces = np.zeros((2, 6), dtype=np.float32)
        forces[1, 2] = -2.0 * 9.81
        state.body_f.assign(forces)
    with wp.ScopedCapture(device=model.device) as capture:
        solver.step(a, b, control, None, DT)
        solver.step(b, a, control, None, DT)

    # A horizontal rod starts with zero potential and kinetic energy. Compare the
    # error with the energy drop to the lowest point over two complete swings.
    peaks = np.zeros(2)
    for _ in range(280):
        wp.capture_launch(capture.graph)
        q = a.body_q.numpy()
        np.testing.assert_allclose(np.linalg.norm(q[:, :3], axis=1), 1.0, atol=2.0e-5)
        omega = a.body_qd.numpy()[:, 4]
        energy = 0.5 * (0.6 + 2.0) * omega**2 + 2.0 * 9.81 * q[:, 2]
        assert np.max(np.abs(energy)) < 0.03 * 2.0 * 9.81
        peaks = np.maximum(peaks, -q[:, 0])
    assert np.min(peaks) > 0.999
    np.testing.assert_allclose(q[0, :3], q[1, :3], atol=0.003)


@pytest.mark.parametrize("disabled", ["constraint_alpha", "nonlinear_iterations"])
def test_disabled_hinge_retains_free_inertial_prediction(disabled):
    model = _pendulum_model()
    solver = s3d.NewtonSolver(model)
    setattr(solver.config, disabled, 0)
    a, b = model.state(), model.state()
    a.body_qd.assign(np.tile(np.array([0.0, 0.0, -2.0, 0.0, 2.0, 0.0], np.float32), (2, 1)))
    solver.sync_affine_body_state(a)
    solver.step(a, b, model.control(), None, DT)
    gravity = model.gravity.numpy()[model.body_world.numpy()]
    expected = a.body_q.numpy()[:, :3] + DT * (a.body_qd.numpy()[:, :3] + DT * gravity)
    np.testing.assert_allclose(b.body_q.numpy()[:, :3], expected, atol=1.0e-6)


def test_unshared_worlds_keep_individual_gravity():
    model = _pendulum_model()
    model.body_mass.assign(np.array([2.0, 4.0], dtype=np.float32))
    solver = s3d.NewtonSolver(model)
    assert solver.synreal_model.world_count == 1
    solver.config.nonlinear_iterations = 0
    a, b = model.state(), model.state()
    solver.step(a, b, model.control(), None, DT)
    gravity = model.gravity.numpy()[model.body_world.numpy()]
    np.testing.assert_allclose(b.body_qd.numpy()[:, :3], DT * gravity, atol=1.0e-6)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind", ["revolute", "prismatic"])
def test_vertical_load_does_not_tilt_centered_joint(method, kind):
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0, 0.0, -9.81))
    body = builder.add_link()
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.75)
    joint = getattr(builder, f"add_joint_{kind}")(
        parent=-1,
        child=body,
        axis=(1.0, 0.0, 0.0) if kind == "revolute" else (0.0, 0.0, 1.0),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.75), wp.quat_identity()),
        limit_lower=-0.3,
        limit_upper=0.3,
    )
    builder.add_articulation([joint])
    model = builder.finalize(device="cuda:0")
    newton.eval_fk(model, model.joint_q, model.joint_qd, model)
    solver = s3d.NewtonSolver(model)
    solver.config.nonlinear_solver = method
    solver.config.nonlinear_iterations = 4
    solver.config.linear_iterations = 10
    a, b, control = model.state(), model.state(), model.control()
    for _ in range(8):
        a.clear_forces()
        solver.step(a, b, control, None, 1.0 / 240.0)
        velocity = b.body_qd.numpy()[0]
        np.testing.assert_allclose(velocity[[0, 1, 3, 4, 5]], 0.0, atol=1.0e-5)
        a, b = b, a
    if kind == "prismatic":
        np.testing.assert_allclose(velocity[2], -9.81 / 30, atol=5.0e-4)


def _drive(kind, *, kp, kd=0.0, limit=1.0e6, armature=0.0, damping=0.0, bounds=(-1.0, 1.0)):
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    body = builder.add_link(
        mass=2.0, inertia=wp.mat33(0.02, 0.0, 0.0, 0.0, 0.03, 0.0, 0.0, 0.0, 0.04), lock_inertia=True
    )
    joint = getattr(builder, f"add_joint_{kind}")(
        parent=-1,
        child=body,
        axis=(0.0, 0.0, 1.0) if kind == "revolute" else (1.0, 0.0, 0.0),
        actuator_mode=newton.JointTargetMode.POSITION_VELOCITY,
        target_ke=kp,
        target_kd=kd,
        effort_limit=limit,
        damping=damping,
        armature=armature,
        limit_lower=bounds[0],
        limit_upper=bounds[1],
    )
    builder.add_articulation([joint])
    model = builder.finalize(device="cuda:0")
    solver = s3d.NewtonSolver(model, joint_damping=0.0)
    solver.config.nonlinear_iterations = 8
    solver.config.linear_iterations = 24
    states = model.state(), model.state()
    for state in states:
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        solver.sync_affine_body_state(state)
        state.clear_forces()
    return model, solver, states, model.control()


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(("kind", "inertia", "component"), [("revolute", 0.04, 5), ("prismatic", 2.0, 0)])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_saturated_motor_reaches_interior_solution(method, kind, inertia, component, sign):
    # At rest the command saturates. A zero tangent would overshoot by 2.5x, then switch
    # to the opposite limit. The exact implicit solution is on the unsaturated branch.
    kp = 10.0 * inertia / DT**2
    target = sign * 0.01
    _, solver, states, control = _drive(kind, kp=kp, limit=kp * abs(target) / 4.0)
    solver.config.nonlinear_solver = method
    control.joint_target_q.fill_(target)
    solver.step(*states, control, None, DT)
    expected = kp * target * DT / (inertia + kp * DT**2)
    np.testing.assert_allclose(states[1].body_qd.numpy()[0, component], expected, rtol=0.003)


@pytest.mark.parametrize("method", METHODS)
def test_implicit_drive_combines_armature_damping_and_bounded_target(method):
    kp, kd, damping, armature = 5_000.0, 8.0, 3.0, 0.5
    _, solver, states, control = _drive(
        "prismatic", kp=kp, kd=kd, damping=damping, armature=armature, bounds=(-0.1, 0.05)
    )
    solver.config.nonlinear_solver = method
    control.joint_target_q.fill_(1.0)
    control.joint_target_qd.fill_(0.2)
    control.joint_f.fill_(2.0)
    feedback = solver.enable_joint_drive_feedback()
    solver.step(*states, control, None, DT)
    np.testing.assert_allclose(feedback.numpy(), [kp * 0.05 + kd * 0.2 + 2.0], rtol=1.0e-6)
    expected = DT * (kp * 0.05 + kd * 0.2 + 2.0) / (2.0 + armature + (kd + damping) * DT + kp * DT**2)
    np.testing.assert_allclose(states[1].body_qd.numpy()[0, 0], expected, rtol=0.003)


@pytest.mark.parametrize("method", METHODS)
def test_revolute_damping_uses_input_pose_after_replaying_an_earlier_state(method):
    model, solver, states, control = _drive("revolute", kp=0.0, kd=3.0, bounds=(-10.0, 10.0))
    solver.config.nonlinear_solver = method
    snapshot = model.state()
    snapshot.assign(states[0])
    control.joint_f.fill_(5.0)
    solver.step(*states, control, None, DT)
    assert states[1].body_qd.numpy()[0, 5] > 0.1

    # A complete snapshot includes the proxy coordinates. Its zero input twist must
    # remain at rest even though the last solve ended at another angle on the same turn.
    control.joint_f.zero_()
    solver.step(snapshot, states[1], control, None, DT)
    np.testing.assert_allclose(states[1].body_qd.numpy(), 0.0, atol=1.0e-6)


def test_hinge_translation_preserves_drive_effort_and_velocity():
    results = []
    for offset in (0.0, 1024.0):
        builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
        body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3, dtype=np.float32) * 0.04), lock_inertia=True)
        joint = builder.add_joint_revolute(
            parent=-1, child=body, axis=(0.0, 0.0, 1.0),
            parent_xform=wp.transform(wp.vec3(offset, offset, 0.0), wp.quat_identity()),
            actuator_mode=newton.JointTargetMode.POSITION, target_ke=100.0, target_kd=0.5, armature=0.01,
        )
        builder.add_articulation([joint])
        builder.joint_q[0] = 0.1234
        model = builder.finalize(device="cuda:0")
        newton.eval_fk(model, model.joint_q, model.joint_qd, model)
        solver = s3d.NewtonSolver(model, joint_damping=0.0)
        feedback = solver.enable_joint_drive_feedback()
        start, end, control = model.state(), model.state(), model.control()
        control.joint_target_q.fill_(0.1264)
        solver.step(start, end, control, None, DT)
        results.append([feedback.numpy()[0], end.body_qd.numpy()[0, 5]])

    np.testing.assert_allclose(results[0], [0.3, 0.3 * DT / (0.05 + DT * (0.5 + DT * 100.0))], rtol=0.003)
    np.testing.assert_allclose(results[1], results[0], atol=1.0e-5)


def test_graph_replay_updates_tangent_and_preserves_external_effort():
    model, solver, states, control = _drive("prismatic", kp=40_000.0, kd=100.0, damping=5.0)
    # A balanced actuator must still resist an independently applied force in the first solve.
    solver.config.nonlinear_iterations = 1
    start = model.state()
    start.assign(states[0])
    control.joint_f.fill_(10.0)
    solver.step(*states, control, None, DT)
    with wp.ScopedCapture(device=model.device) as capture:
        states[0].assign(start)
        solver.step(*states, control, None, DT)

    for limit, motor_k, motor_d in [(1.0e6, 40_000.0, 100.0), (0.0, 0.0, 0.0), (1.0e6, 40_000.0, 100.0)]:
        model.joint_effort_limit.fill_(limit)
        wp.capture_launch(capture.graph)
        expected = DT * 10.0 / (2.0 + (motor_d + 5.0) * DT + motor_k * DT**2)
        np.testing.assert_allclose(states[1].body_qd.numpy()[0, 0], expected, rtol=0.003)


@pytest.mark.parametrize("method", METHODS)
def test_graph_replay_uses_live_motor_parameters_per_replica(method):
    scene = newton.ModelBuilder(gravity=wp.vec3(0.0))
    body = scene.add_link(mass=2.0, inertia=wp.mat33(np.eye(3, dtype=np.float32)), lock_inertia=True)
    slider = scene.add_joint_prismatic(
        parent=-1, child=body, axis=(1.0, 0.0, 0.0), actuator_mode=newton.JointTargetMode.POSITION,
        target_ke=1000.0, target_kd=10.0, effort_limit=500.0,
    )
    scene.add_articulation([slider])
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    builder.replicate(scene, 3)
    model = builder.finalize(device="cuda:0")
    solver = s3d.NewtonSolver(model, joint_damping=0.0)
    assert solver.synreal_model.world_count == 3
    solver.config.nonlinear_solver = method
    control = model.control()
    control.joint_target_q.fill_(0.02)
    initial, state, output = model.state(), model.state(), model.state()
    with wp.ScopedCapture(device=model.device) as capture:
        state.assign(initial)
        solver.step(state, output, control, None, DT)

    for order in ([0, 1, 2], [2, 0, 1]):
        kp = np.array([1000, 5000, 2000], dtype=np.float32)[order]
        kd = np.array([10, 20, 40], dtype=np.float32)[order]
        limit = np.array([500, 0, 500], dtype=np.float32)[order]
        model.joint_target_ke.assign(kp)
        model.joint_target_kd.assign(kd)
        model.joint_effort_limit.assign(limit)
        wp.capture_launch(capture.graph)
        expected = np.minimum(limit * DT / 2.0, 0.02 * kp * DT / (2.0 + DT * kd + DT**2 * kp))
        np.testing.assert_allclose(output.body_qd.numpy()[:, 0], expected, rtol=0.003, atol=1.0e-6)

    # Replay the same graph with three different modes and an independent external force.
    mode = newton.JointTargetMode
    model.joint_target_mode.assign(np.array([mode.VELOCITY, mode.POSITION, mode.NONE], dtype=np.int32))
    model.joint_effort_limit.fill_(500.0)
    model.joint_armature.assign(np.array([0.2, 0.5, 1.0], dtype=np.float32))
    model.joint_damping.assign(np.array([2.0, 4.0, 6.0], dtype=np.float32))
    model.joint_limit_upper.assign(np.array([1.0, 0.01, 1.0], dtype=np.float32))
    control.joint_target_qd.fill_(0.5)
    control.joint_f.fill_(1.0)
    wp.capture_launch(capture.graph)
    expected = [
        DT * (1.0 + 0.5 * kd[0]) / (2.2 + DT * (kd[0] + 2.0)),
        DT * (1.0 + 0.01 * kp[1]) / (2.5 + DT * (kd[1] + 4.0) + DT**2 * kp[1]),
        DT / (3.0 + DT * 6.0),
    ]
    np.testing.assert_allclose(output.body_qd.numpy()[:, 0], expected, rtol=0.003)


def test_replicated_cartpole_keeps_the_same_trajectory_across_warps():
    # Three drives per world put the two hinges on opposite sides of a warp boundary
    # in some replicas. Roundoff in their shared link can grow rapidly as the poles fall.
    scene = newton.ModelBuilder()
    scene.default_joint_cfg.armature = 0.1
    inertia = wp.mat33(0.12, 0.0, 0.0, 0.0, 0.12, 0.0, 0.0, 0.0, 0.1)
    cart = scene.add_link(mass=1.0, inertia=inertia, lock_inertia=True)
    joints = [scene.add_joint_prismatic(parent=-1, child=cart, axis=(0.0, 1.0, 0.0), limit_lower=-4.0, limit_upper=4.0)]
    parent = cart
    for _ in range(2):
        child = scene.add_link(mass=0.25, inertia=inertia, lock_inertia=True)
        hinge = scene.add_joint_revolute(
            parent=parent,
            child=child,
            axis=(1.0, 0.0, 0.0),
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0 if parent == cart else 0.5), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.0, 0.0, -0.5), wp.quat_identity()),
        )
        joints.append(hinge)
        parent = child
    scene.add_articulation(joints)
    scene.joint_q[1] = 0.3
    builder = newton.ModelBuilder()
    builder.replicate(scene, 96)
    model = builder.finalize(device="cuda:0")
    newton.eval_fk(model, model.joint_q, model.joint_qd, model)
    solver = s3d.NewtonSolver(model)
    assert solver.synreal_model.world_count == 96
    a, b, control = model.state(), model.state(), model.control()
    with wp.ScopedCapture(device=model.device) as capture:
        solver.step(a, b, control, None, 1.0 / 600.0)
        solver.step(b, a, control, None, 1.0 / 600.0)
    for _ in range(60):
        wp.capture_launch(capture.graph)
        velocity = a.body_qd.numpy().reshape(96, 3, 6)
        assert np.ptp(velocity, axis=0).max() < 1.0e-5
    assert np.abs(velocity).max() > 0.1


def test_high_gain_slider_settles_after_saturation():
    model, solver, states, control = _drive("prismatic", kp=200_000.0, kd=20.0, limit=500.0)
    target = 0.01
    control.joint_target_q.fill_(target)
    solver.step(*states, control, None, DT)
    with wp.ScopedCapture(device=model.device) as capture:
        solver.step(states[1], states[0], control, None, DT)
        solver.step(states[0], states[1], control, None, DT)

    # Check both halves of each replay to catch a period-two oscillation.
    positions = []
    for _ in range(50):
        wp.capture_launch(capture.graph)
        positions.extend(state.body_q.numpy()[0, 0] for state in states)
    assert np.isfinite(positions).all()
    np.testing.assert_allclose(positions[20:], target, atol=1.0e-6, rtol=0.0)
