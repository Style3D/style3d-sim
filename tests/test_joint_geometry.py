"""Joint geometry and effective mass, including the native affine tangent."""

import math

import numpy as np
import pytest

newton = pytest.importorskip("newton")
wp = pytest.importorskip("warp")

import style3d_sim as s3d  # noqa: E402


pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="NewtonSolver requires CUDA")


@pytest.mark.parametrize("support", ["dynamic", "kinematic", "fixed", "world"])
@pytest.mark.parametrize("spacing", [0.01, 1.0])
def test_hinge_uses_local_axes_and_reduced_transverse_inertia(support, spacing):
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    parent = -1
    joints = []
    if support != "world":
        parent = builder.add_link(
            mass=2.0, inertia=wp.mat33(np.diag([2.0, 3.0, 4.0])), is_kinematic=support == "kinematic", lock_inertia=True
        )
        joints.append(builder.add_joint_fixed(-1, parent) if support == "fixed" else builder.add_joint_free(parent))
    child = builder.add_link(
        mass=1.0, inertia=wp.mat33(np.diag([1.0, 2.0, 2.0])), com=wp.vec3(0.5, 0.0, 0.0), lock_inertia=True
    )
    # Joint Z maps to parent X and child Y. Only the anchor mass depends on the offsets.
    rotation = wp.quat(0.5, 0.5, 0.5, 0.5)
    joints.append(
        builder.add_joint_revolute(
            parent, child, axis=newton.Axis.Z,
            parent_xform=wp.transform(wp.vec3(0.0, 0.5, 0.0), rotation),
            child_xform=wp.transform(wp.vec3(0.5, 0.0, spacing), wp.quat_inverse(rotation)),
        )
    )
    builder.add_articulation(joints)
    solver = s3d.NewtonSolver(builder.finalize(device="cuda:0"), joint_attachment_distance=spacing)
    np.testing.assert_array_equal(solver._joint_body_spring_is_direction.numpy(), [0, 1])
    np.testing.assert_allclose(solver._body_spring_points0.numpy()[1], [1.0, 0.0, 0.0], atol=1.0e-6)
    np.testing.assert_allclose(solver._body_spring_points1.numpy()[1], [0.0, 1.0, 0.0], atol=1.0e-6)
    # The affine second moments along parent Y and child Z are 1.5 and 0.5.
    inv_mass = 1.0 + spacing**2 / 0.5
    inv_inertia = 1.0 / 1.5
    if support == "dynamic":
        inv_mass += 0.5 + 0.5**2 / 1.5
        inv_inertia += 1.0 / 3.5
    np.testing.assert_allclose(solver._body_spring_stiffnesses.numpy(), [1.0 / inv_mass, 1.0 / inv_inertia], rtol=1.0e-6)


def test_hinge_inertia_uses_the_full_local_tensor():
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    inertia = wp.mat33(2.0, -0.5, 0.0, -0.5, 2.0, 0.0, 0.0, 0.0, 3.0)
    child = builder.add_link(mass=2.0, inertia=inertia, lock_inertia=True)
    diagonal = wp.vec3(1.0, 1.0, 0.0)
    joint = builder.add_joint_revolute(
        -1, child, axis=wp.normalize(diagonal), child_xform=wp.transform(diagonal, wp.quat_identity())
    )
    builder.add_articulation([joint])
    solver = s3d.NewtonSolver(builder.finalize(device="cuda:0"))
    # Along this diagonal the second moment is 2, and the perpendicular inertias are 2.5 and 3.
    np.testing.assert_allclose(solver._body_spring_stiffnesses.numpy(), [1.0 / (0.5 + 2.0 / 2.0), 2.75], rtol=1.0e-6)


@pytest.mark.parametrize("method", [s3d.NonlinearSolver.NEWTON, s3d.NonlinearSolver.PD_NEWTON])
@pytest.mark.parametrize("mode", [s3d.JointConstraintMode.PENALTY, s3d.JointConstraintMode.AUGMENTED_LAGRANGIAN])
def test_tilted_hinge_restores_axis_without_translating_com(method, mode):
    builder = s3d.ModelBuilder(gravity=wp.vec3(0.0))
    center = wp.vec3(0.4, -0.25, 0.125)
    child = builder.add_link(mass=1.0, inertia=wp.mat33(2.0 * np.eye(3)), com=center, lock_inertia=True)
    angle = 0.1
    rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), angle)
    hinge = builder.add_joint_revolute(
        -1, child, axis=newton.Axis.Z, parent_xform=wp.transform(center, rotation),
        child_xform=wp.transform(center, wp.quat_identity()), armature=0.0, damping=0.0,
    )
    builder.add_articulation([hinge])
    # An authored spring precedes the generated suffix. It must not shift the direction flag.
    builder.add_body_spring(-1, child, stiffness=0.0, rest_length=0.0)
    model = builder.finalize(device="cuda:0")
    solver = s3d.NewtonSolver(model)
    solver.config.nonlinear_solver = method
    solver.config.joint_constraint_mode = mode
    solver.config.affine_body_rigidity_model = s3d.AffineBodyRigidityModel.SO3_AUGMENTED_LAGRANGIAN
    solver.config.inertia_mode = s3d.InertiaMode.NONE
    solver.config.constraint_alpha = 2.0
    solver.config.linear_iterations = 40
    solver.config.nonlinear_iterations = 1
    state_in, state_out = model.state(), model.state()
    solver.sync_affine_body_state(state_in)
    solver.step(state_in, state_out, model.control(), None, 0.01)

    # At identity, D = I_3 and the SO(3) normal tangent is 2 * sym(dA). The hinge adds
    # 4 * dA[:, 2]. This isolates the XZ and ZX entries of the first linear solve.
    dxz, dzx = np.linalg.solve([[6.0, 1.0], [1.0, 2.0]], [4.0 * np.sin(angle), 0.0])
    dzz = 4.0 * (np.cos(angle) - 1.0) / 7.0
    expected = np.eye(3)
    expected[0, 2], expected[2, 0], expected[2, 2] = dxz, dzx, 1.0 + dzz
    frame = state_out.particle_q.numpy()[solver._affine_body_indices.numpy()[0]]
    np.testing.assert_allclose(frame[0], np.asarray(center), atol=1.0e-7)
    np.testing.assert_allclose(frame[1:].T, expected, atol=2.0e-6)
    np.testing.assert_allclose(state_out.body_qd.numpy()[child, :3], 0.0, atol=1.0e-6)


def test_shared_d6_hinge_allows_twist_and_rejects_translation():
    scene = newton.ModelBuilder(gravity=wp.vec3(0.0))
    body = scene.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), lock_inertia=True)
    hinge = scene.add_joint_d6(-1, body, angular_axes=[scene.JointDofConfig.create_unlimited(newton.Axis.Z)])
    scene.add_articulation([hinge])
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    builder.replicate(scene, 2)
    model = builder.finalize(device="cuda:0")
    solver = s3d.NewtonSolver(model)
    assert solver.synreal_model.world_count == 2
    assert len(solver.synreal_model.joint_body_spring_is_direction) == 2
    solver.config.nonlinear_iterations = 4
    solver.config.linear_iterations = 20
    solver.config.affine_body_rigidity_model = s3d.AffineBodyRigidityModel.SO3_AUGMENTED_LAGRANGIAN
    a, b = model.state(), model.state()
    # Opposite twists must remain free, even when one world needs a large anchor correction.
    poses = a.body_q.numpy().copy()
    poses[0, 0] += 0.05
    poses[:, 5] = [0.6, -0.6]
    poses[:, 6] = 0.8
    a.body_q.assign(poses)
    solver.sync_affine_body_state(a)
    solver.step(a, b, model.control(), None, 1.0 / 240.0)
    result = b.body_q.numpy()
    np.testing.assert_allclose(result[:, :3], 0.0, atol=1.0e-6)
    np.testing.assert_allclose(result[:, 3:], poses[:, 3:], atol=1.0e-6)
    np.testing.assert_allclose(b.body_qd.numpy()[:, 3:], 0.0, atol=1.0e-5)


def test_g1_waist_check_distinguishes_free_twist_from_axis_tilt():
    from examples.example_robot_g1 import Example

    scene = newton.ModelBuilder()
    links = [scene.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), lock_inertia=True) for _ in range(4)]
    joints = [scene.add_joint_free(links[0])]
    # Rotate the joint frames so the final pitch axis maps from local Y to body Z.
    frame = wp.transform(wp.vec3(0.0), wp.quat(0.5, 0.5, 0.5, 0.5))
    axes = (newton.Axis.Z, newton.Axis.X, newton.Axis.Y)
    for i, name in enumerate(("yaw", "roll", "pitch")):
        joints.append(
            scene.add_joint_revolute(
                links[i], links[i + 1], axis=axes[i], parent_xform=frame, child_xform=frame, label=f"waist_{name}_joint"
            )
        )
    scene.add_articulation(joints)
    builder = newton.ModelBuilder()
    builder.replicate(scene, 2)
    # Exercise the example's actual diagnostic without downloading the robot or running a viewer.
    example = Example.__new__(Example)
    example.world_count = 2
    example.sim_time = 0.0
    example.model = builder.finalize(device="cuda:0")
    example.state_0 = example.model.state()
    example._prepare_waist_check()
    poses = example.state_0.body_q.numpy()
    poses[-1, 3:] = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), math.radians(178.0))
    example.state_0.body_q.assign(poses)
    example.test_post_step()

    for gap, tilt in [(0.0, 0.501), (0.00101, 0.0), (np.nan, 0.0)]:
        poses[-1, 0] = gap
        poses[-1, 3:] = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), math.radians(tilt))
        example.state_0.body_q.assign(poses)
        with pytest.raises(AssertionError, match="waist_pitch_joint in world 1"):
            example.test_post_step()


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_slider_stop_impulse_does_not_induce_lateral_motion_or_spin(sign):
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    link = builder.add_link(mass=60.0, inertia=wp.mat33(np.diag([11.45, 11.45, 0.4])), lock_inertia=True)
    joint = builder.add_joint_prismatic(
        -1, link, axis=newton.Axis.Z,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 2.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.75), wp.quat_identity()),
        limit_lower=-0.3, limit_upper=0.3, limit_kd=1.0e3,
    )
    builder.add_articulation([joint])
    # The free step would overshoot the stop by 5 mm. The COM lies on the guide axis.
    builder.joint_q[0] = sign * 0.295
    builder.joint_qd[0] = sign * 2.4
    model = builder.finalize(device="cuda:0")
    solver = s3d.NewtonSolver(model)
    solver.config.affine_body_rigidity_model = s3d.AffineBodyRigidityModel.SO3_AUGMENTED_LAGRANGIAN
    solver.config.joint_constraint_mode = s3d.JointConstraintMode.AUGMENTED_LAGRANGIAN
    solver.config.joint_constraint_primal_iterations = 2
    solver.config.nonlinear_iterations = 20
    solver.config.linear_iterations = 10
    a, b, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, a)
    solver.sync_affine_body_state(a)
    solver.step(a, b, control, None, 1.0 / 240.0)
    np.testing.assert_allclose(b.body_q.numpy()[link, 2], 1.25 + sign * 0.3, atol=1.0e-5)
    np.testing.assert_allclose(b.body_qd.numpy()[link, [0, 1, 3, 4, 5]], 0.0, atol=1.0e-5)
