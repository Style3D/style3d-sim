"""Cable return mapping, same-step restoring torque, and material history lifetime."""

import numpy as np
import pytest

newton = pytest.importorskip("newton")
wp = pytest.importorskip("warp")

import style3d_sim as s3d  # noqa: E402
from test_cable_lifecycle import _model  # noqa: E402


pytestmark = [
    pytest.mark.skipif(not wp.is_cuda_available(), reason="Cable plasticity requires CUDA"),
    pytest.mark.skipif(not s3d._core.has_ability("CablePlasticity"), reason="CablePlasticity is not authorized"),
]


def _prescribed_pair():
    builder = s3d.ModelBuilder(gravity=wp.vec3(0.0))
    for _ in range(2):
        builder.begin_world()
        body = builder.add_link(
            mass=1.0, inertia=wp.mat33(np.eye(3, dtype=np.float32)), lock_inertia=True, is_kinematic=True,
        )
        joint = builder.add_joint_rod(parent=-1, child=body, stretch_stiffness=15.0, bend_stiffness=30.0, twist_stiffness=40.0)
        builder.add_articulation([joint])
        builder.end_world()
    builder.color()
    model = builder.finalize(device="cuda:0")
    solver = s3d.NewtonSolver(model)
    state = model.state()
    poses = state.body_q.numpy()
    for body, axis in enumerate((wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 1.0))):
        poses[body, 3:] = np.asarray(wp.quat_from_axis_angle(axis, 0.2))
    state.body_q.assign(poses)
    solver.sync_affine_body_state(state)
    return solver, state


@pytest.mark.parametrize("framework", [s3d.NonlinearSolver.NEWTON, s3d.NonlinearSolver.PD_NEWTON])
def test_prescribed_bend_and_twist_return_map(framework):
    solver, state_in = _prescribed_pair()
    model = solver.model
    solver.config.nonlinear_solver = framework
    assert not solver.cable_plasticity_enabled
    assert solver.cable_plastic_strain is None
    solver.configure_cable_plasticity(
        bend_length=0.1, twist_length=0.08, bend_yield=0.5, twist_yield=1.0, bend_hardening=0.25, twist_hardening=0.5,
    )
    assert solver.cable_plasticity_enabled
    assert solver.native_solver.cable_plasticity_enabled
    state_out = model.state()
    solver.step(state_in, state_out, model.control(), None, 1.0e-3)

    # Prescribed rotations are both 0.2 rad. DER uses 2 tan(angle / 2) for bend and the signed angle for twist.
    bend = (2.0 * np.tan(0.1) / 0.1 - 0.5) / 1.25
    twist = (0.2 / 0.08 - 1.0) / 1.5
    expected = [[bend, 0.0, 0.0], [0.0, 0.0, twist]]
    np.testing.assert_allclose(solver.cable_plastic_strain.numpy(), expected, atol=1.0e-5)

    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
    assert solver.native_solver.cable_plasticity_enabled
    np.testing.assert_allclose(solver.cable_plastic_strain.numpy(), expected, atol=1.0e-5)
    solver.step(state_out, state_in, model.control(), None, 1.0e-3)
    np.testing.assert_allclose(solver.cable_plastic_strain.numpy(), expected, atol=1.0e-5)
    solver.disable_cable_plasticity()
    assert not solver.native_solver.cable_plasticity_enabled
    assert not solver.cable_plasticity_enabled
    assert solver.cable_plastic_strain is None


def test_twist_yield_reduces_first_step_recoil():
    model, rods = _model(worlds=2)
    tips = [bodies[-1] for bodies, _ in rods]

    def release(solver):
        state_in, state_out = model.state(), model.state()
        poses = state_in.body_q.numpy()
        for body, angle in zip(tips, (0.04, 0.3), strict=True):
            rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), angle)
            poses[body, 3:] = np.asarray(rotation * wp.quat(*poses[body, 3:]))
        state_in.body_q.assign(poses)
        solver.sync_affine_body_state(state_in)
        solver.step(state_in, state_out, model.control(), None, 1.0e-3)
        return state_out.body_qd.numpy()[tips, 5]

    elastic = release(s3d.NewtonSolver(model))
    solver = s3d.NewtonSolver(model)
    # Equal 100 mm segments give a 0.1 rad joint limit. Only the second tip yields.
    solver.configure_cable_plasticity(twist_yield=1.0)
    plastic = release(solver)
    np.testing.assert_allclose(plastic[0], elastic[0], rtol=1.0e-3, atol=1.0e-4)
    assert elastic[1] < plastic[1] < 0.0
    strain = solver.cable_plastic_strain.numpy()
    np.testing.assert_array_equal(strain[0], 0.0)
    assert strain[1, 2] > 0.0


@pytest.mark.parametrize("captured", [False, True])
def test_selected_world_reset_clears_only_its_plastic_history(captured):
    solver, state_in = _prescribed_pair()
    model = solver.model
    solver.configure_cable_plasticity(bend_length=0.1, twist_length=0.1, bend_yield=1.0, twist_yield=1.0)
    state_out = model.state()
    solver.step(state_in, state_out, model.control(), None, 1.0e-3)
    before = solver.cable_plastic_strain.numpy()
    assert np.all(np.linalg.norm(before, axis=1) > 0.0)
    mask = wp.array([False, True, False], dtype=wp.bool, device=model.device)
    if captured:
        solver.reset(state_out, wp.zeros_like(mask), flags=0)
        with wp.ScopedCapture(device=model.device) as capture:
            solver.reset(state_out, mask, flags=0)
        wp.capture_launch(capture.graph)
    else:
        solver.reset(state_out, mask, flags=0)
    after = solver.cable_plastic_strain.numpy()
    np.testing.assert_array_equal(after[1], 0.0)
    np.testing.assert_array_equal(after[0], before[0])
    solver.reset_cable_plasticity()
    np.testing.assert_array_equal(solver.cable_plastic_strain.numpy(), 0.0)


@pytest.mark.parametrize("origin", ["com", "start"])
def test_nonuniform_rod_materials_use_adjacent_half_lengths(origin):
    builder = s3d.ModelBuilder(gravity=0.0)
    rod = newton.Rod([(0.0, 0.0, z) for z in (0.0, 0.1, 0.3, 0.7)], radius=0.01)
    builder.add_rod(rod=rod, body_frame_origin=origin, bend_stiffness=1.0, twist_stiffness=1.0)
    builder.color()
    model = builder.finalize(device="cuda:0")
    solver = s3d.NewtonSolver(model)
    solver.configure_cable_plasticity(bend_yield=[1.0, 2.0], twist_yield=wp.array([2.0, 3.0], device=model.device))
    np.testing.assert_allclose(solver._cable_plasticity.lengths.numpy(), [[0.15, 0.15], [0.30, 0.30]], rtol=1.0e-6)
    np.testing.assert_array_equal(solver._cable_plasticity.thresholds.numpy(), [[1.0, 2.0], [2.0, 3.0]])


def test_invalid_reconfiguration_preserves_existing_material_and_history():
    solver, state = _prescribed_pair()
    solver.configure_cable_plasticity(twist_length=0.1, twist_yield=[np.inf, 1.0])
    solver.step(state, solver.model.state(), solver.model.control(), None, 1.0e-3)
    previous = solver.cable_plastic_strain.numpy()
    np.testing.assert_allclose(previous, [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], atol=1.0e-5)
    for name, value in (
        ("bend_length", None), ("bend_length", 0.0), ("bend_yield", [1.0]), ("bend_yield", np.nan),
        ("bend_yield", -1.0), ("bend_yield", 1e40), ("bend_hardening", -0.1), ("bend_hardening", np.inf),
    ):
        params = dict(bend_yield=1.0, bend_length=0.1)
        params[name] = value
        with pytest.raises(ValueError, match=name):
            solver.configure_cable_plasticity(**params)
        np.testing.assert_array_equal(solver.cable_plastic_strain.numpy(), previous)
    solver.configure_cable_plasticity(bend_yield=1.0, bend_length=0.1)
    np.testing.assert_array_equal(solver.cable_plastic_strain.numpy(), 0.0)
    solver.configure_cable_plasticity()
    assert not solver.cable_plasticity_enabled


def test_model_refresh_does_not_revive_detached_plasticity():
    solver, _ = _prescribed_pair()
    solver.configure_cable_plasticity(bend_yield=1.0, bend_length=0.1)
    solver.native_solver.set_cable_plasticity()
    solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
    assert not solver.cable_plasticity_enabled
    assert solver.cable_plastic_strain is None
