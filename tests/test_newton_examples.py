import sys

import newton
import newton.examples
import numpy as np
import pytest
import warp as wp
from newton.solvers import style3d

import style3d_sim as s3d
from style3d_sim import examples


def test_launcher_restores_newton_on_exit(monkeypatch):
    original = newton.solvers.SolverStyle3D
    argv = sys.argv

    def exit_example():
        from newton.solvers import SolverStyle3D

        assert SolverStyle3D is examples.SolverStyle3DAdapter
        sys.argv = ["example"]
        raise SystemExit(2)

    monkeypatch.setattr(newton.examples, "main", exit_example)
    with pytest.raises(SystemExit, match="2"):
        examples.main()
    assert newton.solvers.SolverStyle3D is original
    assert sys.argv is argv


@pytest.mark.skipif(not wp.is_cuda_available(), reason="NewtonSolver requires CUDA")
@pytest.mark.parametrize("solver", ["style3d", "xpbd"])
def test_launch_upstream_hanging_cloth(monkeypatch, solver):
    original = newton.solvers.SolverStyle3D
    argv = ["style3d_sim.examples", "cloth_hanging", "--solver", solver, "--width", "6", "--height", "4", "--viewer", "null"]
    monkeypatch.setattr(sys, "argv", argv)
    scenes = []
    monkeypatch.setattr(newton.examples, "run", lambda scene, args: scenes.append(scene))
    with wp.ScopedDevice("cuda:0"):
        examples.main()
        assert newton.solvers.SolverStyle3D is original
        assert sys.argv is argv
        (scene,) = scenes
        try:
            assert scene.model.particle_count == 35
            if solver == "xpbd":
                assert isinstance(scene.solver, newton.solvers.SolverXPBD)
                return

            assert isinstance(scene.solver, s3d.NewtonSolver)
            assert isinstance(scene.solver.native_solver, s3d.Solver)
            assert scene.solver.config.nonlinear_iterations == scene.iterations
            assert scene.solver.config.nonlinear_solver == s3d.NonlinearSolver.PD_NEWTON
            assert scene.solver.config.warm_start_particles
            assert scene.solver.config.particle_velocity_retention == pytest.approx(0.998)
            assert scene.solver.config.soft_contact_friction_epsilon == pytest.approx(0.01)
            before = scene.state_0.particle_q.numpy().copy()
            scene.step()
            after = scene.state_0.particle_q.numpy()
            fixed = scene.model.particle_mass.numpy() == 0
            assert fixed.any() and (~fixed).any()
            np.testing.assert_allclose(after[fixed], before[fixed])
            assert np.isfinite(after).all()
            assert after[~fixed, 2].mean() < before[~fixed, 2].mean()
        finally:
            scene.viewer.close()


@pytest.mark.skipif(not wp.is_cuda_available(), reason="NewtonSolver requires CUDA")
def test_hanging_cloth_tracks_newton_through_ground_contact(monkeypatch):
    from newton.examples.cloth.example_cloth_hanging import Example

    args = Example.create_parser().parse_args(["--solver", "style3d"])

    def trajectory():
        viewer = newton.viewer.ViewerNull()
        try:
            scene = Example(viewer, args)
            samples = []
            for frame in range(1, 101):
                scene.step()
                if frame in (32, 60, 100):
                    samples.append(scene.state_0.particle_q.numpy().copy())
            assert scene.contacts.soft_contact_count.numpy()[0] > 0
            return np.stack(samples)
        finally:
            viewer.close()

    with wp.ScopedDevice("cuda:0"):
        reference = trajectory()
        monkeypatch.setattr(newton.solvers, "SolverStyle3D", examples.SolverStyle3DAdapter)
        actual = trajectory()

    # Compare positions before impact, during settling and after sustained sliding.
    rms = np.sqrt(np.mean(np.sum((actual - reference) ** 2, axis=2), axis=1))
    np.testing.assert_array_less(rms, [0.001, 0.02, 0.12])


@pytest.mark.skipif(not wp.is_cuda_available(), reason="NewtonSolver requires CUDA")
def test_prescribed_body_contacts_leave_upstream_states_intact():
    # Match cloth_h1's global collider, per-world garment and preallocated states without downloading assets.
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    body = builder.add_body()
    builder.add_shape_sphere(body=body, radius=0.1)
    cloth = newton.ModelBuilder(gravity=wp.vec3(0.0))
    examples.SolverStyle3DAdapter.register_custom_attributes(cloth)
    style3d.add_cloth_grid(
        cloth,
        pos=wp.vec3(-0.1, -0.1, 0.105),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=2,
        dim_y=2,
        cell_x=0.1,
        cell_y=0.1,
        mass=0.1,
        particle_radius=0.01,
        tri_aniso_ke=wp.vec3(1.0e4, 1.0e4, 1.0e3),
        edge_aniso_ke=wp.vec3(2.0e-6, 1.0e-6, 5.0e-6),
    )
    builder.add_world(cloth)
    model = builder.finalize(device="cuda:0")
    state, result = model.state(), model.state()
    pose = state.body_q.numpy().copy()
    flags = model.body_flags.numpy().copy()
    positions = state.particle_q.numpy().copy()
    solver = examples.SolverStyle3DAdapter(model, iterations=4, linear_iterations=8)
    solver.collision.radius = 0.0035
    assert solver.config.self_collision_radius == pytest.approx(0.0035)
    assert solver.config.enable_self_collision
    assert solver.config.linear_iterations == 8
    assert model.particle_count == state.particle_count == result.particle_count == 9
    np.testing.assert_array_equal(model.body_flags.numpy(), flags)

    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts)
    assert contacts.soft_contact_count.numpy()[0] > 0
    solver.rebuild_bvh(state)
    solver.step(state, result, model.control(), contacts, 1.0 / 480.0)
    np.testing.assert_array_equal(state.body_q.numpy(), pose)
    np.testing.assert_array_equal(result.body_q.numpy(), pose)
    np.testing.assert_allclose(state.particle_q.numpy(), result.particle_q.numpy())
    assert result.particle_q.numpy()[4, 2] > positions[4, 2]
