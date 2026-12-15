import numpy as np
import pytest

import style3d_sim as s3d

wp = pytest.importorskip("warp")

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="Native solver requires CUDA")


def _span(array: wp.array) -> s3d.Span:
    return s3d.Span(ptr=array.ptr, size=len(array))


def _state(positions: wp.array, velocities: wp.array) -> s3d.State:
    state = s3d.State()
    state.particle_q = _span(positions)
    state.particle_qd = _span(velocities)
    return state


@pytest.mark.parametrize("method", (s3d.NonlinearSolver.PD_NEWTON, s3d.NonlinearSolver.NEWTON))
@pytest.mark.parametrize("rows", [7, 32, 33, 255, 256, 257, None], ids=lambda n: "interleaved" if n is None else str(n))
def test_pcg_independent_world_reductions(method, rows):
    # Ordered collinear springs give an exactly linear axial system. Compare both a single
    # Jacobi-PCG iteration and the converged solve, including an idle world.
    device = "cuda:0"
    dt = 0.01
    rng = np.random.default_rng(4832)
    counts = [rows] * 3 if rows else [11, 35, 8]
    size = sum(counts)
    labels = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
    if rows is None:
        rng.shuffle(labels)
    groups = [np.flatnonzero(labels == i) for i in range(len(counts))]
    rest = 1.0 / 32.0
    reference = np.zeros((size, 3), dtype=np.float32)
    for axis, ids in enumerate(groups):
        reference[ids, axis] = rest * np.arange(len(ids))
    initial = reference.copy()
    for axis, amplitude in [(1, 0.001), (2, 0.012)]:
        initial[groups[axis], axis] += rng.uniform(-amplitude, amplitude, size=len(groups[axis]))
    stored_groups = [groups[0]] if rows else groups
    edges = np.concatenate([np.stack((ids[:-1], ids[1:]), axis=1) for ids in stored_groups])
    masses = wp.ones(rows or size, dtype=wp.float32, device=device)
    springs = wp.array(edges, dtype=wp.vec2i, device=device)
    stiffness = wp.full(len(edges), 5_000.0, dtype=wp.float32, device=device)
    lengths = wp.full(len(edges), rest, dtype=wp.float32, device=device)
    model = s3d.Model()
    model.world_count = len(counts) if rows else 1
    model.particle_count = len(masses)
    model.particle_state_count = size
    model.particle_masses = _span(masses)
    if rows is None:
        worlds = wp.array(labels, dtype=wp.int32, device=device)
        model.particle_world = _span(worlds)
    model.spring_count = len(edges)
    model.spring_indices = _span(springs)
    model.spring_stiffnesses = _span(stiffness)
    model.spring_rest_lengths = _span(lengths)
    solver = s3d.Solver()
    solver.initialize(model)
    solver.config.nonlinear_solver = method
    solver.config.nonlinear_iterations = 1
    x0 = wp.array(initial, dtype=wp.vec3, device=device)
    x, v, result, velocity = (wp.zeros_like(x0) for _ in range(4))
    state_in, state_out = _state(x, v), _state(result, velocity)
    for iterations in (1, 24):
        solver.config.linear_iterations = iterations
        with wp.ScopedCapture(device=device) as capture:
            wp.copy(x, x0)
            solver.step(state_in, state_out, dt, wp.get_stream(device))
        for _ in range(2):
            wp.capture_launch(capture.graph)
        actual = result.numpy()
        np.testing.assert_array_equal(actual[groups[0]], initial[groups[0]])
        for ids in groups[1:]:
            positions = initial[ids].astype(np.float64) - reference[ids]
            identity = np.eye(len(ids))
            incidence = np.diff(identity, axis=0)
            matrix = identity + (5_000.0 * dt**2) * (incidence.T @ incidence)
            if iterations == 1:
                residual = positions - matrix @ positions
                direction = residual / np.diag(matrix)[:, None]
                alpha = np.sum(residual * direction) / np.sum(direction * (matrix @ direction))
                expected = positions + alpha * direction
            else:
                expected = np.linalg.solve(matrix, positions)
            np.testing.assert_allclose(actual[ids] - reference[ids], expected, atol=1.0e-6)


@pytest.mark.parametrize(
    "nonlinear_solver", (s3d.NonlinearSolver.PD_NEWTON, s3d.NonlinearSolver.NEWTON)
)
@pytest.mark.parametrize("in_place", (False, True))
@pytest.mark.parametrize("capture", (False, True))
def test_zero_iterations_returns_inertial_prediction(
    nonlinear_solver, in_place: bool, capture: bool
) -> None:
    initial = np.array(((0.0, 0.0, 1.0), (1.0, 0.0, 2.0), (2.0, 0.0, 3.0)), dtype=np.float32)
    velocities = np.array(((1.0, 2.0, 3.0),) * 3, dtype=np.float32)
    position_in = wp.array(initial, dtype=wp.vec3, device="cuda:0")
    velocity_in = wp.array(velocities, dtype=wp.vec3, device="cuda:0")
    position_out = position_in if in_place else wp.full(3, wp.vec3(-123.0), device="cuda:0")
    velocity_out = velocity_in if in_place else wp.zeros(3, dtype=wp.vec3, device="cuda:0")
    masses = wp.array((1.0, 0.0, 1.0), dtype=wp.float32, device="cuda:0")
    flags = wp.array((1, 1, 0), dtype=wp.int32, device="cuda:0")
    gravity = wp.array(((0.0, 0.0, -9.81),), dtype=wp.vec3, device="cuda:0")
    model = s3d.Model()
    model.particle_count = 3
    model.particle_masses = _span(masses)
    model.particle_flags = _span(flags)
    model.gravity = _span(gravity)
    solver = s3d.Solver()
    solver.initialize(model)
    solver.config.nonlinear_solver = nonlinear_solver
    solver.config.nonlinear_iterations = 0
    dt = 0.01
    state_in, state_out = _state(position_in, velocity_in), _state(position_out, velocity_out)
    if capture:
        with wp.ScopedCapture(device="cuda:0") as captured:
            solver.step(state_in, state_out, dt, wp.get_stream("cuda:0"))
        wp.capture_launch(captured.graph)
    else:
        solver.step(state_in, state_out, dt, wp.get_stream("cuda:0"))

    expected = initial.copy()
    expected[0] += dt * velocities[0] + dt * dt * gravity.numpy()[0]
    np.testing.assert_allclose(position_out.numpy(), expected, atol=1.0e-7)
    np.testing.assert_allclose(velocity_out.numpy(), (expected - initial) / dt, atol=1.0e-5)


@pytest.mark.parametrize("iterations", [5, 6])
def test_soft_ground_first_impact_damps_only_penetration(iterations):
    newton = pytest.importorskip("newton")
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=wp.vec3(0.0))
    radius, gap, speed, dt = 0.01, 0.005, 1.0, 0.01
    mass, ke, kd = 0.01, 1000.0, 5.0
    builder.add_particle(pos=(0.0, 0.0, radius + gap), vel=(0.0, 0.0, -speed), mass=mass, radius=radius)
    builder.default_shape_cfg.ke = ke
    builder.default_shape_cfg.kd = kd
    builder.add_ground_plane()
    model = builder.finalize(device="cuda:0")
    model.soft_contact_ke, model.soft_contact_kd = ke, kd
    solver = s3d.NewtonSolver(model)
    solver.config.nonlinear_iterations = iterations
    start, end = model.state(), model.state()
    pipeline = newton.CollisionPipeline(model, soft_contact_gap=2.0 * gap)
    contacts = pipeline.contacts()
    pipeline.collide(start, contacts)
    assert contacts.soft_contact_count.numpy()[0] == 1
    solver.step(start, end, None, contacts, dt)
    penetration = mass * (speed * dt - gap) / (mass + kd * dt + ke * dt**2)
    np.testing.assert_allclose(end.particle_q.numpy()[0, 2], radius - penetration, atol=1.0e-6)


@pytest.mark.parametrize("method", [s3d.NonlinearSolver.NEWTON, s3d.NonlinearSolver.PD_NEWTON])
@pytest.mark.parametrize("coupled", [False, True])
def test_spring_crosses_soft_ground_on_first_solve(method, coupled):
    newton = pytest.importorskip("newton")
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=wp.vec3(0.0))
    mass, radius, dt = 0.01, 0.01, 0.01
    z, anchor, rest = 0.015, -0.02, 0.015
    spring, ke, kd = 200.0, 1000.0, 5.0
    builder.add_particle(pos=(0.0, 0.0, z), vel=(0.0, 0.0, 0.0), mass=mass, radius=radius)
    builder.add_particle(pos=(0.0, 0.0, anchor), vel=(0.0, 0.0, 0.0), mass=0.0, radius=radius)
    builder.add_spring(0, 1, ke=spring, kd=0.0, control=0.0)
    builder.spring_rest_length[0] = rest
    builder.default_shape_cfg.ke = ke
    builder.default_shape_cfg.kd = kd
    builder.add_ground_plane()
    model = builder.finalize(device="cuda:0")
    model.soft_contact_ke, model.soft_contact_kd = ke, kd
    solver = s3d.NewtonSolver(model)
    solver.config.nonlinear_solver = method
    solver.config.enable_collision_hessian_non_diagonal = coupled
    solver.config.nonlinear_iterations = 1
    initial, start, end = model.state(), model.state(), model.state()
    pipeline = newton.CollisionPipeline(model, soft_contact_gap=0.01)
    contacts = pipeline.contacts()
    pipeline.collide(initial, contacts)
    count = int(contacts.soft_contact_count.numpy()[0])
    assert count > 0
    with wp.ScopedCapture(device=model.device) as capture:
        start.assign(initial)
        solver.step(start, end, None, contacts, dt)

    # With no incident velocity the inertial prediction is still separated. The spring
    # pulls the free particle across the contact boundary during the linear solve.
    inertia = mass / dt**2
    load = inertia * z + spring * (anchor + rest)
    tangent = ke + kd / dt
    free = load / (inertia + spring)
    constrained = (load + tangent * radius) / (inertia + spring + tangent)
    assert free < constrained < radius
    for live, expected in ((count, constrained), (0, free), (count, constrained)):
        contacts.soft_contact_count.fill_(live)
        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(end.particle_q.numpy()[:, 2], [expected, anchor], atol=1.0e-6)


@pytest.mark.parametrize("reverse", [False, True])
def test_soft_contact_corner_preserves_both_normals(reverse):
    newton = pytest.importorskip("newton")
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=wp.vec3(0.0))
    builder.add_particle(pos=(0.015, 0.0, 0.015), vel=(-1.0, 0.1, -1.0), mass=0.01, radius=0.01)
    builder.add_particle(pos=(0.005, 0.0, 0.005), vel=(0.0, 0.0, 0.0), mass=0.01, radius=0.01, flags=0)
    builder.default_shape_cfg.ke = 1000.0
    builder.default_shape_cfg.kd = 5.0
    builder.default_shape_cfg.mu = 0.0
    planes = [(0.0, 0.0, 1.0, 0.0), (1.0, 0.0, 0.0, 0.0)]
    for plane in planes[::-1] if reverse else planes:
        builder.add_shape_plane(plane=plane, width=0.0, length=0.0)
    model = builder.finalize(device="cuda:0")
    model.soft_contact_ke, model.soft_contact_kd = 1000.0, 5.0
    solver = s3d.NewtonSolver(model)
    solver.config.nonlinear_solver = s3d.NonlinearSolver.NEWTON
    start, end = model.state(), model.state()
    pipeline = newton.CollisionPipeline(model, soft_contact_gap=0.01)
    contacts = pipeline.contacts()
    pipeline.collide(start, contacts)
    assert contacts.soft_contact_count.numpy()[0] == 2
    solver.step(start, end, None, contacts, 0.01)
    np.testing.assert_allclose(end.particle_q.numpy()[0], (0.0096875, 0.001, 0.0096875), atol=1.0e-6)
    np.testing.assert_allclose(end.particle_q.numpy()[1], (0.005, 0.0, 0.005), atol=1.0e-7)


def test_sticking_ground_friction_does_not_amplify_normal_self_contact():
    newton = pytest.importorskip("newton")
    positions = []
    for gain in (0.0, 1000.0):
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=wp.vec3(0.0))
        for z in (0.002, 0.008):
            builder.add_particle(pos=(0.0, 0.0, z), vel=(0.0, 0.0, 0.0), mass=0.01, radius=0.01)
        builder.default_shape_cfg.ke = 1000.0
        builder.default_shape_cfg.kd = 0.0
        builder.default_shape_cfg.kf = 1000.0
        builder.add_ground_plane()
        model = builder.finalize(device="cuda:0")
        model.soft_contact_ke, model.soft_contact_kd, model.soft_contact_kf = 1000.0, 0.0, gain
        solver = s3d.NewtonSolver(model)
        solver.config.nonlinear_solver = s3d.NonlinearSolver.NEWTON
        solver.config.enable_self_collision = True
        solver.config.nonlinear_iterations = 1
        start, end = model.state(), model.state()
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        pipeline.collide(start, contacts)
        assert contacts.soft_contact_count.numpy()[0] == 2
        solver.step(start, end, None, contacts, 0.01)
        positions.append(end.particle_q.numpy()[:, 2].copy())

    # Both the ground and pair normals are vertical, so there is no sliding in this solve.
    assert positions[0][1] - positions[0][0] > 0.006
    np.testing.assert_allclose(positions[0], positions[1], atol=1.0e-6)


def test_soft_contact_replay_reaches_last_live_row_after_invalid_rows():
    newton = pytest.importorskip("newton")
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=wp.vec3(0.0))
    builder.add_particle(pos=(0.0, 0.0, 0.05), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.1)
    builder.default_shape_cfg.ke = 1.0e4
    builder.default_shape_cfg.kd = 0.0
    builder.add_ground_plane()
    model = builder.finalize(device="cuda:0")
    model.soft_contact_ke = 1.0e4
    solver = s3d.NewtonSolver(model)
    reference, start, end = model.state(), model.state(), model.state()
    capacity = 131073
    pipeline = newton.CollisionPipeline(model, soft_contact_max=capacity)
    contacts = pipeline.contacts()
    # Every lane skips multiple invalid rows before the only active contact.
    ids = np.full(capacity, -1, dtype=np.int32)
    ids[-1] = 0
    contacts.soft_contact_particle.assign(ids)
    contacts.soft_contact_shape.zero_()
    contacts.soft_contact_normal.fill_(wp.vec3(0.0, 0.0, 1.0))
    contacts.soft_contact_body_pos.zero_()
    contacts.soft_contact_body_vel.zero_()
    with wp.ScopedCapture(device=model.device) as capture:
        start.assign(reference)
        solver.step(start, end, None, contacts, 0.01)
    for count, height in [(0, 0.05), (capacity, 0.075), (capacity - 1, 0.05)]:
        contacts.soft_contact_count.fill_(count)
        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(end.particle_q.numpy()[0, 2], height, atol=1.0e-6)


@pytest.mark.parametrize("world_count", (1, 3))
def test_replicated_particles_contact_global_ground(world_count: int) -> None:
    newton = pytest.importorskip("newton")
    scene = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=wp.vec3(0.0))
    scene.add_particle(pos=(0.0, 0.0, 0.05), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.1)
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=wp.vec3(0.0))
    builder.replicate(scene, world_count)
    builder.add_ground_plane()
    model = builder.finalize(device="cuda:0")
    solver = s3d.NewtonSolver(model)
    if world_count > 1:
        assert solver.synreal_model.world_count == world_count
        assert solver.synreal_model.shape_replicated_count == 0
    state_in, state_out = model.state(), model.state()
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state_in.clear_forces()
    pipeline.collide(state_in, contacts)
    assert int(contacts.soft_contact_count.numpy()[0]) == world_count
    solver.step(state_in, state_out, None, contacts, 0.01)

    positions = state_out.particle_q.numpy()
    assert np.all(positions[:, 2] > 0.05 + 1.0e-5)
    np.testing.assert_allclose(
        positions, np.repeat(positions[:1], world_count, axis=0), atol=1.0e-6
    )


@pytest.mark.parametrize(
    "nonlinear_solver", (s3d.NonlinearSolver.PD_NEWTON, s3d.NonlinearSolver.NEWTON)
)
@pytest.mark.parametrize("fixed_side", ("face", "particle", "both"))
@pytest.mark.parametrize("fixed_by_flags", (False, True))
def test_vertex_face_contact_with_fixed_particles(
    nonlinear_solver, fixed_side: str, fixed_by_flags: bool
) -> None:
    initial = np.array(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.25, 0.25, 0.04)),
        dtype=np.float32,
    )
    fixed = np.array((fixed_side != "particle",) * 3 + (fixed_side != "face",))
    mass_values = np.ones(4, dtype=np.float32)
    flag_values = np.ones(4, dtype=np.int32)
    if fixed_by_flags:
        flag_values[fixed] = 0
    else:
        mass_values[fixed] = 0.0
    masses = wp.array(mass_values, dtype=wp.float32, device="cuda:0")
    flags = wp.array(flag_values, dtype=wp.int32, device="cuda:0")
    radii = wp.full(4, 0.08, dtype=wp.float32, device="cuda:0")
    triangles = wp.array(((0, 1, 2),), dtype=wp.vec3i, device="cuda:0")
    particles = wp.array((3,), dtype=wp.int32, device="cuda:0")
    position_in = wp.array(initial, dtype=wp.vec3, device="cuda:0")
    velocity_in = wp.zeros(4, dtype=wp.vec3, device="cuda:0")
    position_out = wp.zeros(4, dtype=wp.vec3, device="cuda:0")
    velocity_out = wp.zeros(4, dtype=wp.vec3, device="cuda:0")
    model = s3d.Model()
    model.particle_count = 4
    model.particle_masses = _span(masses)
    model.particle_flags = _span(flags)
    model.particle_radii = _span(radii)
    model.particle_rest_positions = _span(position_in)
    model.collision_triangle_count = 1
    model.collision_triangle_indices = _span(triangles)
    model.collision_particle_count = 1
    model.collision_particle_indices = _span(particles)
    solver = s3d.Solver()
    solver.initialize(model)
    solver.config.nonlinear_solver = nonlinear_solver
    solver.config.enable_self_collision = True
    solver.config.self_collision_radius = 0.02
    solver.config.self_collision_vertex_face_stiffness = 2.0
    solver.step(_state(position_in, velocity_in), _state(position_out, velocity_out), 0.01)

    result = position_out.numpy()
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result[fixed], initial[fixed], atol=1.0e-7)
    if fixed_side == "face":
        assert result[3, 2] > initial[3, 2] + 1.0e-5
    elif fixed_side == "particle":
        assert np.mean(result[:3, 2]) < -1.0e-5


@pytest.mark.parametrize("mass", (1.0, 1.0e16))
def test_particle_collision_stiffness_remains_finite_for_large_mass(mass: float) -> None:
    position_in = wp.array(((0.0, 0.0, 0.0), (0.1, 0.0, 0.0)), dtype=wp.vec3, device="cuda:0")
    velocity_in = wp.zeros(2, dtype=wp.vec3, device="cuda:0")
    position_out = wp.zeros(2, dtype=wp.vec3, device="cuda:0")
    velocity_out = wp.zeros(2, dtype=wp.vec3, device="cuda:0")
    masses = wp.full(2, mass, dtype=wp.float32, device="cuda:0")
    radii = wp.full(2, 0.1, dtype=wp.float32, device="cuda:0")
    particles = wp.array((0, 1), dtype=wp.int32, device="cuda:0")
    model = s3d.Model()
    model.particle_count = 2
    model.particle_masses = _span(masses)
    model.particle_radii = _span(radii)
    model.particle_rest_positions = _span(position_in)
    model.collision_particle_count = 2
    model.collision_particle_indices = _span(particles)
    solver = s3d.Solver()
    solver.initialize(model)
    solver.config.enable_self_collision = True
    solver.step(_state(position_in, velocity_in), _state(position_out, velocity_out), 0.01)

    result = position_out.numpy()
    assert np.isfinite(result).all()
    assert np.isfinite(velocity_out.numpy()).all()
    assert result[1, 0] - result[0, 0] > 0.1 + 1.0e-5
    np.testing.assert_allclose(result.mean(axis=0), (0.05, 0.0, 0.0), atol=1.0e-6)
