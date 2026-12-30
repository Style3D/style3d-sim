"""Physical regressions for the native solver against Style3D contact conventions."""

import numpy as np
import pytest

newton = pytest.importorskip("newton")
wp = pytest.importorskip("warp")

import style3d_sim as s3d  # noqa: E402

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="NewtonSolver requires CUDA")


def _model_values(model, name, values, dtype):
    # Supply the same optional device arrays when testing with Newton 1.7.
    array = getattr(model, name, None)
    if array is None:
        array = wp.array(values, dtype=dtype, device=model.device)
        object.__setattr__(model, name, array)
    else:
        array.assign(np.asarray(values))
    return array


def _belt_contact():
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    cfg = newton.ModelBuilder.ShapeConfig(density=0.0, ke=4000.0, kd=40.0, kf=50.0, mu=0.25)
    body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.1))
    box = builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
    plane = builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(ke=2000.0, kd=30.0, kf=60.0, mu=1.0))
    model = builder.finalize(device="cuda:0")
    modes = _model_values(model, "shape_material_friction_mode", [1, 1], wp.int32)
    solver = s3d.NewtonSolver(model)
    solver.config.nonlinear_iterations = 8
    solver.config.linear_iterations = 20
    solver.config.rigid_contact_damp_separation = False
    # A contact through the COM isolates translation from the affine rotational modes.
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=1)
    contacts = pipeline.contacts()
    contacts.rigid_contact_surface_velocity = wp.zeros(contacts.rigid_contact_max, dtype=wp.vec3, device=model.device)
    for name in ("rigid_contact_stiffness", "rigid_contact_damping", "rigid_contact_friction"):
        setattr(contacts, name, wp.zeros(contacts.rigid_contact_max, dtype=wp.float32, device=model.device))
    contacts.rigid_contact_count.fill_(1)
    contacts.rigid_contact_shape0.fill_(box)
    contacts.rigid_contact_shape1.fill_(plane)
    contacts.rigid_contact_normal.fill_(wp.vec3(0.0, 0.0, -1.0))
    contacts.rigid_contact_margin0.fill_(0.01)
    return model, solver, contacts, modes


@pytest.mark.parametrize(
    "field,value",
    [
        ("particle_velocity_retention", 1.01),
        ("particle_velocity_retention", np.nan),
        ("soft_contact_friction_epsilon", -0.001),
        ("soft_contact_friction_epsilon", np.inf),
        ("rigid_contact_friction_iterations", -1),
        ("rigid_contact_friction_iterations", 1000),
    ],
)
def test_invalid_solver_settings(field, value):
    model, solver, contacts, _ = _belt_contact()
    setattr(solver.config, field, value)
    with pytest.raises(ValueError, match=field):
        solver.step(model.state(), model.state(), None, contacts, 0.005)


@pytest.mark.parametrize("hard", [False, True])
def test_surface_motion_and_friction_modes_during_graph_replay(hard):
    model, solver, contacts, modes = _belt_contact()
    solver.config.rigid_contact_hard = hard
    solver.config.rigid_contact_alpha = 0.0
    solver.prepare_contacts(contacts)
    initial, state, result = model.state(), model.state(), model.state()
    obs = solver.observables({solver.ObservableKind.CONTACT_F}, contacts=contacts)
    with wp.ScopedCapture(device=model.device) as capture:
        solver.step(state, result, None, contacts, 0.005, observables=obs)

    # Reuse the same graph. Belt motion along the normal cannot change normal loading.
    for flags, speed, active in (([1, 1], 0.0, 1), ([0, 1], 2.0, 1), ([0, 0], 2.0, 1), ([1, 1], -2.0, 1), ([1, 1], 2.0, 0)):
        state.assign(initial)
        modes.assign(np.asarray(flags, dtype=np.int32))
        contacts.rigid_contact_count.fill_(active)
        contacts.rigid_contact_surface_velocity.fill_(wp.vec3(speed, 0.0, 100.0))
        wp.capture_launch(capture.graph)
        force = obs.contact_f.numpy()[0, :3]
        if not active:
            np.testing.assert_array_equal(force, 0.0)
            np.testing.assert_allclose(result.body_qd.numpy(), 0.0, atol=1.0e-6)
            continue
        assert force[2] > 0.0
        if not hard:
            np.testing.assert_allclose(force[2], 30.0 / (1.0 + 3000.0 * 0.005**2), rtol=1.0e-5)
        ratio = np.sign(speed) * 0.5 if any(flags) else 0.0
        np.testing.assert_allclose(force[0], ratio * force[2], atol=2.0e-5)
        if hard:
            # Hard contacts update the multiplier after the primal step.
            assert np.sign(result.body_qd.numpy()[0, 0]) == np.sign(ratio)
        else:
            np.testing.assert_allclose(result.body_qd.numpy()[0, :3], force * 0.005, atol=1.0e-5)


@pytest.mark.parametrize("override", [False, True])
def test_rigid_row_material_and_closing_damping(override):
    model, solver, contacts, _ = _belt_contact()
    dt = 0.005
    state, result = model.state(), model.state()
    obs = solver.observables({solver.ObservableKind.CONTACT_F}, contacts=contacts)
    contacts.rigid_contact_surface_velocity.fill_(wp.vec3(2.0, 0.0, 0.0))
    ke, kd, mu = 3000.0, 35.0, 0.5
    if override:
        ke, kd, mu = 1500.0, 10.0, 0.15
        contacts.rigid_contact_stiffness.fill_(ke)
        contacts.rigid_contact_damping.fill_(kd)
        contacts.rigid_contact_friction.fill_(0.3)
    state.body_qd.fill_(wp.spatial_vector(0.0, 0.0, -0.25, 0.0, 0.0, 0.0))
    solver.step(state, result, None, contacts, dt, observables=obs)
    # Solve the one-kilogram implicit contact exactly while the gap is closing.
    vz = (-0.25 + dt * ke * 0.01) / (1.0 + dt * kd + dt**2 * ke)
    normal = (vz + 0.25) / dt
    expected = np.array([mu * normal, 0.0, normal])
    np.testing.assert_allclose(obs.contact_f.numpy()[0, :3], expected, rtol=1.0e-5)
    np.testing.assert_allclose(result.body_qd.numpy()[0, :3], expected * dt + [0.0, 0.0, -0.25], atol=1.0e-6)


@pytest.mark.parametrize(
    "layers,hx,hz,friction,steps",
    [(1, 0.1, 0.1, 0.5, 86), (2, 0.2, 0.05, 0.45, 46)],
    ids=["box-to-rest", "sliding-stack"],
)
def test_sliding_boxes_respect_coulomb_impulse_and_travel(layers, hx, hz, friction, steps):
    gravity, speed, dt = 9.81, 2.0, 0.005
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0, 0.0, -gravity))
    cfg = newton.ModelBuilder.ShapeConfig(density=1000.0, ke=1.0e7, kd=1.0e3, kf=1.0e4, mu=friction)
    builder.add_ground_plane(cfg=cfg)
    for layer in range(layers):
        position = wp.vec3(0.0, 0.0, (2 * layer + 1) * hz)
        body = builder.add_body(xform=wp.transform(position, wp.quat_identity()))
        builder.add_shape_box(body, hx=hx, hy=0.1, hz=hz, cfg=cfg)
    model = builder.finalize(device="cuda:0")
    solver = s3d.NewtonSolver(model)
    solver.config.constraint_alpha = 1.0e4
    solver.config.nonlinear_iterations = 10
    solver.config.linear_iterations = 20
    # Cover both the diagonal and the 12 x 12 affine block preconditioner in the correction solve.
    solver.config.affine_body_block_preconditioner = layers > 1
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    first, second = model.state(), model.state()
    first.body_qd.fill_(wp.spatial_vector(speed, 0.0, 0.0, 0.0, 0.0, 0.0))
    with wp.ScopedCapture(device=model.device) as capture:
        for source, destination in ((first, second), (second, first)):
            pipeline.collide(source, contacts)
            solver.step(source, destination, None, contacts, dt)

    expected_distance = 0.0
    for step in range(1, steps + 1):
        if step % 2:
            wp.capture_launch(capture.graph)
        # Equal masses let us use the mean velocity. Internal impulses cancel in the stack's momentum.
        state = second if step % 2 else first
        vx, _, vz = state.body_qd.numpy()[:, :3].mean(axis=0)
        assert speed - vx <= friction * (gravity * step * dt + vz) + 0.01
        expected_speed = max(speed - friction * gravity * step * dt, 0.0)
        expected_distance += expected_speed * dt
    assert vx == pytest.approx(expected_speed, abs=0.03)
    assert state.body_q.numpy()[:, 0].mean() == pytest.approx(expected_distance, abs=1.0e-3)


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("method", [s3d.NonlinearSolver.NEWTON, s3d.NonlinearSolver.PD_NEWTON])
def test_sliding_correction_is_world_local_and_handles_uncached_contacts(shared, method):
    scene = s3d.ModelBuilder(gravity=0.0)
    body = scene.add_body(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.1))
    cfg = newton.ModelBuilder.ShapeConfig(density=0.0, ke=4000.0, kd=20.0, kf=30.0, mu=0.5)
    scene.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
    builder = s3d.ModelBuilder(gravity=0.0)
    builder.replicate(scene, 2)
    ground = builder.add_ground_plane(cfg=cfg)
    model = builder.finalize(device="cuda:0")
    _model_values(model, "shape_material_friction_mode", [1, int(shared), 0], wp.int32)
    solver = s3d.NewtonSolver(model)
    assert solver.synreal_model.world_count == (2 if shared else 1)
    solver.config.nonlinear_solver = method
    solver.config.nonlinear_iterations = 1
    solver.config.linear_iterations = 4
    contacts = newton.Contacts(10, 0, device=model.device, rigid_contact_surface_velocity=True)
    contacts.rigid_contact_shape1.fill_(ground)
    contacts.rigid_contact_normal.fill_(wp.vec3(0.0, 0.0, -1.0))
    contacts.rigid_contact_margin0.fill_(0.01)
    contacts.rigid_contact_point0.fill_(wp.vec3(0.03, 0.0, 0.0))
    contacts.rigid_contact_point1.fill_(wp.vec3(0.03, 0.0, 0.0))
    contacts.rigid_contact_offset0.fill_(wp.vec3(0.0, 0.0, -0.1))

    def run(slot, iterations):
        # Leave holes before the sliding row to exercise both the cache and its overflow path.
        shapes = np.full(10, -1, dtype=np.int32)
        shapes[0], shapes[slot] = 1, 0
        belt = np.zeros((10, 3), dtype=np.float32)
        belt[slot, 0] = 2.0
        contacts.rigid_contact_count.fill_(slot + 1)
        contacts.rigid_contact_shape0.assign(shapes)
        contacts.rigid_contact_surface_velocity.assign(belt)
        solver.config.rigid_contact_friction_iterations = iterations
        result = model.state()
        solver.step(model.state(), result, None, contacts, 0.005)
        return result.body_qd.numpy()

    uncorrected, corrected = run(1, 0), run(1, 4)
    assert 0.0 < corrected[0, 0] < uncorrected[0, 0]
    np.testing.assert_allclose(corrected[1], uncorrected[1], atol=1.0e-7)
    np.testing.assert_allclose(run(9, 4), corrected, atol=1.0e-6)


def test_contact_cache_overflow_preserves_independent_worlds_on_replay():
    # With sixteen contacts per box, half the worlds fit in the angular cache and each warp holds two manifolds.
    worlds = 2048
    split = worlds // 2
    perimeter = [(i * 0.05, j * 0.05, -0.1) for i in range(-2, 3) for j in range(-2, 3) if abs(i) == 2 or abs(j) == 2]
    cached_rows = split * len(perimeter)
    total_rows = worlds * len(perimeter)
    scene = s3d.ModelBuilder(gravity=-9.81)
    cfg = newton.ModelBuilder.ShapeConfig(density=1000.0, ke=1.0e6, kd=1.0e3, kf=1.0e4, mu=0.5, mu_rolling=0.025)
    body = scene.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()))
    scene.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
    builder = s3d.ModelBuilder(gravity=-9.81)
    builder.replicate(scene, worlds)
    ground = builder.add_ground_plane(cfg=cfg)
    model = builder.finalize(device="cuda:0")
    _model_values(model, "shape_material_friction_mode", np.full(worlds + 1, 7, dtype=np.int32), wp.int32)
    solver = s3d.NewtonSolver(model)
    solver.config.nonlinear_iterations = 5
    solver.config.linear_iterations = 20
    solver.config.constraint_alpha = 1.0e4

    contacts = newton.CollisionPipeline(model, rigid_contact_max=total_rows).contacts()
    contacts.rigid_contact_shape1.fill_(ground)
    contacts.rigid_contact_normal.fill_(wp.vec3(0.0, 0.0, -1.0))
    points = np.tile(np.asarray(perimeter, dtype=np.float32), (worlds, 1))
    contacts.rigid_contact_point0.assign(points)
    points[:, 2] = 0.0
    contacts.rigid_contact_point1.assign(points)

    initial, state, result = model.state(), model.state(), model.state()
    initial.body_qd.fill_(wp.spatial_vector(0.7, -0.5, -0.15, 0.2, 0.5, 0.4))
    obs = solver.observables({solver.ObservableKind.CONTACT_F}, contacts=contacts)
    with wp.ScopedCapture(device=model.device) as capture:
        state.assign(initial)
        solver.step(state, result, None, contacts, 0.005, observables=obs)

    shapes = np.repeat(np.arange(worlds, dtype=np.int32), len(perimeter))

    def run(active):
        contacts.rigid_contact_count.fill_(active)
        contacts.rigid_contact_shape0.assign(shapes)
        wp.capture_launch(capture.graph)
        return result.body_qd.numpy(), obs.contact_f.numpy()[:active]

    velocity, forces = run(total_rows)
    assert np.any(forces[:, 2] > 0.0)
    np.testing.assert_array_equal(velocity[:split], velocity[split:])
    np.testing.assert_array_equal(forces[:cached_rows], forces[cached_rows:])

    # Shrink the live count on replay. The worlds that still have contacts must keep their solution.
    cached_velocity, cached_forces = run(cached_rows)
    np.testing.assert_array_equal(cached_velocity[:split], velocity[:split])
    np.testing.assert_array_equal(cached_forces, forces[:cached_rows])

    # Discarding rows in earlier worlds must not change the contributions of later manifolds.
    shapes[:cached_rows:2] = -1
    next_velocity, next_forces = run(total_rows)
    np.testing.assert_array_equal(next_velocity[split:], velocity[split:])
    np.testing.assert_array_equal(next_forces[cached_rows:], forces[cached_rows:])


def test_angular_tangents_match_recomputation_for_interleaved_manifolds():
    builder = s3d.ModelBuilder(gravity=-9.81)
    cfg = newton.ModelBuilder.ShapeConfig(density=900.0, ke=1.0e6, kd=500.0, mu=0.45, mu_rolling=0.026, mu_torsional=0.017)
    boxes = []
    for z in (0.079, 0.238):
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_identity()))
        boxes.append(builder.add_shape_box(body, hx=0.12, hy=0.06, hz=0.08, cfg=cfg))
    ground = builder.add_ground_plane(cfg=cfg)
    model = builder.finalize(device="cuda:0")
    modes = _model_values(model, "shape_material_friction_mode", [7, 7, 7], wp.int32)
    solver = s3d.NewtonSolver(model)
    solver.config.nonlinear_iterations = 5
    solver.config.linear_iterations = 20
    solver.config.constraint_alpha = 1.0e4

    # Move the same interleaved manifolds past the cache without changing their lane order.
    uncached_start = 32
    capacity = uncached_start + 8
    contacts = newton.CollisionPipeline(model, rigid_contact_max=capacity).contacts()
    contacts.rigid_contact_shape1.assign(np.array([ground, boxes[0]] * (capacity // 2), dtype=np.int32))
    contacts.rigid_contact_normal.fill_(wp.vec3(0.0, 0.0, -1.0))
    corners = [(x, y, -0.08) for x in (-0.12, 0.12) for y in (-0.06, 0.06)]
    points = np.repeat(np.array(corners * (capacity // 8), dtype=np.float32), 2, axis=0)
    contacts.rigid_contact_point0.assign(points)
    points[:, 2] = [0.0, 0.08] * (capacity // 2)
    contacts.rigid_contact_point1.assign(points)

    initial, state, result = model.state(), model.state(), model.state()
    initial.body_qd.assign(np.array([[0.7, -0.4, -0.15, 0.2, 1.5, 0.4], [-0.3, 0.2, -0.1, 0.6, -2.0, 1.0]], dtype=np.float32))
    obs = solver.observables({solver.ObservableKind.CONTACT_F}, contacts=contacts)
    with wp.ScopedCapture(device=model.device) as capture:
        state.assign(initial)
        solver.step(state, result, None, contacts, 0.005, observables=obs)

    def run(start):
        rows = slice(start, start + 8)
        shapes = np.full(capacity, -1, dtype=np.int32)
        shapes[rows] = boxes * 4
        contacts.rigid_contact_shape0.assign(shapes)
        contacts.rigid_contact_count.fill_(rows.stop)
        wp.capture_launch(capture.graph)
        return result.body_q.numpy(), result.body_qd.numpy(), obs.contact_f.numpy()[rows]

    # The same graph must see updated friction modes for all, none or just one of the two manifolds.
    velocities = []
    for flags in ([7, 7, 7], [1, 1, 1], [1, 7, 1]):
        modes.assign(np.asarray(flags, dtype=np.int32))
        expected = run(uncached_start)
        # At row 8 only the angular tangent is cached. At row 0 both tangents are cached.
        for start in (8, 0):
            for current, reference in zip(run(start), expected, strict=True):
                np.testing.assert_array_equal(current, reference)
        velocities.append(expected[1])
    assert not np.array_equal(velocities[0], velocities[2])
    assert not np.array_equal(velocities[1], velocities[2])


@pytest.mark.parametrize("block", [False, True])
def test_soft_contact_replays_with_fixed_and_translation_only_target(block):
    dt, mass, ke, kd, speed = 0.01, 0.1, 100.0, 10.0, 0.5
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.1), lock_inertia=True)
    cfg = newton.ModelBuilder.ShapeConfig(density=0.0)
    shape = builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
    builder.add_particle(pos=wp.vec3(0.0, 0.0, 0.14), vel=wp.vec3(0.0, 0.0, -speed), mass=mass, radius=0.05)
    model = builder.finalize(device="cuda:0")
    model.soft_contact_ke, model.soft_contact_kd, model.soft_contact_mu = ke, kd, 0.0
    solver = s3d.NewtonSolver(model)
    solver.config.nonlinear_iterations = 8
    solver.config.linear_iterations = 12
    solver.config.affine_body_block_preconditioner = block
    solver.config.soft_contact_friction_epsilon = 0.01
    solver.config.warm_start_particles = True

    contacts = newton.CollisionPipeline(model, soft_contact_max=1).contacts()
    contacts.soft_contact_count.fill_(1)
    contacts.soft_contact_shape.fill_(shape)
    contacts.soft_contact_particle.zero_()
    contacts.soft_contact_body_pos.fill_(wp.vec3(0.0, 0.0, 0.1))
    contacts.soft_contact_body_vel.zero_()
    contacts.soft_contact_normal.fill_(wp.vec3(0.0, 0.0, 1.0))
    initial, state, result = model.state(), model.state(), model.state()
    obs = solver.observables({solver.ObservableKind.CONTACT_F}, contacts=contacts)
    with wp.ScopedCapture(device=model.device) as capture:
        state.assign(initial)
        solver.step(state, result, None, contacts, dt, observables=obs)

    # An axial impact has a closed-form implicit impulse. The body's unit inverse mass enters
    # the relative velocity only when its translation proxy is free.
    flags = model.particle_flags.numpy()
    proxies = model.synreal_affine_body_indices.numpy()[0]
    for dynamic in (False, True, False):
        flags[proxies] = 0
        if dynamic:
            flags[proxies[0]] = int(newton.ParticleFlags.ACTIVE)
        model.particle_flags.assign(flags)
        wp.capture_launch(capture.graph)
        rate = kd + ke * dt
        force = (ke * 0.01 + rate * speed) / (1.0 + rate * dt * (1.0 / mass + float(dynamic)))
        np.testing.assert_allclose(result.particle_qd.numpy()[0, 2], -speed + dt * force / mass, atol=2.0e-5)
        np.testing.assert_allclose(obs.contact_f.numpy()[contacts.rigid_contact_max, 2], -force, atol=2.0e-4)


@pytest.mark.parametrize("vz, sliding", [(-0.5, True), (0.25, True), (-0.5, False)])
def test_cloth_friction_uses_elastic_load_only(vz, sliding):
    dt, mass, ke, kd, mu = 0.01, 0.1, 100.0, 100.0, 0.5
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    builder.add_ground_plane()
    builder.add_particle(pos=wp.vec3(0.0, 0.0, 0.04), vel=wp.vec3(1.0, 0.0, vz), mass=mass, radius=0.05)
    model = builder.finalize(device="cuda:0")
    model.soft_contact_ke, model.soft_contact_kd, model.soft_contact_mu = ke, kd, mu
    _model_values(model, "shape_material_friction_mode", [int(sliding)], wp.int32)
    solver = s3d.NewtonSolver(model)
    solver.config.soft_contact_friction_epsilon = 0.01
    solver.config.particle_velocity_retention = 0.998
    solver.config.warm_start_particles = True
    solver.config.nonlinear_iterations = 8
    state, result = model.state(), model.state()
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts)
    obs = solver.observables({solver.ObservableKind.CONTACT_F}, contacts=contacts)
    solver.step(state, result, None, contacts, dt, observables=obs)

    # At these speeds the friction law is fully sliding on both compression and release.
    damping = kd if vz < 0.0 else 0.0
    normal_speed = (mass * vz + dt * ke * 0.01) / (mass + dt * damping + dt**2 * ke)
    elastic = ke * (0.01 - dt * normal_speed)
    force = np.array([-mu * elastic if sliding else 0.0, 0.0, elastic - damping * normal_speed])
    assert contacts.soft_contact_count.numpy()[0] == 1
    np.testing.assert_allclose(obs.contact_f.numpy()[contacts.rigid_contact_max, :3], -force, atol=6.0e-5)
    expected = np.array([1.0, 0.0, vz]) + dt * force / mass
    np.testing.assert_allclose(result.particle_qd.numpy()[0], 0.998 * expected, atol=1.0e-5)
    np.testing.assert_allclose(result.particle_q.numpy()[0], [0.0, 0.0, 0.04] + dt * expected, atol=1.0e-6)
