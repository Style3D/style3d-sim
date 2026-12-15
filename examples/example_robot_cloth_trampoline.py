# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Robot Cloth Trampoline
#
# Drops a Unitree G1 robot onto a deformable trampoline. The trampoline's
# outer ring is fixed while the remaining vertices are simulated as cloth.
#
# Command: python examples/example_robot_cloth_trampoline.py
#
###########################################################################

from pathlib import Path

import numpy as np
import warp as wp

import newton
import newton.examples
import newton.utils
import style3d_sim as s3d
from newton import JointTargetMode, ParticleFlags
from newton.solvers import style3d


def load_obj_triangles(path: Path) -> tuple[list[tuple[float, float, float]], list[int]]:
    """Load positions and triangulated faces from a Wavefront OBJ file."""
    vertices: list[tuple[float, float, float]] = []
    indices: list[int] = []

    with path.open(encoding="utf-8") as obj_file:
        for line_number, line in enumerate(obj_file, start=1):
            fields = line.split()
            if not fields or fields[0].startswith("#"):
                continue

            if fields[0] == "v":
                if len(fields) < 4:
                    raise ValueError(f"Invalid vertex at {path}:{line_number}")
                vertices.append((float(fields[1]), float(fields[2]), float(fields[3])))
            elif fields[0] == "f":
                if len(fields) < 4:
                    raise ValueError(f"Invalid face at {path}:{line_number}")

                face: list[int] = []
                for field in fields[1:]:
                    obj_index = int(field.split("/", maxsplit=1)[0])
                    vertex_index = obj_index - 1 if obj_index > 0 else len(vertices) + obj_index
                    if vertex_index < 0 or vertex_index >= len(vertices):
                        raise ValueError(f"Invalid vertex index at {path}:{line_number}")
                    face.append(vertex_index)

                for corner in range(1, len(face) - 1):
                    indices.extend((face[0], face[corner], face[corner + 1]))

    if not vertices or not indices:
        raise ValueError(f"OBJ contains no triangle mesh: {path}")

    return vertices, indices


def triangle_mesh_area(vertices: list[tuple[float, float, float]], indices: list[int]) -> float:
    positions = np.asarray(vertices, dtype=np.float64)
    triangles = positions[np.asarray(indices, dtype=np.int32).reshape(-1, 3)]
    double_areas = np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
        axis=1,
    )
    return float(0.5 * np.sum(double_areas))


class Example:
    def __init__(self, viewer, args):
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = 4
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0
        self.viewer = viewer

        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        newton.solvers.SolverStyle3D.register_custom_attributes(builder)

        contact_stiffness = 1.0e5
        contact_damping = 1.0e3

        builder.default_joint_cfg = newton.ModelBuilder.JointDofConfig(
            limit_ke=1.0e3,
            limit_kd=1.0e1,
            friction=1.0e-5,
        )
        builder.default_shape_cfg.ke = contact_stiffness
        builder.default_shape_cfg.kd = contact_damping
        builder.default_shape_cfg.kf = 1.0e3
        builder.default_shape_cfg.mu = 0.75

        asset_path = newton.utils.download_asset("unitree_g1")
        builder.add_usd(
            str(asset_path / "usd_structured" / "g1_29dof_with_hand_rev_1_0.usda"),
            # Drop the soles from about 0.3 m above the unloaded mat.
            xform=wp.transform(wp.vec3(0.0, 0.0, 1.3)),
            collapse_fixed_joints=True,
            enable_self_collisions=False,
            hide_collision_shapes=True,
            skip_mesh_approximation=True,
        )

        for dof in range(6, builder.joint_dof_count):
            builder.joint_target_ke[dof] = 500.0
            builder.joint_target_kd[dof] = 10.0
            builder.joint_target_mode[dof] = int(JointTargetMode.POSITION)

        builder.approximate_meshes("bounding_box")

        # The 5 mm spheres under each foot can fit between cloth vertices. Cover the sole
        # for particle contacts only, preserving the USD inertia and rigid colliders.
        sole = builder.default_shape_cfg.copy()
        sole.density = 0.0
        sole.is_visible = False
        sole.has_shape_collision = False
        self.sole_shapes = [
            builder.add_shape_box(
                body,
                xform=wp.transform(wp.vec3(0.035, 0.0, -0.010), wp.quat_identity()),
                hx=0.105,
                hy=0.052,
                hz=0.025,
                cfg=sole,
            )
            for body, name in enumerate(builder.body_label)
            if name.endswith("ankle_roll_link")
        ]
        self.pelvis = next(i for i, name in enumerate(builder.body_label) if name.endswith("pelvis"))

        # USD materials may override the builder defaults. Soft contacts use
        # the smaller of the particle and shape stiffness, so set every G1
        # collision shape explicitly to avoid silently limiting the response.
        for shape_index in range(len(builder.shape_body)):
            builder.shape_material_ke[shape_index] = contact_stiffness
            builder.shape_material_kd[shape_index] = contact_damping

        obj_path = Path(__file__).resolve().parents[1] / "assets" / "trampoline_v1051.obj"
        if not obj_path.is_file():
            obj_path = Path(s3d.get_asset("models/trampoline/trampoline_v1051.obj"))
        trampoline_vertices, trampoline_indices = load_obj_triangles(obj_path)
        trampoline_area = triangle_mesh_area(trampoline_vertices, trampoline_indices)
        trampoline_start = len(builder.particle_q)
        trampoline_mass = 5.0
        # A smaller rest panel tensions the mat. Density is defined in panel space,
        # so account for the reduced rest area to keep the authored mass unchanged.
        panel_scale = 0.97
        panel_vertices = panel_scale * np.asarray(trampoline_vertices)[:, :2]

        style3d.add_cloth_mesh(
            builder,
            pos=wp.vec3(0.0, 0.0, 1.0),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            vertices=trampoline_vertices,
            indices=trampoline_indices,
            panel_verts=panel_vertices,
            density=trampoline_mass / (trampoline_area * panel_scale**2),
            tri_aniso_ke=wp.vec3(2.0e5, 2.0e5, 2e5),
            edge_aniso_ke=wp.vec3(2.0e-4, 2.0e-4, 2.0e-4),
            tri_kd=5.0,
            edge_kd=1.0,
            particle_radius=0.025,
            label="trampoline",
        )

        self.trampoline = slice(trampoline_start, len(builder.particle_q))
        self.rim = slice(trampoline_start, trampoline_start + 64)
        for particle_index in range(self.rim.start, self.rim.stop):
            builder.particle_flags[particle_index] &= ~ParticleFlags.ACTIVE
            builder.particle_mass[particle_index] = 0.0

        builder.add_ground_plane()

        self.model = builder.finalize()
        self.model.set_gravity((0.0, 0.0, -9.81))
        self.model.soft_contact_ke = contact_stiffness
        self.model.soft_contact_kd = contact_damping
        self.model.soft_contact_mu = 0.6

        # Synreal builds affine proxies from model.body_q, so initialize the
        # authored articulation pose before constructing the solver.
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.model)

        # Resolve the light finger links and the waist together with the much heavier torso.
        self.solver = s3d.NewtonSolver(self.model, joint_drive_armature=1.0e-5)
        self.solver.config.affine_body_rigidity_model = s3d.AffineBodyRigidityModel.SO3_AUGMENTED_LAGRANGIAN
        self.solver.config.joint_constraint_mode = s3d.JointConstraintMode.AUGMENTED_LAGRANGIAN
        self.solver.config.nonlinear_solver = s3d.NonlinearSolver.NEWTON
        self.solver.config.inertia_mode = s3d.InertiaMode.MIDPOINT_CAYLEY
        self.solver.config.affine_body_block_preconditioner = True
        self.solver.config.constraint_alpha = 1.0e3
        self.solver.config.joint_constraint_primal_iterations = 1
        self.solver.config.nonlinear_iterations = 10
        self.solver.config.linear_iterations = 20

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.collision_pipeline = newton.CollisionPipeline(self.model, soft_contact_gap=0.035, soft_contact_max=1024)
        self.contacts = self.collision_pipeline.contacts()
        self._lowest_contact_height = np.inf
        self._rebounded = False

        newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)

        self.viewer.set_model(self.model)
        self.capture()

    def capture(self):
        if wp.get_device().is_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph
        else:
            self.graph = None

    def simulate(self):
        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)
            self.collision_pipeline.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        self.sim_time += self.frame_dt

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_contacts(self.contacts, self.state_0)
        self.viewer.end_frame()

    def test_post_step(self):
        state = self.state_0
        particles = state.particle_q.numpy()
        poses = state.body_q.numpy()
        velocities = state.body_qd.numpy()
        for values in (particles, state.particle_qd.numpy(), poses, velocities):
            if not np.isfinite(values).all():
                raise AssertionError("G1 or trampoline state contains nonfinite values")
        angular_step = np.linalg.norm(velocities[:, 3:], axis=1).max() * self.sim_dt
        if angular_step > 0.5:
            raise AssertionError(f"Unstable G1 angular step of {angular_step:.3f} rad at t={self.sim_time:.3f} s")
        pelvis = poses[self.pelvis]
        up_z = 1.0 - 2.0 * (pelvis[3] ** 2 + pelvis[4] ** 2)
        if up_z < 0.94 or pelvis[2] < 1.0 or np.linalg.norm(pelvis[:2]) > 0.3:
            raise AssertionError(f"G1 lost its stance on the trampoline at t={self.sim_time:.3f} s")
        # The remaining particle rows store affine axes, whose z components can be negative.
        if particles[self.trampoline, 2].min() < 0.0:
            raise AssertionError("Trampoline passed through the ground")

        count = int(self.contacts.soft_contact_count.numpy()[0])
        if count > self.contacts.soft_contact_max:
            raise AssertionError("Trampoline contact capacity exceeded")
        if not self._rebounded:
            # The collision pipeline also reports affine proxies. Only mat vertices
            # near the two soles count towards the landing and subsequent lift-off.
            ids = self.contacts.soft_contact_particle.numpy()[:count]
            shapes = self.contacts.soft_contact_shape.numpy()[:count]
            on_mat = (ids >= self.trampoline.start) & (ids < self.trampoline.stop)
            if np.any(np.isin(shapes[on_mat], self.sole_shapes)):
                self._lowest_contact_height = min(self._lowest_contact_height, pelvis[2])
            elif pelvis[2] > self._lowest_contact_height + 0.05:
                self._rebounded = True

    def test_final(self):
        if self.sim_time >= 1.0 and not self._rebounded:
            raise AssertionError("G1 did not land and rebound from the mat")
        np.testing.assert_allclose(
            self.state_0.particle_q.numpy()[self.rim], self.model.particle_q.numpy()[self.rim], atol=1.0e-6
        )

    @staticmethod
    def create_parser():
        return newton.examples.create_parser()


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
