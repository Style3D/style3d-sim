# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Robot G1
#
# Shows how to set up a simulation of a G1 robot articulation
# from a USD stage using newton.ModelBuilder.add_usd().
#
# Command: python examples/example_robot_g1.py --solver synreal --world-count 64
#
###########################################################################

import numpy as np
import warp as wp

import newton
import newton.examples
import newton.utils
import style3d_sim as s3d
from newton import JointTargetMode


def _rotate(poses, vectors):
    xyz, w = poses[:, 3:6], poses[:, 6:7]
    return vectors + 2.0 * np.cross(xyz, np.cross(xyz, vectors) + w * vectors)


class Example:
    def __init__(self, viewer, args):
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        self.sim_substeps = 4 if args.solver == "synreal" else 6
        self.sim_dt = self.frame_dt / self.sim_substeps

        self.world_count = args.world_count
        self.solver_type = args.solver

        self.viewer = viewer

        g1 = newton.ModelBuilder()
        if self.solver_type == "mujoco":
            newton.solvers.SolverMuJoCo.register_custom_attributes(g1)
        g1.default_joint_cfg = newton.ModelBuilder.JointDofConfig(limit_ke=1.0e3, limit_kd=1.0e1, friction=1e-5)
        g1.default_shape_cfg.ke = 1.0e5
        g1.default_shape_cfg.kd = 2.0e3
        g1.default_shape_cfg.kf = 1.0e3
        g1.default_shape_cfg.mu = 0.75

        asset_path = newton.utils.download_asset("unitree_g1")

        g1.add_usd(
            str(asset_path / "usd_structured" / "g1_29dof_with_hand_rev_1_0.usda"),
            xform=wp.transform(wp.vec3(0, 0, 0.2)),
            collapse_fixed_joints=True,
            enable_self_collisions=False,
            hide_collision_shapes=True,
            skip_mesh_approximation=True,
        )

        for i in range(6, g1.joint_dof_count):
            g1.joint_target_ke[i] = 500.0
            g1.joint_target_kd[i] = 10.0
            g1.joint_target_mode[i] = int(JointTargetMode.POSITION)

        # approximate meshes for faster collision detection
        g1.approximate_meshes("bounding_box")

        builder = newton.ModelBuilder()
        builder.replicate(g1, self.world_count)

        builder.default_shape_cfg.ke = 1e5
        builder.default_shape_cfg.kd = 2e3
        builder.default_shape_cfg.mu = 0.75
        builder.add_ground_plane()

        self.model = builder.finalize()
        if args.test:
            self._prepare_waist_check()

        use_mujoco_contacts = self.solver_type == "mujoco" and args.use_mujoco_contacts
        if self.solver_type == "mujoco":
            self.solver = newton.solvers.SolverMuJoCo(
                self.model,
                use_mujoco_cpu=False,
                solver="newton",
                integrator="implicitfast",
                njmax=300,
                nconmax=150,
                cone="elliptic",
                impratio=100,
                iterations=100,
                ls_iterations=50,
                use_mujoco_contacts=use_mujoco_contacts,
            )
        else:
            # The finger rotors have much more inertia than the phalanges they drive.
            self.solver = s3d.NewtonSolver(self.model, joint_drive_armature=1.0e-5)
            self.solver.config.affine_body_rigidity_model = s3d.AffineBodyRigidityModel.SO3_AUGMENTED_LAGRANGIAN
            self.solver.config.joint_constraint_mode = s3d.JointConstraintMode.AUGMENTED_LAGRANGIAN
            self.solver.config.nonlinear_solver = s3d.NonlinearSolver.NEWTON
            self.solver.config.inertia_mode = s3d.InertiaMode.MIDPOINT_CAYLEY
            # The light waist links transmit the torso's landing impulse. Update the multiplier
            # every iteration to keep the axes aligned through impact at four substeps per frame.
            self.solver.config.constraint_alpha = 2.0e3
            self.solver.config.joint_constraint_primal_iterations = 1
            self.solver.config.affine_body_block_preconditioner = True
            self.solver.config.rigid_contact_friction_epsilon = 1.0e-3
            self.solver.config.nonlinear_iterations = 7
            self.solver.config.linear_iterations = 20

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()

        # Evaluate forward kinematics for collision detection
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)

        self.use_mujoco_contacts = use_mujoco_contacts
        if use_mujoco_contacts:
            self.contacts = newton.Contacts(self.solver.get_max_contact_count(), 0)
        else:
            self.collision_pipeline = newton.CollisionPipeline(self.model)
            self.contacts = self.collision_pipeline.contacts()

        self.viewer.set_model(self.model)

        self.capture()

    def capture(self):
        self.graph = None
        with wp.ScopedCapture() as capture:
            self.simulate()
        self.graph = capture.graph

    def simulate(self):
        if not self.use_mujoco_contacts:
            self.collision_pipeline.collide(self.state_0, self.contacts)
        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()

            # apply forces to the model for picking, wind, etc
            self.viewer.apply_forces(self.state_0)

            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)

            # swap states
            self.state_0, self.state_1 = self.state_1, self.state_0

        if self.use_mujoco_contacts:
            self.solver.update_contacts(self.contacts, self.state_0)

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

    def test_final(self):
        newton.examples.test_body_state(
            self.model,
            self.state_0,
            "all bodies are above the ground",
            lambda q, qd: q[2] > 0.0,
        )
        # Keep the comparison on the lambda line so Warp extracts the full predicate.
        newton.examples.test_body_state(
            self.model,
            self.state_0,
            "all body velocities are small",
            lambda q, qd: max(abs(qd)) < 0.015,
        )

    def _prepare_waist_check(self):
        names = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
        joints = np.array([i for i, label in enumerate(self.model.joint_label) if label.endswith(names)], dtype=np.int32)
        assert len(joints) == 3 * self.world_count
        self._waist_joint_names = [self.model.joint_label[i].rsplit("/", 1)[-1] for i in joints]
        self._waist_worlds = self.model.joint_world.numpy()[joints]
        self._waist_joint_parents = self.model.joint_parent.numpy()[joints]
        self._waist_joint_children = self.model.joint_child.numpy()[joints]
        assert np.all(self._waist_joint_parents >= 0)
        self._waist_parent_frames = self.model.joint_X_p.numpy()[joints]
        self._waist_child_frames = self.model.joint_X_c.numpy()[joints]
        axes = self.model.joint_axis.numpy()[self.model.joint_qd_start.numpy()[joints]]
        self._waist_parent_axes = _rotate(self._waist_parent_frames, axes)
        self._waist_child_axes = _rotate(self._waist_child_frames, axes)

    def test_post_step(self):
        body_q = self.state_0.body_q.numpy()
        parent = body_q[self._waist_joint_parents]
        child = body_q[self._waist_joint_children]
        parent_anchor = parent[:, :3] + _rotate(parent, self._waist_parent_frames[:, :3])
        child_anchor = child[:, :3] + _rotate(child, self._waist_child_frames[:, :3])
        gap = np.linalg.norm(child_anchor - parent_anchor, axis=1)

        # Coincident anchors can hide axis misalignment. Compare the world axes without penalizing twist.
        a = _rotate(parent, self._waist_parent_axes)
        b = _rotate(child, self._waist_child_axes)
        tilt = np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), np.sum(a * b, axis=1)))
        gap_limit, tilt_limit = 1.0e-3, 0.5
        worst = int(np.argmax(np.maximum(gap / gap_limit, tilt / tilt_limit)))
        if not (gap[worst] < gap_limit and tilt[worst] < tilt_limit):
            raise AssertionError(
                f"G1 {self._waist_joint_names[worst]} in world {self._waist_worlds[worst]} at t={self.sim_time:.3f} s "
                f"has a {gap[worst] * 1.0e3:.3f} mm gap and {tilt[worst]:.3f} degrees of axis misalignment"
            )

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        newton.examples.add_mujoco_contacts_arg(parser)
        # Let the impact settle before checking the passive articulation.
        parser.set_defaults(world_count=64, num_frames=500)
        parser.add_argument(
            "--solver",
            type=str,
            default="synreal",
            choices=["synreal", "mujoco"],
            help="Solver type: synreal (default) or mujoco.",
        )
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)

    newton.examples.run(Example(viewer, args), args)
