# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Robot Allegro Hand
#
# Shows how to set up a simulation of a Allegro hand articulation
# from a USD file using newton.ModelBuilder.add_usd().
# We also apply a sinusoidal trajectory to the joint targets and
# apply a continuous rotation to the fixed root joint in the form
# of the joint parent transform. The MuJoCo solver is updated
# about this change in the joint parent transform by calling
# self.solver.notify_model_changed(ModelFlags.JOINT_PROPERTIES).
#
# Command: python -m newton.examples robot_allegro_hand --world-count 16
#
###########################################################################


import numpy as np
import warp as wp

import newton
import newton.examples
import style3d_sim as s3d
from newton import JointTargetMode, ModelFlags


@wp.kernel
def move_hand(
    joint_qd_start: wp.array[wp.int32],
    joint_target_q_start: wp.array[wp.int32],
    joints_per_world: int,
    finger_dofs: int,
    joint_limit_lower: wp.array[wp.float32],
    joint_limit_upper: wp.array[wp.float32],
    sim_time: wp.array[wp.float32],
    sim_dt: float,
    hand_rotation: wp.quat,
    animate_root: bool,
    # outputs
    joint_target_q: wp.array[wp.float32],
    joint_parent_xform: wp.array[wp.transform],
):
    world_id = wp.tid()
    root_joint_id = world_id * joints_per_world
    t = sim_time[world_id]

    # The free cube contributes seven coordinates but only six velocity DOFs per world.
    root_dof_start = joint_qd_start[root_joint_id]
    root_target_start = joint_target_q_start[root_joint_id]

    # animate the finger joints
    for i in range(finger_dofs):
        di = root_dof_start + i
        target = wp.sin(t + float(i * 6) * 0.1) * 0.08 + 0.3
        joint_target_q[root_target_start + i] = wp.clamp(
            target, joint_limit_lower[di], joint_limit_upper[di]
        )

    if animate_root:
        # animate the root joint transform
        q = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.sin(t) * 0.1)
        root_xform = joint_parent_xform[root_joint_id]
        joint_parent_xform[root_joint_id] = wp.transform(
            root_xform.p, q * hand_rotation
        )

    # update the sim time
    sim_time[world_id] += sim_dt


class Example:
    def __init__(self, viewer, args):
        newton.use_coord_layout_targets = True
        self.solver_type = args.solver
        self.fps = 50
        self.frame_dt = 1.0 / self.fps

        self.sim_time = 0.0
        self.sim_substeps = 32 if self.solver_type == "synreal" else 8
        self.sim_dt = self.frame_dt / self.sim_substeps

        self.world_count = args.world_count

        self.viewer = viewer

        self.device = wp.get_device()

        self.hand_rotation = wp.normalize(
            wp.quat(0.21643, 0.706218, -0.648166, 0.185191)
        )
        max_contacts_per_world = 300

        allegro_hand = newton.ModelBuilder()
        if self.solver_type == "mujoco":
            newton.solvers.SolverMuJoCo.register_custom_attributes(allegro_hand)
        allegro_hand.default_shape_cfg.ke = 1.0e3
        allegro_hand.default_shape_cfg.kd = 1.0e2
        allegro_hand.default_shape_cfg.margin = 0.005
        allegro_hand.default_shape_cfg.gap = 0.015

        asset_path = newton.utils.download_asset("wonik_allegro")
        asset_file = str(asset_path / "usd" / "allegro_left_hand_with_cube.usda")
        allegro_hand.add_usd(
            asset_file,
            xform=wp.transform(wp.vec3(0, 0, 0.5)),
            enable_self_collisions=False,
            ignore_paths=[".*Dummy", ".*CollisionPlane"],
            hide_collision_shapes=True,
        )

        self.joints_per_world = allegro_hand.joint_count
        self.finger_dofs = allegro_hand.joint_qd_start[self.joints_per_world - 1]
        # The fixed palm and fingertip joints occupy joint slots but have no DOFs.
        for joint, kind in enumerate(allegro_hand.joint_type):
            if kind != newton.JointType.REVOLUTE:
                continue
            dof = allegro_hand.joint_qd_start[joint]
            initial = 0.6 if allegro_hand.joint_label[joint].endswith("_0") else 0.3
            angle = float(np.clip(initial, allegro_hand.joint_limit_lower[dof], allegro_hand.joint_limit_upper[dof]))
            coord = allegro_hand.joint_q_start[joint]
            allegro_hand.joint_q[coord] = angle
            allegro_hand.joint_target_q[coord] = angle
            allegro_hand.joint_target_ke[dof] = 150
            allegro_hand.joint_target_kd[dof] = 5
            allegro_hand.joint_target_mode[dof] = int(JointTargetMode.POSITION)
            allegro_hand.joint_armature[dof] = 1e-2

        # Update root pose of the cube (free joint)
        q = np.array(allegro_hand.joint_q)
        q[-7:-4] += np.array([0.0, 0.0, 0.05])
        q[-4:] = wp.quat_rpy(0.3, 0.5, 0.1)
        allegro_hand.joint_q = q.tolist()

        builder = newton.ModelBuilder()
        builder.replicate(allegro_hand, self.world_count)

        builder.default_shape_cfg.ke = 1.0e3
        builder.default_shape_cfg.kd = 1.0e2
        builder.add_ground_plane()

        self.model = builder.finalize()

        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.model)
        self.initial_world_positions = self.model.body_q.numpy()[
            :: allegro_hand.body_count, :3
        ].copy()

        # Find the cube body index (it's the last body in each world)
        self.cube_body_offset = allegro_hand.body_count - 1

        self.world_time = wp.zeros(self.world_count, dtype=wp.float32)

        if self.solver_type == "mujoco":
            self.solver = newton.solvers.SolverMuJoCo(
                self.model,
                solver="newton",
                integrator="implicitfast",
                njmax=200,
                nconmax=max_contacts_per_world,
                impratio=20.0,
                cone="elliptic",
                iterations=100,
                ls_iterations=50,
                use_mujoco_contacts=False,
            )
        else:
            self.solver = s3d.NewtonSolver(self.model)

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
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
        if self.solver_type == "mujoco":
            self.collision_pipeline.collide(self.state_0, self.contacts)
        for _ in range(self.sim_substeps):
            if self.solver_type == "synreal":
                self.collision_pipeline.collide(self.state_0, self.contacts)
            self.state_0.clear_forces()

            # apply forces to the model for picking, wind, etc
            self.viewer.apply_forces(self.state_0)

            wp.launch(
                move_hand,
                dim=self.world_count,
                inputs=[
                    self.model.joint_qd_start,
                    self.model.joint_target_q_start,
                    self.joints_per_world,
                    self.finger_dofs,
                    self.model.joint_limit_lower,
                    self.model.joint_limit_upper,
                    self.world_time,
                    self.sim_dt,
                    self.hand_rotation,
                    self.solver_type == "mujoco",
                ],
                outputs=[self.control.joint_target_q, self.model.joint_X_p],
            )

            if self.solver_type == "mujoco":
                # Update MuJoCo after changing the root joint parent transform.
                self.solver.notify_model_changed(ModelFlags.JOINT_PROPERTIES)

            self.solver.step(
                self.state_0, self.state_1, self.control, self.contacts, self.sim_dt
            )

            # swap states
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

    def test_final(self):
        num_bodies_per_world = self.model.body_count // self.world_count
        cubes_held = 0
        targets = self.control.joint_target_q.numpy().reshape(self.world_count, -1)
        fingers = targets[:, : self.finger_dofs]
        np.testing.assert_allclose(fingers, np.broadcast_to(fingers[0], fingers.shape))
        initial = self.model.joint_target_q.numpy().reshape(targets.shape)
        np.testing.assert_array_equal(targets[:, self.finger_dofs :], initial[:, self.finger_dofs :])

        for i in range(self.world_count):
            world_offset = i * num_bodies_per_world
            world_pos = wp.vec3(*self.initial_world_positions[i])

            # Test hand bodies - must stay near initial position
            hand_lower = world_pos - wp.vec3(0.5, 0.5, 0.5)
            hand_upper = world_pos + wp.vec3(0.5, 0.5, 0.5)
            hand_body_indices = (
                np.arange(num_bodies_per_world - 1, dtype=np.int32) + world_offset
            )
            newton.examples.test_body_state(
                self.model,
                self.state_0,
                f"hand bodies from world {i} are close to the initial position",
                lambda q, qd: newton.math.vec_inside_limits(
                    q.p, hand_lower, hand_upper
                ),  # noqa: B023
                indices=hand_body_indices,
            )

            # Count cubes still in the hand — at least 50% must remain
            cube_body_idx = world_offset + self.cube_body_offset
            cube_lower = wp.vec3(world_pos.x - 0.5, world_pos.y - 0.5, 0.9)
            cube_upper = world_pos + wp.vec3(0.5, 0.5, 0.5)
            cube_pos = wp.vec3(*self.state_0.body_q.numpy()[cube_body_idx, :3])
            if newton.math.vec_inside_limits(cube_pos, cube_lower, cube_upper):
                cubes_held += 1

        held_ratio = cubes_held / self.world_count
        assert held_ratio >= 0.5, (
            f"Only {cubes_held}/{self.world_count} ({held_ratio:.0%}) cubes stayed in the hand, expected at least 50%"
        )

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        parser.set_defaults(world_count=4)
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
