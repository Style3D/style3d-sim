# SPDX-FileCopyrightText: Copyright (c) 2026 Zhejiang Linctex Digital Technology Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Run Newton 1.7 examples with Style3D Sim in place of SolverStyle3D."""

import sys
from copy import copy

import newton
import newton.examples
import warp as wp

from . import Config, NewtonSolver, NonlinearSolver


class _ClothCollision:
    """Expose the collision radius set by Newton's cloth_h1 example."""

    def __init__(self, config: Config) -> None:
        self._config = config

    @property
    def radius(self) -> float:
        return self._config.self_collision_radius

    @radius.setter
    def radius(self, value: float) -> None:
        self._config.self_collision_radius = value


class SolverStyle3DAdapter(NewtonSolver):
    """Adapt Newton 1.7's cloth-only solver interface to the native solver."""

    register_custom_attributes = newton.solvers.SolverStyle3D.register_custom_attributes

    def __init__(self, model: newton.Model, *, iterations: int = 10, linear_iterations: int = 10) -> None:
        self._cloth_count = model.particle_count
        if model.body_count:
            # The example owns the avatar or IK poses. Keep affine proxies out of
            # its model, existing states, collision pipeline and particle indices.
            if model.world_count > 1:
                raise NotImplementedError("The cloth example adapter supports one world with prescribed bodies.")
            model = copy(model)
            model.body_flags = wp.full_like(model.body_flags, int(newton.BodyFlags.KINEMATIC))
            model.joint_enabled = wp.zeros_like(model.joint_enabled)
            # H1 is global in Newton, while the jacket belongs to world zero.
            # Append the proxies after the cloth in the private single-world model.
            model.body_world = wp.zeros_like(model.body_world)

        super().__init__(model)
        self.config.nonlinear_iterations = iterations
        self.config.linear_iterations = linear_iterations
        self.config.enable_self_collision = True
        if hasattr(self.config, "warm_start_particles"):
            # Newton applies this decay once per substep and regularizes slip in m/s.
            # Keep the cloth settings local to this adapter, including for prescribed avatars.
            self.config.nonlinear_solver = NonlinearSolver.PD_NEWTON
            self.config.warm_start_particles = True
            self.config.particle_velocity_retention = 0.998
            self.config.soft_contact_friction_epsilon = 0.01
        self.collision = _ClothCollision(self.config)
        if model.body_count:
            self._state_in = model.state()
            self._state_out = model.state()

    def rebuild_bvh(self, state: newton.State) -> None:
        """The native self-collision solver updates its acceleration structure inside step()."""

    def step(self, state_in, state_out, control, contacts, dt, *, observables=None) -> None:
        if not self.model.body_count:
            return super().step(state_in, state_out, control, contacts, dt, observables=observables)

        # Keep the proxy history across substeps, including CUDA graph replay.
        src, dst = self._state_in, self._state_out
        count = self._cloth_count
        wp.copy(src.particle_q, state_in.particle_q, count=count)
        wp.copy(src.particle_qd, state_in.particle_qd, count=count)
        wp.copy(src.particle_f, state_in.particle_f, count=count)
        src.body_q = state_in.body_q
        src.body_qd = state_in.body_qd
        super().step(src, dst, control, contacts, dt, observables=observables)
        # SolverStyle3D updates positions in both buffers and velocities only in the output.
        wp.copy(state_in.particle_q, dst.particle_q, count=count)
        wp.copy(state_out.particle_q, dst.particle_q, count=count)
        wp.copy(state_out.particle_qd, dst.particle_qd, count=count)


def main() -> None:
    """Keep Newton's CLI, example discovery and viewer, including non-Style3D solver choices."""
    original = newton.solvers.SolverStyle3D
    argv = sys.argv
    try:
        newton.solvers.SolverStyle3D = SolverStyle3DAdapter
        newton.examples.main()
    finally:
        newton.solvers.SolverStyle3D = original
        sys.argv = argv


if __name__ == "__main__":
    main()
