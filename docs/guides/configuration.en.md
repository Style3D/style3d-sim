# Configuration and Performance

Modify `solver.config` to affect subsequent direct `step()` calls.
Begin with an example resembling your task; change stiffness, timestep, and scene size one at a time.

## Common Settings

```python
import style3d_sim as s3d

solver.config.nonlinear_solver = s3d.NonlinearSolver.NEWTON
solver.config.nonlinear_iterations = 4
solver.config.linear_iterations = 50
solver.config.enable_collision_hessian_non_diagonal = True
```

This fragment uses an initialized solver. It is a debugging starting point;
each scene still needs stability and performance checks.

| Property | Purpose | Tuning considerations |
| --- | --- | --- |
| `nonlinear_solver` | `NEWTON` or `PD_NEWTON` | Algorithm choice changes more than iteration counts |
| `nonlinear_iterations` | Nonlinear budget per step | Stiff materials and complex contacts may require more |
| `linear_iterations` | PCG budget per nonlinear iteration | Too few can limit outer-iteration progress |
| `enable_collision_hessian_non_diagonal` | Coupled contact tangents | Changes cost; some contacts always retain coupling |
| `enable_self_collision` | Deformable self-collision | Shape and dedicated granular contacts remain enabled |
| `self_collision_radius` | Deformable collision thickness | Consider model scale and particle radius |
| `constraint_alpha` | Shared penalty for affine rigidity, generated joints, and hard distances | 0 disables all three |
| `wind_velocity` | World-coordinate wind, m/s | Use a three-component tuple |
| `air_density` | Air density, kg/m³ | 0 disables aerodynamic drag |
| `fluid_relaxation` | Fluid Newton step scaling | Range `(0, 1]` |
| `fluid_max_step_ratio` | Increment bound relative to kernel radius | 0 disables the limit |

See [Native Config](../reference/native.en.md#config) for all current binding properties.
An older binary may expose fewer properties than the current source.

## Matching Newton's SolverStyle3D

With a native build that exposes these settings, `python -m style3d_sim.examples` applies them to Newton 1.7
Style3D cloth examples. To use the same settings with `NewtonSolver`, set them before CUDA graph capture.

```python
solver.config.nonlinear_solver = s3d.NonlinearSolver.PD_NEWTON
solver.config.warm_start_particles = True
solver.config.particle_velocity_retention = 0.998
solver.config.soft_contact_friction_epsilon = 0.01
```

Warm starting linearizes at the input positions and seeds PCG with `dt * velocity`. Each substep retains 99.8%
of the non-affine particle velocity. Direct solver instances default to no warm start and full velocity retention.
A positive soft contact smoothing speed (m/s) selects the Style3D law. It uses the particle material directly,
damps only compression and uses elastic normal force for the friction limit. The default of zero keeps mixed
materials and the critical damping cap.

Rigid penalty contacts average stiffness, damping and tangential gain and use the geometric mean of friction
coefficients. Each row can override stiffness and damping and scale friction. Relative surface velocity only
affects tangential slip. Set `rigid_contact_damp_separation = False` to match Newton's closing-only damping.

With contact coupling enabled and `rigid_contact_friction_epsilon = 0`, the solver corrects sliding friction
for changes in normal load. Each world accepts or rejects its own update. `rigid_contact_friction_iterations`
defaults to 8 and is capped by `linear_iterations`. Set it to 0 to avoid extra computation and kernel launches.
Hard contacts skip this correction.
If a sliding stack loses speed too quickly, try `affine_body_block_preconditioner = True` to treat each
body's translation and rotation together. If needed, increase the correction budget up to `linear_iterations`.

## Rigid Body and Joint Modes

| Type | Options |
| --- | --- |
| `AffineBodyRigidityModel` | `CO_ROTATED`, `ABD_ORTHOGONALITY`, `SIX_SPRINGS`, `SO3_AUGMENTED_LAGRANGIAN` |
| `JointConstraintMode` | `PENALTY`, `AUGMENTED_LAGRANGIAN` |
| `InertiaMode` | `EXPLICIT_EULER`, `IMPLICIT_EULER`, `LIE_GROUP_MIDPOINT`, `MIDPOINT_CAYLEY`, `NONE` |

`InertiaMode.NONE` selects the free-particle inertia path; rigid bodies still simulate.
AL primal iteration parameters control iterations with fixed multipliers rather than increasing every nonlinear iteration.
Reuse a basic-shapes or joint example configuration, then compare settings individually.

Prismatic and revolute motors use fully implicit integration. The solver evaluates position and
velocity feedback at each nonlinear iterate and retains positive curvature at nonzero effort
limits to prevent high-gain motors from oscillating between opposite limits. Position targets
are clamped to the joint limits. Angular targets use the continuous joint angle. Actuator
saturation leaves external `control.joint_f` and passive damping unchanged.
Joint drive feedback reports the instantaneous effort at the start of the substep.

Revolute joints and equivalent single-axis D6 joints use separate constraints for anchor
coincidence and axis alignment. The anchor uses the effective point mass. For a unit axis
`a` in each body's local frame, the mean transverse inertia about the center of mass is
`I_perp = (trace(I) - aᵀ I a) / 2`. The alignment weight is `1 / sum(1 / I_perp)` over
movable bodies, multiplied by `constraint_alpha / dt²`. This leaves twist free and keeps
tilt stiffness independent of `joint_attachment_distance` and anchor offsets.

For impact tests, measure both anchor separation and the angle between the world-space axes.
The G1 example requires a gap below 1 mm and a tilt below 0.5° at all three waist joints on
every frame. Its SynReal configuration uses `constraint_alpha = 2000`, four substeps per frame,
seven nonlinear iterations per substep and up to 20 linear iterations per nonlinear iteration.
Updating the joint multipliers after every nonlinear iteration helps the light waist links
withstand the landing impulse.

Prismatic joints place two parallel guides symmetrically about the sliding axis. Each guide
extends half the marker spacing past each travel limit so that the leading markers reach
the stops at the specified joint positions. This balances the impulse for a centered load.

For a hinge attached directly to the world, the midpoint Cayley predictor rotates the
center-of-mass velocity increment around the fixed axis when augmented Lagrangian
joint constraints are active. This reduces artificial damping in sustained swings.
Run `python examples/example_physical_pendulum.py --viewer null --test` to check the swing
against a numerical reference over 50 seconds.

On first contact, soft normal damping covers only the compressed part of the step.
Self-contact repulsion includes normal support from nearby shapes and excludes sliding friction.
Edge-face intersection recovery uses the contact-free stiffness and accounts for separation
already achieved during the substep. Check peak penetration throughout a drop or grasp,
since a cloth layer can return above the surface before the final frame.

Measure driven chains with `python -m benchmarks.benchmark_joint_solver --worlds 1 128`.
The benchmark reports median CUDA Graph substep time, anchor gap in meters and axis tilt
in degrees. Both errors are measured at their peak over 20 warmup substeps and at the
final step. State readback is outside the timed region.

## Stability Checklist

1. Check units, masses, inertia, active flags, mesh quality, and initial penetration.
2. Reduce to a single object, use a fixed timestep, and disable graphs.
3. Increase substeps to reduce each step's `dt`.
4. Confirm contacts are updated and passed to the solver each step.
5. Increase reasonable nonlinear/linear budgets, then adjust stiffness and damping.
6. Measure physical error alongside runtime; a visually intact scene alone is insufficient to judge accuracy.

Excessive contact damping suppresses bounce; high stiffness increases the system's condition number.
Fluid bulk modulus, kernel radius, and mass calibration also interact.

## CUDA Graph {#cuda-graph}

Verify the ordinary loop first. A graph captures CUDA work, parameters, and addresses;
Python object swaps during capture do not run again on replay.

This fragment uses an initialized pipeline, states, control, contacts, and solver:

```python
import warp as wp

dt = 1.0 / 240.0

def substep(source, target):
    source.clear_forces()
    pipeline.collide(source, contacts)
    solver.step(source, target, control, contacts, dt)

# Compile kernels and establish allocations before capture.
substep(state, following)
substep(following, state)
wp.synchronize()

with wp.ScopedCapture(device=model.device) as capture:
    substep(state, following)
    substep(following, state)

for _ in range(120):
    wp.capture_launch(capture.graph)
wp.synchronize()
```

Capturing two substeps returns the result to `state`, so replay needs no extra Python swap.
Warmup and capture may themselves advance states. Reset as needed before recording the official trajectory.

Recapture after changing configuration, `dt`, array addresses, model structure, or drive-feedback settings.
Keep all model/state/contact/feedback buffers referenced by the graph alive.
Perform `ParticleSurface.rebuild()`, `.numpy()`, dynamic allocations, and initial login outside capture.

## Measure Actual Runtime

GPU submission is asynchronous; CPU timing without GPU synchronization underestimates runtime:

```python
import time
import warp as wp

wp.synchronize()
started = time.perf_counter()
for _ in range(100):
    wp.capture_launch(capture.graph)
wp.synchronize()
print(f"100 graph replays: {time.perf_counter() - started:.3f}s")
```

Measure after warmup and track physics, collision detection, surface reconstruction, and rendering separately.
`.numpy()` synchronizes and copies to the CPU; reduce sampling frequency after debugging.
On multiple GPUs, keep model, state, stream, and contacts on the same device.
Pointers from another GPU cannot be treated as local memory.
