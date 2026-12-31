# Changelog

## Unrelease

### Added

- Added a bilingual documentation selector with one entry per minor version and a development site for `main`.
  Release drafts include a `docs.zip` archive for GitHub Pages.
- Added `python -m style3d_sim.examples` to run Newton 1.7 cloth examples with `style3d_sim.NewtonSolver`.
  See the [cloth example commands](README.md#newton-170-cloth-examples) for `cloth_hanging`, `cloth_style3d` and `cloth_h1`.
- Added per-body gravity scaling, per-contact material overrides, surface velocities and shape friction modes.
- Added optional Style3D cloth warm starts, per-substep velocity retention and smoothed soft contact friction.
- Added cable simulation to `NEWTON` and `PD_NEWTON` with stretch, shear, bending, twist, and Dahl hysteresis.
  The [cable examples](examples/cable/) cover buckling, coiling, branching, and robotic manipulation.
- Added cable bending and torsional plasticity through `NewtonSolver.configure_cable_plasticity()` and
  `Solver.set_cable_plasticity()`. The Newton adapter manages material buffers and per-world plastic history.
  Without the `CablePlasticity` permission, the solver warns and uses elastic cables.
- Added joint limits that act independently of motor effort limits.
- Enabled selective resets with `solver.reset(state, world_mask=...)` and selective body synchronization with
  `solver.sync_affine_body_state(state, body_mask=...)`.
- Exposed body accelerations (`body_qdd`) and contact forces and torques (`contact_f`) through Newton observables.
- Added support for gravity vectors, moving kinematic surfaces, and zero-mass cable endpoints in `ModelBuilder`.
- Added `InertiaMode.VBD_SEMI_IMPLICIT` and an affine-body block preconditioner that can include hard contact terms.
- Enabled full-surface soft contacts and updates to body mass and inertia in coupled Newton simulations.
- Added [Piper Package Transport](demos/piper_package_transport/).
- Exposed `deactive()` to release the remote session and `logout()` to clear local authentication state.

### Changed

- Updated the prebuilt extensions for Python 3.11 and 3.12 on Windows and Linux to match `synreal-solver` at `fe895bc`.
- Authenticated builds now require the SynReal Sim `Basic` permission and a verified online session to run solver steps.
- Matched Newton's rigid penalty contact material mixing and added an option for closing-only damping.
- Raised the minimum Newton version from 1.5.0 to 1.7.0. The `examples` extra no longer lists PyTorch as a direct dependency.
- Made revolute and prismatic drives fully implicit and clamped position targets to joint limits.
- Updated hinge alignment to use transverse inertia and balanced slider stops to avoid spurious rotation under centered loads.
- Simplified CMake installation, linked the CUDA runtime statically, and restored the default uv cache location.
- Updated the native solver submodule URL. Existing source checkouts can run `git submodule sync -- synreal-solver`.

### Removed

- Removed obsolete joint, cloth, and robot examples, the standalone spin and Dzhanibekov demos, and the benchmark scripts.
  See the [remaining examples](README.md#run-examples) for current commands.

### Performance

- Reduced PCG matrix storage by sharing symmetric off-diagonal blocks in a warp-sliced ELL layout.
- Reused surface contact tangents across PCG iterations and expanded the cache for rolling and torsional friction.
  When contacts exceed the angular friction cache, only the excess rows are recomputed.
- Tuned CUDA block sizes for self-collision and tetrahedral tangent products.

### Fixed

- Reduced excessive braking on stiff sliding contacts by correcting for changes in the normal load per world.
- Prevented simulations from affecting each other's PCG updates by computing coefficients independently for each world.
- Reduced artificial damping in pendulum motion and limited soft contact damping to the compressed part of an impact step.
- Fixed Linux builds on Ubuntu 24.04 and compilation errors with CUDA 12.5 and later.
- Fixed sessions remaining active after normal program exit.

## Release

### [2.0.0](https://github.com/Style3D/style3d-sim/tree/v2.0.0) - 2026-10-20

- Introduced the `style3d_sim` Python API with `ModelBuilder` and `NewtonSolver` for Newton Physics.
- Implemented CUDA implicit integration with `NEWTON` and `PD_NEWTON` nonlinear solvers and a block-PCG linear solver.
- Supported particles, Style3D cloth, tetrahedral soft bodies, affine rigid bodies, fluids, and bonded granular materials.
- Added contact, friction, self-collision, springs, joint drives, and motor effort feedback.
- Included Go2 and G1 locomotion training, [G1 Jelly Drop](demos/g1_jelly_drop/), and
  [Piper Bag Transport](demos/piper_bag_transport/).
- Packaged prebuilt extensions for Python 3.11 and 3.12 on Windows and Linux.
- Added automatic login during `NewtonSolver` initialization and on-demand downloads of example assets.
- Published [English](docs/index.en.md) and [Chinese](docs/index.md) guides for installation, simulation, and the Python API.
