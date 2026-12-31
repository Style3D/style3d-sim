<div align="center">
  <h1>Style3D Sim</h1>
  <p>CUDA-accelerated implicit simulation for particles, cloth, deformable bodies, and affine rigid bodies.</p>
  <p>
    <a href="https://style3d.github.io/style3d-sim/stable/en/">English Docs</a> &middot;
    <a href="https://style3d.github.io/style3d-sim/stable/">中文文档</a> &middot;
    <a href="#demo-showcase">Demos</a> &middot;
    <a href="#build-and-install">Build</a> &middot;
    <a href="#authentication">Login</a> &middot;
    <a href="#run-examples">Run examples</a> &middot;
    <a href="#python-api">Use the API</a>
  </p>
</div>

Style3D Sim provides a Python API and a Newton Physics adapter, so a Newton
model can use the native backend for contact handling, constraints, and nonlinear solves.
The `synreal-solver` native backend is closed source and available only to authorized
internal developers. This public repository contains the Python adapter, examples,
documentation, and integration code; it does not contain the native backend source.
The Python library and type stubs are open source under the [Apache License 2.0](LICENSE).
See [License](#license) for the separate terms covering native binaries and third-party components.

The documentation opens on the latest stable release. For code on `main`, use the
[development documentation](https://style3d.github.io/style3d-sim/latest/en/) or
[开发版文档](https://style3d.github.io/style3d-sim/latest/).
Each minor version in the selector follows its newest published patch.

## Demo Showcase

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="docs/images/g1_jelly_drop_demo.gif" alt="G1 humanoid interacting with deformable jelly blocks" width="100%" />
      <p><strong>G1 Jelly Drop</strong><br />Humanoid interaction with deformable FEM blocks.</p>
      <p><a href="demos/g1_jelly_drop/demo_g1_jelly_drop.py">View demo code</a></p>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="docs/images/piper_scene_demo.gif" alt="Piper robot arm transporting a deformable bag of apples" width="100%" />
      <p><strong>Piper Bag Transport</strong><br />Robotic manipulation of a deformable bag.</p>
      <p><a href="demos/piper_bag_transport/demo_piper_bag_transport.py">View demo code</a></p>
    </td>
  </tr>
</table>

## Features

- CUDA-native implicit integration and block-PCG linear solves.
- Particle, tetrahedral, cloth, and affine rigid-body support.
- Contact, friction, joint, spring, and drive constraints.
- Newton Physics solver integration through `NewtonSolver`.
- Optional prebuilt extensions from the public `style3d-sim-bin` repository.
- Python and CMake build workflows.

## Requirements

- Windows or Linux with CPython 3.11 or 3.12.
- An NVIDIA GPU, driver and CUDA 12 runtime compatible with the installed Warp and Newton packages.
- Git and [uv](https://docs.astral.sh/uv/). Enable Git LFS to download the public binaries.

Native development also requires CMake 3.20 or newer on your PATH, the CUDA Toolkit and a compatible C++20 compiler.
Use Visual Studio with MSVC on Windows.

## Build and install

```bash
git clone https://github.com/Style3D/style3d-sim.git
cd style3d-sim
```

Choose the workflow for your checkout **before the first sync**.

### Public checkout

```bash
uv sync --extra examples
```

On a fresh clone, this initializes only the public `style3d-sim-bin` submodule and installs the matching extension
and license in the virtual environment. See the [installation guide](docs/getting-started/installation.en.md)
for updating the binary after a pull.

### Native development (internal developers only)

Skip the first command if you already have the private source and its dependencies.

```bash
git submodule update --init --recursive synreal-solver
uv sync --extra examples
uv run cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
```

When `synreal-solver/CMakeLists.txt` exists, sync leaves the native extension to the developer.
Build and install it once before the first import and again after C++ or CUDA changes.

```bash
cmake --build build/native --config Release --target install
```

The install target writes `_core` to `src/style3d_sim/`. Restart any Python process that loaded the previous version.

### Verify the installation

```bash
uv run python -c "import style3d_sim._core as core; print(core.__file__)"
```

The extension should load from `site-packages/style3d_sim/` in a public checkout or `src/style3d_sim/` in a native checkout.
Both workflows load the Python files from `src/style3d_sim/`.

### Build a wheel

Regular wheels use the public binaries even in a native checkout.

```bash
git submodule update --init -- style3d-sim-bin
uv build --wheel
```

An explicit source build uses `uv build --wheel -C cmake.define.SYNREAL_SOLVER_USE_PREBUILT=OFF`.
Public source distributions include the prebuilt binaries and exclude private native source.

## Authentication

Style3D Sim authentication is required before using authenticated native solver
features. `NewtonSolver` checks the current session when it is created. If the
session is not authenticated, it reads credentials from the environment or
prompts in the terminal.

### Environment variables

Set the credentials in the terminal that will run the example.

PowerShell:

```powershell
$env:STYLE3D_SIM_ACCOUNT = "your-account"
$env:STYLE3D_SIM_PASSWORD = "your-password"
```

Bash or Zsh:

```bash
export STYLE3D_SIM_ACCOUNT="your-account"
export STYLE3D_SIM_PASSWORD="your-password"
```

The variables are process-local; set them again in a new terminal session.

### Interactive login

If either credential is missing, `NewtonSolver` asks for the account and reads the password without echoing it:

```text
Style3D Sim account: your-account
Password:
```

For applications that need to authenticate explicitly, use the public API:

```python
import getpass
import style3d_sim as s3d

account = input("Style3D Sim account: ").strip()
password = getpass.getpass("Password: ")
if not s3d.login(account, password, False):
    raise RuntimeError("Style3D Sim login failed")

# Stop the remote session before clearing local authentication state.
if not s3d.deactive():
    raise RuntimeError("Style3D Sim deactivation failed")
s3d.logout()
```

Avoid committing credentials to source files or shell scripts. Prefer a temporary
terminal environment or an external secret manager.

## Run examples

All commands below run inside the managed environment created by `uv`.

### Example assets

`s3d.get_asset("joints/ball/ball.urdf")` returns a path in the Style3D Sim asset repository.
The first call clones `https://github.com/Style3D/style3d-sim-assets.git` into
`~/.cache/style3d_sim/assets`; later calls reuse it. If a requested file is missing,
`get_asset()` attempts one fast-forward update before reporting a missing asset.
Git and network access are required. The repository root should contain the
asset groups directly, such as `joints/` and `piper/`.

For a local checkout, set `STYLE3D_SIM_ASSETS_DIR` to its root. For example, in PowerShell:

```powershell
$env:STYLE3D_SIM_ASSETS_DIR = "D:\path\to\style3d-sim-assets"
```

`s3d.get_assets()` returns the asset root. Neither function is called when the
Python package is imported.

### Basic Newton scene

The basic-shapes example demonstrates the Newton adapter with SynReal:

```bash
uv run python examples/example_basic_shapes.py --solver synreal
```

### Newton 1.7.0 cloth examples

Run the installed Newton examples on CUDA with `style3d_sim.NewtonSolver` handling the cloth.
Newton still builds the scene, drives the H1 robot and runs the viewer.

```bash
uv run -m style3d_sim.examples cloth_hanging --solver style3d
uv run -m style3d_sim.examples cloth_style3d
uv run -m style3d_sim.examples cloth_h1
```

Replace `style3d_sim.examples` with `newton.examples` to run the original solver with the same arguments.
The launcher only replaces `SolverStyle3D` during the run. Omitting `--solver style3d` on `cloth_hanging` keeps its VBD default.

### Particle and material examples

```bash
uv run python examples/example_fluid.py
uv run python examples/example_snow.py
uv run python examples/example_granular_beaf.py
```

The fluid example supports a headless regression run:

```bash
uv run python examples/example_fluid.py --viewer null --num-frames 180 --test
```

### Joint and rigid-body example

The basic joints scene demonstrates revolute, prismatic, and ball joints.

```bash
uv run python examples/example_basic_joints.py --solver synreal
```

Set the environment credentials to run the motion checks without a viewer.

```bash
uv run python examples/example_basic_joints.py --solver synreal --viewer null --num-frames 300 --test
```

### Locomotion examples

Install the optional dependencies first:

```bash
uv sync --extra locomotion
uv run --extra locomotion python -m examples.locomotion.validate --robot all
```

Training commands validate by default. Add `--run` to start training:

```bash
uv run --extra locomotion python -m examples.locomotion.train \
  --robot go2 --num-envs 2048 --run
```

## Python API

The Newton adapter uses a Newton model and state while the native SynReal solver owns the numerical solve:

```python
import newton
import style3d_sim as s3d

builder = s3d.ModelBuilder(up_axis=newton.Axis.Z)
builder.add_ground_plane()
builder.add_particle(
    pos=(0.0, 0.0, 1.0),
    vel=(0.0, 0.0, 0.0),
    mass=1.0,
    radius=0.05,
)

model = builder.finalize(device="cuda:0")
solver = s3d.NewtonSolver(model)
```

For lower-level native use, the package also exports `Model`, `State`, `Config`,
`Solver`, and `login`. See the type stubs in `src/style3d_sim/_core.pyi` for
the complete public native API.

## Tests and checks

The G1 locomotion tests import MuJoCo and PyTorch during collection. Enable both extras when running the full suite.
Many tests also require a CUDA-capable device.

```bash
uv run --extra examples --extra locomotion pytest -q
```

To check test discovery and imports without running the simulations, use the same extras.

```bash
uv run --extra examples --extra locomotion pytest --collect-only -q
```

Run the formatter and linter check with:

```bash
uv run ruff check src tests examples
```

## Documentation and releases

The documentation builds without the native solver or its submodules. To check a working copy and preview both languages, run

```bash
uv run --locked --only-group docs python scripts/check_docs.py
uv run --locked --only-group docs mkdocs serve
```

For a release, prepare the version change in `pyproject.toml` and update `uv.lock` in the release commit.

1. Push just the new `vX.Y.Z` tag at that commit. [Prepare release](.github/workflows/release.yml) builds the tag's
   bilingual site and attaches `docs.zip` to a draft GitHub Release.
2. Review the draft, attach the release binaries and publish it. Verify that the assets are publicly downloadable.
3. Push the release commit to `main`. [Documentation](.github/workflows/docs.yml) builds `latest` and assembles Pages
   from the published archives. If `main` already contains the commit or you released a patch on an older branch,
   run **Documentation** manually on `main`.

Pull requests validate the development site. Pushes to `main` deploy only when documentation, API sources, build dependencies
or the documentation workflow change. Drafts and prereleases stay out of the version selector. Both the site root and
`stable/` follow the highest published version, even after a patch to an older series.

Pages verifies each selected release's `docs.zip` against its SHA-256 digest on GitHub, including cached copies.
If an archive or its digest is missing, deployment stops and the previous site stays online.

To reproduce an archive created by this workflow, check out its tag and run
`uv run --locked --only-group docs python scripts/build_docs.py --release vX.Y.Z` with the actual tag name.
The resulting `build/docs.zip` contains one site with `index.html` at the archive root. Pages serves it under `X.Y/`.

## License

The Python source files (`.py`) and public type stubs (`.pyi`) under `src/style3d_sim/`
are licensed under the [Apache License 2.0](LICENSE). Preserve the applicable copyright,
license, and attribution notices when redistributing these files or modified versions.

The native `synreal-solver` implementation is closed source, and its source is available
only to authorized internal developers. The Apache-2.0 license for the Python API and
type stubs does not grant access to or license the native implementation.

Prebuilt native extensions (`.pyd` and `.so`), including copies installed alongside the
Python package, are governed by the
[Style3D Sim Binary License Agreement](style3d-sim-bin/LICENSE).
Their use requires an applicable account entitlement or written agreement;
redistribution requires prior written permission from the licensor.

Third-party code, dependencies, and assets retain their respective licenses and notices.
