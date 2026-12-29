# Installation and Build

Run the commands from the repository root after cloning. Public users can go straight to
`uv sync --extra examples`. Developers with the private `synreal-solver` source install the extension manually.

## 1. Prepare the Tools

| Tool | Purpose | Requirement |
| --- | --- | --- |
| Git | Fetch the repository and submodules | Enable Git LFS for the binaries in `style3d-sim-bin` |
| Python | Run the Python API | CPython 3.11 or 3.12. `.python-version` currently selects 3.12 |
| uv | Manage `.venv` and dependencies | [Install uv](https://docs.astral.sh/uv/getting-started/installation/) |
| NVIDIA driver | Run CUDA | Compatible with the GPU and CUDA versions used by Warp and the extension |
| CUDA runtime | Run prebuilt extensions | CUDA 12 |
| CMake | Build and install the native extension manually | 3.20+ on PATH for native development |
| CUDA Toolkit | Internal source development only | Use a compatible host compiler |
| C++ compiler | Internal source development only | C++20 |

```bash
git --version
uv --version
nvidia-smi
```

For native development, also check `cmake --version` and `nvcc --version`. The CUDA version reported by
`nvidia-smi` is the maximum supported by the driver. Use Visual Studio **Developer PowerShell** on Windows
or a CUDA-supported GCC or Clang toolchain on Linux.

## 2. Clone the Repository

```bash
git clone https://github.com/Style3D/style3d-sim.git
cd style3d-sim
```

## 3. Install the Python Package

Choose **one** of the following workflows before the first sync. Both use the Python files in `src/style3d_sim/`.
Run commands with `uv run` to select the project environment. Omit `--extra examples` for the base API only.
See [Demos](../guides/demos.en.md) for training dependencies.

### Public checkout

```bash
uv sync --extra examples
```

On a fresh clone, sync initializes only the public `style3d-sim-bin` submodule. It installs the matching extension
and license in the virtual environment. For example, CPython 3.12 on Windows x64 uses `_core.cp312-win_amd64.pyd`.
If you work offline, initialize the binary submodule before disconnecting.

When a pull changes the pinned binary revision, update the submodule and sync again.
uv tracks `style3d-sim-bin/git_commit.txt` so it can refresh the extension even if the Python package version stays the same.

```bash
git submodule update --init -- style3d-sim-bin
uv sync --extra examples
```

### Native checkout (internal developers only)

Initialize the private source and its dependencies before syncing. Skip the first command if they are already present.

```bash
git submodule update --init --recursive synreal-solver
uv sync --extra examples
uv run cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
```

The default development environment includes pybind11. Running CMake through uv selects the project interpreter.
Use a fresh build directory if your existing CMake cache points to another Python version or toolchain.

If `synreal-solver/CMakeLists.txt` exists, sync skips both the prebuilt extension and the native build.
Run the following command before the first import and after each C++ or CUDA change.

```bash
cmake --build build/native --config Release --target install
```

To run the same steps separately, use the following commands.

```bash
cmake --build build/native --config Release --target _core
cmake --install build/native --config Release
```

A fresh source build at the repository root defaults to the `src` install prefix.
The extension goes into `src/style3d_sim/`. To override an older cached prefix, add `--prefix src`
to the install command. Until a matching extension exists there, importing `style3d_sim` will fail.
Restart any process that has already imported `_core` to load the new build.

## 4. Verify the Installation

```bash
uv run python -c "import style3d_sim as s3d; print(s3d.__file__)"
uv run python -c "import style3d_sim._core as core; print(core.__file__)"
uv run python -c "import warp as wp; wp.init(); print(wp.is_cuda_available())"
```

| Checkout | Python package | Native extension |
| --- | --- | --- |
| Public | `src/style3d_sim/` | `site-packages/style3d_sim/` |
| Native | `src/style3d_sim/` | `src/style3d_sim/` |

The CUDA check should print `True`. Continue with [Authentication](authentication.en.md).

## 5. Build a Wheel

Regular wheels use the public binary by default, including in an internal checkout.

```bash
git submodule update --init -- style3d-sim-bin
uv build --wheel
```

The wheel in `dist/` contains Python files, type stubs, the matching native extension and the binary license.
For an explicit internal source build, run `uv build --wheel -C cmake.define.SYNREAL_SOLVER_USE_PREBUILT=OFF`.
`uv build` also creates a public source distribution containing the prebuilt binaries and excluding private native source.
