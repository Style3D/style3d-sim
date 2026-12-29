# 安装与构建

克隆仓库后，在仓库根目录执行本页命令。公开用户直接运行 `uv sync --extra examples` 即可。
已有 `synreal-solver` 源码的开发人员需要手动编译并安装原生扩展。

## 1. 准备工具

| 工具 | 用途 | 要求 |
| --- | --- | --- |
| Git | 下载仓库与子模块 | 下载 `style3d-sim-bin` 中的预编译扩展需要启用 Git LFS |
| Python | 执行 Python API | 支持 CPython 3.11、3.12，`.python-version` 当前选择 3.12 |
| uv | 管理 `.venv` 和依赖 | [安装说明](https://docs.astral.sh/uv/getting-started/installation/) |
| NVIDIA 驱动 | 运行 CUDA | 与 GPU、Warp 和扩展使用的 CUDA 版本兼容 |
| CUDA 运行时 | 运行预编译扩展 | CUDA 12 |
| CMake | 手动编译和安装原生扩展 | 源码开发需要将 CMake 3.20 或更高版本加入 PATH |
| CUDA Toolkit | 仅供内部源码开发 | 需要兼容的主机编译器 |
| C++ 编译器 | 仅供内部源码开发 | C++20 |

```bash
git --version
uv --version
nvidia-smi
```

源码开发还需检查 `cmake --version` 和 `nvcc --version`。`nvidia-smi` 显示的是驱动支持的 CUDA 版本上限。
Windows 建议使用 Visual Studio 的 **Developer PowerShell**，Linux 使用 CUDA 支持的 GCC 或 Clang。

## 2. 下载仓库

```bash
git clone https://github.com/Style3D/style3d-sim.git
cd style3d-sim
```

## 3. 安装 Python 包

首次同步前，根据是否有原生源码选择一种安装方式。两种方式都直接使用 `src/style3d_sim/` 下的 Python 文件。
用 `uv run` 运行命令即可使用项目环境。只使用基础 API 时可以省略 `--extra examples`，训练相关依赖见 [示例](../guides/demos.md)。

### 使用公开预编译扩展

```bash
uv sync --extra examples
```

全新克隆后，首次同步只会初始化公开的 `style3d-sim-bin` 子模块，并将匹配的扩展和许可证安装到虚拟环境。
例如，Windows x64 上的 CPython 3.12 使用 `_core.cp312-win_amd64.pyd`。如需离线工作，请提前初始化该子模块。

如果拉取更新后主仓库指定的二进制版本发生变化，先更新子模块，再同步环境。
uv 会检查 `style3d-sim-bin/git_commit.txt` 的修改时间，即使 Python 包的版本号不变，也能更新预编译扩展。

```bash
git submodule update --init -- style3d-sim-bin
uv sync --extra examples
```

### 使用原生源码（仅限内部开发人员）

获授权的开发人员请先初始化私有源码及其依赖，再同步 Python 环境。已有完整源码时可跳过第一条命令。

```bash
git submodule update --init --recursive synreal-solver
uv sync --extra examples
uv run cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
```

默认开发环境包含 pybind11。通过 `uv run` 配置 CMake 可选用项目的 Python 解释器。
若已有构建目录缓存了其他 Python 版本或编译工具链，请使用新的构建目录。

如果存在 `synreal-solver/CMakeLists.txt`，同步时会跳过预编译扩展和原生编译。
首次导入前以及每次修改 C++ 或 CUDA 后，执行这一条命令即可编译并安装。

```bash
cmake --build build/native --config Release --target install
```

也可以分开执行编译和安装。

```bash
cmake --build build/native --config Release --target _core
cmake --install build/native --config Release
```

从主仓库根目录新配置的源码构建默认使用 `src` 作为安装前缀。扩展会安装到 `src/style3d_sim/`。
若已有构建目录缓存了其他安装前缀，可在安装命令后加 `--prefix src`。
该目录中缺少匹配的扩展时，导入 `style3d_sim` 会失败。已经加载过 `_core` 的进程需要重启才能使用新版本。

## 4. 验证安装

```bash
uv run python -c "import style3d_sim as s3d; print(s3d.__file__)"
uv run python -c "import style3d_sim._core as core; print(core.__file__)"
uv run python -c "import warp as wp; wp.init(); print(wp.is_cuda_available())"
```

| 安装方式 | Python 包目录 | 原生扩展目录 |
| --- | --- | --- |
| 公开预编译扩展 | `src/style3d_sim/` | `site-packages/style3d_sim/` |
| 原生源码 | `src/style3d_sim/` | `src/style3d_sim/` |

CUDA 检查应打印 `True`。下一步是 [登录](authentication.md)。

## 5. 构建 wheel

常规 wheel 默认使用公开预编译扩展，内部源码工作区也遵循此规则。

```bash
git submodule update --init -- style3d-sim-bin
uv build --wheel
```

产物位于 `dist/`，包含 Python 文件、类型声明、匹配的原生扩展及二进制许可证。
如需从内部源码构建 wheel，显式执行 `uv build --wheel -C cmake.define.SYNREAL_SOLVER_USE_PREBUILT=OFF`。
`uv build` 还会生成公开源码分发包，其中包含预编译二进制，不包含闭源原生源码。
