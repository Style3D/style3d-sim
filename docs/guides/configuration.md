# 参数调优与性能

配置从 `solver.config` 修改，影响之后的直接 `step()`。
先选与任务相近的示例作为起点；不要一次同时增大刚度、dt 和模型规模。

## 常用配置

```python
import style3d_sim as s3d

solver.config.nonlinear_solver = s3d.NonlinearSolver.NEWTON
solver.config.nonlinear_iterations = 4
solver.config.linear_iterations = 50
solver.config.enable_collision_hessian_non_diagonal = True
```

片段使用已初始化的 solver。这是调试起点，不是所有场景都稳定或最快的预设。

| 属性 | 用途 | 调整时注意 |
| --- | --- | --- |
| `nonlinear_solver` | `NEWTON` 或 `PD_NEWTON` | 算法选择不等同于仅改变迭代数 |
| `nonlinear_iterations` | 每个 step 的非线性迭代预算 | 刚度大、接触复杂时可能需要更多 |
| `linear_iterations` | 每次非线性迭代的 PCG 预算 | 太少可能让外层迭代收效有限 |
| `enable_collision_hessian_non_diagonal` | 启用接触耦合切线 | 会改变计算与存储成本；部分接触本来就保留耦合项 |
| `enable_self_collision` | 变形体自碰撞 | 不关闭 shape 接触和专用颗粒接触 |
| `self_collision_radius` | 变形体碰撞厚度 | 结合模型尺寸与粒子半径调整 |
| `constraint_alpha` | 仿射刚性、生成关节与硬距离约束的共享无量纲惩罚 | 0 禁用这三类约束，不能当作一般加速开关 |
| `wind_velocity` | 世界坐标风速，m/s | 使用 3 分量元组 |
| `air_density` | 空气密度，kg/m³ | 0 关闭气动阻力 |
| `fluid_relaxation` | 流体 Newton 步缩放 | 范围 `(0, 1]` |
| `fluid_max_step_ratio` | 相对核半径的增量界限 | 0 禁用限制 |

完整的当前绑定属性见 [原生 Config 参考](../reference/native.md#config)。
属性表只描述已暴露接口，不承诺旧二进制实现了当前源码的所有属性。

## 对照 Newton 的 SolverStyle3D

在支持以下选项的原生版本中，`python -m style3d_sim.examples` 启动的 Newton 1.7 布料示例会自动使用这组设置。
直接使用 `NewtonSolver` 时，可以在捕获 CUDA 图之前设置同样的参数。

```python
solver.config.nonlinear_solver = s3d.NonlinearSolver.PD_NEWTON
solver.config.warm_start_particles = True
solver.config.particle_velocity_retention = 0.998
solver.config.soft_contact_friction_epsilon = 0.01
```

热启动在子步初始位置计算第一次线性化，用 `dt * velocity` 初始化 PCG。
每个子步保留 99.8% 的粒子速度，仿射刚体不受此项影响。直接创建求解器时，默认关闭热启动并保留全部速度。
正的软接触平滑速度（m/s）启用 Style3D 的接触模型。它直接使用粒子材质，只对压缩过程施加阻尼，
并以弹性法向力计算摩擦上限。默认值 0 保留混合材质和临界阻尼上限。

刚体罚函数接触按两侧刚度、阻尼和切向增益的算术平均值求解，摩擦系数取几何平均值。
接触行可覆盖刚度和阻尼、缩放摩擦系数。表面相对速度只影响切向滑动。
若要与 Newton 一样只在靠近时施加阻尼，设置 `rigid_contact_damp_separation = False`。

启用接触耦合且 `rigid_contact_friction_epsilon = 0` 时，求解器会校正滑动摩擦对法向载荷变化的响应。
每个世界独立判断是否接受校正。`rigid_contact_friction_iterations` 默认是 8，不超过 `linear_iterations`。
校正需要额外的计算和内核调度，设为 0 可关闭。硬接触不使用此项校正。
堆叠刚体滑动时，如果质心速度衰减过快，可先试 `affine_body_block_preconditioner = True`。
它会联合处理每个刚体的平移和转动。若误差仍大，再增加校正次数，最多可设为 `linear_iterations`。

## 刚体与关节约束模式

| 类型 | 可选项 |
| --- | --- |
| `AffineBodyRigidityModel` | `CO_ROTATED`、`ABD_ORTHOGONALITY`、`SIX_SPRINGS`、`SO3_AUGMENTED_LAGRANGIAN` |
| `JointConstraintMode` | `PENALTY`、`AUGMENTED_LAGRANGIAN` |
| `InertiaMode` | `EXPLICIT_EULER`、`IMPLICIT_EULER`、`LIE_GROUP_MIDPOINT`、`MIDPOINT_CAYLEY`、`NONE` |

`InertiaMode.NONE` 选择自由粒子惯性路径，不是停止模拟刚体。
使用 AL 时的 primal iteration 参数描述固定乘子下的迭代预算，不等同于增加所有非线性迭代。
先复用 `example_basic_shapes.py` 或关节示例的配置，再进行逐项对照实验。

移动关节和转动关节的驱动采用全隐式积分。求解器在每次非线性迭代中重新计算位置和速度反馈，
并在驱动力达到非零上限时保留正曲率，避免高增益电机在正负限幅之间振荡。
位置目标限制在关节范围内，转动关节使用连续角度。外部广义力 `control.joint_f` 和被动阻尼独立于驱动力限幅。
关节驱动反馈记录子步开始时的瞬时力或力矩。

转动关节和等价的单转轴 D6 关节分别约束锚点重合与转轴对齐。锚点使用该处的有效质量。
设 `a` 为刚体局部坐标系下的单位转轴，`I` 为质心处的惯量张量，平均横向转动惯量为
`I_perp = (trace(I) - aᵀ I a) / 2`。转轴对齐刚度为 `constraint_alpha / dt²` 乘以
`1 / sum(1 / I_perp)`，只对能够转动的刚体求和。这样关节仍能绕轴自由旋转，
抗倾斜刚度也不受 `joint_attachment_distance` 或锚点偏移影响。

冲击测试应同时检查锚点间距和两侧转轴在世界坐标系中的夹角。G1 示例逐帧检查三个腰部关节，
要求间距小于 1 毫米，夹角小于 0.5°。示例的 SynReal 配置使用 `constraint_alpha = 2000`，
每帧 4 个子步，每个子步 7 次非线性迭代，每次最多 20 次线性迭代。
每次非线性迭代后更新关节乘子，帮助轻量腰部连杆承受落地冲击。

移动关节的两条平行导轨相对滑动轴对称布置。导轨两端各延长半个标记间距，
让前端标记恰好在指定的行程限位处碰到端点，使沿轴线作用的冲量保持平衡。

直接固定在世界坐标系的铰链启用增广拉格朗日关节约束时，中点 Cayley 预测会将质心速度和外力增量
绕固定轴旋转，减少持续摆动时的数值耗散。
运行 `python examples/example_physical_pendulum.py --viewer null --test` 可对照数值参考解检查 50 秒内的摆角误差。

软接触首次发生时，法向阻尼只计入子步内发生压缩的部分。
布料自碰撞的排斥刚度计入外部形状的法向支撑，排除切向摩擦。
边与三角面相交时，恢复力使用接触前的基础刚度，扣除本子步内已经分开的距离。
落地和抓取时应逐帧检查最大穿透量，布料可能在结束前重新回到表面上方。

运行 `python -m benchmarks.benchmark_joint_solver --worlds 1 128` 可测量驱动链。
基准输出 CUDA Graph 子步时间中位数、关节锚点间距（米）和转轴夹角（度）。
两项误差都报告 20 个预热子步的峰值和末步值。计时不含状态读回。

## 稳定性排查顺序

1. 检查单位、质量、惯量、active 标志、网格与初始穿透。
2. 缩小场景到单个对象，使用固定步长且关闭 graph。
3. 增加 substeps，减少每个 step 的 dt。
4. 检查碰撞是否每步生成、是否传入正确 contacts。
5. 增加合理的 nonlinear/linear 迭代预算，再调整刚度与阻尼。
6. 同时观察物理误差和耗时；性能收益不能仅靠“画面没爆炸”判断。

接触阻尼过大会过度衰减反弹；过大刚度会提高系统条件数。
可压缩流体的 bulk modulus、核半径与质量标定也相互影响。

## CUDA Graph {#cuda-graph}

先确认普通循环结果正确。Graph 捕获的是 CUDA 工作及对应参数和地址，不能把 Python 状态交换理解为回放时也会执行。

以下片段使用已初始化的 pipeline、state、following、control、contacts 与 solver：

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

捕获两次子步后，最后结果仍回到 `state`；回放时不需要做一次额外的 Python 对象交换。
预热和捕获本身也可能推进状态，开始记录正式轨迹前要按应用要求重置，不能把它们当作零时长检查。

修改 config、dt、数组地址、模型结构或启用/禁用驱动反馈后应重建 graph。
保持 graph 引用的 model/state/contacts/feedback 缓冲区存活。
`ParticleSurface.rebuild()`、`.numpy()`、动态数组分配和首次登录等操作放在捕获外。

## 测量真实耗时

GPU 提交异步执行，用普通 CPU 计时但不等待 GPU 会低估耗时：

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

预热之后再测，分别统计物理、碰撞、表面重建和渲染。
每步 `.numpy()` 会同步并拷贝到 CPU，调试完成后降低采样频率。
多 GPU 场景保证模型、状态、stream 和 contacts 在一致设备上，不能把另一 GPU 的指针当成同一内存。
