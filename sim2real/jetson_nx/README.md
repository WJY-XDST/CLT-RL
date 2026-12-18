# Jetson NX 上位机工程

现役平地策略参见 [Fudan 部署说明](DEPLOY_NX.md) 和 [下位机配置](../h750/series_balance_rtos/control/FUDAN_VXYZ.md)。下位机每 10 ms 发送 kind 10 的 25 维观测，NX 返回 kind 8 的六路动作，STM32 本地执行 PD。下文的旧版力矩包、27 维协议和 UART4 记录仅供历史核对。

本机导出时，先用 `python -m wheelleg_deploy prepare-fudan --checkpoint "$checkpoint" --output "$bundle"` 生成独立目录，再用 `python tools/build_nx_package.py --bundle "$bundle" --output "$archive"` 打包。请显式选择本次导出的目录，工作站的 `bundles/selected_nx_policy` 仍指向历史 8330。打包不会切换实机策略。

当前接入为 **UART8：PE1 TX、PE0 RX，2 Mbps、8N1**。对应下位机工程是 `../h750/series_balance_rtos/`，
NX默认以只读方式接收原生物理量、腿部几何和正式观测物理量；不需要握手，不发送电机动作。

2026-11-18更新：正式反馈kind6解析支持18维统一SI物理量，以及明确的 `vy=0` 部署约定。
vx沿用原速度估计器的 `Real_real_xdot`，只在运行模式中有有效更新时使用；vy固定零不再要求横向估计器。
原生遥测kind3仍保留原始单位和坐标、vy测量有效位仍为0，避免把部署约定冒充传感器测量。
左右腿长、腿长速度、摆角和摆角速度通过kind4在100Hz发送，主反馈kind6为500Hz。

只读核对入口：

```bash
~/clt_rl/run_nx.sh observe-physical \
  --port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5C7B018519-if00 \
  --duration 10
```

该命令同时显示原生物理量、左右腿部状态、正式观测状态及有效位，不加载Actor、不发送HELLO/STOP/动作/力矩。
固定姿态参考保留原生roll=2.723619°、pitch=3.393508°，yaw保留INS复位参考。正式帧内的姿态校准由下位机完成，NX不再重复减零偏。

当前 8330 策略（`model_8329.pt`）通过 `run-actor` 接收下位机的 27 维观测。有推理许可时，NX 计算 6 维 Actor 输出。动作响应只携带这 6 个值和来源帧标识。下位机决定是否采用动作、怎样计算目标并执行腿部位置 PD 和轮速控制。

下位机从 ET08 生成前进速度、偏航角速度和机身高度命令，并在组装观测时执行前进加速度限制。CH3 控制前后速度，CH2 控制偏航角速度。CH0 ≥1500 或 ≤600 时，机身目标高度以 0.03 m/s 连续升降；中间区域保持上一目标。每次获得本地执行许可时从 0.24 m 起步，可在 0.24～0.36 m 内调节。左右腿的测量长度见 kind4，原始命令见 kind6。

当前采用界内直接起立。下位机以遥控 `isOnline`、SB=2 到 SB=3 的切换、关节角、姿态和反馈决定推理及执行许可。下位机在遥控失效或输出失去许可时请求零力矩。四个关节和双轮分别在驱动换算时限幅。NX 默认只读。启用动作回传还需策略实机批准，当前 8330 的 `hardware_approved` 为 false。

以下旧版模型说明、UART4及NX计算最终力矩接口为历史记录，不能作为当前UART8接入步骤。

## 1. 工程入口

| 路径 | 用途 |
| --- | --- |
| [run_nx.sh](run_nx.sh) | NX 启动入口，先设置 BLAS 单线程再导入 NumPy |
| [requirements-nx.txt](requirements-nx.txt) | NX 运行依赖；不需要 Isaac、PyTorch、CUDA |
| [config/nx.example.json](config/nx.example.json) | 运行配置；串口设备必须明确填写 |
| [bundles/selected_nx_policy/](bundles/selected_nx_policy/) | 冻结 FP32 Actor、配置、观测格式和数值校验样本 |
| [wheelleg_deploy/serial_interface.py](wheelleg_deploy/serial_interface.py) | 打开串口、接收观测、发送力矩、停止和关闭 |
| [wheelleg_deploy/nx_runtime.py](wheelleg_deploy/nx_runtime.py) | 默认 200 Hz 控制循环和 100 Hz Actor 调度 |
| [wheelleg_deploy/torque_control.py](wheelleg_deploy/torque_control.py) | 直接关节位置 PD、轮速反馈与最终力矩限幅（当前无重力前馈） |
| [wheelleg_deploy/observation.py](wheelleg_deploy/observation.py) | 物理数据构造观测的参考函数，以及命令斜坡 |
| [wheelleg_deploy/wire.py](wheelleg_deploy/wire.py) | 正式二进制帧、CRC32、分包与粘包解析 |
| [PROTOCOL.md](PROTOCOL.md) | 上下位机字段、单位、顺序及接入说明 |
| [host_link.c](../h750/series_balance_rtos/Usr/Module_task/host_link.c)、[rl_pd.c](../h750/series_balance_rtos/control/rl_pd.c) | 独立下位机工程中的交互模块 |
| [tests/](tests/) | 协议、虚拟串口、回执、超时及推理检查 |
| [tools/verify_selected_bundle.py](tools/verify_selected_bundle.py) | 历史7476的735次回放核对工具；不用于当前模型 |
| [verification/](verification/) | 本次离线验证的实际结果 |

H750 完整工程位于 `../h750/series_balance_rtos/`，`Core`、`Usr`、`MDK-ARM`、`project_h7.ioc` 均在该层。目录迁移记录和历史备份位于 `../.directory_migrations/`。

## 2. NX 安装与检查

使用 NX 上的原生 Python 3.8 或更高版本，不要把工作站的 x86 Python 环境复制到 ARM 设备。

```bash
cd /你的路径/sim2real/jetson_nx
python3 -m venv .venv-nx
source .venv-nx/bin/activate
python -m pip install -r requirements-nx.txt
./run_nx.sh check-nx --bundle bundles/selected_nx_policy
./run_nx.sh mcu-config --bundle bundles/selected_nx_policy
./run_nx.sh benchmark-nx --bundle bundles/selected_nx_policy --duration 30 --output nx_timing_001.json
python -m unittest discover -s tests -p 'test_nx*.py' -v
```

`check-nx` 校验权重和配置，完成一次人工观测下的推理与力矩计算，不打开串口。`mcu-config` 打印与当前 bundle 对应的 `RLHost_Config` C 初始化内容，包括完整哈希、力矩上限、动作上限和命令范围。

默认 Python 是 `python3`，可通过 `NX_PYTHON=/完整路径/python` 指定。启动脚本默认限制 NumPy BLAS 为单线程，减少小型单样本 MLP 的调度开销。

`benchmark-nx` 不打开串口，使用人工传感器输入测量 Actor 加 PD、纯 PD、唤醒延迟的均值、P95、P99、最大值和超周期次数。结果保存设备型号及架构；在 PC 上运行会明确标记为 PC 数据，不能当作 NX 的实测性能。它只检验计算和调度预算，不检验闭环运动或真实通信。

## 3. 串口运行

选择现有 **UART4：PA0 TX、PA1 RX；2,000,000 baud、8N1、无流控**。RX DMA 为 DMA1 Stream2，TX DMA 为 DMA1 Stream3。CubeMX 的 `project_h7.ioc` 和生成的 `Core/Src/usart.c` 已同步设置波特率。

NX 的设备名由载板和接线决定，程序不会扫描设备。下例设备名需要替换成实际使用的串口：

```bash
./run_nx.sh run-nx \
  --config config/nx.example.json \
  --port /dev/ttyTHS0 \
  --duration 30 \
  --log bench_001.jsonl
```

默认请求 **shadow 模式**：NX 发送候选力矩，MCU 接口不提供可执行电机请求，用于检查数据、计算耗时、单位、顺序和回执。实际进行输出验证时，`--execute` 才会请求执行；MCU 还须由本机控制逻辑允许执行并确认标定。配置文件不接受自动执行选项。

默认使用 STM32 观测中的速度、偏航角速度和高度命令。需要固定命令时，可明确传入：

```bash
./run_nx.sh run-nx \
  --bundle bundles/selected_nx_policy \
  --port /dev/ttyTHS0 \
  --command 0 0 0.30 \
  --duration 30
```

`--command` 顺序是 `vx[m/s] yaw_rate[rad/s] height[m]`。线速度每个配对策略周期（当前100Hz）按训练加速度限制推进；接收、打印和日志不会额外推进命令。高度表示仿真机身参考点的离地高度，不是直接发送虚拟腿长。

日志拒绝覆盖既有文件。每个 Actor 周期记录输入、有效动作、目标、前馈、总力矩、源观测编号、回执状态和耗时。`--duration 0` 表示持续运行；Ctrl+C 会发送 STOP 后关闭串口。

## 4. 对外串口接口

```python
from wheelleg_deploy.serial_interface import open_robot_serial
from wheelleg_deploy.numpy_policy import NumpyPolicy
from wheelleg_deploy.torque_control import TorqueController

policy = NumpyPolicy("bundles/selected_nx_policy")
controller = TorqueController(policy)
link = open_robot_serial(
    port="/dev/ttyTHS0",
    baudrate=2_000_000,
    contract_sha256=policy.metadata["contract_sha256"],
    execute=False,
)
try:
    frame = link.receive_observation()
    if frame is not None:
        # frame.observation: 27 个已裁剪、缩放的 Actor 输入。
        # frame.actuator_state: 未裁剪 q4、dq4、轮速2。
        result = controller.step(
            frame.observation, frame.actuator_state, infer=True,
            previous_action=frame.observation[21:27],
        )
        link.send_torques(
            result["torque_nm"],
            state_sequence=frame.sequence,
            effective_action=result["effective_action"],
            command=result["command"],
        )
finally:
    link.close()
```

这是接口调用示意。直接使用这些函数时，调用者负责控制频率、新鲜度、限幅和回执；`run-nx` 已将这些环节组合成完整主循环。

`receive_observation()` 返回本次读取到的最新有效样本或 `None`。重复序号、倒序、倒退设备时钟及错误会话不会刷新样本年龄。`send_torques()` 必须关联最近接受的观测编号。`send_stop()` 是独立停止请求；六个零 action 不代表零力矩。

## 5. 控制计算与周期

动作顺序是 `[LB, LL, LW, RB, RL, RW]`；四个腿关节数组顺序是 `[LB, LL, RB, RL]`，左右轮数组顺序是 `[L, R]`。

```text
STM32: IMU + 编码器 + 机身速度估计
    → 27 维已预处理 obs + 10 维未裁剪执行器状态
NX: 100 Hz Actor
    → 四个真实关节角目标 + 两个轮速目标
NX: 默认 200 Hz
    → 腿 τ = Kp(q_ref-q) - Kd*dq
    → 轮 τ = D(ω_ref-ω)
    → 对合成后的每路力矩限幅
STM32:
    → 校验来源、序号、年龄、范围
    → 换算为电机协议输出
    → 写入实际输出路径后回执
```

| 参数 | 当前值 |
| --- | --- |
| Actor | 27 → 128 → 64 → 32 → 6，ELU，FP32 |
| Actor 周期 | 10 ms，100 Hz |
| NX 力矩计算周期 | 默认 5 ms，200 Hz |
| 训练物理子步 | 5 ms，PhysX 隐式位置 PD |
| 关节增益 | Kp = 20，Kd = 1 |
| 轮速阻尼 | 0.2，直接取配对训练配置 |
| 腿力矩上限 | 每路 35.574 N·m |
| 轮力矩上限 | 每路 4.80944 N·m |
| 轮速目标上限 | ±45 rad/s |
| 速度、yaw rate 范围 | ±2.0 m/s、±1.0 rad/s |
| 高度命令范围 | 0.23～0.37 m |
| 名义整车质量 | 14.2 kg |
| 名义单腿重力前馈基值 | 关闭，0 N·m |
| 反馈及回执超时 | 默认 30 ms，异常锁存 |

观测经过裁剪，不能直接作为全部 PD 原始反馈，所以 STATUS 额外发送未裁剪的 `q4/dq4/ω2`。NX 核对它们与 obs 对应字段的顺序、单位及缩放。

当前配对配置关闭重力前馈，NX不会调用重力补偿。下位机收到最终N·m，不再叠加PD、VMC、重力或旧LQR的0.3经验倍率。

**NX 显式 PD 与训练中的 PhysX 隐式 PD 存在动力学差异**，串口和 Linux 调度也会增加延迟。算式相符只能证明实现与训练辅助函数一致；后续仍须验证相同延迟及显式执行链下的闭环表现，并实测 NX 耗时。当前没有打开实物串口或使能电机。

## 6. 下位机接入

下位机交互代码集中在 `../series_balance_rtos/control/rl_host.c` 与 `rl_host.h`，已加入下位机的 `MDK-ARM/project_h7.uvprojx`。串口 4 与串口 1、7 统一复用现有 `uart_base`；该库管理 DMA 与 D-Cache，`rl_host` 仿照原 `brain.c/.h`，接收回调 `RLHost_callback()` 把数据复制入队；任务取队后调用 `RLHost_DataUnpack()` 更新命令缓存，并通过 `RLHost_RobotToHost()` 组包发送 obs、检查超时。`usart.c` 用户代码区域转交整块 DMA 完成与错误事件，UART4 IRQ 调用公共空闲中断处理。

`All_init()`集中创建队列、初始化RLHost/传感器适配、注册UART4回调并启动DMA；通信任务每1ms轮询、200Hz回传。中断入队，任务取队后解包。原复位／准备阶段保留；准备完成后，原电机任务消费RL最终力矩，维持原CAN发送节拍与isOnline保护。

`rl_balance.c`已提供obs27/raw10、编码器坐标转换与失效保护；轴向标定默认未确认。当前遥控速度/偏航端点跟随合同±2m/s、±1rad/s，五档机体高度0.23/0.265/0.30/0.335/0.37m。命令范围不等于实车已能安全执行该速度。

更换bundle必须同时更新 `rl_host.c`的生成配置和 `rl_balance.c`的观测合同号，核对坐标、缩放和零点。失联、过期、STOP、遥控掉线时仍失力；最终腿/轮力矩上限不变。详见 [PROTOCOL.md](PROTOCOL.md)。

## 7. 工作站导出、核对与打包

导出需要 PyTorch、PyYAML、USD Python；这些不需要装到 NX。检查点旁须保留自己的 `params/env.yaml` 和 `agent.yaml`。

```bash
python -m wheelleg_deploy prepare-nx \
  --checkpoint /完整路径/model_2829.pt \
  --output bundles/新的导出目录

python tools/build_nx_package.py \
  --bundle bundles/selected_nx_policy \
  --output dist/clt_nx_actual2830_purepd_uart4_20261109.zip
```

导出拒绝覆盖 bundle，也不重写检查点或 Adam。核对分别检查真实回放输入的 Actor 输出、关节目标、重力力矩、协议、回执与超时，并注明尚未验证的环节。

打包只包含 NX 代码、选择的模型、文档、配置、验证结果和两个下位机接口参考文件，不包含完整 STM32 工程、历史模型、Isaac 或虚拟环境。

`prepare/check/dry-run` 及 JSON 离线接口保留用于旧接口核对。当前 NX 串口运行使用 `prepare-nx/check-nx/run-nx`、`wire.py` 和 `clt_nx_torque_numpy_v1`；旧 bundle 不能代替当前包。

## 8. 后续验证

先完成冻结策略在质量、摩擦、增益、噪声及延迟下的测试，再按失败原因决定是否建立域随机化续训分支。续训保留当前策略和优化器，同时复验名义环境。然后用独立种子与参数组合做全工况及持续回放，检查 MuJoCo、NX 推理和真实串口时序，逐步缩小部署差异。


## 2026-11-03：AE 零轴对齐与 RL 接管

下位机保留 AE 机械零偏，按电机顺序 0=LB、1=LL、2=RL、3=RB 转成 CAD 关节角；轮速采用 17/268，vy 按既有非侧滑假设为 0。新固件已接真实 obs27/raw10 与六路最终力矩，保留原速度准备、腿先轮后和最终限幅；物理标定确认仍默认关闭。本次没有更换 bundle，没有烧录或启动 NX。

只读核对几组腿姿态时，先确认没有其他进程占用串口，再运行：

```bash
python3 tools/check_leg_alignment.py \
  --bundle bundles/selected_nx_policy --port /dev/ttyUSB0 \
  --seconds 15 --output leg_alignment.jsonl
```

设备路径按实际串口填写。工具只发送 shadow HELLO 与退出 STOP，不调用 Actor、不发送 TORQUE，显示 L0、相对 AE 的 phi0 及原始 CAD q。它需要真实 IMU 和电机反馈；无有效数据时不会把占位数值报告为腿姿态。与下位机 `VMC_joint_*.u0/L` 和已知实物姿态对照。
