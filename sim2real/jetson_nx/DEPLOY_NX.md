# Fudan 模型的收发时序（2026-12-17）

`run-actor` 用下位机 kind 10 观测的毫秒时间戳安排 10 ms 推理周期。常驻服务仍以 500 Hz 读取串口，启动日志中 `timing_source` 为 `mcu_observation`。允许 1 ms 的时间戳抖动，兼容连续的 11 ms、9 ms 观测间隔。

- 同一观测只用于一次决策。无新有效观测时不重发旧动作。一次读到多帧时按顺序更新历史，只对最新有效状态推理，末帧无效时清空历史且不回传。
- 复核录包时，按 kind 8 偏移 52、56 的来源序号和时间戳匹配 kind 10 偏移 8、12。连续两条命令数值相同不代表使用了同一观测。观测中的上一动作仅反映下位机采样时的采用结果，无法标定实际电流生效时刻。
- 本次调整不改变 H750 的动作有效期、遥控使能、PD 或电流限制。车辆补偿按 `config/parking_trim.json` 配置，当前 `forward_trim_enabled=true`，停车时启用纵向及偏航补偿。

# NX 速度与偏航补偿（2026-12-15）

2026-12-17 起，车辆配置 `config/parking_trim.json` 的 `forward_integral_gain` 为 0.0035。每个有效积分周期（10 ms）按滤波后的轮缘速度更新纵向偏置，再限幅。偏航系数仍为 0.014。日志 `parking_integral_gain` 依次记录纵向、偏航系数。复现原配置时将纵向系数显式设为 0.014。

`run-actor --execute` 对 Fudan 模型从 `config/parking_trim.json` 加载本车停车补偿。切换模型时继续使用同一份 NX 配置。

| 工况 | 使用的偏置 |
| --- | --- |
| 静止，前进与偏航命令回中 | 速度和偏航 |
| 静止调腿长 | 保持已学到的速度和偏航 |
| 直线前进，偏航命令回中 | 保持已学到的偏航 |

下位机采用动作后，速度和偏航命令回中、目标高度不变、姿态与腿部几何满足站立条件，且滤波轮缘速度绝对值不超过 0.18 m/s、滤波偏航角速度绝对值不超过 0.25 rad/s 时，连续满足 50 拍后开始更新偏置。纵向上限为 ±0.09 m/s，偏航上限为 ±0.25 rad/s。失能后清零。日志的 `parking_offset` 是当前实际加给模型的偏置，`parking_learned_offset` 是保留的学习值，`parking_mode` 标明当前工况。

# 当前 NX 接收端更新（2026-11-18）

当前连接使用UART8 PE1/PE0、2Mbps、TX/RX/GND，不接转换器VCC。NX SSH当前为192.168.1.126；DHCP地址变化时按实际IP连接。
稳定入口为`~/clt_rl/jetson_nx`，启动脚本`~/clt_rl/run_nx.sh`始终引用该入口。
当前只读核验：

```bash
~/clt_rl/run_nx.sh observe-physical \
  --port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5C7B018519-if00 \
  --duration 10
```

接收器同时读取原生物理量、左右腿部几何及正式状态帧。新固件未下载前，旧板端kind6仍可能为全零占位；
不能据接收器更新就声称新正式观测已通过实机核对。现有固定姿态参考和模型文件保留，未启用动作或力矩。
发布策略为当前代码加一份回退；新代码通过验证后清理更旧代码和临时包副本，保留模型、配置和核对记录。
以下UART4与旧模型部署步骤为历史记录，不作为当前UART8操作步骤。

# NX 首次部署与 UART4 联调

2026-11-12更新：当前SSH使用`ssh clt-nx`或`ssh jetson@yahboom.local`；当前IP为192.168.1.130，可随DHCP变化。无线连接和SSH已启用自启动，当前免密连接已验证，但未主动重启做端到端复连测试。

上位机代码已同步至`~/clt_rl/releases/20261112T205912_code_sync_keep_policy`，`~/clt_rl/jetson_nx`已切换到该目录。NX仍保留原actual7476模型及运行配置，47项NX测试、离线推理与5秒耗时检查通过；未更新模型、打开实物串口或烧录下位机。旧版位于`~/clt_rl/releases/20261102_uart4_rtos_v2`。

2026-11-02 已确认的设备是 `jetson@192.168.1.118`，Orin NX、Ubuntu 22.04、Python 3.10。USB 串口模块目前识别为 `/dev/ttyACM0`，稳定路径是：

```text
/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C7B018519-if00
```

设备名末尾的数字与 STM32 UART 编号没有对应关系。UART4 指下位机外设，NX 仍通过上述 USB 设备通信。

| USB 转 TTL 模块 | STM32 UART4 |
| --- | --- |
| TXD | PA1 / RX |
| RXD | PA0 / TX |
| GND | GND |

使用 3.3V TTL 信号；上述接法不连接模块的 5V 电源脚。若板上接口经过 RS485 收发器，A/B 不是 PA0/PA1 的 TTL 引脚，不能照此直接连接。

通信格式为 2,000,000 baud、8N1、无流控。`project_h7.ioc`、生成的 `usart.c`、`rl_host.c/.h` 以及 UART4 中断已同步修改；RX/TX DMA 是 DMA1 Stream2/Stream3。UART4 不再调用旧 A1 驱动的空闲中断处理。USART3 不再向 RL 接口转交回调。

## 在 NX 上运行

进入传输后的 `~/clt_rl/jetson_nx`。运行包使用便携 NumPy Actor，NX 不需要 Isaac Lab、PyTorch 或训练虚拟环境。

```bash
cd ~/clt_rl/jetson_nx
./run_nx.sh check-nx --bundle bundles/selected_nx_policy
./run_nx.sh list-serial
./run_nx.sh benchmark-nx --bundle bundles/selected_nx_policy --duration 30 --output timing_nx_001.json
```

接好 UART4 并烧录配套固件后，先检查协议流。这条命令只发送 shadow HELLO 和 STOP，不发送 TORQUE，不运行策略：

```bash
./run_nx.sh probe-serial \
  --bundle bundles/selected_nx_policy \
  --port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5C7B018519-if00 \
  --duration 5 --output uart4_probe_001.json
```

`accepted_status_frames` 至少为 2 且序号、设备时间前进后，才报告 `status_stream_received`。`rx_bytes=0` 表示没有收到下位机数据；仅识别到 USB 设备或成功打开串口不能算通信成功。合同号不一致、CRC、重复帧和传感器无效状态会分别报告。这个探针不确认力矩执行、标定或闭环控制。

收到有效观测后，用默认 shadow 模式检查完整推理链：

```bash
./run_nx.sh run-nx --config config/nx.usb_ttl.json --duration 30 --log shadow_uart4_001.jsonl
```

2026-11-09本地运行包已更新为actual2830（model_2829.pt，SHA256 `8347bc52591435329fc3e95796b60fc76c156c05f27681bc389471f09a1cf02f`），纯PD20/1、Actor100Hz、控制200Hz。新合同号为`992b181ebf97a21d5a297d443a3af7a13a0afec7fba282465144db06715d0584`，必须与本地下位机固件一起更新。NX当前关机，本次仅更新本地，未传输或烧录。该模型仅供联调，未通过实车验收，默认仍为shadow。

## 下位机 RTOS 任务与观测接入

`Usr/all_init.c` 现已调用 `RLHost_StartTask()`，创建独立的 `nx_uart4` 任务。它每 1 ms 解析接收和检查超时，按 200 Hz 回传状态，使用静态 2 KiB 栈。UART DMA 缓冲区由 `MDK-ARM/rl_host_uart4.sct` 放在 AXI SRAM；重新编译时必须保留此链接设置。

没有已对齐的真实观测发布者时，任务发送明确标为传感器无效的通信诊断帧，其数值不是机器人测量。`probe-serial` 可以据此验证链路；`run-nx` 会拒绝这些数据。不能将诊断帧收到等同于真实观测、标定、力矩输出或闭环已经通过。

真实快照由应用任务调用 `RLHost_PublishTelemetry()` 发布，包含 obs27、raw10、有效性标志和实际采样时间。时钟使用 `RLHost_NowUs()`，分辨率 1 ms；旧快照不能重新标为新采样。详细接入和 Keil 编译步骤见工作站下位机工程的 `docs/NX_UART4.md`。本地电机任务已接入RL输出与复位准备互斥，未烧录实物。

```bash
./run_nx.sh mcu-config --bundle bundles/selected_nx_policy
```

这条命令生成配套 `RLHost_Config`；其合同号必须与 NX bundle 相同。27 维观测、10 维原始关节反馈的顺序、单位和缩放见 [PROTOCOL.md](PROTOCOL.md)。不能用假观测或强行置有效标志代替传感器对齐。
