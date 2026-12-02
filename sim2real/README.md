# sim2real 工程导航

上位机与下位机分开维护，各有独立 README。

| 工程 | 位置 | 说明 |
| --- | --- | --- |
| Jetson NX 上位机 | [jetson_nx/](jetson_nx/) | Python 推理、控制计算、串口接口、模型包和测试。安装与运行见 [上位机 README](jetson_nx/README.md)。 |
| STM32H750 下位机 | [series_balance_rtos/](series_balance_rtos/) | CubeMX、Keil、传感器和电机执行工程。 |
| STM32H723 下位机 | [h723/](h723/) | STM32H723VGT6 移植工程，使用 GNU Arm 工具链。 |

两套下位机使用相同的 UART8 观测和动作接口。当前字段与单位见 [三轴速度估计部署配置](series_balance_rtos/control/FUDAN_VXYZ.md)。

复制到 NX 时使用 `jetson_nx/`。历史压缩备份和 `.directory_migrations/` 不属于 NX 运行依赖。
