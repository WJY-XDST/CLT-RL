# STM32 下位机工程

本目录是现有 STM32H750VBT6 固件工程，与 [Jetson NX 上位机](../../jetson_nx/README.md) 分开维护。

| 路径 | 用途 |
| --- | --- |
| `project_h7.ioc` | CubeMX 配置入口。 |
| `MDK-ARM/project_h7.uvprojx` | Keil 工程入口。 |
| `Core/`、`Drivers/`、`Middlewares/` | 启动、HAL、外设与系统依赖。 |
| `Usr/` | 应用初始化和任务。 |
| `Usr/Module_task/host_link.c` | UART8 观测发送、遥测和动作接收。 |
| `control/rl_pd.c` | 执行下位机位置 PD、轮速控制和力矩限制。 |

当前接口使用 UART8，PE1 TX、PE0 RX，2,000,000 baud、8N1。每 10 ms 发送 25 维本体观测，接收 NX 返回的 6 路动作。字段顺序、单位和缩放见 [三轴速度估计部署配置](control/FUDAN_VXYZ.md)。

`joint_task.c` 根据遥控器和起立准备状态决定是否执行动作。下位机会停止采用过期的动作。
