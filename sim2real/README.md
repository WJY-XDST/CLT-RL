# 实机部署

| 工程 | 位置 |
| --- | --- |
| Jetson NX 上位机 | [推理和通信](jetson_nx/)、[通信协议](jetson_nx/PROTOCOL.md)、[车辆补偿参数](jetson_nx/config/parking_trim.json) |
| STM32H723 下位机 | [H723 源码及编译说明](h723/README.md)、[CubeMX 工程](h723/clt_h723.ioc) |
| STM32H750 下位机 | [H750 工程](h750/series_balance_rtos/)、[PD 执行](h750/series_balance_rtos/control/rl_pd.c) |

不同主控使用各自的固件和引脚配置。模型部署与训练分开执行。训练或本机 MuJoCo 回放不会更新 NX 或写入下位机。
