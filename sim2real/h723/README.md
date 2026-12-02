# CLT-RL STM32H723VGT6 下位机工程

目标芯片为 STM32H723VGT6（LQFP100）。源码从 `../series_balance_rtos` 的当前版本移植，包含 BMI088、ET08、两路 CAN、电机 PD、NX UART8 协议和 FreeRTOS。推理继续由 NX 提供动作帧，板端使用原有的动作有效期、遥控器和姿态保护。现阶段 Cube.AI 配置为空。

## 编译

安装带 Newlib 的 Arm GNU Toolchain，把 `arm-none-eabi-gcc` 加入 PATH，然后在本目录运行 `make -j`。输出为 `build/clt_h723.elf`、`build/clt_h723.hex` 和 `build/clt_h723.bin`。固件向量表从 `0x08000000` 开始。

[clt_h723.ioc](clt_h723.ioc) 记录了移植后的引脚、时钟和外设配置，留作日后打开 CubeMX、添加 X-CUBE-AI 的起点。本次构建使用 [Makefile](Makefile)，已用 GNU Arm 工具链交叉编译和链接。此 `.ioc` 由 H750 配置迁移，待用 CubeMX 验证。后续用 CubeMX 生成代码时，先生成到单独目录，再合入本工程的 DMA 段、板级初始化、应用源码和中断回调。

## 时钟

配置按 **8 MHz 外部晶振、内部 LDO** 编写。接板时需核对晶振频率及供电方式。

| 时钟 | 频率 |
| --- | ---: |
| HSE | 8 MHz |
| CPU / SYSCLK | 480 MHz |
| AHB / AXI | 240 MHz |
| APB1 / 2 / 3 / 4、UART 内核、I²C 内核 | 120 MHz |
| TIM8 内核 | 240 MHz |
| FDCAN 内核（PLL1Q） | 40 MHz |
| SPI1 内核（PLL2P） | 84 MHz |
| SPI1 SCK（÷8） | 10.5 MHz |

PLL1 按 M=3、N=180、P=1、Q=12、R=2 配置。PLL2 按 M=5、N=105、P/Q/R=2 配置。分频适配 H723 的 VCO 规格，CPU 和外设使用的时钟频率与 H750 一致。Flash 使用 VOS0、3 WS 和编程延迟 3。HAL TIM8 和 FreeRTOS 各自使用 1 ms 时基。 [STM32H723 数据手册](https://www.st.com/resource/en/datasheet/stm32h723vg.pdf) · [ST 参考时钟配置](https://github.com/STMicroelectronics/STM32CubeH7/blob/master/Projects/NUCLEO-H723ZG/Examples/DMA/DMAMUX_RequestGen/Src/main.c)

## 外设与引脚

| 外设 | MCU 引脚 | 配置 |
| --- | --- | --- |
| FDCAN1 | RX PA11，TX PA12 | 经典 CAN，1 Mbit/s |
| FDCAN2 | RX PB5，TX PB6 | 经典 CAN，1 Mbit/s |
| UART8（NX） | RX PE0，TX PE1 | 2 Mbit/s，8N1，DMA1 Stream6/7 |
| USART1（ET08） | RX PA10，TX PA9 | 100 kbit/s，8E1 |
| UART7 | RX PE7，TX PE8 | 115200 |
| UART4 | RX PA1，TX PA0 | 4.8 Mbit/s |
| UART5 | RX PB12，TX PB13 | 4.8 Mbit/s |
| USART2 | RX PA3，TX PA2 | 115200 |
| USART3 | RX PD9，TX PD8 | 115200 |
| USART6 | RX PC7，TX PC6 | 115200 |
| SPI1（BMI088） | SCK PA5，MISO PA6，MOSI PA7 | CS 加速度计 PA4，CS 陀螺仪 PC4 |
| I²C2 / I²C4 | PB10/PB11、PD12/PD13 | 每对先 SCL 后 SDA |
| SWD | SWDIO PA13，SWCLK PA14 | 调试 |

这些是 MCU 的引脚配置。板上走线、CAN 收发器、电源和 BOM 尚待实物核验。引脚复用按 ST 的 LQFP100 数据核对。 [ST 引脚数据库](https://github.com/STMicroelectronics/STM32_open_pin_data/blob/master/mcu/STM32H723VGTx.xml)

## H723 适配

- 使用 H723 的 CMSIS 启动文件、1 MiB Flash 布局和 FreeRTOS Cortex-M7 GNU 端口。端口来自 ST 的 FreeRTOS V10.3.1。
- 串口 DMA 缓冲位于 AXI SRAM 的 `.dma_buffers` 段，从 `0x2401F000` 起，32 字节对齐。MPU 将这 4 KiB 配为普通非缓存内存，DTCM 用于主栈和后续可分配的 CPU 数据。
- USART1、UART7 的队列元素大小与现有回调传入的指针匹配，避免复制越过指针对象。沿用原解包流程。迁入 H750 当前的 RL 摆角保护修正。
- UART8 沿用 Fudan 25 维观测和六路动作协议，观测周期 10 ms，动作有效期上限 30 ms。

本次验证覆盖交叉编译、链接、ELF 内存映射及离线引脚核对。当前尚未烧录 H723 板。
