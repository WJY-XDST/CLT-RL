TARGET := clt_h723
BUILD ?= build
CROSS_COMPILE ?= arm-none-eabi-
CC := $(CROSS_COMPILE)gcc
OBJCOPY := $(CROSS_COMPILE)objcopy
SIZE := $(CROSS_COMPILE)size

DEVICE := Drivers/CMSIS/Device/ST/STM32H7xx
HAL := Drivers/STM32H7xx_HAL_Driver
RTOS := Middlewares/Third_Party/FreeRTOS/Source
PORT := $(RTOS)/portable/GCC/ARM_CM7/r0p1
DSP := support/ARM/DSP
DSP_GROUPS := BasicMathFunctions CommonTables FastMathFunctions MatrixFunctions QuaternionMathFunctions
APP_DIRS := Core/Src Usr Usr/Module_task control control/MRAC Joints \
	cubotMiddleware/Drivers cubotMiddleware/Devices cubotMiddleware/Devices/BMI088 \
	cubotMiddleware/Devices/MPU6050 cubotMiddleware/Algorithms cubotMiddleware/Algorithms/Matrix
INCLUDES := Core/Inc $(filter-out Core/Src,$(APP_DIRS)) support \
	$(HAL)/Inc $(HAL)/Inc/Legacy Drivers/CMSIS/Include $(DEVICE)/Include \
	$(RTOS)/include $(RTOS)/CMSIS_RTOS $(PORT) $(DSP)/Include $(DSP)/Include/dsp
STARTUP := $(DEVICE)/Source/Templates/gcc/startup_stm32h723xx.s
SOURCES := $(foreach dir,$(APP_DIRS) $(HAL)/Src,$(wildcard $(dir)/*.c)) \
	$(wildcard $(RTOS)/*.c) $(RTOS)/CMSIS_RTOS/cmsis_os.c \
	$(PORT)/port.c $(RTOS)/portable/MemMang/heap_4.c \
	$(foreach group,$(DSP_GROUPS),$(DSP)/Source/$(group)/$(group).c)
OBJECTS := $(addprefix $(BUILD)/,$(SOURCES:.c=.o) $(STARTUP:.s=.o))
CPU := -mcpu=cortex-m7 -mthumb -mfpu=fpv5-d16 -mfloat-abi=hard
CPPFLAGS += -DSTM32H723xx -DUSE_HAL_DRIVER -DCLT_FUDAN_VXYZ \
	$(addprefix -I,$(INCLUDES))
CFLAGS += -std=gnu11 -Os -g3 -Wall -ffunction-sections -fdata-sections -MMD -MP
LDSCRIPT := STM32H723VGTX_FLASH.ld
LDFLAGS += -T$(LDSCRIPT) --specs=nano.specs --specs=nosys.specs \
	-Wl,--gc-sections,-Map=$(BUILD)/$(TARGET).map,--print-memory-usage

.PHONY: all clean
all: $(BUILD)/$(TARGET).elf $(BUILD)/$(TARGET).hex $(BUILD)/$(TARGET).bin

$(BUILD)/%.o: %.c
	@mkdir -p $(@D)
	$(CC) $(CPU) $(CPPFLAGS) $(CFLAGS) $(TOOLCHAIN_FLAGS) -c $< -o $@

$(BUILD)/%.o: %.s
	@mkdir -p $(@D)
	$(CC) $(CPU) $(TOOLCHAIN_FLAGS) -c $< -o $@

$(BUILD)/$(TARGET).elf: $(OBJECTS) $(LDSCRIPT)
	$(CC) $(CPU) $(TOOLCHAIN_FLAGS) $(LDFLAGS) $(OBJECTS) -lm -o $@
	$(SIZE) $@

$(BUILD)/%.hex: $(BUILD)/%.elf
	$(OBJCOPY) -O ihex $< $@

$(BUILD)/%.bin: $(BUILD)/%.elf
	$(OBJCOPY) -O binary $< $@

clean:
	rm -rf "$(BUILD)"

-include $(OBJECTS:.o=.d)
