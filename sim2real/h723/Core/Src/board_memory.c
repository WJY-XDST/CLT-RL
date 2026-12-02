#include "board_memory.h"
#include "stm32h7xx_hal.h"
#include <string.h>

extern uint8_t __dma_start__[], __dma_end__[];

void Board_InitMemory(void)
{
    MPU_Region_InitTypeDef dma = {
        .Enable = MPU_REGION_ENABLE,
        .Number = MPU_REGION_NUMBER1,
        .BaseAddress = (uint32_t)(uintptr_t)__dma_start__,
        .Size = MPU_REGION_SIZE_4KB,
        .TypeExtField = MPU_TEX_LEVEL1,
        .AccessPermission = MPU_REGION_FULL_ACCESS,
        .DisableExec = MPU_INSTRUCTION_ACCESS_DISABLE,
        .IsShareable = MPU_ACCESS_SHAREABLE,
        .IsCacheable = MPU_ACCESS_NOT_CACHEABLE,
        .IsBufferable = MPU_ACCESS_NOT_BUFFERABLE,
    };

    HAL_MPU_Disable();
    HAL_MPU_ConfigRegion(&dma);
    HAL_MPU_Enable(MPU_PRIVILEGED_DEFAULT);
    SCB_EnableICache();
    SCB_EnableDCache();
    memset(__dma_start__, 0, (uintptr_t)__dma_end__ - (uintptr_t)__dma_start__);
}
