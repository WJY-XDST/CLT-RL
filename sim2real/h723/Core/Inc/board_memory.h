#ifndef CLT_BOARD_MEMORY_H
#define CLT_BOARD_MEMORY_H

#define DMA_BUFFER __attribute__((section(".dma_buffers"), aligned(32)))

void Board_InitMemory(void);

#endif
