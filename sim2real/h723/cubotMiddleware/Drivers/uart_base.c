#include "uart_base.h"
#include "FreeRTOS.h"
#include "usart.h"
#include "dma.h"
#include "queue.h"
#include "cmsis_os.h"
#include "et08.h"
#include "HI04.h"
UART_Object uart1;
UART_Object uart2;
UART_Object uart3;
UART_Object uart4;
UART_Object uart5;
UART_Object uart6;
UART_Object uart7;
UART_Object uart8;

/**
  * @brief   串口初始化，将句柄和接收回调拷贝至串口结构体
  */
void UARTx_Init(UART_HandleTypeDef* handle, UART_RxIdleCallback rxIdleCallback)
{
	// 初始化uart1
	if (handle->Instance == USART1)
	{
		uart1.Handle = handle;
		uart1.RxIdleCallback = rxIdleCallback;
	}
	
	// 初始化uart2
	if (handle->Instance == USART2)
	{
		uart2.Handle = handle;
		uart2.RxIdleCallback = rxIdleCallback;
	}
	
	// 初始化uart3
	if (handle->Instance == USART3)
	{
		uart3.Handle = handle;
		uart3.RxIdleCallback = rxIdleCallback;
	}
	
	// 初始化uart4
	if (handle->Instance == UART4)
	{
		uart4.Handle = handle;
		uart4.RxIdleCallback = rxIdleCallback;
	}
	
	// 初始化uart5
	if (handle->Instance == UART5)
	{
		uart5.Handle = handle;
		uart5.RxIdleCallback = rxIdleCallback;
	}
	
	// 初始化uart6
	if (handle->Instance == USART6)
	{
		uart6.Handle = handle;
		uart6.RxIdleCallback = rxIdleCallback;
	}
			// 初始化uart6
	if (handle->Instance == UART7)
	{
		uart7.Handle = handle;
		uart7.RxIdleCallback = rxIdleCallback;
	}
			// 初始化uart6
	if (handle->Instance == UART8)
	{
		uart8.Handle = handle;
		uart8.RxIdleCallback = rxIdleCallback;
	}
}


/**
  * @brief  串口设备中断函数，执行中断DMA操作，调用串口用户回调函数 
  */
/* Opt-in DMA/cache path. Legacy UART1/UART7 behavior remains unchanged. */
static void UART_CachedIdle_Handler(UART_Object *uart, UART_RxBuffer *rxBuffer)
{
    uint32_t remaining;
    uint16_t received;
    if (uart->Handle == NULL || uart->Handle->hdmarx == NULL ||
        rxBuffer == NULL || rxBuffer->Data == NULL) return;
    if (__HAL_UART_GET_FLAG(uart->Handle, UART_FLAG_IDLE) == RESET) return;
    __HAL_UART_CLEAR_IDLEFLAG(uart->Handle);
    /* Leave hardware errors for HAL_UART_IRQHandler and its error callback. */
    if (__HAL_UART_GET_FLAG(uart->Handle, UART_FLAG_ORE) != RESET ||
        __HAL_UART_GET_FLAG(uart->Handle, UART_FLAG_NE) != RESET ||
        __HAL_UART_GET_FLAG(uart->Handle, UART_FLAG_FE) != RESET ||
        __HAL_UART_GET_FLAG(uart->Handle, UART_FLAG_PE) != RESET) {
        uart->RxStatus = HAL_ERROR;
        return;
    }
    /* DMAStop also aborts TX. Stop only RX to preserve full-duplex frames. */
    uart->RxStatus = HAL_UART_AbortReceive(uart->Handle);
    if (uart->RxStatus != HAL_OK) return;
    remaining = __HAL_DMA_GET_COUNTER(uart->Handle->hdmarx);
    if (remaining > rxBuffer->Size) {
        uart->RxStatus = HAL_ERROR;
        return;
    }
    received = rxBuffer->Size - (uint16_t)remaining;
    SCB_InvalidateDCache_by_Addr((uint32_t *)rxBuffer->Data, rxBuffer->Size);
    if (received && uart->RxIdleCallback != NULL)
        uart->RxIdleCallback(rxBuffer->Data, received);
    UART_Receive_DMA(uart, rxBuffer);
}

void UART_RxComplete_Handler(UART_Object *uart, UART_RxBuffer *rxBuffer)
{
    if (uart == NULL || !uart->DmaCacheMaintenance || uart->Handle == NULL ||
        uart->Handle->hdmarx == NULL || rxBuffer == NULL || rxBuffer->Data == NULL ||
        uart->Handle->hdmarx->Init.Mode != DMA_NORMAL ||
        __HAL_DMA_GET_COUNTER(uart->Handle->hdmarx) != 0) return;
    SCB_InvalidateDCache_by_Addr((uint32_t *)rxBuffer->Data, rxBuffer->Size);
    if (uart->RxIdleCallback != NULL)
        uart->RxIdleCallback(rxBuffer->Data, rxBuffer->Size);
    UART_Receive_DMA(uart, rxBuffer);
}

void UART_Idle_Handler(UART_Object* uart, UART_RxBuffer* rxBuffer)
{
    if (uart != NULL && uart->DmaCacheMaintenance) {
        UART_CachedIdle_Handler(uart, rxBuffer);
        return;
    }
	assert_param(uart != NULL);
	
	uint16_t usart_rx_num;
	
	if((__HAL_UART_GET_FLAG(uart->Handle, UART_FLAG_IDLE) != RESET))
	{	
		HAL_UART_DMAStop(uart->Handle);																																					//< 关闭DMA，防止解算过程中数据更新，造成丢失数据															
		__HAL_UART_CLEAR_IDLEFLAG(uart->Handle);																																//< 清楚idle标志位，防止再次进入中断			
		__HAL_UART_CLEAR_OREFLAG(uart->Handle);	
//		if ((((DMA_Stream_TypeDef*)uartManage->huart.hdmarx->Instance)->NDTR) == uartManage->rxBufferSize)		//< 判断缓存区长度 是否等于 DMA中未传输数据长度。若为等于，数据更新完一次。 
		usart_rx_num = rxBuffer->Size - ((DMA_Stream_TypeDef*)uart->Handle->hdmarx->Instance)->NDTR;  			//< 
		{																																																				//< 如果发送方先启动，则接收方开始接收后是否需要匹配头字节和尾字节																																														
			if((*uart).RxIdleCallback!=NULL)
			{
				uart->RxIdleCallback(rxBuffer->Data, usart_rx_num);//<用户回调
			}				
		};

		HAL_UART_Receive_DMA(uart->Handle, rxBuffer->Data, rxBuffer->Size);
	}
}
 

/**
  * @brief  串口管理器结构体参数已经预先填写好的串口设备初始化
  */
void UART_Receive_DMA(UART_Object* uart, UART_RxBuffer* rxBuffer)
{
    if (uart != NULL && uart->DmaCacheMaintenance) {
        if (uart->Handle == NULL || uart->Handle->hdmarx == NULL ||
            rxBuffer == NULL || rxBuffer->Data == NULL || rxBuffer->Size == 0 ||
            ((uintptr_t)rxBuffer->Data & 31u) || (rxBuffer->Size & 31u)) {
            uart->RxStatus = HAL_ERROR;
            return;
        }
        SCB_CleanInvalidateDCache_by_Addr((uint32_t *)rxBuffer->Data, rxBuffer->Size);
        uart->RxStatus = HAL_UART_Receive_DMA(uart->Handle, rxBuffer->Data, rxBuffer->Size);
        if (uart->RxStatus == HAL_OK)
            __HAL_DMA_DISABLE_IT(uart->Handle->hdmarx, DMA_IT_HT);
        return;
    }
	HAL_UART_Receive_DMA(uart->Handle, rxBuffer->Data, rxBuffer->Size);
//	__HAL_UART_ENABLE_IT(uart->Handle, UART_IT_IDLE);   		//<开启中断前分配回调比较好
} 


/**
  * @brief  串口管理器结构体参数已经预先填写好的串口设备初始化     //舵轮步兵分开使用，延后DMA接收
  */
void UART_ENABLE_IT(UART_Object* uart, UART_RxBuffer* rxBuffer)
{
    if (uart != NULL && uart->DmaCacheMaintenance) {
        UART_Receive_DMA(uart, rxBuffer);
        if (uart->RxStatus == HAL_OK) {
            __HAL_UART_CLEAR_IDLEFLAG(uart->Handle);
            __HAL_UART_ENABLE_IT(uart->Handle, UART_IT_IDLE);
        }
        return;
    }
	HAL_UART_Receive_DMA(uart->Handle, rxBuffer->Data, rxBuffer->Size);
	__HAL_UART_ENABLE_IT(uart->Handle, UART_IT_IDLE);   		//<开启中断前分配回调比较好
} 

/**
  * @brief  串口调用dma发送数据，数据需拆分为字节
  */
uint32_t UART_Send(UART_Object* uart,UART_TxBuffer* txBuffer)
{
    if (uart != NULL && uart->DmaCacheMaintenance) {
        if (txBuffer == NULL || txBuffer->Data == NULL || txBuffer->DataSize == 0 ||
            ((uintptr_t)txBuffer->Data & 31u)) return HAL_ERROR;
        SCB_CleanDCache_by_Addr((uint32_t *)txBuffer->Data,
                              (txBuffer->DataSize + 31u) & ~31u);
    }
	return HAL_UART_Transmit_DMA(uart->Handle,txBuffer->Data, txBuffer->DataSize);
}


