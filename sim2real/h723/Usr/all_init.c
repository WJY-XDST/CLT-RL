/**
  *********************************************************************
  * @file      all_init.c/h
  * @brief     该函数用于初始化任务，以及初始化API函数
  * @note       
  * @history
  *
  @verbatim
  ==============================================================================

  ==============================================================================
  @endverbatim
  *********************************************************************
  */    
/*module*/
#include "uart_base.h"
#include "can_base.h"
#include "motor.h"
#include "all_init.h"
#include "board_memory.h"
#include "mpu6050.h"
#include "et08.h"
#include "A1_stm32.h"
#include "wheel.h"
#include "vmc.h"
#include "WBR.h"
#include "HI04.h"
#include "DMmotor.h"


/*TASK*/
#include "gyro_task.h"
#include "joint_task.h"
#include "chasis_task.h"
#include "observe_task.h"
#include "INS_task.h"
#include "stp_task.h"
#include "can_modify_task.h"
#include "online_check_task.h"
#include "LK_motor.h"
#include "host_link.h"

/*和freertos相关*/
#include "cmsis_os.h"
#include "FreeRTOS.h"
#include "FreeRTOS.h"
#include "task.h"
#include "queue.h"

//static QueueSetHandle_t can_xQueueSet; /* 输入设备的队列集 */
//static QueueHandle_t g_xQueueCan1;/*队列1*/
//static QueueHandle_t g_xQueueCan2;/*队列2*/

/*结构体变量初始化*/
/*函数初始化*/
void All_init(void)
{
    /*陀螺仪初始化*/
    Board_InitMemory();
    DWT_Init(SystemCoreClock / 1000000u);
    INS_Init(&bmi088.bmi088_Data); // 确保BMI088被正确初始化.
    /*将陀螺仪初始化放前面主要为了在陀螺仪初始化之前不打开空闲中断，否则空闲终中断中写消息发送队列而没任务接收导致程序卡死*/
    
    /*初始化串口队列*/
    /* USART1 and UART7 callbacks enqueue a pointer, not a UART_RxBuffer. */
    uart7.g_xQueueUart = xQueueCreate(10, sizeof(uint8_t *));
    /* UART8 copies diagnostic bytes; do not create the old HI04 queue. */
    uart8.g_xQueueUart = xQueueCreateStatic(HOST_LINK_QUEUE_DEPTH,
        sizeof(HostLink_RxMessage), HostLink_RxQueueStorage, &HostLink_RxQueueControl);
    if (uart8.g_xQueueUart == NULL) Error_Handler();
    uart1.g_xQueueUart = xQueueCreate(10, sizeof(uint8_t *));
    if (uart1.g_xQueueUart == NULL || uart7.g_xQueueUart == NULL) Error_Handler();

    /*串口任务*/
    ET08Init(&rc_Ctrl);

    UARTx_Init(&huart1,ET08_callback);
    UART_ENABLE_IT(&uart1,&ET08_Rxbuffer);

    UARTx_Init(&huart7,stp_callback);
    UART_ENABLE_IT(&uart7,&uart7_buffer);

    /* Initialize diagnostics before enabling its interrupts/DMA. No motor permission. */
    HostLink_Init();
    if (huart8.Instance != UART8 || huart8.Init.BaudRate != HOST_LINK_BAUD ||
        huart8.Init.WordLength != UART_WORDLENGTH_8B ||
        huart8.Init.StopBits != UART_STOPBITS_1 || huart8.Init.Parity != UART_PARITY_NONE ||
        huart8.Init.HwFlowCtl != UART_HWCONTROL_NONE ||
        huart8.hdmarx == NULL || huart8.hdmatx == NULL ||
        huart8.hdmarx->Instance != DMA1_Stream6 || huart8.hdmatx->Instance != DMA1_Stream7 ||
        huart8.hdmarx->Init.Mode != DMA_NORMAL) Error_Handler();
    UARTx_Init(&huart8, HostLink_RxCallback);
    uart8.DmaCacheMaintenance = 1;
    UART_ENABLE_IT(&uart8, &HostLink_rx_buffer);
    if (uart8.RxStatus != HAL_OK) Error_Handler();

    /*电机初始化*/
    wheel_joint_Init(&Wheel ,CAN2);
	  LK_MotorInit(&lkmotor[0], 51904,CAN2,1);
	  LK_MotorInit(&lkmotor[1], 37894,CAN1,2);
	  LK_MotorInit(&lkmotor[2], 11792,CAN1,3);
	  LK_MotorInit(&lkmotor[3], 14533,CAN1,4);

    CANx_Init(&hfdcan1,CAN1_rxCallBack);//初始化can回调及can消息队列
    CANx_Init(&hfdcan2,CAN2_rxCallBack);
    CAN_Open(&can1);//打开can
    CAN_Open(&can2);
    
    /*连杆参数初始化*/
    link_length_init(&VMC_joint_left,&VMC_joint_right);

		UART_Receive_DMA(&uart1, &ET08_Rxbuffer);
		UART_Receive_DMA(&uart7, &uart7_buffer);

    
}
void start_task_freertos(void *params)/*在这创建任务*/
{    
    /*创建处理can数据任务*/
    xTaskCreate(can_data_modify_task, "motordatatask", 160, &can1, osPriorityNormal, NULL);//创建can1数据处理函数
    xTaskCreate(can_data_modify_task, "motordatatask", 160, &can2, osPriorityNormal, NULL);//创建can2数据处理函数

//    xTaskCreate(LK_MotorData_Task, "lkmotordatatask", 128, NULL, osPriorityNormal, NULL);
    xTaskCreate(Gyrodata_task, "gyrodatatask", 256, NULL, osPriorityNormal+1, NULL);//EKF
//    
    /*创建电机最终输出任务*/
    xTaskCreate(joint_task, "jointtask", 192, NULL, osPriorityNormal, NULL);
//    /*创建底盘任务*/
    xTaskCreate(chassis_task, "chassistask", 256, NULL, osPriorityNormal+1, NULL);
//    /*创建测距任务*/
    xTaskCreate(STP_task, "stptask", 128, NULL, osPriorityNormal, NULL);//创建测距任务
//    /*模块离线判断任务*/
    xTaskCreate(online_check_task, "onlinetask", 128, NULL, osPriorityNormal-1, NULL);
//    /*滤波任务*/
    xTaskCreate(Observe_task, "observetask", 128, NULL, osPriorityNormal+1, NULL);
//    /*MRAC*/
//    //xTaskCreate(mrac_task, "mractask", 512*10, NULL, osPriorityNormal+1, NULL);
//    /*遥控器*/
    xTaskCreate(ET08_task, "et08task", 128, NULL, osPriorityNormal+1, NULL);
    if (HostLink_StartTask() != pdPASS) Error_Handler();


}