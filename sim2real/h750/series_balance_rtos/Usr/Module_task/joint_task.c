/**
  *********************************************************************
  * @file      joint_task.c/h
  * @brief     ���������ڸ�����������ݿ���
  * @note       
  * @history
  *
  @verbatim
  ==============================================================================

  ==============================================================================
  @endverbatim
  *********************************************************************
  */
	
#include "motor.h"
#include "can_base.h"
#include "all_init.h"
#include "driver_counter.h"
#include "torque.h"
#include "host_link.h"
#include "et08.h"
#include "WBR.h"
#include "A1_stm32.h"
#include "online_check_task.h"
#include "resurgence_control.h"
#include "gpio.h"
/*freertos*/
#include "freertos.h"
#include "FreeRTOS.h"
#include "task.h"
#include "DMmotor.h"
#include "pid.h"


UBaseType_t uxHighWaterMark_joint;
int joint_count;

void joint_task(void *param)
{
    unsigned int startup_ticks = 0;
    TickType_t last_wake = xTaskGetTickCount();
    while (1)
    {
        ++joint_count;
        if (startup_ticks < 1200u)
        {
            if (++startup_ticks == 1200u)
                leg_reset_flag = 0;
        }
        else
        {
            float rl_efforts[6];
            HostLink_RLEfforts(rc_Ctrl.isOnline && RL_flag && RL_ready_flag && !leg_reset_flag,
                               HAL_GetTick(), rl_efforts);
            torque_LK(&VMC_joint_left, &VMC_joint_right, rl_efforts);
            torque_motor3508(&Wheel, rl_efforts[2], rl_efforts[5]);
        }
        if (joint_count % 2 == 0)
            MotorCanOutput(can2, 0x200);
        uxHighWaterMark_joint = uxTaskGetStackHighWaterMark(NULL);
        vTaskDelayUntil(&last_wake, 1);
    }
}
