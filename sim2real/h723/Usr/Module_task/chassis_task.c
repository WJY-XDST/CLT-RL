#include "chasis_task.h"
#include "vmc.h"
#include "WBR.h"
#include "wheel.h"
#include "FreeRTOS.h"
#include "task.h"

UBaseType_t uxHighWaterMark_chassis;
int chassis_count;//≤‚ ‘÷¥––∆µ¬ 


void chassis_task(void *param)
{
	TickType_t xLastWakeTime;
	xLastWakeTime = xTaskGetTickCount();
	chassis_count = 0;
	while(1)
	{
		chassis_count++;	
        VMC_Count(&VMC_joint_left, &VMC_joint_right);
        S_count(&Wheel, &rc_Ctrl);
        state_control();
        VMC_UpdateResetSpeed(&VMC_joint_left, leg_left_ready);
        VMC_UpdateResetSpeed(&VMC_joint_right, leg_right_ready);
		uxHighWaterMark_chassis = uxTaskGetStackHighWaterMark(NULL);
		/*delay*/
		vTaskDelayUntil(&xLastWakeTime,2);//2ms
	}

}
