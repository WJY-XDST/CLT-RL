#ifndef __ALL_INIT_H
#define __ALL_INIT_H

#include "motor.h"
#include "pid.h"

void All_init(void);

void start_task_freertos(void *params);

extern Motor motor3508;
#define AtR 0.0174532f
#define RtD 57.2957795f
#define gyro_get 1
#endif
