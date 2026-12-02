#ifndef __WBR_H_
#define __WBR_H_

#include "arm_math.h"

/* Remote motion commands in m/s, rad/s and metres. */
float WBR_ForwardSpeedCommand(uint16_t ch3, float last_speed_mps, uint32_t elapsed_ms);
float WBR_YawRateCommand(uint16_t ch2);
float WBR_InitialHeightCommand(void);
float WBR_UpdateHeightCommand(float height_m, uint16_t previous_ch0,
                              uint32_t elapsed_ms, uint8_t both_online);
void state_control(void);

extern int8_t RL_flag;
extern int RL_ready_flag;
extern int RL_reset_flag;
extern int leg_left_ready;
extern int leg_right_ready;
extern int pitch_ready;

#endif
