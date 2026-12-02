#ifndef __VMC_H_
#define __VMC_H_


#include "arm_math.h"
#include "pid.h"
typedef struct
{
  float u0;
  float u2;
  float theta0;
  float u0_last;
  float u0_dot;
  float theta0_speed;
  float L;
  float L_last;
  float L_dot;

  float theta1;//前
  float theta2;//后
  float link_length[5];
  float reset_speed;
}VMC_joint;

extern VMC_joint VMC_joint_left;//左五连杆
extern VMC_joint VMC_joint_right;//右五连杆
	

void link_length_init(VMC_joint *vmc_joint_left,VMC_joint *vmc_joint_right);//腿部连杆长度初始化
void get_l_theta(VMC_joint* vmc);//计算五连杆参数
void VMC_Count(VMC_joint* vmc1,VMC_joint* vmc2);//VMC
void VMC_UpdateResetSpeed(VMC_joint *leg, int ready);

#endif
