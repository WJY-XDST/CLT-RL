#include "A1_stm32.h"
#include "vmc.h"
#include "mpu6050.h"
#include "arm_math.h"
#include "WBR.h"
#include "HI04.h"
#include "matrix.h"
#include "ins.h"
#include "INS_task.h"
#include "all_init.h"
#include "LK_Motor.h"
#include "motor.h"


VMC_joint VMC_joint_left;//��������
VMC_joint VMC_joint_right;//��������

/*�Ȳ����˳��ȳ�ʼ��*/
void link_length_init(VMC_joint *vmc_joint_left,VMC_joint *vmc_joint_right)
{
	vmc_joint_left->link_length[0]=0.21;
	vmc_joint_left->link_length[1]=0.25;
	vmc_joint_left->link_length[2]=0.25;
	vmc_joint_left->link_length[3]=0.21;
	vmc_joint_left->link_length[4]=0;//��L5�е�Ϊԭ��
	
	vmc_joint_right->link_length[0]=0.21;
	vmc_joint_right->link_length[1]=0.25;
	vmc_joint_right->link_length[2]=0.25;
	vmc_joint_right->link_length[3]=0.21;
	vmc_joint_right->link_length[4]=0;
	


}

//0 3
//1 2
/*�����ĸ��ؽڽǶ�*/
void get_joint_angle_left()
{  
     VMC_joint_left.theta2=-AtR*lkmotor[1].angle;
     VMC_joint_left.theta1=AtR*(180-lkmotor[0].angle);
}
void get_joint_angle_right()
{  
     VMC_joint_right.theta1=AtR*(180+lkmotor[3].angle);
     VMC_joint_right.theta2=AtR*(lkmotor[2].angle);
}
/*���������˲���(DSP) */	
void get_l_theta(VMC_joint* vmc)
{
    float xb,yb,xd,yd,lbd,A0,B0,C0,xc,yc,Sin,Cos,u_sqrt;
	Cos=arm_cos_f32(vmc->theta1);
	Sin=arm_sin_f32(vmc->theta1);
	xb=Cos*vmc->link_length[0];
	yb=Sin*vmc->link_length[0];
  xd=vmc->link_length[4]+vmc->link_length[3]* arm_cos_f32(vmc->theta2);
	yd = vmc->link_length[3] * arm_sin_f32(vmc->theta2);
	arm_sqrt_f32(((xd - xb)*(xd - xb)+(yd - yb)*(yd - yb)),&lbd);
	A0 = 2 * vmc->link_length[1] * (xd - xb);
	B0 = 2 * vmc->link_length[1]  * (yd - yb);
	C0 = vmc->link_length[1]*vmc->link_length[1] + lbd*lbd - vmc->link_length[2]*vmc->link_length[2];
	arm_sqrt_f32(A0*A0 + B0*B0 - C0*C0,&u_sqrt);
	vmc->u2 = 2 * atan2((B0 + u_sqrt),(A0 + C0));
	xc = xb + vmc->link_length[1] * arm_cos_f32(vmc->u2);
	yc = yb + vmc->link_length[1] * arm_sin_f32(vmc->u2);
	vmc->u0=atan2(yc,xc-vmc->link_length[4]/2);

	vmc->theta0=-(vmc->u0-1.57)+(INS_attitude->pitch+2.0f)*AtR;

    
	vmc->u0_dot = (vmc->u0-vmc->u0_last)*500;

	vmc->theta0_speed= -vmc->u0_dot + INS_attitude->pitch_speed;

	vmc->u0_last=vmc->u0;
	arm_sqrt_f32(((xc-vmc->link_length[4]/2)*(xc-vmc->link_length[4]/2)+yc*yc),&vmc->L);
	vmc->L_dot = (vmc->L - vmc->L_last)*500;
	vmc->L_last = vmc->L;
  if(vmc->theta0>1.1) vmc->theta0-=2*pi;

}
//
/*������������ģ�Ͳ���*/
void VMC_Count(VMC_joint* vmc1,VMC_joint* vmc2)//VMC
{
  get_joint_angle_left();
	get_joint_angle_right();
	get_l_theta(vmc1);
	get_l_theta(vmc2);
}

void VMC_UpdateResetSpeed(VMC_joint *leg, int ready)
{
    leg->reset_speed = (RL_reset_flag && !RL_flag && !ready) ? 400.0f : 0.0f;
}
