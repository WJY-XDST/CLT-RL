#include "torque.h"
#include "WBR.h"
#include "LK_motor.h"
#include "ins.h"
#include "matrix.h"
#include "online_check_task.h"
#include <math.h>

int leg_flag;
static unsigned int torque_cnt;

static int wheel_current(float torque)
{
    int current = (int)(torque / CHASSIS_MOTOR_CURRENT_TO_TORQUE_SEN);
    if (current > 16000) return 16000;
    if (current < -16000) return -16000;
    return current;
}

void torque_motor3508(wheel *wheels, float left, float right)
{
    int enabled = rc_Ctrl.isOnline && RL_flag && leg_flag &&
                  !leg_reset_flag && wheel_left_online && wheel_right_online;
    MotorFillData(&wheels->Motors3508.motor[0], enabled ? wheel_current(-left) : 0);
    MotorFillData(&wheels->Motors3508.motor[1], enabled ? wheel_current(right) : 0);
}

/* Each scheduled motor gets a newly filled frame, including when cancelling. */
static void send_joint(LK_Motor *motor, float speed, float effort)
{
    if (speed != 0.0f)
    {
        LK_MotorFillDataInSpeed(motor, speed);
        LK_Motor_CanOutputInSpeed(motor);
    }
    else
    {
        LK_MotorFillData(motor, effort);
        LK_Motor_CanOutput(motor);
    }
}

static int leg_within_rl_tilt(float angle)
{
    /* VMC keeps the recovery branch. Compare physical tilt about vertical. */
    if (angle > pi)
        angle -= 2*pi;
    else if (angle < -pi)
        angle += 2*pi;
    return fabsf(angle) < pi/2;
}

void torque_LK(VMC_joint *left, VMC_joint *right, const float rl_efforts[6])
{
    int walking, positioning;
    float speed;

    leg_flag = rc_Ctrl.isOnline && !leg_reset_flag && (RL_flag || RL_reset_flag);
    /* Running tilt protection is separate from the entry window. */
    if (leg_flag && RL_flag &&
        !(fabs(INS_attitude->pitch) < 30 &&
          leg_within_rl_tilt(left->theta0) && leg_within_rl_tilt(right->theta0)))
    {
        leg_flag = 0;
        RL_flag = 0;
        RL_reset_flag = 0;
    }
    walking = leg_flag && RL_flag;
    positioning = leg_flag && RL_reset_flag && !RL_flag;

    /* Same 1 ms schedule: alternate the right and left motor pairs. */
    if (++torque_cnt % 2u)
    {
        speed = positioning && !leg_right_ready ? -right->reset_speed : 0.0f;
        send_joint(&lkmotor[2], speed, walking ? -rl_efforts[4] : 0.0f);
        send_joint(&lkmotor[3], speed, walking ? -rl_efforts[3] : 0.0f);
    }
    else
    {
        speed = positioning && !leg_left_ready ? left->reset_speed : 0.0f;
        send_joint(&lkmotor[0], speed, walking ? -rl_efforts[0] : 0.0f);
        send_joint(&lkmotor[1], speed, walking ? -rl_efforts[1] : 0.0f);
    }
}
