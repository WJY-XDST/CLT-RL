#include "WBR.h"
#include "vmc.h"
#include "et08.h"
#include "ins.h"
#include "online_check_task.h"
#include "rl_pd_config.h"
#include "host_link.h"
#include <math.h>

int8_t RL_flag;
int RL_ready_flag;
int RL_reset_flag;
int leg_left_ready;
int leg_right_ready;
int pitch_ready;
static int pitch_ready_cnt;

static void judge_rl_readiness(void)
{
    if (!rc_Ctrl.isOnline)
        rc_Ctrl.rc.s1_last = 3;
    else
    {
        if (rc_Ctrl.rc.s1 == 2)
        {
            RL_flag = 0;
            RL_reset_flag = 0;
        }
        else if (rc_Ctrl.rc.s1 == 3 && rc_Ctrl.rc.s1_last == 2)
            RL_reset_flag = 1;

        rc_Ctrl.rc.s1_last = rc_Ctrl.rc.s1;
    }

    leg_left_ready  = VMC_joint_left.theta0 > -1.3 && VMC_joint_left.theta0 < 1;
    leg_right_ready = VMC_joint_right.theta0 > -1.3 && VMC_joint_right.theta0 < 1;
    if (fabs(INS_attitude->pitch) < 20)
    {
        if (pitch_ready_cnt < 50)
            ++pitch_ready_cnt;
        else
            pitch_ready = 1;
    }
    else
    {
        if (pitch_ready_cnt > -50)
            --pitch_ready_cnt;
        else
            pitch_ready = 0;
    }

    if (RL_reset_flag && leg_left_ready && leg_right_ready && pitch_ready)
    {
        RL_reset_flag = 0;
        RL_flag = 1;
    }
    if (RL_flag && VMC_joint_left.theta0 < 1.05 && VMC_joint_right.theta0 < 1.05)
        RL_ready_flag = 1;
}

static float clamp_command(float value, float low, float high)
{
    return fmaxf(low, fminf(value, high));
}

float WBR_InitialHeightCommand(void)
{
    return clamp_command(0.26f, clt_actor_config.height_min, clt_actor_config.height_max);
}

float WBR_UpdateHeightCommand(float height_m, uint16_t previous_ch0,
                              uint32_t elapsed_ms, uint8_t both_online)
{
    /* Apply the stick position held during this remote sample interval. */
    if (!both_online)
        return WBR_InitialHeightCommand();

    if (elapsed_ms <= HOST_LINK_FRESH_MS)
    {
        float step_m = 0.00003f * elapsed_ms;
        if (previous_ch0 >= 1500u)
            height_m += step_m;
        else if (previous_ch0 <= 600u)
            height_m -= step_m;
    }
    return clamp_command(height_m, clt_actor_config.height_min, clt_actor_config.height_max);
}

static int forward_stick_offset(uint16_t ch3)
{
    if (ch3 >= 974u && ch3 <= 1174u)
        return 0;
    return (int)ch3 - 1024;
}

float WBR_ForwardSpeedCommand(uint16_t ch3, float last_speed_mps, uint32_t elapsed_ms)
{
    float target_mps = 0.002f * forward_stick_offset(ch3);
    float max_step_mps;

    target_mps = clamp_command(target_mps, clt_actor_config.vx_min, clt_actor_config.vx_max);
    /* A delayed observation may advance the ramp by at most one frame. */
    if (elapsed_ms > HOST_LINK_ACTOR_PERIOD_MS)
        elapsed_ms = HOST_LINK_ACTOR_PERIOD_MS;
    max_step_mps = clt_actor_config.max_vx_step * (float)elapsed_ms / (float)HOST_LINK_POLICY_PERIOD_MS;
    return last_speed_mps + clamp_command(target_mps - last_speed_mps, -max_step_mps, max_step_mps);
}

static int turn_stick_offset(uint16_t ch2)
{
    if (ch2 >= 924u && ch2 <= 1124u)
        return 0;
    return (int)ch2 - 1024;
}

float WBR_YawRateCommand(uint16_t ch2)
{
    float yaw_rate_rad_s = -0.005f * turn_stick_offset(ch2);
    return clamp_command(yaw_rate_rad_s, clt_actor_config.yaw_min, clt_actor_config.yaw_max);
}

void state_control(void)
{
    judge_rl_readiness();
    if (!rc_Ctrl.isOnline || leg_reset_flag || (!RL_reset_flag && !RL_flag))
    {
        RL_flag = 0;
        RL_reset_flag = 0;
        RL_ready_flag = 0;
    }
}
