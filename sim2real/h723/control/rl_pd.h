#ifndef CLT_RL_PD_H
#define CLT_RL_PD_H
#include <stdint.h>

/* Six SI channels: LB LL LW RB RL RW. No HAL dependency. */
#define RL_PD_ACTION_BYTES 88u
#ifdef CLT_FUDAN_VXYZ
#define RL_ACTOR_OBSERVATION_SIZE 25u
#else
#define RL_ACTOR_OBSERVATION_SIZE 27u
#endif
typedef struct { float position, velocity, effort, kp, kd; } RL_PDTarget;
typedef struct {
    uint8_t contract[32];
    float lower[6], upper[6], velocity_limit[6], effort_limit[6];
    float kp_limit[6], kd_limit[6];
} RL_PDConfig;
typedef struct {
    float joint_offset[4], joint_scale[4], target_margin;
    float wheel_scale, action_wheel_limit, max_vx_step;
    float vx_min, vx_max, yaw_min, yaw_max, height_min, height_max;
    float clip_gyro, clip_gravity, clip_q, clip_dq, clip_velocity, clip_wheel, clip_action;
    float scale_gyro, scale_q, scale_dq, scale_velocity, scale_height;
} RL_ActorConfig;
typedef struct {
    RL_PDConfig config;
    RL_PDTarget target[6];
    float action[6], effort[6];
    uint32_t session, received_sequence, received_ms, timeout_ms;
    uint8_t have_command;
} RL_PD;
void RL_PDInit(RL_PD *pd, const RL_PDConfig *config);
int RL_PDAcceptAction(RL_PD *pd, const RL_ActorConfig *actor, const uint8_t packet[RL_PD_ACTION_BYTES],
                     uint32_t received_ms, uint32_t timeout_ms);
void RL_PDBuildObservation(const RL_ActorConfig *actor, const float feedback[18],
                          const float command[3], const float previous_action[6], float observation[RL_ACTOR_OBSERVATION_SIZE]);
int RL_PDCompute(RL_PD *pd, const float q[6], const float dq[6], uint32_t now);
#endif
