#include "rl_pd.h"
#include <string.h>
#include <math.h>
#include <float.h>

static uint32_t u32(const uint8_t *p) {
    return (uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24);
}
static float f32(const uint8_t *p) { float f; uint32_t u=u32(p); memcpy(&f,&u,4); return f; }
static int finite_float(float f) { return f>=-FLT_MAX && f<=FLT_MAX; }
static int newer(uint32_t a,uint32_t b) { uint32_t d=a-b; return d && d<0x80000000u; }
static float clamp(float value, float low, float high) {
    return fmaxf(low, fminf(value, high));
}
static float clip(float value, float bound) { return clamp(value, -bound, bound); }
void RL_PDInit(RL_PD *pd, const RL_PDConfig *config)
{
    memset(pd, 0, sizeof(*pd));
    pd->config = *config;
}

/* UART framing, source age and local permission are validated by HostLink.
 * An Actor packet only carries normalized actions. Gains and motor modes are local. */
int RL_PDAcceptAction(RL_PD *pd, const RL_ActorConfig *actor, const uint8_t packet[RL_PD_ACTION_BYTES],
                     uint32_t received_ms, uint32_t timeout_ms)
{
    const RL_PDConfig *config = &pd->config;
    uint32_t session = u32(packet + 48), sequence = u32(packet + 8);
    RL_PDTarget targets[6] = {0};
    float effective[6];
    uint8_t i, leg = 0u;
    if (!session || (session == pd->session && !newer(sequence, pd->received_sequence))) return 0;
    for (i = 0u; i < 6u; ++i) {
        float action = f32(packet + 60u + 4u*i);
        if (!finite_float(action)) return 0;
        targets[i].kp = config->kp_limit[i];
        targets[i].kd = config->kd_limit[i];
        if (i == 2u || i == 5u) {
            effective[i] = clip(action, actor->action_wheel_limit);
            targets[i].velocity = effective[i] * actor->wheel_scale;
        } else {
            float offset = actor->joint_offset[leg], scale = actor->joint_scale[leg];
#ifdef CLT_FUDAN_VXYZ
            effective[i] = clip(action, actor->clip_action);
            targets[i].position = offset + scale * effective[i];
#else
            float low = fmaxf(config->lower[i] + actor->target_margin, offset - scale);
            float high = fminf(config->upper[i] - actor->target_margin, offset + scale);
            targets[i].position = clamp(offset + scale * clip(action, 1.f), low, high);
            effective[i] = (targets[i].position - offset) / scale;
#endif
            ++leg;
        }
    }
    memcpy(pd->target, targets, sizeof(targets));
    memcpy(pd->action, effective, sizeof(effective));
    pd->session = session;
    pd->received_sequence = sequence;
    pd->received_ms = received_ms;
    pd->timeout_ms = timeout_ms;
    pd->have_command = 1u;
    return 1;
}

void RL_PDBuildObservation(const RL_ActorConfig *actor, const float feedback[18],
                           const float command[3], const float previous_action[6], float observation[RL_ACTOR_OBSERVATION_SIZE])
{
    uint8_t i;
#ifdef CLT_FUDAN_VXYZ
    static const uint8_t leg_col[4] = {0,1,3,4};
    for (i = 0u; i < 3u; ++i) {
        observation[i] = feedback[i] * actor->scale_gyro;
        observation[3u+i] = feedback[3u+i];
    }
    observation[6] = command[0] * actor->scale_velocity;
    observation[7] = command[1] * actor->scale_gyro;
    observation[8] = command[2] * actor->scale_height;
    for (i = 0u; i < 4u; ++i) {
        observation[9u+i] = (feedback[6u+i] - actor->joint_offset[i]) * actor->scale_q;
        observation[13u+leg_col[i]] = feedback[10u+i] * actor->scale_dq;
    }
    observation[15] = feedback[16] * actor->scale_dq;
    observation[18] = feedback[17] * actor->scale_dq;
    for (i = 0u; i < 6u; ++i)
        observation[19u+i] = clip(previous_action[i], actor->clip_action);
#else
    for (i = 0u; i < 3u; ++i) {
        observation[i] = clip(feedback[i], actor->clip_gyro) * actor->scale_gyro;
        observation[3u+i] = clip(feedback[3u+i], actor->clip_gravity);
    }
    observation[6] = command[0] * actor->scale_velocity;
    observation[7] = command[1] * actor->scale_gyro;
    observation[8] = command[2] * actor->scale_height;
    for (i = 0u; i < 4u; ++i) {
        observation[9u+i] = clip(feedback[6u+i] - actor->joint_offset[i], actor->clip_q) * actor->scale_q;
        observation[13u+i] = clip(feedback[10u+i], actor->clip_dq) * actor->scale_dq;
    }
    for (i = 0u; i < 2u; ++i) {
        observation[17u+i] = clip(feedback[14u+i], actor->clip_velocity) * actor->scale_velocity;
        observation[19u+i] = clip(feedback[16u+i], actor->clip_wheel) * actor->scale_dq;
    }
    for (i = 0u; i < 6u; ++i)
        observation[21u+i] = clip(previous_action[i], actor->clip_action);
#endif
}
static int feedback_valid(const RL_PD *pd, const float q[6], const float dq[6])
{
    uint8_t i;
    for (i = 0u; i < 6u; ++i) {
        if (!finite_float(q[i]) || !finite_float(dq[i])) return 0;
#ifdef CLT_FUDAN_VXYZ
        /* Leg bounds constrain individual efforts below, not RL entry. */
        if (i != 2u && i != 5u) continue;
#endif
        if (q[i] < pd->config.lower[i] || q[i] > pd->config.upper[i]) return 0;
    }
    return 1;
}

static int calculate_effort(RL_PD *pd, const RL_PDTarget targets[6],
                            const float q[6], const float dq[6])
{
    uint8_t i;
    for (i = 0u; i < 6u; ++i) {
        const RL_PDTarget *t = &targets[i];
        float limit = pd->config.effort_limit[i];
        float value = t->kp * (t->position-q[i]) + t->kd * (t->velocity-dq[i]) + t->effort;
        if (!finite_float(value)) return 0;
#ifdef CLT_FUDAN_VXYZ
        /* CAD coordinates: allow recovery, never push farther out of range. */
        if (i != 2u && i != 5u &&
            ((q[i] <= pd->config.lower[i] && value < 0.f) ||
             (q[i] >= pd->config.upper[i] && value > 0.f)))
            value = 0.f;
#endif
        pd->effort[i] = fmaxf(-limit, fminf(limit, value));
    }
    return 1;
}

int RL_PDCompute(RL_PD *pd, const float q[6], const float dq[6], uint32_t now)
{
    return pd->have_command && (uint32_t)(now-pd->received_ms) <= pd->timeout_ms &&
        feedback_valid(pd, q, dq) && calculate_effort(pd, pd->target, q, dq);
}
