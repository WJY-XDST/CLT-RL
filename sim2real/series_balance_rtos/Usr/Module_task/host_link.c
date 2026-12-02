#include "host_link.h"
#include "../../control/WBR.h"
#include "../../control/rl_pd_config.h"
#include <string.h>
#include <float.h>
#include <math.h>

#if HOST_LINK_ACTOR_PERIOD_MS != CLT_ACTOR_OBSERVATION_PERIOD_MS
#error Actor observation period and the generated contract disagree
#endif

/* Retain references to observations across the existing action age budget. */
#define ACTOR_HISTORY_SIZE (HOST_LINK_FRESH_MS / HOST_LINK_ACTOR_PERIOD_MS + 2u)

/* Match this project's ARMCC5 absolute AXI-SRAM allocation convention.
 * Whole 32-byte cache lines; separate RX/TX buffers, accessible by DMA1.
 * RX: 0x24008000..0x240080ff; TX: 0x24008100..0x240081bf. */
static uint8_t rx_dma[HOST_LINK_RX_BYTES] __attribute__((at(0x24008000)));
static uint8_t tx_dma[HOST_LINK_TELEMETRY_BYTES] __attribute__((at(0x24008100)));
UART_RxBuffer HostLink_rx_buffer = {rx_dma, HOST_LINK_RX_BYTES};
StaticQueue_t HostLink_RxQueueControl;
uint8_t HostLink_RxQueueStorage[HOST_LINK_QUEUE_DEPTH * sizeof(HostLink_RxMessage)];
volatile HostLink_Stats HostLinkStats;

static const uint8_t magic[4] = {'U', 'T', 'S', 'T'};
static HostLink_RxMessage isr_message, task_message;
static uint8_t frame[RL_PD_ACTION_BYTES], have_rx;
static uint16_t frame_used;
static uint32_t tx_sequence;
static uint32_t telemetry_sequence;
static uint32_t current_sequence;
enum { MOTOR_COMMAND_CURRENT = 1u, MOTOR_COMMAND_SPEED = 2u };
typedef struct {
    uint32_t tx_ms, rx_ms;
    int16_t command, feedback;
    uint8_t mode, feedback_seen;
} HostLink_MotorCurrent;
/* ID1, ID2, ID3, ID4, left wheel (0x202), right wheel (0x201). */
static HostLink_MotorCurrent motor_current[6];
typedef struct {
    float gyro[3], rpy[3], quaternion[4], accel[3];
    float joint_angle[4], joint_speed[4], wheel_rpm[2], vx;
    float command_height_m;
    uint16_t encoder[4], channels[4];
    int16_t feedback_speed[4];
    uint8_t switches[4], remote_online, vx_valid;
    uint16_t seen;
    uint32_t imu_ms, joint_ms[4], wheel_ms[2], vx_ms, remote_ms;
} HostLink_Physical;
static HostLink_Physical physical;
static const uint8_t joint_id[4] = {0, 1, 3, 2}, leg_column[4] = {0, 1, 3, 4};
static const float joint_zero[4] = {.4124286489f, -.5168675610f, -.4124286489f, .5168675610f};
static float attitude_axes[3][3], applied_action[6];
static float last_forward_mps;
static uint32_t actor_sequence, last_forward_ms;
static struct {uint32_t sequence, tick, sample_ms; uint8_t valid;} observation_history[ACTOR_HISTORY_SIZE];
static struct {uint8_t bytes[RL_PD_ACTION_BYTES]; uint32_t timestamp, lifetime, sequence;} mailbox;
static uint32_t consumed;
static RL_PD actor;

static StackType_t host_stack[384];
static StaticTask_t host_tcb;
static TaskHandle_t host_task;

static uint32_t get_u32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void put_u32(uint8_t *p, uint32_t value)
{
    p[0] = (uint8_t)value; p[1] = (uint8_t)(value >> 8);
    p[2] = (uint8_t)(value >> 16); p[3] = (uint8_t)(value >> 24);
}

static void put_u16(uint8_t *p, uint16_t value)
{
    p[0] = (uint8_t)value; p[1] = (uint8_t)(value >> 8);
}

static void put_float(uint8_t *p, float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    put_u32(p, bits);
}

static uint8_t finite_values(const float *values, uint8_t count)
{
    uint8_t i;
    for (i = 0; i < count; ++i)
        if (!(values[i] >= -FLT_MAX && values[i] <= FLT_MAX)) return 0;
    return 1;
}

void HostLink_RecordIMU(const float gyro[3], const float rpy_deg[3],
                       const float quaternion_wxyz[4], const float accel[3], uint32_t sample_ms)
{
    if (!gyro || !rpy_deg || !quaternion_wxyz || !accel) return;
    taskENTER_CRITICAL();
    memcpy(physical.gyro, gyro, sizeof(physical.gyro));
    memcpy(physical.rpy, rpy_deg, sizeof(physical.rpy));
    memcpy(physical.quaternion, quaternion_wxyz, sizeof(physical.quaternion));
    memcpy(physical.accel, accel, sizeof(physical.accel));
    physical.imu_ms = sample_ms; physical.seen |= 1u;
    taskEXIT_CRITICAL();
}

void HostLink_RecordJoint(uint8_t index, float angle_deg, float driver_speed,
                         uint16_t encoder, int16_t feedback_speed_word,
                         int16_t feedback_current, uint32_t sample_ms)
{
    if (index >= 4u) return;
    taskENTER_CRITICAL();
    physical.joint_angle[index] = angle_deg; physical.joint_speed[index] = driver_speed;
    physical.encoder[index] = encoder; physical.feedback_speed[index] = feedback_speed_word;
    physical.joint_ms[index] = sample_ms; physical.seen |= (uint16_t)(1u << (index + 1u));
    motor_current[index].feedback = feedback_current;
    motor_current[index].rx_ms = sample_ms;
    motor_current[index].feedback_seen = 1u;
    taskEXIT_CRITICAL();
}

void HostLink_RecordWheel(uint8_t index, float motor_rpm, int16_t feedback_current, uint32_t sample_ms)
{
    if (index >= 2u) return;
    taskENTER_CRITICAL();
    physical.wheel_rpm[index] = motor_rpm; physical.wheel_ms[index] = sample_ms;
    physical.seen |= (uint16_t)(1u << (index + 5u));
    motor_current[index+4u].feedback = feedback_current;
    motor_current[index+4u].rx_ms = sample_ms;
    motor_current[index+4u].feedback_seen = 1u;
    taskEXIT_CRITICAL();
}

void HostLink_RecordCanCommand(uint32_t id, const uint8_t data[8], uint32_t sample_ms)
{
    uint8_t i;
    HostLink_MotorCurrent *motor;
    if (id == 0x200u) {
        taskENTER_CRITICAL();
        for (i = 0u; i < 2u; ++i) {
            uint8_t start = 2u - 2u*i; /* CAN ID 0x202 precedes 0x201 in UART data. */
            motor = &motor_current[i+4u];
            motor->command = (int16_t)(((uint16_t)data[start] << 8) | data[start+1u]);
            motor->mode = MOTOR_COMMAND_CURRENT;
            motor->tx_ms = sample_ms;
        }
        taskEXIT_CRITICAL();
    } else if (id >= 0x141u && id <= 0x144u && (data[0] == 0xa1u || data[0] == 0xa2u)) {
        motor = &motor_current[id-0x141u];
        taskENTER_CRITICAL();
        motor->mode = data[0] == 0xa1u ? MOTOR_COMMAND_CURRENT : MOTOR_COMMAND_SPEED;
        motor->command = (int16_t)((uint16_t)data[4] | ((uint16_t)data[5] << 8));
        if (motor->mode == MOTOR_COMMAND_SPEED) motor->command = 0;
        motor->tx_ms = sample_ms;
        taskEXIT_CRITICAL();
    }
}

void HostLink_RecordVelocity(float vx, uint8_t valid, uint32_t sample_ms)
{
    taskENTER_CRITICAL();
    physical.vx_valid = valid;
    if (valid) {
        physical.vx = vx; physical.vx_ms = sample_ms; physical.seen |= 128u;
    }
    taskEXIT_CRITICAL();
}

void HostLink_RecordRemote(const uint16_t channels[4], const uint8_t switches[4],
                          uint8_t online, uint32_t sample_ms)
{
    if (!channels || !switches) return;
    taskENTER_CRITICAL();
    physical.command_height_m = WBR_UpdateHeightCommand(
        physical.command_height_m, physical.channels[0], sample_ms - physical.remote_ms,
        online && physical.remote_online);
    memcpy(physical.channels, channels, sizeof(physical.channels));
    memcpy(physical.switches, switches, sizeof(physical.switches));
    physical.remote_online = online; physical.remote_ms = sample_ms; physical.seen |= 256u;
    taskEXIT_CRITICAL();
}

/* Snapshot existing feedback without changing its sources or RC state. */
static uint8_t actor_feedback(const HostLink_Physical *s, uint32_t now, float values[18], uint32_t *stamp)
{
    const float rad = .01745329251994329577f;
    const float wheel_scale = 6.2831853071795864769f*17.f/(60.f*268.f);
    uint32_t age, oldest = now-s->imu_ms;
    float gravity[3], q[4], inv, norm = 0.f;
    uint8_t i, j;
    if ((s->seen & 0x7fu) != 0x7fu || oldest > HOST_LINK_FRESH_MS ||
        !finite_values(s->gyro, 3) || !finite_values(s->quaternion, 4)) return 0u;
    for (i = 0u; i < 4u; ++i) norm += s->quaternion[i]*s->quaternion[i];
    if (!(norm >= .81f && norm <= 1.21f)) return 0u;
    inv = 1.f/sqrtf(norm);
    for (i = 0u; i < 4u; ++i) q[i] = s->quaternion[i]*inv;
    gravity[0] = 2.f*(q[0]*q[2]-q[1]*q[3]);
    gravity[1] = -2.f*(q[0]*q[1]+q[2]*q[3]);
    gravity[2] = 2.f*(q[1]*q[1]+q[2]*q[2])-1.f;
    for (i = 0u; i < 3u; ++i) {
        values[i] = values[3u+i] = 0.f;
        for (j = 0u; j < 3u; ++j) {
            values[i] += attitude_axes[i][j]*s->gyro[j];
            values[3u+i] += attitude_axes[i][j]*gravity[j];
        }
    }
    for (i = 0u; i < 4u; ++i) {
        uint8_t id = joint_id[i];
        age = now-s->joint_ms[id];
        if (age > oldest) oldest = age;
        values[6u+i] = joint_zero[i]-s->joint_angle[id]*rad;
        values[10u+i] = -s->feedback_speed[id]*rad/6.f;
    }
    for (i = 0u; i < 2u; ++i) {
        age = now-s->wheel_ms[i];
        if (age > oldest) oldest = age;
        values[16u+i] = s->wheel_rpm[i]*wheel_scale*(i ? 1.f : -1.f);
    }
    values[14] = 0.f; values[15] = 0.f;
    if (s->vx_valid && now-s->vx_ms <= HOST_LINK_FRESH_MS) {
        values[14] = s->vx;
        age = now-s->vx_ms;
        if (age > oldest) oldest = age;
    }
    *stamp = now-oldest;
    return oldest <= HOST_LINK_FRESH_MS && finite_values(values, 18);
}

void HostLink_RLEfforts(uint8_t enabled, uint32_t now_ms, float efforts[6])
{
    /* This routine has one caller, the original joint output task. */
    static HostLink_Physical sample;
    static uint8_t packet[RL_PD_ACTION_BYTES];
    float feedback[18], q[6] = {0}, dq[6] = {0};
    float action[6] = {0};
    uint8_t i, pending = 0u;
    uint32_t stamp, received = 0u, lifetime = 0u;
    memset(efforts, 0, 6u*sizeof(float));
    taskENTER_CRITICAL();
    if (enabled) {
        sample = physical;
        if (mailbox.sequence != consumed) {
            consumed = mailbox.sequence;
            memcpy(packet, mailbox.bytes, sizeof(packet));
            received = mailbox.timestamp;
            lifetime = mailbox.lifetime;
            pending = 1u;
        }
    } else {
        consumed = mailbox.sequence;
        actor.have_command = 0u;
    }
    taskEXIT_CRITICAL();
    if (enabled && actor_feedback(&sample, now_ms, feedback, &stamp)) {
        if (pending && now_ms-received <= lifetime)
            RL_PDAcceptAction(&actor, &clt_actor_config, packet, received, lifetime);
        for (i = 0u; i < 4u; ++i) {
            q[leg_column[i]] = feedback[6u+i];
            dq[leg_column[i]] = feedback[10u+i];
        }
        dq[2] = feedback[16]; dq[5] = feedback[17];
        if (RL_PDCompute(&actor, q, dq, now_ms)) {
            memcpy(efforts, actor.effort, sizeof(action));
            memcpy(action, actor.action, sizeof(action));
        }
    }
    taskENTER_CRITICAL();
    memcpy(applied_action, action, sizeof(action));
    taskEXIT_CRITICAL();
}

static void cache_action(const uint8_t *packet, uint32_t tick)
{
    uint32_t sequence = get_u32(packet+52), index = sequence % ACTOR_HISTORY_SIZE;
    uint32_t age = tick-observation_history[index].sample_ms;
    if (memcmp(packet+16, clt_pd_config.contract, 32) || !observation_history[index].valid ||
        sequence != observation_history[index].sequence ||
        get_u32(packet+56) != observation_history[index].tick || age > HOST_LINK_FRESH_MS) return;
    taskENTER_CRITICAL();
    memcpy(mailbox.bytes, packet, RL_PD_ACTION_BYTES);
    mailbox.timestamp = tick;
    mailbox.lifetime = HOST_LINK_FRESH_MS-age;
    ++mailbox.sequence;
    taskEXIT_CRITICAL();
}

/* CRC-32/ISO-HDLC, matching Python zlib.crc32, over bytes 0..59. */
static uint32_t crc32(const uint8_t *data, uint16_t size)
{
    uint32_t crc = 0xffffffffu;
    uint16_t i;
    uint8_t bit;
    for (i = 0; i < size; ++i) {
        crc ^= data[i];
        for (bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ ((crc & 1u) ? 0xedb88320u : 0u);
    }
    return crc ^ 0xffffffffu;
}

void HostLink_Init(void)
{
    const float rx = 3.393507719f*.01745329251994329577f;
    const float ry = 2.723619461f*.01745329251994329577f;
    const float cx = cosf(rx), sx = sinf(rx), cy = cosf(ry), sy = sinf(ry);
    attitude_axes[0][1] = cx;  attitude_axes[0][2] = -sx;
    attitude_axes[1][0] = -cy; attitude_axes[1][1] = -sy*sx; attitude_axes[1][2] = -sy*cx;
    attitude_axes[2][0] = -sy; attitude_axes[2][1] = cy*sx;  attitude_axes[2][2] = cy*cx;
    last_forward_mps = 0.f;
    last_forward_ms = HAL_GetTick() - HOST_LINK_ACTOR_PERIOD_MS;
    actor_sequence = consumed = 0;
    memset(observation_history, 0, sizeof(observation_history));
    memset(&mailbox, 0, sizeof(mailbox));
    memset(applied_action, 0, sizeof(applied_action));
    RL_PDInit(&actor, &clt_pd_config);
    memset((void *)&HostLinkStats, 0, sizeof(HostLinkStats));
    frame_used = 0;
    have_rx = 0;
    tx_sequence = 0;
    telemetry_sequence = 0;
    current_sequence = 0;
    memset(&physical, 0, sizeof(physical));
    physical.command_height_m = WBR_InitialHeightCommand();
    memset(motor_current, 0, sizeof(motor_current));
}

uint8_t HostLink_RxCallback(uint8_t *data, uint16_t size)
{
    if (data == NULL || size == 0 || size > HOST_LINK_RX_BYTES) return 1;
    isr_message.size = size;
    isr_message.received_ms = HAL_GetTick();
    memcpy(isr_message.data, data, size); /* Own the bytes before DMA reuses them. */
    HostLinkStats.rx_bytes += size;
    if (xQueueSendFromISR(uart8.g_xQueueUart, &isr_message, NULL) != pdPASS) {
        ++HostLinkStats.rx_queue_drops;
        return 1;
    }
    return 0;
}

void HostLink_ErrorFromISR(uint32_t error)
{
    ++HostLinkStats.uart_errors;
    HostLinkStats.last_uart_error = error;
    uart8.RxStatus = HAL_ERROR; /* RX-only recovery is deferred to the task. */
}

/* Retain a complete or partial next header after a corrupt/invalid frame. */
static void resync(void)
{
    uint16_t i, n;
    for (i = 1; i < frame_used; ++i) {
        n = frame_used - i;
        if (n > sizeof(magic)) n = sizeof(magic);
        if (memcmp(frame + i, magic, n) == 0) {
            frame_used -= i;
            memmove(frame, frame + i, frame_used);
            return;
        }
    }
    frame_used = 0;
}

static void receive_bytes(const HostLink_RxMessage *message)
{
    uint16_t i, size;
    uint32_t seq, delta;
    for (i = 0; i < message->size; ++i) {
        if (frame_used < sizeof(magic)) {
            if (message->data[i] == magic[frame_used])
                frame[frame_used++] = message->data[i];
            else {
                frame_used = (message->data[i] == magic[0]) ? 1u : 0u;
                if (frame_used) frame[0] = magic[0];
            }
            continue;
        }
        frame[frame_used++] = message->data[i];
        if (frame_used >= 8u) {
            size = frame[5] == 1u ? HOST_LINK_FRAME_BYTES :
                   frame[5] == 8u ? RL_PD_ACTION_BYTES : 0u;
            if (frame[4] != 1 || !size || frame[6] != size || frame[7] != 0) {
                ++HostLinkStats.rx_header_errors;
                resync();
                continue;
            }
            if (frame_used < size) continue;
            if (get_u32(frame + size - 4u) != crc32(frame, size - 4u)) {
                ++HostLinkStats.rx_crc_errors;
                resync();
                continue;
            }
            if (frame[5] == 8u) {
                cache_action(frame, message->received_ms);
                frame_used = 0;
                continue;
            }
            seq = get_u32(frame + 8);
            if (have_rx) {
                delta = seq - HostLinkStats.last_rx_seq;
                if (delta == 0 || delta >= 0x80000000u)
                    ++HostLinkStats.rx_seq_errors; /* Duplicate, reorder or host restart. */
                else if (delta > 1)
                    HostLinkStats.rx_lost += delta - 1u;
            }
            HostLinkStats.last_rx_seq = seq;
            HostLinkStats.last_rx_ms = message->received_ms;
            ++HostLinkStats.rx_frames;
            have_rx = 1;
            frame_used = 0;
        }
    }
}

static void send_status(uint32_t now_ms)
{
    UART_TxBuffer tx = {tx_dma, HOST_LINK_FRAME_BYTES};
    uint32_t seq = tx_sequence++;
    /* A DMA buffer must stay immutable until the previous TX completes. */
    if (huart8.gState != HAL_UART_STATE_READY) {
        ++HostLinkStats.tx_skipped;
        return;
    }
    memcpy(tx_dma, magic, sizeof(magic));
    tx_dma[4] = 1; tx_dma[5] = 2; /* Device STATUS kind 2. */
    tx_dma[6] = HOST_LINK_FRAME_BYTES; tx_dma[7] = 0;
    put_u32(tx_dma + 8, seq);
    put_u32(tx_dma + 12, now_ms);
    put_u32(tx_dma + 16, have_rx ? HostLinkStats.last_rx_seq : 0xffffffffu);
    put_u32(tx_dma + 20, HostLinkStats.rx_frames);
    put_u32(tx_dma + 24, HostLinkStats.rx_crc_errors);
    put_u32(tx_dma + 28, HostLinkStats.rx_lost);
    put_u32(tx_dma + 32, HostLinkStats.rx_seq_errors);
    put_u32(tx_dma + 36, HostLinkStats.rx_queue_drops);
    put_u32(tx_dma + 40, HostLinkStats.uart_errors);
    put_u32(tx_dma + 44, HostLinkStats.tx_skipped);
    put_u32(tx_dma + 48, HostLinkStats.tx_errors);
    put_u32(tx_dma + 52, HostLinkStats.rx_restarts);
    put_u32(tx_dma + 56, have_rx ? now_ms - HostLinkStats.last_rx_ms : 0xffffffffu);
    put_u32(tx_dma + 60, crc32(tx_dma, 60));
    if (UART_Send(&uart8, &tx) == HAL_OK)
        ++HostLinkStats.tx_frames;
    else
        ++HostLinkStats.tx_errors;
}

/* Kind3 contains source-native physical values, never motor requests.
 * Source timestamps are preserved; packing an old sample does not refresh it. */
static void send_telemetry(uint32_t now_ms)
{
    HostLink_Physical sample;
    UART_TxBuffer tx = {tx_dma, HOST_LINK_TELEMETRY_BYTES};
    uint32_t flags = 0u, seq = telemetry_sequence++;
    float norm2 = 0.f;
    uint8_t i, imu_fresh;
    if (huart8.gState != HAL_UART_STATE_READY) {
        ++HostLinkStats.telemetry_skipped;
        return;
    }
    taskENTER_CRITICAL();
    sample = physical;
    taskEXIT_CRITICAL();
    imu_fresh = (sample.seen & 1u) && (uint32_t)(now_ms - sample.imu_ms) <= HOST_LINK_FRESH_MS;
    if (imu_fresh && finite_values(sample.gyro, 3) && finite_values(sample.rpy, 3)) flags |= 1u;
    for (i = 0; i < 4; ++i) norm2 += sample.quaternion[i] * sample.quaternion[i];
    if (imu_fresh && finite_values(sample.quaternion, 4) && norm2 >= .81f && norm2 <= 1.21f) flags |= 2u;
    if (imu_fresh && finite_values(sample.accel, 3)) flags |= 4u;
    for (i = 0; i < 4; ++i)
        if ((sample.seen & (1u << (i + 1u))) &&
            (uint32_t)(now_ms - sample.joint_ms[i]) <= HOST_LINK_FRESH_MS &&
            finite_values(&sample.joint_angle[i], 1) && finite_values(&sample.joint_speed[i], 1))
            flags |= 1u << (i + 4u);
    for (i = 0; i < 2; ++i)
        if ((sample.seen & (1u << (i + 5u))) &&
            (uint32_t)(now_ms - sample.wheel_ms[i]) <= HOST_LINK_FRESH_MS &&
            finite_values(&sample.wheel_rpm[i], 1)) flags |= 1u << (i + 8u);
    if ((sample.seen & 128u) && sample.vx_valid &&
        (uint32_t)(now_ms - sample.vx_ms) <= HOST_LINK_FRESH_MS && finite_values(&sample.vx, 1)) flags |= 1u << 10;
    /* bit11 (vy) stays clear: no lateral estimator exists in this source. */
    if ((sample.seen & 256u) && sample.remote_online &&
        (uint32_t)(now_ms - sample.remote_ms) <= HOST_LINK_FRESH_MS) flags |= 1u << 12;
    memset(tx_dma, 0, HOST_LINK_TELEMETRY_BYTES);
    memcpy(tx_dma, magic, sizeof(magic));
    tx_dma[4] = 1; tx_dma[5] = 3;
    put_u16(tx_dma + 6, HOST_LINK_TELEMETRY_BYTES);
    put_u32(tx_dma + 8, seq); put_u32(tx_dma + 12, now_ms);
    put_u32(tx_dma + 16, flags); put_u32(tx_dma + 20, sample.imu_ms);
    for (i = 0; i < 4; ++i) put_u32(tx_dma + 24 + 4*i, sample.joint_ms[i]);
    for (i = 0; i < 2; ++i) put_u32(tx_dma + 40 + 4*i, sample.wheel_ms[i]);
    put_u32(tx_dma + 48, sample.vx_ms); put_u32(tx_dma + 52, sample.remote_ms);
    for (i = 0; i < 3; ++i) {
        put_float(tx_dma + 56 + 4*i, sample.gyro[i]);
        put_float(tx_dma + 68 + 4*i, sample.rpy[i]);
        put_float(tx_dma + 96 + 4*i, sample.accel[i]);
    }
    for (i = 0; i < 4; ++i) {
        put_float(tx_dma + 80 + 4*i, sample.quaternion[i]);
        put_float(tx_dma + 108 + 4*i, sample.joint_angle[i]);
        put_float(tx_dma + 124 + 4*i, sample.joint_speed[i]);
        put_u16(tx_dma + 156 + 2*i, sample.channels[i]);
        tx_dma[164+i] = sample.switches[i];
        put_u16(tx_dma + 168 + 2*i, sample.encoder[i]);
        put_u16(tx_dma + 176 + 2*i, (uint16_t)sample.feedback_speed[i]);
    }
    for (i = 0; i < 2; ++i) put_float(tx_dma + 140 + 4*i, sample.wheel_rpm[i]);
    put_float(tx_dma + 148, sample.vx);
    /* User2026-11-15: ID1..4=LB,LL,RL,RB; motor speed reduction6.
     * Mask bits0/1 confirm those facts ONLY. Physical signs/zeros still unverified. */
    put_u32(tx_dma + 184, 3u);
    /* vy at152 remains0 with its validity bit clear. */
    put_u32(tx_dma + 188, crc32(tx_dma, 188));
    if (UART_Send(&uart8, &tx) == HAL_OK) ++HostLinkStats.telemetry_frames;
    else ++HostLinkStats.telemetry_errors;
}

static uint8_t send_actor_observation(uint32_t now_ms)
{
    UART_TxBuffer tx = {tx_dma, HOST_LINK_ACTOR_BYTES};
    HostLink_Physical sample;
    float action[6], feedback[18], cmd[3], obs[RL_ACTOR_OBSERVATION_SIZE] = {0};
    uint32_t sequence, stamp = 0;
    uint8_t i, valid;
    if (huart8.gState != HAL_UART_STATE_READY) return 0u;
    taskENTER_CRITICAL();
    now_ms = HAL_GetTick();
    sample = physical;
    memcpy(action, applied_action, sizeof(action));
    taskEXIT_CRITICAL();
    if (sample.remote_online) {
        cmd[0] = WBR_ForwardSpeedCommand(sample.channels[3], last_forward_mps, now_ms - last_forward_ms);
        cmd[1] = WBR_YawRateCommand(sample.channels[2]);
    } else {
        last_forward_mps = 0.f;
        cmd[0] = 0.f;
        cmd[1] = 0.f;
    }
    cmd[2] = sample.command_height_m;
    valid = actor_feedback(&sample, now_ms, feedback, &stamp);
    if (valid) RL_PDBuildObservation(&clt_actor_config, feedback, cmd, action, obs);
    sequence = actor_sequence++;
    memcpy(tx_dma, magic, 4);
    tx_dma[4] = 1u; tx_dma[5] = HOST_LINK_ACTOR_KIND;
    put_u16(tx_dma+6, HOST_LINK_ACTOR_BYTES);
    put_u32(tx_dma+8, sequence);
    put_u32(tx_dma+12, now_ms);
    memcpy(tx_dma+16, clt_pd_config.contract, 32);
    put_u32(tx_dma+48, valid);
    for (i = 0u; i < RL_ACTOR_OBSERVATION_SIZE; ++i) put_float(tx_dma+52u+4u*i, obs[i]);
    put_u32(tx_dma+HOST_LINK_ACTOR_BYTES-4u, crc32(tx_dma, HOST_LINK_ACTOR_BYTES-4u));
    if (UART_Send(&uart8, &tx) == HAL_OK) {
        i = (uint8_t)(sequence % ACTOR_HISTORY_SIZE);
        observation_history[i].sequence = sequence;
        observation_history[i].tick = now_ms;
        observation_history[i].sample_ms = stamp;
        observation_history[i].valid = valid;
        if (valid) {
            last_forward_mps = cmd[0];
            last_forward_ms = now_ms;
        }
        return 1u;
    }
    return 0u;
}

static uint8_t send_motor_current(void)
{
    HostLink_MotorCurrent sample[6];
    UART_TxBuffer tx = {tx_dma, HOST_LINK_CURRENT_BYTES};
    uint32_t now;
    uint8_t i;
    if (huart8.gState != HAL_UART_STATE_READY) return 0u;
    taskENTER_CRITICAL();
    now = HAL_GetTick();
    memcpy(sample, motor_current, sizeof(sample));
    taskEXIT_CRITICAL();
    memset(tx_dma, 0, HOST_LINK_CURRENT_BYTES);
    memcpy(tx_dma, magic, sizeof(magic));
    tx_dma[4] = 1u; tx_dma[5] = 9u;
    put_u16(tx_dma + 6, HOST_LINK_CURRENT_BYTES);
    put_u32(tx_dma + 8, current_sequence);
    put_u32(tx_dma + 12, now);
    for (i = 0u; i < 6u; ++i) {
        uint8_t *entry = tx_dma + 16u + 16u*i;
        put_u32(entry, sample[i].tx_ms);
        put_u32(entry + 4u, sample[i].rx_ms);
        put_u16(entry + 8u, (uint16_t)sample[i].command);
        put_u16(entry + 10u, (uint16_t)sample[i].feedback);
        entry[12] = sample[i].mode;
        entry[13] = sample[i].feedback_seen;
    }
    put_u32(tx_dma + HOST_LINK_CURRENT_BYTES-4u, crc32(tx_dma, HOST_LINK_CURRENT_BYTES-4u));
    if (UART_Send(&uart8, &tx) != HAL_OK) return 0u;
    ++current_sequence;
    return 1u;
}

static void host_link_task(void *argument)
{
    TickType_t last_wake = xTaskGetTickCount();
    uint32_t now, last_tx = HAL_GetTick() - HOST_LINK_PERIOD_MS;
    uint32_t last_telemetry = HAL_GetTick() - (HOST_LINK_PERIOD_MS - 2u);
    uint32_t last_actor = HAL_GetTick() - (HOST_LINK_ACTOR_PERIOD_MS - 4u);
    uint32_t last_recovery = HAL_GetTick() - 10u;
    uint32_t last_current = HAL_GetTick();
    uint8_t budget, actor_pending = 0u;
    (void)argument;
    for (;;) {
        now = HAL_GetTick();
        if (uart8.RxStatus != HAL_OK && (uint32_t)(now - last_recovery) >= 10u) {
            last_recovery = now;
            /* Exclude UART8/RX-DMA IRQs while repairing RX state; never abort TX. */
            taskENTER_CRITICAL();
            uart8.RxStatus = HAL_UART_AbortReceive(&huart8);
            if (uart8.RxStatus == HAL_OK)
                UART_ENABLE_IT(&uart8, &HostLink_rx_buffer);
            taskEXIT_CRITICAL();
            frame_used = 0;
            ++HostLinkStats.rx_restarts; /* Attempts, including failed attempts. */
        }
        /* Bound work even under host flooding, then block for a tick. */
        for (budget = 0; budget < HOST_LINK_QUEUE_DEPTH; ++budget) {
            if (xQueueReceive(uart8.g_xQueueUart, &task_message, 0) != pdPASS) break;
            receive_bytes(&task_message);
        }
        now = HAL_GetTick();
        if ((uint32_t)(now - last_tx) >= HOST_LINK_PERIOD_MS) {
            last_tx = now;
            send_status(now); /* Independent of any received frame. */
        }
        if ((uint32_t)(now - last_telemetry) >= HOST_LINK_PERIOD_MS) {
            last_telemetry = now;
            send_telemetry(now); /* 2ms phase offset from the64-byte diagnostic. */
        }
        if ((uint32_t)(now-last_actor) >= HOST_LINK_ACTOR_PERIOD_MS) {
            last_actor += ((now-last_actor)/HOST_LINK_ACTOR_PERIOD_MS)*HOST_LINK_ACTOR_PERIOD_MS;
            actor_pending = 1u;
        }
        /* Coalesce releases and sample when TX succeeds. The original priority
         * and timing of status and physical telemetry stay above the Actor. */
        if (actor_pending && send_actor_observation(now)) actor_pending = 0u;
        if (!actor_pending && (uint32_t)(now-last_current) >= HOST_LINK_CURRENT_PERIOD_MS &&
            send_motor_current()) last_current = now;
        vTaskDelayUntil(&last_wake, pdMS_TO_TICKS(1));
    }
}

BaseType_t HostLink_StartTask(void)
{
    if (host_task != NULL) return pdPASS;
    /* Same priority as existing motor tasks; no dynamic heap allocation. */
    host_task = xTaskCreateStatic(host_link_task, "uart8_link", 384, NULL,
                                 tskIDLE_PRIORITY, host_stack, &host_tcb);
    return host_task != NULL ? pdPASS : pdFAIL;
}
