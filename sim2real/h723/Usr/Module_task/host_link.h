#ifndef HOST_LINK_H
#define HOST_LINK_H

#include "uart_base.h"

/* UART8: PE1 TX, PE0 RX, 2 Mbps 8N1; telemetry TX and validated Actor action RX. */
#define HOST_LINK_BAUD         2000000u
#define HOST_LINK_FRAME_BYTES  64u
#define HOST_LINK_RX_BYTES     256u
#define HOST_LINK_QUEUE_DEPTH  4u
#define HOST_LINK_PERIOD_MS    5u
#define HOST_LINK_TELEMETRY_BYTES 192u
#define HOST_LINK_FRESH_MS     30u
#ifdef CLT_FUDAN_VXYZ
#define HOST_LINK_ACTOR_KIND 10u
#define HOST_LINK_ACTOR_BYTES 156u
#define HOST_LINK_ACTOR_PERIOD_MS 10u
#else
#define HOST_LINK_ACTOR_KIND 7u
#define HOST_LINK_ACTOR_BYTES 164u
#define HOST_LINK_ACTOR_PERIOD_MS 5u
#endif
#define HOST_LINK_POLICY_PERIOD_MS 10u
#define HOST_LINK_CURRENT_BYTES 116u
#define HOST_LINK_CURRENT_PERIOD_MS 20u

typedef struct {
    uint16_t size;
    uint32_t received_ms;
    uint8_t data[HOST_LINK_RX_BYTES];
} HostLink_RxMessage;

typedef struct {
    uint32_t tx_frames, tx_skipped, tx_errors;
    uint32_t rx_frames, rx_bytes, rx_crc_errors, rx_header_errors;
    uint32_t rx_lost, rx_seq_errors, rx_queue_drops;
    uint32_t uart_errors, last_uart_error, rx_restarts;
    uint32_t last_rx_seq, last_rx_ms;
    uint32_t telemetry_frames, telemetry_skipped, telemetry_errors;
} HostLink_Stats;

extern volatile HostLink_Stats HostLinkStats; /* Keil watch; counters reset on boot. */
extern UART_RxBuffer HostLink_rx_buffer;
extern StaticQueue_t HostLink_RxQueueControl;
extern uint8_t HostLink_RxQueueStorage[HOST_LINK_QUEUE_DEPTH * sizeof(HostLink_RxMessage)];

void HostLink_Init(void);
/* Only the original joint task calls this, with its existing local mode gate. */
void HostLink_RLEfforts(uint8_t enabled, uint32_t now_ms, float efforts[6]);
/* Task-context producers publish only after a real sensor/estimator update.
 * INS values keep their native axes; joints are ID1..4, not CAD joint order.
 * wheel index0=CAN2 0x202, index1=CAN2 0x201. No output-shaft conversion here. */
void HostLink_RecordIMU(const float gyro[3], const float rpy_deg[3],
                        const float quaternion_wxyz[4], const float accel[3], uint32_t sample_ms);
void HostLink_RecordJoint(uint8_t index, float angle_deg, float driver_speed,
                          uint16_t encoder, int16_t feedback_speed_word,
                          int16_t feedback_current, uint32_t sample_ms);
void HostLink_RecordWheel(uint8_t index, float motor_rpm, int16_t feedback_current, uint32_t sample_ms);
/* Record the exact motor payload accepted by the FDCAN transmit queue. */
void HostLink_RecordCanCommand(uint32_t id, const uint8_t data[8], uint32_t sample_ms);
void HostLink_RecordVelocity(float vx, uint8_t valid, uint32_t sample_ms);
void HostLink_RecordRemote(const uint16_t channels[4], const uint8_t switches[4],
                           uint8_t online, uint32_t sample_ms);
uint8_t HostLink_RxCallback(uint8_t *data, uint16_t size);
void HostLink_ErrorFromISR(uint32_t error);
BaseType_t HostLink_StartTask(void);

#endif
