# UART8 motion communication check

This project sends diagnostic frames independently of the motor tasks. Received
frames only update communication counters; they cannot command motors. Existing
motor motion, remote control and protection code is unchanged.

- UART8, PE1 TX -> host RX, PE0 RX <- host TX, common GND.
- 2000000 baud, 8 data bits, no parity, 1 stop bit, no hardware flow control.
- MCU sends one 64-byte STATUS every 5 ms (nominally 200 Hz), without a handshake.
- Host may send 64-byte TEST frames at 200 Hz concurrently. This is a 200 Hz
  motion interference check, not a full 2 Mbps line-rate saturation benchmark.
- Frames are binary. Serial tools must show hexadecimal rather than text.

All multi-byte values are little endian. Each frame is exactly 64 bytes:

| Offset | Bytes | Meaning |
| --- | --- | --- |
| 0 | 4 | ASCII `UTST` (`55 54 53 54`) |
| 4 | 1 | Version `01` |
| 5 | 1 | `01` host TEST; `02` MCU STATUS |
| 6 | 2 | Length `40 00` (64) |
| 8 | 4 | Sender sequence number; increment each transmission attempt |
| 12 | 4 | Sender uptime in milliseconds, modulo 2^32 |
| 16 | 4 | STATUS: last valid host sequence; `ffffffff` before reception |
| 20 | 4 | STATUS: valid TEST frame count |
| 24 | 4 | STATUS: TEST CRC error count |
| 28 | 4 | STATUS: missing host sequences after first valid TEST |
| 32 | 4 | STATUS: duplicate/backward sequence count (also counts host restarts) |
| 36 | 4 | STATUS: RX queue drops |
| 40 | 4 | STATUS: UART/DMA error callback count |
| 44 | 4 | STATUS: TX skipped because UART was busy |
| 48 | 4 | STATUS: failed TX starts |
| 52 | 4 | STATUS: RX recovery attempts, successful or unsuccessful |
| 56 | 4 | STATUS: age of last valid TEST in ms; `ffffffff` before reception |
| 60 | 4 | CRC-32/ISO-HDLC of bytes 0..59, matching Python `zlib.crc32` |

In a host TEST, bytes 16..59 may contain any test pattern. They are checked by
CRC but are never interpreted as motor commands. For example, the host can build
a TEST with Python (serial port opening and transmission are left to the user):

```python
import struct, zlib
def make_test(seq, uptime_ms):
    body = struct.pack('<4sBBHII', b'UTST', 1, 1, 64,
                       seq & 0xffffffff, uptime_ms & 0xffffffff)
    body += bytes((seq + i) & 255 for i in range(44))
    return body + struct.pack('<I', zlib.crc32(body) & 0xffffffff)
```

Host reception must accumulate a byte stream, search for `UTST`, validate
version/kind/length and CRC, and handle split or concatenated frames. Do not
assume one serial read equals one frame. Check MCU STATUS sequence gaps, CRC
errors and inter-frame timing on the host. Confirm the echoed host sequence and
RX count keep advancing. Monitor `HostLinkStats` in Keil for additional RX byte,
header error, TX success and last HAL error counters. An unplugged host TX wire
does not stop autonomous STATUS; the RX age keeps growing instead.

Counters reset on MCU boot and otherwise accumulate (32-bit wrap allowed).
Missing sequences before the first valid frame are unknowable. A host restart
resets the sequence baseline after counting the backward jump. Count an RX
recovery, UART error or queue drop as a diagnostic event even if traffic resumes.
RX uses the existing normal-DMA + IDLE model; continuous gapless host flooding
can expose its rearm window and is distinct from the 200 Hz check.

Only source/static review was performed. Compilation, flash/download, reset,
debugger operations and motion/communication execution remain user operations.


## Physical quantities added2026-11-15

Kind1 TEST and kind2 diagnostics remain64 bytes. A separate kind3 physical
frame is192 bytes, version1, same `UTST` magic and little-endian integers/float32.
Its CRC32 covers bytes0..187 and is stored at188..191. It is sent every5ms,
2ms out of phase with diagnostics. Both streams are autonomous, no handshake.
Each kind has its own sequence incremented on every send attempt. One TX DMA
buffer is shared only after HAL reports READY; busy sends are counted/skipped.
RX remains TEST-only and cannot send anything to motors.

| Offset | Bytes | Field / units |
| --- | --- | --- |
| 0 | 4 | UTST |
| 4 | 1 | version1 |
| 5 | 1 | kind3 physical |
| 6 | 2 | total length192 |
| 8 | 4 | physical stream sequence |
| 12 | 4 | send uptime ms |
| 16 | 4 | per-source validity bits |
| 20 | 4 | IMU producer update ms |
| 24 | 16 | joint ID1,2,3,4 producer update ms |
| 40 | 8 | wheel CAN2 0x202,0x201 producer update ms |
| 48 | 4 | vx estimator update ms |
| 52 | 4 | RC decode update ms |
| 56 | 12 | INS_attitude.gyro[0..2], rad/s, native corrected INS axes |
| 68 | 12 | INS_attitude.roll,pitch,yaw, deg; native field names |
| 80 | 16 | INS_attitude.q[0..3], w,x,y,z, unnormalized source values |
| 96 | 12 | INS_attitude.accel[0..2], m/s^2 |
| 108 | 16 | lkmotor[0..3].angle, deg after existing encoder offset |
| 124 | 16 | lkmotor[0..3].speed, existing driver value (CAN int16 /6), deg/s after confirmed motor reduction6 |
| 140 | 8 | wheel motor RPM, CAN2 0x202 then0x201, native signs |
| 148 | 8 | vx=Real_real_xdot m/s; vy unavailable0 with valid bit CLEAR |
| 156 | 8 | RC ch0,ch1,ch2,ch3 raw uint16 |
| 164 | 4 | RC sA,s1,s2,sD raw uint8 |
| 168 | 8 | joint ID1..4 raw encoder words uint16 |
| 176 | 8 | joint ID1..4 original CAN speed words int16, before driver /6 |
| 184 | 4 | confirmation mask: bit0 ID mapping, bit1 speed reduction6; currently3, not sign/zero approval |
| 188 | 4 | CRC32 |

Validity: bit0 gyro/RPY; bit1 quaternion norm0.9..1.1; bit2 acceleration;
bits4..7 joint ID1..4 (LB,LL,RL,RB); bits8..9 wheel CAN0x202/0x201; bit10 vx;
bit11 vy (currently alwaysCLEAR); bit12 RC online. Other bits0.
A bit requires a recorded producer update within30ms and finite numeric values.
This is cache/update freshness, NOT motor permission or verified physical axes.
IMU timestamps mark attitude-update completion. CAN and RC timestamps mark queue
processing/decode completion, not hardware capture/IRQ arrival. Do not use them
to claim complete sensor-to-host latency or to certify an output control loop.

Each source publishes a coherent cache only after its actual update. Reading or
sending that cache never changes the update timestamp. A vx estimate is valid
only in the branch that actually updates the Kalman filter; a reset/forced-zero
value is not marked as a measured velocity. No vy estimator is fabricated.
Current EKF calls its rotation-about-X angle `pitch` and about-Y angle `roll`;
keep these source labels for Watch comparison. User confirmed ID1..4=LB,LL,RL,RB and speed reduction6. Actor order LB,LL,RB,RL
therefore uses IDs1,2,4,3. NX can derive output rad/s from the original CAN speed
word as word/6*pi/180 without the driver integer division truncation. Body-axis
remapping, joint angle zero/sign and wheel output conversion remain pending.
IMU_Param_Correction and all motor/INS algorithms remain unchanged.

New watch counters: HostLinkStats.telemetry_frames, telemetry_skipped,
telemetry_errors. The original counters remain for the64-byte diagnostic stream.
NX receive-only command (no HELLO/STOP/ACTION/inference):

```bash
./run_nx.sh observe-physical --port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5C7B018519-if00 --baudrate 2000000 --duration 30 --output physical.json
```

The first real-hardware test requires the user to build/download this source
and Run. Source edits or successful CPU tests do not prove that the MCU is
already sending physical frames.
