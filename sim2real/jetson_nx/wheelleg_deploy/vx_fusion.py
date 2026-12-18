"""Compare longitudinal velocity fusion against the Fudan encoder on UTST captures."""

import argparse
import csv
import math
from pathlib import Path
import struct
import sys

import numpy as np

from .fudan_policy import FudanPolicy
from .serial_probe import PhysicalTelemetryCodec, decode_physical_telemetry
from .wire import newer32


WHEEL_RADIUS_M = 0.06
IMU_TO_BODY_ROLL_RAD = math.radians(3.393507719)
GRAVITY_M_S2 = 9.80665
SOURCE_MAX_AGE_MS = 30
RESET_GAP_MS = 100
WHEEL_WEIGHT = 0.65
WHEEL_STD_M_S = 0.06
ENCODER_STD_M_S = 0.10
ACCEL_STD_M_S2 = 0.50
JERK_VARIANCE = 5.0
BIAS_WALK_VARIANCE = 0.0025
VELOCITY_MEASUREMENT = np.array([1., 0., 0.])
ACCEL_MEASUREMENT = np.array([0., 1., 1.])
JOINT_SPEED_COLUMNS = [13, 14, 16, 17]


def age_ms(tick, source):
    return (tick - source) & 0xffffffff


def forward_acceleration(telemetry):
    """Remove gravity and rotate the native INS forward axis as in HostLink_Init."""
    quat = np.array(telemetry["quaternion_wxyz"])
    w, x, y, z = quat / np.linalg.norm(quat)
    gx = 2. * (w * y - x * z)
    gy = -2. * (w * x + y * z)
    gz = 2. * (x * x + y * y) - 1.
    _, ay, az = np.array(telemetry["accel_m_s2"]) + GRAVITY_M_S2 * np.array([gx, gy, gz])
    return float(math.cos(IMU_TO_BODY_ROLL_RAD) * ay - math.sin(IMU_TO_BODY_ROLL_RAD) * az)


def wheel_odometry(observation):
    wheel_speeds = observation[[15, 18]] * (20. * WHEEL_RADIUS_M)
    eligible = (observation[5] < -0.966
                and abs(observation[:3]).max() * 4. < 0.30
                and abs(observation[JOINT_SPEED_COLUMNS]).max() * 20. < 0.35
                and abs(wheel_speeds[0] - wheel_speeds[1]) < 0.15)
    return float(wheel_speeds.mean()), eligible


def velocity_observation(encoder_vx, wheel_vx, wheel_used):
    weight = WHEEL_WEIGHT if wheel_used else 0.
    velocity = weight * wheel_vx + (1. - weight) * encoder_vx
    # Encoder and wheel odometry share measurements. A convex blend and the
    # fully correlated variance bound avoid an independent double update.
    std = weight * WHEEL_STD_M_S + (1. - weight) * ENCODER_STD_M_S
    return velocity, std


class LongitudinalFilter:
    """State in SI units is forward velocity, acceleration and accelerometer bias."""

    def __init__(self):
        self.state = np.zeros(3)
        self.covariance = np.diag([ENCODER_STD_M_S**2, 1., 0.25])

    def predict(self, seconds):
        transition = np.array([[1., seconds, 0.], [0., 1., 0.], [0., 0., 1.]])
        process_noise = JERK_VARIANCE * np.array([
            [seconds**3 / 3., seconds**2 / 2., 0.],
            [seconds**2 / 2., seconds, 0.],
            [0., 0., 0.],
        ])
        process_noise[2, 2] = BIAS_WALK_VARIANCE * seconds
        self.state = transition @ self.state
        self.covariance = transition @ self.covariance @ transition.T + process_noise

    def update(self, measurement, model, std):
        projected = self.covariance @ model
        variance = std**2
        gain = projected / (model @ projected + variance)
        self.state += gain * (measurement - model @ self.state)
        residual = np.eye(3) - np.outer(gain, model)
        self.covariance = residual @ self.covariance @ residual.T + variance * np.outer(gain, gain)


class FusionReplay:
    def __init__(self, policy, *, use_acceleration=True):
        self.policy = policy
        self.use_acceleration = use_acceleration
        self.telemetry = None
        self.reset()

    def reset(self):
        self.policy.reset()
        self.filter = LongitudinalFilter()
        self.last_tick = self.last_imu_tick = self.last_wheel_ticks = None

    def observe(self, frame):
        kind = frame[5]
        if kind == 3:
            self.telemetry = decode_physical_telemetry(frame)
        if kind != 10:
            return None
        tick, = struct.unpack_from("<I", frame, 12)
        ready, = struct.unpack_from("<I", frame, 48)
        observation = np.array(struct.unpack_from("<25f", frame, 52), dtype=np.float32)
        if ready != 1 or not np.isfinite(observation).all():
            self.reset()
            return None
        elapsed = age_ms(tick, self.last_tick) if self.last_tick is not None else 0
        if self.last_tick is not None and elapsed == 0:
            return None
        if elapsed > RESET_GAP_MS:
            self.reset()
        self.policy.observe(observation, tick)
        self.policy.predict()
        encoder_vx = float(self.policy.velocity_m_s[0])

        wheel_vx, wheel_eligible = wheel_odometry(observation)
        telemetry = self.telemetry
        valid = telemetry["valid"] if telemetry is not None else {}
        times = telemetry["source_updated_ms"] if telemetry is not None else {}
        wheel_ticks = (times.get("wheel_can202"), times.get("wheel_can201"))
        # First pass uses wheel odometry in quiet, upright motion. Wheel contact
        # itself is not measured by the capture used for this version.
        wheel_used = (all(valid.get("wheels", (False, False)))
                      and all(age_ms(tick, source) <= SOURCE_MAX_AGE_MS for source in wheel_ticks)
                      and wheel_ticks != self.last_wheel_ticks
                      and wheel_eligible)
        velocity_measurement, velocity_std = velocity_observation(encoder_vx, wheel_vx, wheel_used)
        if self.last_tick is None:
            self.filter.state[0] = velocity_measurement
        else:
            self.filter.predict(elapsed / 1000.)

        imu_tick = times.get("imu")
        acceleration = None
        if (self.use_acceleration and valid.get("accel") and valid.get("quaternion")
                and age_ms(tick, imu_tick) <= SOURCE_MAX_AGE_MS
                and (self.last_imu_tick is None or newer32(imu_tick, self.last_imu_tick))):
            acceleration = forward_acceleration(telemetry)
            self.last_imu_tick = imu_tick
            if abs(acceleration) <= 12.:
                self.filter.update(acceleration, ACCEL_MEASUREMENT, ACCEL_STD_M_S2)
            else:
                acceleration = None
        self.filter.update(velocity_measurement, VELOCITY_MEASUREMENT, velocity_std)
        self.last_tick = tick
        if wheel_used:
            self.last_wheel_ticks = wheel_ticks
        return dict(
            tick_ms=tick, command_vx_m_s=float(observation[6] / 2.),
            encoder_vx_m_s=encoder_vx, wheel_vx_m_s=wheel_vx, wheel_used=bool(wheel_used),
            accel_used_m_s2=acceleration, imu_age_ms=age_ms(tick, imu_tick) if acceleration is not None else None,
            fused_vx_m_s=float(self.filter.state[0]), accel_bias_m_s2=float(self.filter.state[2]),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", help="Raw received UTST recording, or '-' for a recorded byte stream on stdin")
    parser.add_argument("--bundle", type=Path, required=True, help="Matching Fudan Actor/encoder bundle")
    parser.add_argument("--output", type=Path, required=True, help="New CSV destination")
    parser.add_argument("--without-acceleration", action="store_true", help="Compare using only the two velocity sources")
    args = parser.parse_args()
    replay = FusionReplay(FudanPolicy(args.bundle), use_acceleration=not args.without_acceleration)
    codec = PhysicalTelemetryCodec()
    with (open(args.capture, "rb") if args.capture != "-" else sys.stdin.buffer) as source:
        with args.output.open("x", newline="", buffering=1) as output:
            writer = None
            for chunk in iter(lambda: source.read1(65536), b""):
                for frame in codec.feed(chunk):
                    row = replay.observe(frame)
                    if row is None:
                        continue
                    if writer is None:
                        writer = csv.DictWriter(output, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
            if writer is None:
                raise SystemExit("No ready Fudan observations found")


if __name__ == "__main__":
    main()
