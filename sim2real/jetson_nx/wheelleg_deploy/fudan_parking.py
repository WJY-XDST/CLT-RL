"""Command trim for stationary height changes and straight forward motion."""
import math

import numpy as np

from .alignment import leg_geometry


class ParkingDriftCorrection:
    def __init__(self, config):
        self.wheel_radius = float(config['wheel_radius_m'])
        self.hip_z = float(config['hip_z_m'])
        self.joint_zero = np.asarray(config['joint_zero_rad'], dtype=np.float32)
        self.geometry = dict(five_bar_geometry=config['five_bar_geometry'])
        if (not 0. < self.wheel_radius < .2 or not math.isfinite(self.hip_z)
                or self.joint_zero.shape != (4,) or not np.isfinite(self.joint_zero).all()):
            raise ValueError('Invalid parking geometry calibration')
        leg_geometry(self.joint_zero.tolist(), self.geometry)
        self.filtered = np.zeros(3, dtype=np.float32)
        self.offset = np.zeros(2, dtype=np.float32)
        self.applied_offset = np.zeros(2, dtype=np.float32)
        forward_trim_enabled = config.get('forward_trim_enabled', True)
        if not isinstance(forward_trim_enabled, bool):
            raise ValueError('forward_trim_enabled must be a boolean')
        self.limit = np.asarray([.09 if forward_trim_enabled else 0., .25], dtype=np.float32)
        # Per 10 ms update. Older vehicle configs used 0.014 on both axes.
        gain = config.get('forward_integral_gain', .014)
        if type(gain) not in (float, int) or not 0. <= gain <= .014:
            raise ValueError('forward_integral_gain must be between 0 and 0.014')
        self.integral_gain = np.asarray([gain, .014], dtype=np.float32)
        self.command_scale = np.asarray([2., .25], dtype=np.float32)
        self.alpha = -math.expm1(-.01 / .20)
        self.corrected_frames = 0
        self.reset()

    def reset(self):
        self.filtered.fill(0.)
        self.clear_offset()
        self.previous_height = None
        self.last_tick = None

    def clear_offset(self):
        self.offset.fill(0.)
        self.applied_offset.fill(0.)
        self.quiet_ticks = 0
        self.have_trim = False
        self.holding_height_trim = False
        self.mode = None

    @property
    def active(self):
        return self.mode is not None

    @staticmethod
    def action_applied(frame):
        # The MCU reports the six actions it actually used, or zeros when its
        # local RL drive is off. Receiving valid sensors alone is insufficient.
        return np.max(np.abs(frame[19:25])) > 1.e-6

    def observe(self, frame):
        if not self.action_applied(frame):
            self.clear_offset()

    def standing_geometry(self, frame, target_height):
        try:
            legs = leg_geometry((frame[9:13] + self.joint_zero).tolist(), self.geometry)
        except ValueError:
            return False
        for leg in legs:
            wheel_supported_height = self.wheel_radius - self.hip_z - leg['wheel_body_Z_m']
            if (abs(wheel_supported_height - target_height) > .045
                    or abs(leg['RL_body_relative_vertical_angle_deg']) > 25.):
                return False
        return True

    def update(self, frame, estimated_vx, tick):
        if tick is None or tick == self.last_tick:
            return
        self.last_tick = tick
        wheel_vx = (frame[15] + frame[18]) * 10. * self.wheel_radius
        gyro_z = frame[2] * 4.
        sensed = np.asarray([wheel_vx, estimated_vx, gyro_z], dtype=np.float32)
        self.filtered += self.alpha * (sensed - self.filtered)
        wheel_vx, _, gyro_z = self.filtered
        height = float(frame[8]) * .2
        fixed_height = self.previous_height is not None and abs(height - self.previous_height) < 1.e-6
        self.previous_height = height
        upright = np.max(np.abs(frame[3:5])) < .15 and frame[5] < -.95
        if not self.action_applied(frame) or not upright:
            self.clear_offset()
            return

        self.mode = None
        self.applied_offset.fill(0.)
        forward, yaw = frame[6:8]
        yaw_neutral = abs(yaw) < 1.e-6
        if abs(forward) >= 1.e-6 or not yaw_neutral:
            self.quiet_ticks = 0
            self.holding_height_trim = False
            if self.have_trim and forward > 0. and yaw_neutral:
                self.applied_offset[1] = self.offset[1]
                self.mode = 'forward_yaw'
                self.corrected_frames += 1
            return

        if self.have_trim and not fixed_height:
            self.holding_height_trim = True
        # Wheel feedback determines whether the vehicle is near rest. The
        # learned velocity estimate can carry a bias at zero command.
        settled = (fixed_height and abs(wheel_vx) <= .18 and abs(gyro_z) <= .25
                   and self.standing_geometry(frame, height))
        self.quiet_ticks = self.quiet_ticks + 1 if settled else 0
        if self.quiet_ticks >= 50:
            self.have_trim = True
            self.holding_height_trim = False
            self.offset -= self.integral_gain * self.filtered[[0, 2]]
            self.offset.clip(-self.limit, self.limit, out=self.offset)

        changing_height = self.holding_height_trim and abs(wheel_vx) < .18 and abs(gyro_z) <= .25
        if self.have_trim and (settled or changing_height):
            self.applied_offset[:] = self.offset
            self.mode = 'height_change' if changing_height else 'stationary'
            self.corrected_frames += 1

    def status(self):
        return dict(parking_active=self.active, parking_offset=self.applied_offset.tolist(),
                    parking_integral_gain=self.integral_gain.tolist(),
                    parking_mode=self.mode, parking_learned_offset=self.offset.tolist(),
                    parking_filtered_wheel_vx_m_s=float(self.filtered[0]),
                    parking_filtered_estimated_vx_m_s=float(self.filtered[1]),
                    parking_corrected_frames=self.corrected_frames)
