"""Bidirectional latency on the STM32 observation and NX action paths."""
import math

import torch

from .fudan_flat_env import FudanFlatEnv
from .fudan_flat_policy import proprioception
from .leg_control import LEG_ACTION_COLUMNS
from .robustness import DelayHistory


class FudanDelayedFlatEnv(FudanFlatEnv):
    def __init__(self, cfg, mass_profile, *, domain_randomization=True):
        super().__init__(cfg, mass_profile, domain_randomization=domain_randomization)
        if cfg.decimation != 2 or not math.isclose(self.physics_dt, .005):
            raise ValueError("This latency profile requires 5 ms physics and a 10 ms policy period")
        rng = torch.Generator(device=self.device).manual_seed(cfg.seed + 1)
        ages = torch.randint(3, (self.num_envs, 2), device=self.device, generator=rng)
        self.observation_age, self.action_age = ages.unbind(1)
        self.observation_queue = DelayHistory(self.num_envs, 25, 2, device=self.device)
        self.action_queue = DelayHistory(self.num_envs, 6, 2, device=self.device)
        self.delivered_request = torch.zeros_like(self.requests)
        self.pending_reset_ids = None
        counts = torch.bincount(3 * self.observation_age + self.action_age, minlength=9)
        self.readback.update(sensor_delay_ms=(self.observation_age * 5).tolist(),
                             action_delay_ms=(self.action_age * 5).tolist(),
                             delay_levels_ms=[0, 5, 10], observation_by_action_counts=counts.reshape(3, 3).tolist())

    def _packet(self, q):
        data = self._robot.data
        return proprioception(data.root_ang_vel_b, data.projected_gravity_b, self._commands[:, :3],
                              (q - self.zero)[:, LEG_ACTION_COLUMNS], self.motor_velocity, self.delivered_request)

    def _reset_idx(self, ids):
        if ids is None:
            ids = self._robot._ALL_INDICES
        super()._reset_idx(ids)
        self.delivered_request[ids] = 0.
        self.action_queue.reset(ids, self.delivered_request[ids])
        self.pending_reset_ids = ids

    def _drive_request(self, q):
        # At the midpoint, sample the MCU state before accepting the next action.
        # Policy boundaries are sampled after integration in _policy_frame.
        if self._sim_step_counter % self.cfg.decimation == 0:
            self.observation_queue.push(self._packet(q))
        self.action_queue.push(self.requests)
        self.delivered_request = self.action_queue.read(self.action_age)
        return self.delivered_request

    def _policy_frame(self, clean):
        packet = self._packet(self.motor_positions())
        if self.pending_reset_ids is not None:
            self.observation_queue.reset(self.pending_reset_ids, packet[self.pending_reset_ids])
            self.pending_reset_ids = None
        self.observation_queue.push(packet)
        return self.observation_queue.read(self.observation_age)
