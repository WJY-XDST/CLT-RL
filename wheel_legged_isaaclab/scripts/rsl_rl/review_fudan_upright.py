"""Stationary-command replay from the geometrically grounded upright reset."""
import torch

from wheel_legged_gym_isaaclab.fudan_flat_env import FudanFlatEnv
from wheel_legged_gym_isaaclab.fudan_recovery_env import add_ground_load_sensors

HEIGHTS = (.27, .30, .32)


class UprightReviewEnv(FudanFlatEnv):
    def _setup_scene(self):
        super()._setup_scene()
        add_ground_load_sensors(self)

    def _resample_commands_for(self, ids):
        self._commands[ids, :2] = 0.
        self._commands[ids, 2] = self._commands.new_tensor(HEIGHTS)[ids % len(HEIGHTS)]
        self._target_lin_vel_x[ids] = 0.
        self._command_resample_step[ids] = self.common_step_counter

    def _reset_idx(self, ids):
        if ids is None:
            ids = self._robot._ALL_INDICES
        super()._reset_idx(ids)
        from_rest = ids[(ids // len(HEIGHTS)) % 2 == 0]
        if len(from_rest):
            self._robot.write_root_velocity_to_sim(self.requests.new_zeros((len(from_rest), 6)), from_rest)


@torch.inference_mode()
def review_upright(env, network):
    network.eval()
    obs, _ = env.reset()
    ids = env._robot._ALL_INDICES
    expected = env._commands.detach().clone()
    assert torch.equal(expected[:, :2], torch.zeros_like(expected[:, :2]))
    torch.testing.assert_close(expected[:, 2], expected.new_tensor(HEIGHTS)[ids % len(HEIGHTS)])
    weights = env._robot.root_physx_view.get_masses().sum(1).to(env.device) * 9.81
    alive = torch.ones_like(ids, dtype=torch.bool)
    diagnostics, valid, joint_speed = [], [], []
    peak_joint_speed = torch.zeros((env.num_envs, 4), device=env.device)
    for tick in range(1, round(6. / env.step_dt) + 1):
        actions, _ = network.act_inference(obs['policy'], obs['history'])
        obs, _, done, timeout, _ = env.step(actions)
        alive &= ~(done | timeout)
        speed = env.motor_velocity[:, [0, 1, 3, 4]].abs()
        peak_joint_speed = torch.maximum(peak_joint_speed, torch.where(alive[:, None], speed, 0.))
        if tick <= round(5. / env.step_dt):
            continue
        data = env._robot.data
        forces = {name: sensor.data.force_matrix_w[:, 0, 0, 2].clamp_min(0.)
                  for name, sensor in env.ground_sensors.items()}
        left, right = forces['LW_link'] / weights, forces['RW_link'] / weights
        legs = sum(forces[k] for k in env.cfg.leg_body_names) / weights
        height = data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
        error = height - expected[:, 2]
        tilt = data.projected_gravity_b[:, :2].abs().amax(1)
        vx = env.velocity_truth[:, 0].abs()
        yaw = data.root_ang_vel_b[:, 2].abs()
        posture = (data.projected_gravity_b[:, 2] < 0.) & (tilt < .1392)
        support = (left >= .05) & (right >= .05) & (left + right >= .9)
        clear = (legs <= .05) & (forces['base_link'] <= env.cfg.base_contact_force_threshold)
        checks = torch.stack((posture, support, clear, error.abs() <= .035, vx <= .15, yaw <= .2), 1)
        valid.append(checks & alive[:, None])
        diagnostics.append(torch.stack((height, error.abs(), vx, yaw, left + right, legs), 1))
        joint_speed.append(speed)
    torch.testing.assert_close(env._commands, expected)
    passed = torch.stack(valid).all(dim=0)
    metrics = torch.stack(diagnostics)
    speed = torch.stack(joint_speed)
    trials = []
    starts = ('rest', 'training_reset_velocity') if env.domain_randomization else ('rest',)
    for i, label in enumerate(starts):
        for j, height_cmd in enumerate(HEIGHTS):
            mask = ids % len(HEIGHTS) == j
            if env.domain_randomization:
                mask &= (ids // len(HEIGHTS)) % 2 == i
            if not mask.any():
                continue
            survivors = mask & alive
            means = metrics[:, survivors].mean(dim=(0, 1)).tolist() if survivors.any() else [None] * 6
            q95 = torch.quantile(speed[:, survivors].reshape(-1, 4), .95, dim=0).tolist() if survivors.any() else None
            trials.append(dict(start=label, target_m=height_cmd, count=int(mask.sum()),
                success=int((mask & passed.all(dim=1)).sum()), resets=int((mask & ~alive).sum()),
                tail_counts_by_gate=dict(zip(('tilt','wheel_load','leg_base_clear','height','vx','yaw'),
                                            passed[mask].sum(0).tolist())),
                tail_mean_height_m=means[0], tail_height_mae_m=means[1],
                tail_mean_abs_vx_m_s=means[2], tail_mean_abs_yaw_rad_s=means[3],
                tail_wheels_mean_load_fraction=means[4], tail_legs_mean_load_fraction=means[5],
                tail_leg_joint_abs_speed_p95_rad_s=q95,
                leg_joint_abs_speed_peak_rad_s=peak_joint_speed[mask].amax(0).tolist()))
    return dict(trials=trials, duration_s=6, final_continuous_s=1, reset=env.reset_readback,
                joint_order=['LB','LL','RB','RL'], nominal_kg=env.readback['nominal_total_kg'],
                actual_mass_range_kg=[float(weights.min()/9.81),float(weights.max()/9.81)],
                thresholds=dict(tilt_component_deg=8, wheel_min_each_bw=.05, wheel_min_sum_bw=.9,
                    legs_max_bw=.05, base_max_N=env.cfg.base_contact_force_threshold,
                    height_error_m=.035, abs_vx_m_s=.15, abs_yaw_rad_s=.2))
