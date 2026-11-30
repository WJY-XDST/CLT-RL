"""Isaac Lab implementation of the EGA plane task for the measured closed-chain vehicle."""
import torch
from isaaclab.utils.math import quat_apply_inverse
from .fudan_flat_policy import proprioception, shift_history
from .joint_reset import closed_chain_pose
from .leg_control import LEG_ACTION_COLUMNS, joint_position_targets
from .reward_signals import VirtualLegOscillation
from .robot_model import MODEL
from .tasks.direct.wheel_legged_vmc_flat.wheel_legged_vmc_flat_env import WheelLeggedVMCFlatEnv


class FudanFlatEnv(WheelLeggedVMCFlatEnv):
    terminate_on_low_height = True

    def __init__(self, cfg, mass_profile, *, domain_randomization=True):
        super().__init__(cfg)
        n, dev = self.num_envs, self.device
        self.set_command_stage(small=False)
        self.history = torch.zeros(n, 5, 25, device=dev)
        self.reset_mask = torch.ones(n, dtype=torch.bool, device=dev)
        self.requests = torch.zeros(n, 6, device=dev)
        self.applied_torque = torch.zeros_like(self.requests)
        self.previous_requests = torch.zeros(n, 2, 6, device=dev)
        self.motor_sign = self.requests.new_tensor([1, 1, 1, 1, 1, -1])
        self.previous_q = self.motor_positions().clone()
        self.motor_velocity = torch.zeros_like(self.previous_q)
        self.previous_velocity = torch.zeros_like(self.previous_q)
        self.previous_position = self._robot.data.root_link_pos_w.clone()
        self.acceleration = torch.zeros_like(self.previous_q)
        self.velocity_truth = torch.zeros(n, 3, device=dev)
        self.body_gyro = self._robot.data.root_ang_vel_b.clone()
        self.body_gravity = self._robot.data.projected_gravity_b.clone()
        self.oscillation = VirtualLegOscillation(self._theta0, self.step_dt)
        for name in ('leg_oscillation_left', 'leg_oscillation_right'):
            self._episode_sums[name] = torch.zeros(n, device=dev)
        self.last_velocity_tick = -1
        self.domain_randomization = domain_randomization
        if domain_randomization:
            self._randomize_vehicle(mass_profile)
        else:
            self._randomize_vehicle(mass_profile, enabled=False)

    def motor_positions(self):
        return self._robot.data.joint_pos[:, self._torque_joint_ids] * self.motor_sign

    def _randomize_vehicle(self, mass_profile, *, enabled=True):
        robot, n = self._robot, self.num_envs
        view = robot.root_physx_view
        ids = torch.arange(n, dtype=torch.int32)
        base = robot.body_names.index('base_link')
        nominal = view.get_masses().clone()
        wanted = nominal.new_tensor([mass_profile['body_mass_properties'][name]['mass_kg'] for name in robot.body_names])
        torch.testing.assert_close(nominal, wanted.expand_as(nominal), atol=2.e-5, rtol=0.)
        torch.testing.assert_close(nominal.sum(1), torch.full_like(nominal[:, 0], 15.85), atol=2.e-5, rtol=0.)
        mass = nominal.clone()
        base_label = mass[:, base].clone()
        inertia = view.get_inertias().clone()
        com = view.get_coms().clone()
        material = view.get_material_properties().clone()
        if enabled:
            added = torch.empty(n).uniform_(-1., 2.)
            factors = torch.empty_like(nominal).uniform_(.9, 1.1)
            mass[:, base] += added
            # Upstream stores the critic label before the link mass multipliers.
            base_label = mass[:, base].clone()
            mass *= factors
            inertia *= factors.unsqueeze(-1)
            com[:, base, :3] += torch.empty(n, 3).uniform_(-.02, .02)
            friction = torch.empty(64).uniform_(.6, 1.4)[torch.randint(64, (n,))]
            restitution = torch.empty(n).uniform_(.6, 1.)
            material[..., :2] = friction[:, None, None]
            material[..., 2] = restitution[:, None]
            for setter, getter, values in ((view.set_masses, view.get_masses, mass),
                                           (view.set_inertias, view.get_inertias, inertia),
                                           (view.set_coms, view.get_coms, com),
                                           (view.set_material_properties, view.get_material_properties, material)):
                setter(values, ids)
                torch.testing.assert_close(getter(), values, rtol=1.e-5, atol=1.e-6)
        else:
            friction, restitution = material[:, 0, 0], material[:, 0, 2]
        self.refresh_privileged_physics()
        self._privileged_mass_deviation = (base_label - base_label.mean()).to(self.device)
        self.reference_bias = torch.zeros_like(self.requests)
        self.kp = self.requests.new_tensor([20, 20, 0, 20, 20, 0]).expand_as(self.requests).clone()
        self.kd = self.requests.new_tensor([1, 1, .2, 1, 1, .2]).expand_as(self.requests).clone()
        self.strength = torch.ones_like(self.requests)
        if enabled:
            self.reference_bias.uniform_(-.03, .03)
            self.kp *= torch.empty_like(self.requests).uniform_(.95, 1.05)
            self.kd *= torch.empty_like(self.requests).uniform_(.95, 1.05)
            self.strength.uniform_(.95, 1.05)
        self.zero = self._robot.data.default_joint_pos[:, self._torque_joint_ids] * self.motor_sign + self.reference_bias
        # Disable implicit position/velocity feedback; the explicit torque law below runs every 5 ms.
        for name in ('stiffness', 'damping'):
            getattr(robot, f'write_joint_{name}_to_sim')(torch.zeros_like(self.requests), joint_ids=self._torque_joint_ids)
            actual = getattr(view, 'get_dof_stiffnesses' if name == 'stiffness' else 'get_dof_dampings')()
            torch.testing.assert_close(actual[:, self._torque_joint_ids], torch.zeros_like(actual[:, self._torque_joint_ids]))
        # ImplicitActuator computes Isaac Lab's reward torque separately from the PhysX drive.
        for group in ('legs', 'wheels'):
            robot.actuators[group].stiffness.zero_()
            robot.actuators[group].damping.zero_()
        self.reset_positions = robot.data.default_joint_pos.clone()
        self.reset_height = torch.empty(n, device=self.device)
        positions, heights = [], []
        for angles in self.zero[:, list(LEG_ACTION_COLUMNS)].tolist():
            joint, legs = closed_chain_pose(angles, self.cfg.five_bar_geometry)
            positions.append([joint[name] for name in robot.joint_names])
            heights.append(max(self.cfg.wheel_radius - MODEL['hip_z'] - leg['wheel_z_m'] for leg in legs))
        self.reset_positions.copy_(self.requests.new_tensor(positions))
        self.reset_positions[:, self._wheel_joint_ids] = self.zero[:, [2, 5]] * self.motor_sign[[2, 5]]
        self.reset_height.copy_(self.requests.new_tensor(heights))
        self.readback = dict(body_names=robot.body_names, nominal_link_kg=nominal[0].tolist(),
                             nominal_total_kg=float(nominal[0].sum()), actual_total_kg=mass.sum(1).tolist(),
                             actual_link_mass_kg=mass.tolist(), reset_height_range_m=[min(heights), max(heights)],
                             friction_range=[float(friction.min()), float(friction.max())],
                             restitution_range=[float(restitution.min()), float(restitution.max())],
                             implicit_drives_zero=True, sensor_delay_ms=0, action_delay_ms=0,
                             domain_randomization_strength=float(enabled), observation_noise_enabled=enabled,
                             reset_velocity_half_range=.5 if enabled else 0.,
                             reference_bias_abs_max_rad=float(self.reference_bias.abs().max()),
                             motor_strength_range=[float(self.strength.min()), float(self.strength.max())])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self._record_reset_geometry()
        # BaseTask.reset first seeds the history with clean frames, then advances a zero-action policy step.
        self.history[:] = self.history[:, :1].clone()
        obs, _, _, _, extras = self.step(torch.zeros_like(self.requests))
        return obs, extras

    def _record_reset_geometry(self):
        wheel_ids, _ = self._robot.find_bodies(["LW_link", "RW_link"], preserve_order=True)
        wheel_z = self._robot.data.body_link_pos_w[:, wheel_ids, 2] - self.scene.env_origins[:, 2:3]
        clearance = wheel_z - self.cfg.wheel_radius
        height = self._robot.data.root_link_pos_w[:, 2] - self.scene.env_origins[:, 2]
        torch.testing.assert_close(height, self.reset_height, rtol=0., atol=.0001)
        self.reset_readback = dict(root_height_m=[float(height.min()), float(height.max())],
                                   lower_wheel_clearance_m=[float(clearance.amin(1).min()), float(clearance.amin(1).max())],
                                   upper_wheel_clearance_max_m=float(clearance.max()),
                                   sampled_height_command_m=[float(self._commands[:, 2].min()), float(self._commands[:, 2].max())])

    def set_command_stage(self, *, small):
        commands = self.cfg.commands
        self.forward_limit = .5 if small else 2.
        self.forward_ceiling = .5 if small else 2.5
        commands.ranges_lin_vel_x = (.1, self.forward_limit)
        commands.ranges_reverse_lin_vel_x = (-self.forward_limit, -.1)
        commands.ranges_ang_vel_yaw = (-.3, .3) if small else (-2., 2.)
        commands.ranges_height = (.27, .32) if small else (.23, .37)

    def _resample_commands_for(self, ids):
        draw = torch.rand(len(ids), 3, device=self.device)
        low, high = self.cfg.commands.ranges_height
        self._commands[ids, 0] = (2 * draw[:, 0] - 1) * self.forward_limit
        self._commands[ids, 1] = (2 * draw[:, 1] - 1) * self.cfg.commands.ranges_ang_vel_yaw[1]
        self._commands[ids, 2] = low + (high - low) * draw[:, 2]
        self._target_lin_vel_x[ids] = self._commands[ids, 0]
        self._command_resample_step[ids] = self.common_step_counter

    def _reset_idx(self, ids):
        if ids is None:
            ids = self._robot._ALL_INDICES
        if self.common_step_counter and self.common_step_counter % self.max_episode_length == 0 and len(ids):
            rewards = self.cfg.rewards
            linear = self._episode_sums['track_lin_vel'][ids].mean() / self.max_episode_length
            yaw = self._episode_sums['track_ang_vel'][ids].mean() / self.max_episode_length
            if linear > .7 * rewards.tracking_lin_vel * self.step_dt and yaw > .56 * rewards.tracking_ang_vel * self.step_dt:
                self.forward_limit = min(self.forward_ceiling, self.forward_limit + .1)
        last_request = self.requests[ids].clone()
        super()._reset_idx(ids)
        root = self._robot.data.default_root_state[ids].clone()
        root[:, :3] += self.scene.env_origins[ids]
        root[:, 2] = self.scene.env_origins[ids, 2] + self.reset_height[ids]
        root[:, 7:] = torch.empty_like(root[:, 7:]).uniform_(-.5, .5) if self.domain_randomization else 0.
        self._robot.write_root_link_state_to_sim(root, ids)
        self._robot.write_joint_state_to_sim(self.reset_positions[ids], torch.zeros_like(self.reset_positions[ids]), env_ids=ids)
        self.previous_q[ids] = self.reset_positions[ids][:, self._torque_joint_ids] * self.motor_sign
        self.motor_velocity[ids] = self.previous_velocity[ids] = 0.
        self.previous_position[ids] = root[:, :3]
        # EGA has already sampled the completed transition, including its velocity and
        # acceleration. reset_idx resets the displacement origin for the NEXT step.
        self.reset_mask[ids] = True
        self.previous_requests[ids] = 0.
        # EGA clears the two previous actions but its reset proprioception includes the current request.
        self.requests[ids] = last_request
        self.oscillation.reset(ids)

    def _read_motor_velocity(self, tick):
        if self.last_velocity_tick != tick:
            q = self.motor_positions()
            self.motor_velocity = ((q - self.previous_q + torch.pi) % (2 * torch.pi) - torch.pi) / self.physics_dt
            self.previous_q.copy_(q)
            self.last_velocity_tick = tick

    def _pre_physics_step(self, actions):
        self.requests.copy_(actions.clamp(-100., 100.))
        self._raw_actions.copy_(actions)
        # Preserve the existing reward's normalized effective-target signal.
        self._actions.copy_(actions.clamp(-4.5, 4.5))
        limits = self._robot.data.joint_pos_limits[:, self._leg_joint_ids]
        _, applied = joint_position_targets(actions[:, LEG_ACTION_COLUMNS], self.cfg.leg_joint_position_offset,
            self.cfg.leg_joint_position_scale, limits, self.cfg.leg_joint_target_limit_margin, action_clip=100., validate=False)
        self._actions[:, LEG_ACTION_COLUMNS] = applied

    def _apply_action(self):
        # DirectRLEnv increments the physics counter before each substep.
        self._read_motor_velocity(self._sim_step_counter - 1)
        q = self.motor_positions()
        request = self._drive_request(q)
        position_error = self.zero + .5 * request - q
        velocity_ref = torch.zeros_like(self.requests)
        velocity_ref[:, [2, 5]] = 10. * request[:, [2, 5]]
        torque = (self.kp * position_error + self.kd * (velocity_ref - self.motor_velocity)) * self.strength
        self.applied_torque = torque.clamp(-self._torque_limits, self._torque_limits)
        self._robot.set_joint_effort_target(self.applied_torque * self.motor_sign, joint_ids=self._torque_joint_ids)

    def _drive_request(self, q):
        return self.requests

    def _get_dones(self):
        self._read_motor_velocity(self._sim_step_counter)
        data = self._robot.data
        self.velocity_truth = quat_apply_inverse(data.root_quat_w, (data.root_link_pos_w - self.previous_position) / self.step_dt)
        self.body_gyro.copy_(data.root_ang_vel_b)
        self.body_gravity.copy_(data.projected_gravity_b)
        self.previous_position.copy_(data.root_link_pos_w)
        self.acceleration = (self.previous_velocity - self.motor_velocity) / self.step_dt
        self.previous_velocity.copy_(self.motor_velocity)
        self._base_height = data.root_pos_w[:, 2]
        self._resample_commands_for((self.episode_length_buf % 500 == 0).nonzero().flatten())
        fail = data.projected_gravity_b[:, 2] > -.1
        self._fail_buf = (self._fail_buf + 1) * fail
        fallen = self._fail_buf > 100
        self._termination_reasons = {'fallen': fallen}
        if self.terminate_on_low_height:
            height = self._base_height - self.scene.env_origins[:, 2]
            self._low_height_buf, low_height = self._advance_failure_counter(
                self._low_height_buf, height < self.cfg.min_root_height,
                self.cfg.low_height_terminal_time_s, inclusive=True, minimum_steps=1.0,
            )
            self._termination_reasons['low_height'] = low_height
            fallen = fallen | low_height
        return fallen, self.episode_length_buf > self.max_episode_length

    def _get_rewards(self):
        reward = super()._get_rewards()
        command = self._commands[:, :3]
        cost = self.oscillation.update(self._theta0_dot, command, self._five_bar_valid)
        for name, term in zip(('leg_oscillation_left', 'leg_oscillation_right'), (-.5 * self.step_dt * cost).unbind(1)):
            self._last_reward_terms[name] = term
            self._episode_sums[name] += term
            reward += term
        return reward

    def _clean_frame(self):
        joint_delta = (self.motor_positions() - self.zero)[:, LEG_ACTION_COLUMNS]
        return proprioception(self.body_gyro, self.body_gravity, self._commands[:, :3],
                               joint_delta, self.motor_velocity, self.requests)

    def _policy_frame(self, clean):
        return clean

    def _get_observations(self):
        data = self._robot.data
        clean = self._clean_frame()
        policy_frame = self._policy_frame(clean)
        frame = policy_frame
        if self.domain_randomization:
            noise = clean.new_tensor([.05]*6 + [0.]*3 + [.02]*4 + [.075]*6 + [0.]*6)
            frame = policy_frame + torch.empty_like(clean).uniform_(-1, 1) * noise
        self.history = shift_history(self.history, frame, policy_frame, self.reset_mask)
        height = ((data.root_pos_w[:, 2:3] - .5).clamp(-1, 1) * 5.).expand(-1, 77)
        critic = torch.cat((2*self.velocity_truth, clean, self.previous_requests.flatten(1), self.acceleration*.0025,
                            height, self.applied_torque*.05, self._privileged_mass_deviation[:, None], self._privileged_com_offset,
                            self.reference_bias, self._privileged_friction[:, None], self._privileged_restitution[:, None]), 1)
        self.previous_requests[:, 1] = self.previous_requests[:, 0]
        self.previous_requests[:, 0] = self.requests
        self._last_actions[:, :, 1] = self._last_actions[:, :, 0]
        self._last_actions[:, :, 0] = self._actions
        self.reset_mask.zero_()
        return dict(policy=frame.clamp(-100., 100.), critic=critic.clamp(-100., 100.), history=self.history.flatten(1))
