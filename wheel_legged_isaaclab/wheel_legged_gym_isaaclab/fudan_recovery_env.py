"""Recovery-only resets for the Fudan flat policy, using measured zero-drive pose banks."""
import hashlib
import json

import torch

from .fudan_flat_env import FudanFlatEnv
from .leg_control import LEG_ACTION_COLUMNS


def add_ground_load_sensors(env):
    from isaaclab.sensors import ContactSensor, ContactSensorCfg
    from pxr import Usd, UsdPhysics
    ground = env.sim.stage.GetPrimAtPath(env.cfg.terrain.prim_path)
    colliders = [str(p.GetPath()) for p in Usd.PrimRange(ground) if p.HasAPI(UsdPhysics.CollisionAPI)
                 and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False]
    if len(colliders) != 1:
        raise ValueError(f'Expected one ground collider, got {colliders}')
    env.ground_sensors = {}
    for name in ['base_link', 'LW_link', 'RW_link', *env.cfg.leg_body_names]:
        sensor = ContactSensor(ContactSensorCfg(prim_path='/World/envs/env_.*/Robot/'+name,
            filter_prim_paths_expr=colliders, update_period=env.cfg.sim.dt))
        env.scene.sensors['recovery_ground_'+name] = env.ground_sensors[name] = sensor


class FudanRecoveryEnv(FudanFlatEnv):
    terminate_on_low_height = False

    def __init__(self, cfg, mass_profile, profile_path, *, review=False, domain_randomization=True):
        self.review = review
        super().__init__(cfg, mass_profile, domain_randomization=domain_randomization)
        profile = json.loads(profile_path.read_text())
        if profile['usd_sha256'] != mass_profile['asset_sha256']:
            raise ValueError('Recovery bank and vehicle mass profile refer to different assets')
        self.families = profile['recovery_families']
        joints, roots, groups = [], [], []
        for family in self.families:
            group = []
            for name, state in profile['settled_states'].items():
                if name.split('/')[0] != family:
                    continue
                if (any(state['motor_effort_nm']) or state['base_ground_normal_n'] <= 0 or
                        max(state['final_window_peak_hinge_gap_mm']) > profile['max_settled_hinge_gap_mm'] or
                        max(state['wheel_x_body_m_lr']) > profile['max_initial_wheel_x_m']):
                    raise ValueError(f'Invalid settled recovery pose: {name}')
                group.append(len(joints))
                joints.append([state['joint_positions_rad'][j] for j in self._robot.joint_names])
                roots.append(state['position_m'] + state['quaternion_wxyz'] + [0.] * 6)
            if not group:
                raise ValueError(f'No recovery poses for {family}')
            groups.append(group)
        self.bank_joints = self.requests.new_tensor(joints)
        self.bank_roots = self.requests.new_tensor(roots)
        self.group_sizes = torch.tensor([len(g) for g in groups], device=self.device)
        self.bank_family = torch.arange(len(groups), device=self.device).repeat_interleave(self.group_sizes)
        self.group_ids = torch.tensor([g + [g[-1]] * (max(map(len, groups)) - len(g)) for g in groups], device=self.device)
        self.pose_rng = torch.Generator(device=self.device).manual_seed(cfg.seed + 931)
        self.family = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.pose = torch.zeros_like(self.family)
        self.reset_counts = torch.zeros(len(joints), device=self.device, dtype=torch.long)
        self.readback.update(recovery_profile=str(profile_path), recovery_sha256=hashlib.sha256(profile_path.read_bytes()).hexdigest(),
                             recovery_families=self.families, variants_per_family=self.group_sizes.tolist(),
                             recovery_command=[0., 0., .26], passive_reset_ms=10)

    def _setup_scene(self):
        super()._setup_scene()
        if self.review:
            add_ground_load_sensors(self)

    def set_command_stage(self, *, small):
        self.forward_limit = self.forward_ceiling = 0.
        self.cfg.commands.ranges_ang_vel_yaw = (0., 0.)
        self.cfg.commands.ranges_height = (.26, .26)
        self.cfg.commands.ranges_lin_vel_x = self.cfg.commands.ranges_reverse_lin_vel_x = (0., 0.)

    def _resample_commands_for(self, ids):
        self._commands[ids, :2] = 0.
        self._commands[ids, 2] = .26
        self._target_lin_vel_x[ids] = 0.
        self._command_resample_step[ids] = self.common_step_counter

    def _reset_idx(self, ids):
        if ids is None:
            ids = self._robot._ALL_INDICES
        super()._reset_idx(ids)
        family = torch.randint(len(self.families), (len(ids),), device=self.device, generator=self.pose_rng)
        variant = (torch.rand(len(ids), device=self.device, generator=self.pose_rng) * self.group_sizes[family]).long()
        pose = self.group_ids[family, variant]
        if self.review:
            pose = ids % len(self.bank_roots)
            family = self.bank_family[pose]
        self.family[ids], self.pose[ids] = family, pose
        self.reset_counts.scatter_add_(0, pose, torch.ones_like(pose))
        root = self.bank_roots[pose].clone()
        root[:, :3] += self.scene.env_origins[ids]
        joint = self.bank_joints[pose]
        self._robot.write_root_link_state_to_sim(root, ids)
        self._robot.write_joint_state_to_sim(joint, torch.zeros_like(joint), env_ids=ids)
        self.previous_q[ids] = joint[:, self._torque_joint_ids] * self.motor_sign
        self.previous_position[ids] = root[:, :3]
        self.requests[ids] = 0.
        self.applied_torque[ids] = 0.
        self.body_gyro[ids] = 0.
        self.body_gravity[ids] = self._robot.data.projected_gravity_b[ids]

    def _record_reset_geometry(self):
        root = self._robot.data.root_link_pos_w - self.scene.env_origins
        torch.testing.assert_close(root, self.bank_roots[self.pose, :3], atol=2.e-5, rtol=0.)
        torch.testing.assert_close(self._robot.data.joint_pos, self.bank_joints[self.pose], atol=1.e-5, rtol=0.)
        self.reset_readback = dict(root_height_m=[float(root[:, 2].min()), float(root[:, 2].max())],
                                   families=self.families, family_counts=self.family.bincount(minlength=len(self.families)).tolist(),
                                   sampled_height_command_m=[float(self._commands[:, 2].min()), float(self._commands[:, 2].max())])

    def _apply_action(self):
        super()._apply_action()
        self.applied_torque.masked_fill_((self.episode_length_buf == 0)[:, None], 0.)
        self._robot.set_joint_effort_target(self.applied_torque * self.motor_sign, joint_ids=self._torque_joint_ids)

    def exploration_sample(self, network, tick):
        # Compare mean +/- one learned std through the same instantaneous PD and torque envelope.
        ids = self._robot._ALL_INDICES[(tick // 8) % 16::16]
        cols = list(LEG_ACTION_COLUMNS)
        mean, std = network.action_mean[ids][:, cols], network.std[cols].detach()
        q = self.motor_positions()[ids][:, cols]
        gain = self.kp[ids][:, cols] * self.strength[ids][:, cols]
        baseline = (self.zero[ids][:, cols] - q) * gain - (self.kd * self.strength)[ids][:, cols] * self.motor_velocity[ids][:, cols]
        limit = self._torque_limits[ids][:, cols]
        upper = (baseline + .5 * gain * (mean + std).clamp(-100., 100.)).clamp(-limit, limit)
        lower = (baseline + .5 * gain * (mean - std).clamp(-100., 100.)).clamp(-limit, limit)
        retain = ((upper - lower) / (gain * std)).clamp(0., 1.)
        return ids, q, retain, self.episode_length_buf[ids].clone(), self.family[ids].clone()

    def exploration_result(self, sample, ended):
        ids, q, retain, age, family = sample
        keep = (age > 0) & ~ended[ids]
        cols = list(LEG_ACTION_COLUMNS)
        dq = (self.motor_positions()[ids][:, cols] - q).abs()
        return torch.cat((family[:, None], age[:, None], retain, dq), 1)[keep]

    def exploration_report(self, samples, network):
        samples = torch.cat(samples)
        rows = {}
        for i, name in enumerate(self.families):
            # Focus on actual drive during the first two seconds of a recovery.
            group = samples[(samples[:, 0] == i) & (samples[:, 1] <= 200)]
            if len(group):
                retained = group[:, 2:6].quantile(.1, dim=0)
                rows[name] = dict(count=len(group), one_sigma_torque_span_retained_p10=retained.tolist(),
                                  below_080=(retained < .8).tolist(),
                                  actual_joint_movement_10ms_p90_rad=group[:, 6:10].quantile(.9, dim=0).tolist())
        return dict(joints=['LB','LL','RB','RL'], std_floor=.5, policy_std=network.std[list(LEG_ACTION_COLUMNS)].detach().tolist(),
                    first_two_seconds_by_family=rows, driven_sample_count=len(samples),
                    all_pose_torque_span_retained_p10=(samples[:, 2:6].quantile(.1, dim=0).tolist() if len(samples) else []),
                    reset_count_per_variant=self.reset_counts.tolist())
