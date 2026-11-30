"""Check both transport directions at each physical tick against timestamped samples."""
import torch
from isaaclab.utils.math import quat_apply_inverse
from wheel_legged_gym_isaaclab.fudan_flat_policy import proprioception
from wheel_legged_gym_isaaclab.leg_control import LEG_ACTION_COLUMNS


@torch.no_grad()
def audit_transport(env, network):
    obs, _ = env.reset()
    groups = env.readback['observation_by_action_counts']
    if min(v for row in groups for v in row) == 0:
        raise ValueError('Use enough audit environments to cover all nine delay combinations')
    ids = torch.arange(env.num_envs, device=env.device)
    zero = torch.zeros_like(env.requests)
    accepted = zero.clone()
    data = env._robot.data
    ages = env.observation_age
    action_age = env.action_age
    packets, attempted = [], [zero, zero]
    apply, write = env._apply_action, env.scene.write_data_to_sim
    peak = dict(received_action=0., physx_nm=0., actor_beyond_noise=0., history=0., critic_velocity=0.)
    noise = zero.new_tensor([.05]*6+[0.]*3+[.02]*4+[.075]*6+[0.]*6)

    def physical_packet(q):
        return proprioception(data.root_ang_vel_b, data.projected_gravity_b, env._commands[:, :3],
                              (q-env.zero)[:, LEG_ACTION_COLUMNS], env.motor_velocity, accepted)

    def instrument_apply():
        nonlocal accepted, expected_torque
        env._read_motor_velocity(env._sim_step_counter - 1)
        q = env.motor_positions()
        packets.append(physical_packet(q).clone())
        attempted.append(env.requests.clone())
        accepted = torch.stack(attempted[-3:])[2-action_age, ids]
        vref = torch.zeros_like(accepted)
        vref[:, [2, 5]] = 10 * accepted[:, [2, 5]]
        expected_torque = (env.kp*(env.zero+.5*accepted-q) + env.kd*(vref-env.motor_velocity))*env.strength
        expected_torque = expected_torque.clamp(-env._torque_limits, env._torque_limits)*env.motor_sign
        apply()
        peak['received_action'] = max(peak['received_action'], float((env.delivered_request-accepted).abs().max()))

    def instrument_write():
        write()
        actual = env._robot.root_physx_view.get_dof_actuation_forces()[:, env._torque_joint_ids]
        peak['physx_nm'] = max(peak['physx_nm'], float((actual-expected_torque).abs().max()))

    expected_torque = zero
    env._apply_action, env.scene.write_data_to_sim = instrument_apply, instrument_write
    try:
        for i in range(1, 9):
            previous = obs['history'].clone()
            pos = data.root_link_pos_w.clone()
            cmd = zero.new_tensor([.08, -.1, .3, -.12, .09, -.35]).expand_as(zero) * i * (-1)**i
            obs, _, terminal, timeout, _ = env.step(cmd)
            assert not (terminal | timeout).any()
            latest = physical_packet(env.motor_positions())
            wanted = torch.stack([latest, packets[-1], packets[-2]])[ages, ids]
            diff = ((obs['policy'] - wanted.clamp(-100,100)).abs()-noise).clamp_min(0.)
            peak['actor_beyond_noise'] = max(peak['actor_beyond_noise'],float(diff.max()))
            peak['history'] = max(peak['history'], float((obs['history'][:, :-25]-previous[:, 25:]).abs().max()),
                                  float((obs['history'][:, -25:].clamp(-100,100)-obs['policy']).abs().max()))
            truth = quat_apply_inverse(data.root_link_quat_w, (data.root_link_pos_w-pos)/env.step_dt)
            peak['critic_velocity'] = max(peak['critic_velocity'],float((obs['critic'][:,:3]*.5-truth).abs().max()))
    finally:
        env._apply_action, env.scene.write_data_to_sim = apply, write
    selected = ids[::2]
    env.episode_length_buf[selected] = env.max_episode_length
    obs, _, _, timeout, _ = env.step(cmd)
    assert torch.equal(timeout.nonzero().flatten(), selected)
    assert not env.action_queue.values[:, selected].any()
    assert not obs['history'][selected].reshape(-1,5,25)[:, :, 19:].any()
    assert (env.delivered_request[ids[1::2]].abs().sum(1)>0).all()
    return dict(passed=max(peak.values()) < 1.e-5, max_errors=peak, physics_dt=env.physics_dt,
                all_nine_combinations=groups, verified_physics_ticks=16, reset_isolated=len(selected))
