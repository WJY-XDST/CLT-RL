"""Read the simulation tensors on both sides of a policy step and an episode reset."""
import torch
from isaaclab.utils.math import quat_apply, quat_apply_inverse


@torch.no_grad()
def audit_transition(env, network):
    if env.num_envs < 4:
        raise ValueError("Need at least four environments to compare reset and ongoing episodes")
    robot = env._robot
    view, data = robot.root_physx_view, robot.data
    motors = env._torque_joint_ids
    selector = torch.arange(0, env.num_envs, 2, device=env.device)

    def max_abs(x):
        return float(x.abs().max())

    def vector(x):
        return x.detach().cpu().tolist()

    def physical_velocity():
        twist = view.get_root_velocities().to(env.device)
        quat = data.root_link_quat_w
        arm = quat_apply(quat, data.body_com_pos_b[:, 0])
        linear = twist[:, :3] - torch.linalg.cross(twist[:, 3:], arm)
        return quat_apply_inverse(quat, linear)

    # Independently sample physical root positions before each policy step and immediately
    # after integration, before DirectRLEnv calls its reward and partial reset hooks.
    positions, reference = [], []
    prepare, dones = env._pre_physics_step, env._get_dones

    def sample_start(action):
        positions.append(data.root_link_pos_w.clone())
        prepare(action)

    def sample_end():
        velocity = (data.root_link_pos_w - positions[-1]) / env.step_dt
        reference.append(quat_apply_inverse(data.root_link_quat_w, velocity))
        return dones()

    env._pre_physics_step, env._get_dones = sample_start, sample_end
    obs, _ = env.reset()

    def label_check(obs, idx):
        label = obs['critic'][idx, :3] * .5
        target = reference[-1][idx]
        actual = physical_velocity()[idx]
        return dict(count=len(idx), fd_label_max_error_m_s=max_abs(label-target),
                    instantaneous_velocity_difference_m_s=max_abs(label-actual),
                    sample_label_m_s=vector(label[0]), sample_position_difference_m_s=vector(target[0]),
                    sample_instantaneous_physx_m_s=vector(actual[0]))

    result = dict(num_envs=env.num_envs, policy_dt=env.step_dt, physics_dt=env.physics_dt,
                  joint_names=[robot.joint_names[i] for i in motors], startup_steps=len(reference),
                  cold_start=label_check(obs, torch.arange(env.num_envs, device=env.device)))
    request = env.requests.new_tensor([120., -120., 10., 1.77, -1.30, -11.]).expand(env.num_envs, -1)
    env.episode_length_buf[selector] = env.max_episode_length
    obs, _, terminated, timeout, _ = env.step(request)
    assert torch.equal(timeout.nonzero().flatten(), selector) and not terminated.any()
    result['partial_reset'] = label_check(obs, selector)
    previous_position = data.root_link_pos_w.clone()
    env._pre_physics_step, env._get_dones = prepare, dones

    captured = []
    hook = network.actor[0].register_forward_pre_hook(lambda module, args: captured.append(args[0].clone()))
    try:
        network.act(obs['policy'], obs['history'])
    finally:
        hook.remove()
    expected = request.clamp(-100., 100.)
    result['action'] = dict(sample_request=vector(request[0]), sample_actor=vector(captured[0][0, 19:25]),
        actor_shape=list(captured[0].shape), actor_max_error=max_abs(captured[0][:, 19:25] - expected),
        newest_history_max_error=max_abs(obs['history'][:, -6:] - expected),
        after_reset_history_max_error=max_abs(obs['history'][selector].reshape(-1, 5, 25)[:, :, 19:25] - expected[selector, None]))
    command = request.new_tensor([.17, -.28, .65, .39, -.24, -.42]).expand_as(request).clone()
    command[1::2] = request[1::2]
    substeps = []
    write = env.scene.write_data_to_sim

    def record_write():
        write()
        raw = command.clamp(-100., 100.)
        leg = [0, 1, 3, 4]
        wheel = [2, 5]
        torque = torch.zeros_like(raw)
        torque[:, leg] = env.kp[:, leg] * (env.zero[:, leg] + .5 * raw[:, leg] - env.motor_positions()[:, leg]) - env.kd[:, leg] * env.motor_velocity[:, leg]
        torque[:, wheel] = env.kd[:, wheel] * (10. * raw[:, wheel] - env.motor_velocity[:, wheel])
        target = (env.strength * torque).clamp(-env._torque_limits, env._torque_limits) * env.motor_sign
        applied = view.get_dof_actuation_forces()[:, motors].clone()
        reward_tensor = data.applied_torque[:, motors]
        substeps.append(dict(physx_max_error_nm=max_abs(applied-target), reward_tensor_max_error_nm=max_abs(reward_tensor-target),
            effort_limit_nm=vector(env._torque_limits[0]), nominal_request_nm=vector(applied[0]), high_request_nm=vector(applied[1]),
            actuator_command_max_error_nm=max_abs(robot._joint_effort_target_sim[:, motors]-target)))
    simulate = env.sim.step

    def record_simulate(*args, **kwargs):
        simulate(*args, **kwargs)
        forces = view.get_dof_actuation_forces()[:, motors]
        target = robot._joint_effort_target_sim[:, motors]
        substeps[-1]['post_physics_command_max_error_nm'] = max_abs(forces - target)
        reaction = view.get_dof_projected_joint_forces()[:, motors]
        substeps[-1]['projected_joint_force_sample_nm'] = vector(reaction[0])

    env.sim.step = record_simulate
    env.scene.write_data_to_sim = record_write
    try:
        obs_next, _, term, tout, _ = env.step(command)
        assert not (term | tout).any()
    finally:
        env.scene.write_data_to_sim = write
        env.sim.step = simulate
    result['torque_substeps'] = substeps
    displacement = quat_apply_inverse(data.root_link_quat_w, (data.root_link_pos_w - previous_position)/env.step_dt)
    result['following_frame'] = dict(reset_group_error_m_s=max_abs(obs_next['critic'][selector, :3] * .5 - displacement[selector]),
                                    ongoing_group_error_m_s=max_abs(obs_next['critic'][1::2, :3] * .5 - displacement[1::2]))
    result['next_action_max_error'] = max_abs(obs_next['policy'][:, 19:25] - command.clamp(-100., 100.))
    result['prior_history_shift_max_error'] = max_abs(obs_next['history'][:, -31:-25] - expected)
    result['runtime_drive_max'] = dict(kp=max_abs(view.get_dof_stiffnesses()[:, motors]), kd=max_abs(view.get_dof_dampings()[:, motors]))
    result['physx_dof_speed_caps_rad_s'] = vector(view.get_dof_max_velocities()[0, motors])
    errors = [result['cold_start']['fd_label_max_error_m_s'], result['partial_reset']['fd_label_max_error_m_s'],
              *result['following_frame'].values(), result['action']['actor_max_error'], result['action']['newest_history_max_error'],
              result['action']['after_reset_history_max_error'], result['next_action_max_error'], result['prior_history_shift_max_error']]
    for sample in substeps:
        errors.extend(sample[k] for k in ('physx_max_error_nm', 'reward_tensor_max_error_nm', 'post_physics_command_max_error_nm'))
    result['passed'] = len(substeps) == 2 and result['startup_steps'] == 1 and max(errors) < .00001
    return result
