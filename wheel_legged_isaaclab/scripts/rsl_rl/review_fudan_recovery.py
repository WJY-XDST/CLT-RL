"""Frozen multi-pose stand evaluation with separate ground-only wheel, leg and base forces."""
import torch


@torch.inference_mode()
def review_recovery(env, network):
    if env.num_envs < len(env.bank_roots):
        raise ValueError('The review needs at least one environment per bank pose')
    obs, _ = env.reset()
    family = env.family.clone()
    weight = env._robot.root_physx_view.get_masses().sum(1).to(env.device) * 9.81
    counts = torch.zeros_like(family)
    alive = torch.ones_like(family, dtype=torch.bool)
    first = torch.full_like(weight, float('nan'))
    peak_height = torch.full_like(weight, -torch.inf)
    peak_stable_ticks = torch.zeros_like(counts)
    hold = round(1. / env.step_dt)
    max_wheel = torch.zeros_like(weight)
    roll_pitch = torch.zeros_like(weight)
    err = torch.zeros((env.num_envs, 3),device=env.device)
    ticks = torch.zeros_like(weight)
    loaded_start = env._robot.root_physx_view.get_dof_actuation_forces()[:,env._torque_joint_ids].abs().max().item()
    if loaded_start > 1.e-6:
        raise RuntimeError('Recovery passive first interval carried drive torque')
    for tick in range(1, round(6./env.step_dt)+1):
        action, _ = network.act_inference(obs['policy'], obs['history'])
        obs, _, done, timeout, _ = env.step(action)
        alive &= ~(done | timeout)
        data = env._robot.data
        loads = {k: v.data.force_matrix_w[:, 0, 0, 2].clamp_min(0.)/weight for k,v in env.ground_sensors.items()}
        supported = (loads['LW_link'] >= .05) & (loads['RW_link'] >= .05) & (loads['LW_link']+loads['RW_link'] >= .90)
        braced = sum(loads[k] for k in env.cfg.leg_body_names) > .05
        height = data.root_link_pos_w[:,2] - env.scene.env_origins[:,2]
        peak_height = torch.where(alive, torch.maximum(peak_height, height), peak_height)
        he = (height-.26).abs()
        vx = env.velocity_truth[:,0].abs()
        yaw = data.root_link_ang_vel_b[:,2].abs()
        gravity = data.projected_gravity_b
        tilt = gravity[:,:2].abs().amax(1)
        stable = (gravity[:,2] < 0) & (tilt < .1392) & (he <= .035) & (vx <= .15) & (yaw <= .20)
        stable &= (loads['base_link']*weight <= env.cfg.base_contact_force_threshold) & supported & ~braced & alive
        counts = torch.where(stable, counts+1, 0)
        peak_stable_ticks = torch.maximum(peak_stable_ticks, counts)
        first = torch.where((counts == hold) & first.isnan(), (tick+1-hold)*env.step_dt, first)
        max_wheel = torch.maximum(max_wheel,env.motor_velocity[:,[2,5]].abs().amax(1)*alive)
        roll_pitch = torch.maximum(roll_pitch,torch.asin(tilt.clamp(0,1))*alive)
        if tick > round(5./env.step_dt):
            err += torch.stack((vx,he,yaw),1)*alive[:,None]
            ticks += alive
    rows = {}
    for i,name in enumerate(env.families):
        mask = family == i
        success = mask & (counts >= hold)
        valid = mask & (ticks > 0)
        rows[name] = dict(trials=int(mask.sum()), success=int(success.sum()), resets=int((mask & ~alive).sum()),
            ever_stood_one_second=int((mask & first.isfinite()).sum()),
            max_continuous_stand_s=float(peak_stable_ticks[mask].max()) * env.step_dt,
            ever_reached_min_stand_height=int((mask & (peak_height >= .225)).sum()),
            final_height_median_m=float(height[mask & alive].median()) if (mask & alive).any() else None,
            continuous_stand_start_median_s=float(first[success].median()) if success.any() else None,
            peak_wheel_rad_s=float(max_wheel[mask].max()), peak_tilt_component_rad=float(roll_pitch[mask].max()),
            tail_mean_abs_vx_height_yaw=(err[valid]/ticks[valid,None]).mean(0).tolist() if valid.any() else None,
            last_frame_inadequate_wheel_load=int((mask & alive & ~supported).sum()),
            last_frame_leg_bracing=int((mask & alive & braced).sum()))
    return dict(families=rows, trials=env.num_envs, duration_s=6., continuous_final_hold_s=1.,
                passive_start_physx_drive_peak_nm=loaded_start)
