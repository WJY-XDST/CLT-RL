"""Train the measured vehicle with Fudan EGA's original flat-ground PPO and encoder."""
import argparse
import copy
import hashlib
import json
import math
import traceback
from pathlib import Path
import sys
import time

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[3]
REFERENCE = ROOT.parent / '串联腿开源/复旦/fudan_rl_wheel_leg'
CONFIG = ROOT / 'wheel_legged_isaaclab/configs/fudan_flat'
PROFILE = CONFIG / 'mass_properties.json'
REWARDS = CONFIG / 'rewards_8830.json'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--reference', type=Path, default=REFERENCE)
parser.add_argument('--num-envs', type=int, default=8192)
parser.add_argument('--iterations', type=int, default=2000)
parser.add_argument('--small-command-updates', type=int, default=0,
                    help='Use the small command ranges for this many initial PPO updates.')
parser.add_argument('--no-domain-randomization', action='store_true',
                    help='Use nominal rigid-body parameters and motor gains, zero reset velocity, and clean observations.')
parser.add_argument('--min-root-height', type=float, default=.20,
                    help='Normal-motion reset threshold in metres, sustained for 0.15 seconds.')
parser.add_argument('--recovery-profile', type=Path, help='Settled pose bank for a recovery-only continuation.')
parser.add_argument('--recovery-review', action='store_true', help='Frozen six-second wheel-supported stand evaluation.')
parser.add_argument('--upright-review', action='store_true', help='Evaluate stationary commands from the normal upright reset.')
parser.add_argument('--full-transport-delay', action='store_true',
                    help='Randomize MCU observation and NX action latency independently over 0, 5 and 10 ms.')
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--seed', type=int, default=1)
parser.add_argument('--resume', type=Path)
parser.add_argument('--smoke', action='store_true')
parser.add_argument('--audit', action='store_true', help='Trace reset labels, actual Actor inputs and PhysX actuator forces.')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
sys.path[:0] = [str(args.reference / 'plane'), str(ROOT / 'wheel_legged_isaaclab')]
app = AppLauncher(args).app
import torch
from torch.utils.tensorboard import SummaryWriter
from isaaclab.utils.io import dump_yaml
from wheel_legged_gym.rsl_rl.algorithms import PPO
from wheel_legged_gym.rsl_rl.modules import ActorCriticSequence
from wheel_legged_gym_isaaclab.fudan_flat_env import FudanFlatEnv
from wheel_legged_gym_isaaclab.fudan_flat_policy import FudanInferenceStep
from wheel_legged_gym_isaaclab.tasks.direct.wheel_legged_vmc_flat.wheel_legged_vmc_flat_env_cfg import WheelLeggedVMCFlatEnvCfg


def json_file(path, values):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(values, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def save(folder, step, alg, env):
    data = dict(format='fudan_flat_body_vxyz_v1', completed_updates=step, model_state_dict=alg.actor_critic.state_dict(),
                optimizer_state_dict=alg.optimizer.state_dict(), estimator_optimizer_state_dict=alg.extra_optimizer.state_dict(),
                forward_limit=env.forward_limit, learning_rate=alg.learning_rate)
    path = folder / f'updates_{step:06}.pt'
    temp = path.with_suffix('.tmp')
    torch.save(data, temp)
    temp.replace(path)
    return path


def export_and_check(folder, network, obs):
    deploy = FudanInferenceStep(copy.deepcopy(network.actor).cpu(), copy.deepcopy(network.encoder).cpu())
    artifact = torch.jit.script(deploy)
    path = folder / 'inference_step.pt'
    temp = path.with_suffix('.tmp')
    artifact.save(str(temp))
    loaded = torch.jit.load(str(temp))
    frame, history = obs['policy'][:8], obs['history'][:8]
    # Keep exactly the training window by passing its first four frames as the previous tail.
    prior = torch.cat((history[:, :25], history[:, :-25]), 1).reshape(-1, 5, 25)
    # The newest history sample is pre-clip. The returned Actor frame is clipped.
    incoming = history[:, -25:]
    action, velocity, new_history = loaded(incoming.cpu(), prior.cpu(), torch.zeros(len(frame), dtype=torch.bool))
    expected, latent = network.act_inference(frame, history)
    torch.testing.assert_close(velocity, latent.cpu() / 2, rtol=1.e-4, atol=1.e-5)
    torch.testing.assert_close(action, expected.cpu(), rtol=1.e-4, atol=2.e-5)
    torch.testing.assert_close(new_history.flatten(1), history.cpu())
    temp.replace(path)


def main():
    if args.upright_review and (not args.resume or args.recovery_profile or args.full_transport_delay or args.audit):
        raise ValueError('Upright review requires an upright checkpoint evaluation without other modes.')
    if args.recovery_review and not (args.recovery_profile and args.resume):
        raise ValueError('Recovery evaluation requires a profile and a checkpoint')
    if args.small_command_updates < 0:
        raise ValueError('--small-command-updates must be nonnegative')
    if not math.isfinite(args.min_root_height) or args.min_root_height <= 0.:
        raise ValueError('--min-root-height must be finite and positive')
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=args.resume is not None)
    reference = json.loads(PROFILE.read_text())
    usd = (PROFILE.parent / reference['asset']).resolve()
    asset_hash = hashlib.sha256(usd.read_bytes()).hexdigest()
    if asset_hash != reference['asset_sha256']:
        raise ValueError('Mass calibration and USD checksum differ')
    cfg = WheelLeggedVMCFlatEnvCfg()
    cfg.robot.spawn.usd_path = str(usd)
    cfg.robot.actuators['legs'].velocity_limit_sim = 1.e9
    cfg.scene.num_envs = args.num_envs
    cfg.scene.env_spacing = 3.
    cfg.seed = args.seed
    cfg.min_root_height = args.min_root_height
    cfg.sim.device = args.device or 'cuda:0'
    cfg.events = cfg.action_noise_model = cfg.observation_noise_model = None
    cfg.observation_space = 25
    cfg.state_space = 141
    cfg.leg_joint_position_scale = (.5,) * 4
    cfg.leg_joint_action_clip = cfg.obs_clip.action = 100.
    cfg.wheel_action_limit = 4.5  # legacy reward signal only; explicit EGA control takes all six requests to +/-100
    cfg.commands.grouped_training = False
    cfg.commands.fixed_spin_env_fraction = 0.
    cfg.commands.standing_env_fraction = 0.
    cfg.commands.ranges_lin_vel_x = (.1, 2.)
    cfg.commands.ranges_reverse_lin_vel_x = (-2., -.1)
    cfg.commands.ranges_ang_vel_yaw = (-2., 2.)
    cfg.commands.ranges_height = (.23, .37)
    domain_randomization = not args.no_domain_randomization
    cfg.reset_velocity_initial = cfg.reset_velocity_final = .5 if domain_randomization else 0.
    cfg.rewards.from_dict(json.loads(REWARDS.read_text())['rewards'])
    cfg.terrain.physics_material.restitution = cfg.sim.physics_material.restitution = .5
    if args.smoke or args.audit or args.recovery_review or args.upright_review:
        cfg.sim.physx.gpu_max_rigid_patch_count = 2**15
        cfg.sim.physx.gpu_max_rigid_contact_count = 2**17
        cfg.sim.physx.gpu_found_lost_pairs_capacity = 2**18
        cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 2**18
        cfg.sim.physx.gpu_total_aggregate_pairs_capacity = 2**17
    torch.manual_seed(args.seed)
    if args.recovery_profile and args.full_transport_delay:
        raise ValueError('Recovery-only and full-motion latency are separate training stages')
    if args.upright_review:
        from review_fudan_upright import UprightReviewEnv, review_upright
        env = UprightReviewEnv(cfg, reference, domain_randomization=domain_randomization)
    elif args.recovery_profile:
        from wheel_legged_gym_isaaclab.fudan_recovery_env import FudanRecoveryEnv
        env = FudanRecoveryEnv(cfg, reference, args.recovery_profile, review=args.recovery_review,
                               domain_randomization=domain_randomization)
    elif args.full_transport_delay:
        from wheel_legged_gym_isaaclab.fudan_delayed_flat_env import FudanDelayedFlatEnv
        env = FudanDelayedFlatEnv(cfg, reference, domain_randomization=domain_randomization)
    else:
        env = FudanFlatEnv(cfg, reference, domain_randomization=domain_randomization)
    try:
        height_termination = dict(
            enabled=env.terminate_on_low_height,
            height_m=cfg.min_root_height,
            continuous_s=cfg.low_height_terminal_time_s,
        )
        env.readback['low_height_termination'] = height_termination
        env.set_command_stage(small=args.small_command_updates > 0)
        network = ActorCriticSequence(25, 144, 6, num_encoder_obs=125, latent_dim=3, encoder_hidden_dims=[128,64],
                                      actor_hidden_dims=[128,64,32], critic_hidden_dims=[256,128,64],
                                      activation='elu', init_noise_std=.5).to(env.device)
        if args.audit:
            if args.full_transport_delay:
                from audit_fudan_transport import audit_transport as audit_transition
            else:
                from audit_fudan_transition import audit_transition
            report = audit_transition(env, network)
            json_file(folder/'transition_audit.json', report)
            if not report['passed']:
                raise RuntimeError('Fudan transition audit failed; see transition_audit.json')
            return
        if args.recovery_review or args.upright_review:
            ckpt = torch.load(args.resume, map_location=env.device, weights_only=True)
            network.load_state_dict(ckpt['model_state_dict'])
            if args.upright_review:
                report = review_upright(env, network)
                name = 'upright_review.json'
            else:
                from review_fudan_recovery import review_recovery
                report = review_recovery(env, network)
                name = 'wheel_supported_review.json'
            json_file(folder/name, dict(report, checkpoint=str(args.resume), seed=args.seed,
                      domain_randomization_strength=env.readback['domain_randomization_strength'],
                      low_height_termination=height_termination,
                      completed_updates=ckpt['completed_updates'], asset_sha256=asset_hash))
            return
        alg = PPO(network, num_learning_epochs=5, num_mini_batches=4, gamma=.99, lam=.95, clip_param=.2,
                  entropy_coef=.01, learning_rate=.001, extra_learning_rate=.001, schedule='adaptive',
                  desired_kl=.005, value_loss_coef=1., use_clipped_value_loss=True, max_grad_norm=1., device=env.device)
        alg.init_storage(env.num_envs, 48, [25], [144], [125], [6])
        start = 0
        if args.resume:
            ckpt = torch.load(args.resume, map_location=env.device, weights_only=True)
            if ckpt['format'] != 'fudan_flat_body_vxyz_v1':
                raise ValueError('A Fudan body-vxyz checkpoint is required')
            network.load_state_dict(ckpt['model_state_dict'])
            alg.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            alg.extra_optimizer.load_state_dict(ckpt['estimator_optimizer_state_dict'])
            alg.learning_rate = ckpt['learning_rate']
            start = ckpt['completed_updates']
            env.set_command_stage(small=start < args.small_command_updates)
            env.forward_limit = max(env.forward_limit, min(env.forward_ceiling, ckpt['forward_limit']))
        else:
            assert not alg.optimizer.state and not alg.extra_optimizer.state
            save(folder, 0, alg, env)
        if args.recovery_profile:
            leg_columns = [0, 1, 3, 4]
            @torch.no_grad()
            def enforce_leg_exploration(*unused):
                network.std[leg_columns] = network.std[leg_columns].clamp_min(.5)
            enforce_leg_exploration()
            alg.optimizer.register_step_post_hook(enforce_leg_exploration)
        dump_yaml(str(folder/'params/env.yaml'), cfg)
        json_file(folder/'physics_readback.json', dict(env.readback, asset_sha256=asset_hash))
        json_file(folder/'run.json', dict(seed=args.seed, num_envs=env.num_envs, target_updates=args.iterations,
                  from_update=start, reward_profile_sha256=hashlib.sha256(REWARDS.read_bytes()).hexdigest(),
                  reference=str(args.reference), proprioception_dim=25, actor_input_dim=28, critic_input_dim=144,
                  velocity_axes=['body_x','body_y','body_z'], history_shape=[5,25], raw_action_limit=100.,
                  position_scale=.5, wheel_speed_scale=10., implicit_feedback=False,
                  full_transport_delay=args.full_transport_delay, recovery_only=bool(args.recovery_profile),
                  domain_randomization_strength=env.readback['domain_randomization_strength'],
                  low_height_termination=height_termination,
                  small_command_updates=args.small_command_updates, speed_limit_initial=env.forward_limit,
                  speed_limit_curriculum_max=env.forward_ceiling, yaw_limit=cfg.commands.ranges_ang_vel_yaw[1],
                  height_range_m=cfg.commands.ranges_height,
                  leg_oscillation_weight=.5, initialize_episode_ages_randomly=True, save_every=100))
        obs, _ = env.reset()
        json_file(folder/'reset_readback.json', env.reset_readback)
        if not args.recovery_profile:
            env.episode_length_buf.random_(0, int(env.max_episode_length))
        writer = SummaryWriter(str(folder))
        try:
            for step in range(start + 1, args.iterations + 1):
                if args.small_command_updates and step == args.small_command_updates + 1 and step != start + 1:
                    env.set_command_stage(small=False)
                begin = time.monotonic()
                with torch.inference_mode():
                    joint_speeds, resets, low_height_resets = [], 0, 0
                    exploration = []
                    for tick in range(48):
                        actions = alg.act(obs['policy'], obs['history'], obs['critic'])
                        if args.recovery_profile and tick % 8 == 0:
                            sample = env.exploration_sample(network, tick)
                        obs, reward, terminal, timeout, _ = env.step(actions)
                        if args.recovery_profile and tick % 8 == 0:
                            exploration.append(env.exploration_result(sample, terminal | timeout))
                        alg.process_env_step(reward, terminal | timeout, {'time_outs':timeout}, obs['policy'])
                        joint_speeds.append(env.motor_velocity[:, (0,1,3,4)].abs())
                        resets += (terminal | timeout).sum()
                        if env.terminate_on_low_height:
                            low_height_resets += env._termination_reasons['low_height'].sum()
                    alg.compute_returns(torch.cat((obs['critic'], network.encode(obs['history'])), 1))
                losses = alg.update()
                if not all(math.isfinite(value) for value in losses):
                    raise FloatingPointError(f'Nonfinite optimizer update {step}: {losses}')
                sample = torch.cat(joint_speeds)
                speed_p95 = torch.quantile(sample, .95, dim=0).tolist()
                speed_max = sample.amax(0).tolist()
                for name, value in zip(('value','policy','kl','encoder_mse_scaled'), losses):
                    writer.add_scalar('Loss/'+name, value, step)
                for j, name in enumerate(('LB','LL','RB','RL')):
                    writer.add_scalar('Actual_joint_speed_p95_rad_s/'+name, speed_p95[j], step)
                    writer.add_scalar('Actual_joint_speed_peak_rad_s/'+name, speed_max[j], step)
                json_file(folder/'progress.json', dict(completed_updates=step, resets=int(resets), seconds=time.monotonic()-begin,
                          low_height_resets=int(low_height_resets),
                          speed_limit=env.forward_limit, yaw_limit=cfg.commands.ranges_ang_vel_yaw[1],
                          height_range_m=cfg.commands.ranges_height, command_min=env._commands[:, :3].amin(0).tolist(),
                          command_max=env._commands[:, :3].amax(0).tolist(),
                          joint_speed_p95_rad_s=speed_p95, joint_speed_peak_rad_s=speed_max,
                          encoder_scaled_mse=losses[-1]))
                if args.recovery_profile:
                    metrics = env.exploration_report(exploration, network)
                    with (folder/'recovery_exploration.jsonl').open('a') as log:
                        log.write(json.dumps(dict(completed_updates=step, **metrics), allow_nan=False)+'\n')
                print(f'Completed update {step}/{args.iterations}, encoder MSE {losses[-1]:.6f}', flush=True)
                if step%100 == 0 or step == args.iterations:
                    path = save(folder, step, alg, env)
                    with torch.no_grad():
                        export_and_check(folder, network, obs)
                    if args.smoke:
                        ckpt = torch.load(path, weights_only=True, map_location=env.device)
                        assert ckpt['optimizer_state_dict']['state'] and ckpt['estimator_optimizer_state_dict']['state']
                        network.load_state_dict(ckpt['model_state_dict'])
                        alg.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
                        alg.extra_optimizer.load_state_dict(ckpt['estimator_optimizer_state_dict'])
                        json_file(folder/'smoke_passed.json', dict(completed_updates=step, checkpoint_reload=True,
                                  inference_parity=True, physic_readback=True, initial_std=.5))
                    if (folder/'STOP_TRAINING').exists():
                        break
        finally:
            writer.close()
    finally:
        env.close()


try:
    main()
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    raise
finally:
    app.close()
