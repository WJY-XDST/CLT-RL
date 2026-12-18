"""NX Actor/torque/UART project plus retained offline reference tools."""

import argparse
import json
import sys
import time
from pathlib import Path

from .policy import BundlePolicy, prepare_bundle
from .protocol import OfflineJsonCodec
from .session import PolicySession
from .transport import MemoryTransport


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser('list-serial', help='List serial device metadata without opening a port')
    probe = commands.add_parser('probe-serial', help='Check shadow HELLO/STATUS/STOP; never send motor torque')
    probe.add_argument('--bundle', type=Path, required=True)
    probe.add_argument('--port', required=True)
    probe.add_argument('--baudrate', type=int, default=2000000)
    probe.add_argument('--duration', type=float, default=5.)
    probe.add_argument('--output', type=Path)
    observe=commands.add_parser('observe-physical',help='Read UART8 physical telemetry only; no handshake, Actor or motor packets')
    observe.add_argument('--port',required=True)
    observe.add_argument('--baudrate',type=int,default=2000000)
    observe.add_argument('--duration',type=float,default=30.)
    observe.add_argument('--output',type=Path)
    attitude=observe.add_mutually_exclusive_group()
    attitude.add_argument('--level-reference',type=Path,help='Fixed world-level roll/pitch offset JSON; yaw remains unchanged')
    attitude.add_argument('--raw-attitude',action='store_true',help='Disable level-offset display; raw fields are always retained')
    prepare = commands.add_parser("prepare", help="Freeze an explicit new-vehicle checkpoint and its exact contract")
    prepare.add_argument("--checkpoint", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    fudan_prepare = commands.add_parser('prepare-fudan', help='Export a three-axis EGA checkpoint and its MCU digest header')
    fudan_prepare.add_argument('--checkpoint', type=Path, required=True)
    fudan_prepare.add_argument('--output', type=Path, required=True)
    nx_prepare=commands.add_parser('prepare-nx',help='Workstation export: portable FP32 NumPy Actor and controller contract')
    nx_prepare.add_argument('--checkpoint',type=Path,required=True)
    nx_prepare.add_argument('--output',type=Path,required=True)
    nx_prepare.add_argument('--verified-replay',type=Path)
    nx_check=commands.add_parser('check-nx',help='Validate portable bundle, infer and calculate a synthetic torque vector')
    nx_check.add_argument('--bundle',type=Path,required=True)
    mcu=commands.add_parser('mcu-config',help='Print the C initializer matching the selected portable bundle')
    mcu.add_argument('--bundle',type=Path,required=True)
    pd_config=commands.add_parser('mcu-pd-config',help='Generate MCU observation, action and servo configuration')
    pd_config.add_argument('--bundle',type=Path,required=True)
    pd_run=commands.add_parser('run-actor',aliases=['run-pd'],help='Infer from MCU observations; default read-only')
    pd_run.add_argument('--bundle',type=Path,required=True)
    pd_run.add_argument('--port',required=True)
    pd_run.add_argument('--duration',type=float,default=10.,
                        help='0 runs continuously with 500 Hz receive polling and 100 Hz inference/action replies')
    pd_run.add_argument('--execute',action='store_true',help='Reply with raw Actor actions when the MCU permits inference')
    pd_run.add_argument('--vx-estimator',type=Path,help='Five-frame forward-speed estimator weights')
    bench=commands.add_parser('benchmark-nx',help='Run compute/scheduler timing on this machine; no UART or motor output')
    bench.add_argument('--bundle',type=Path,required=True)
    bench.add_argument('--duration',type=float,default=30.)
    bench.add_argument('--control-hz',type=int,default=200)
    bench.add_argument('--output',type=Path)
    nx_run=commands.add_parser('run-nx',help='Receive STM32 obs/raw sensors and send final motor torques; default shadow mode')
    nx_run.add_argument('--config',type=Path)
    nx_run.add_argument('--bundle',type=Path)
    nx_run.add_argument('--port')
    nx_run.add_argument('--baudrate',type=int)
    nx_run.add_argument('--control-hz',type=int)
    nx_run.add_argument('--state-timeout',dest='state_timeout_s',type=float)
    nx_run.add_argument('--execute',action='store_true',help='Request execution; compatible MCU must independently accept it')
    nx_run.add_argument('--log',type=Path)
    nx_run.add_argument('--duration',type=float,help='0 runs until interruption')
    nx_run.add_argument('--command',dest='motion_command',type=float,nargs=3,metavar=('VX','YAW','HEIGHT'))
    check = commands.add_parser("check", help="Check bundle hashes and run one synthetic inference (no UART)")
    check.add_argument("--bundle", type=Path, required=True)
    dry = commands.add_parser("dry-run", help="Offline byte-loopback obs -> policy -> reference requests")
    dry.add_argument("--bundle", type=Path, required=True)
    dry.add_argument("--obs", type=Path, help="JSON {obs:[27 scaled values]}; defaults to clearly labelled synthetic sample")
    dry.add_argument("--steps", type=int, default=5)
    args = parser.parse_args()
    try:
        if args.command in ('mcu-pd-config','run-actor','run-pd'):
            from .numpy_policy import NumpyPolicy
            from .actor_link import c_configuration,run
            metadata = json.loads((args.bundle/'manifest.json').read_text())
            if metadata.get('format') == 'fudan_flat_body_vxyz_v1':
                from .fudan_policy import FudanPolicy, header
                parking_config = None
                if args.command != 'mcu-pd-config' and args.execute:
                    path = Path(__file__).resolve().parents[1] / 'config/parking_trim.json'
                    if path.is_file():
                        parking_config = json.loads(path.read_text())
                policy = FudanPolicy(args.bundle, parking_config=parking_config)
                if args.command == 'mcu-pd-config':
                    print(header(policy.metadata['contract_sha256']), end='')
                    return 0
            else:
                policy = NumpyPolicy(args.bundle)
            if args.command=='mcu-pd-config':
                print(c_configuration(policy),end='')
            else:
                velocity_estimator = None
                if args.vx_estimator is not None:
                    from .velocity_estimator import HistoryVelocityEstimator
                    velocity_estimator = HistoryVelocityEstimator(args.vx_estimator, policy)
                print(json.dumps(run(policy,args.port,args.duration,reply=args.execute,
                                     velocity_estimator=velocity_estimator),indent=2))
            return 0
        if args.command == 'list-serial':
            from .serial_probe import list_serial_ports
            print(json.dumps(list_serial_ports(), ensure_ascii=False, indent=2))
            return 0
        if args.command == 'observe-physical':
            from .serial_probe import observe_physical_link,validate_level_reference
            if args.output is not None and args.output.exists():
                raise ValueError('Output already exists')
            reference=None
            if not args.raw_attitude:
                ref_path=args.level_reference or Path(__file__).resolve().parents[1]/'config/imu_level_reference.json'
                if ref_path.exists():
                    reference=validate_level_reference(json.loads(ref_path.read_text()))
                    if reference.get('serial_by_id') and Path(args.port).resolve()!=Path(reference['serial_by_id']).resolve():
                        raise ValueError('Level reference belongs to a different serial adapter')
                elif args.level_reference is not None:
                    raise ValueError('Requested level reference does not exist')
            def display(sample):
                print(json.dumps(dict(sequence=sample['sequence'],valid=sample['valid'],
                    gyro_rad_s=sample['gyro_rad_s'],rpy_deg=sample['rpy_deg'],
                    rpy_level_deg=sample.get('rpy_level_deg'),
                    joint_angle_deg=sample['joint_angle_deg'],wheel_motor_rpm=sample['wheel_motor_rpm']),
                    ensure_ascii=False,allow_nan=False),flush=True)
            def display_leg(sample):
                print(json.dumps(dict(kind='leg_rl_state',sequence=sample['sequence'],
                    left=sample['left'],right=sample['right'],robot_status=sample['robot_status'],
                    model_inference_allowed=sample['model_inference_allowed'],
                    inference_blockers=sample['inference_blockers'],inference_input_problems=sample['inference_input_problems']),
                    ensure_ascii=False,allow_nan=False),flush=True)
            def display_pd(sample):
                p=sample['physical']
                print(json.dumps(dict(kind='aligned_pd_state',sequence=sample['sequence'],
                    flags=sample['flags'],source_age_ms=sample['source_age_ms'],
                    observation_inputs_valid=sample['observation_inputs_valid'],vy_source=sample['vy_source'],
                    gyro_body_rad_s=p[:3],gravity_body=p[3:6],q_CAD_rad=p[6:10],dq_CAD_rad_s=p[10:14],
                    vx_vy_m_s=p[14:16],wheel_forward_rad_s=p[16:18]),
                    ensure_ascii=False,allow_nan=False),flush=True)
            def display_current(sample):
                print(json.dumps(dict(kind='motor_current', **sample),
                    ensure_ascii=False,allow_nan=False),flush=True)
            result=observe_physical_link(args.port,args.baudrate,duration_s=args.duration,on_sample=display,
                level_reference=reference,on_leg_sample=display_leg,on_pd_sample=display_pd,
                on_current_sample=display_current)
            encoded=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)
            if args.output is not None:
                with args.output.open('x',encoding='utf-8') as stream:stream.write(encoded+'\n')
            print(encoded)
            return 0 if result['physical_frames'] or result['pd_frames'] else 2
        if args.command == 'probe-serial':
            from .numpy_policy import NumpyPolicy
            from .serial_probe import probe_serial_link
            if args.output is not None and args.output.exists():
                raise ValueError('Probe output already exists')
            policy = NumpyPolicy(args.bundle)
            result = probe_serial_link(args.port, args.baudrate, policy.metadata['contract_sha256'],
                                       duration_s=args.duration)
            encoded = json.dumps(result, ensure_ascii=False, indent=2)
            if args.output is not None:
                with args.output.open('x', encoding='utf-8') as stream:
                    stream.write(encoded + '\n')
            print(encoded)
            return 0 if result['status_stream_received'] else 2
        if args.command=='benchmark-nx':
            from .benchmark import benchmark
            print(json.dumps(benchmark(args.bundle,duration_s=args.duration,
                  control_hz=args.control_hz,output=args.output),ensure_ascii=False,indent=2))
            return 0
        if args.command == 'prepare-fudan':
            from .fudan_policy import prepare as prepare_fudan
            print(json.dumps(prepare_fudan(args.checkpoint, args.output), indent=2))
            return 0
        if args.command=='prepare-nx':
            from .numpy_policy import prepare_numpy_bundle
            print(json.dumps(prepare_numpy_bundle(args.checkpoint,args.output,verified_replay=args.verified_replay),ensure_ascii=False,indent=2))
            return 0
        if args.command in ('check-nx','run-nx','mcu-config'):
            from .numpy_policy import NumpyPolicy
            from .nx_runtime import run_serial,warmup
            if args.command=='run-nx':
                from .configuration import run_options
                print(json.dumps(run_serial(**run_options(args)),indent=2))
                return 0
            policy=NumpyPolicy(args.bundle)
            if args.command=='mcu-config':
                from .configuration import mcu_initializer
                print(mcu_initializer(policy))
                return 0
            warmup(policy)
            from .torque_control import TorqueController
            obs=[0.]*27
            obs[5]=-1.
            obs[8]=sum(policy.cfg['commands']['ranges_height'])/2*policy.cfg['obs_scales']['height_measurements']
            raw=policy.cfg['leg_joint_position_offset']+[0.]*6
            result=TorqueController(policy).step(obs,raw,infer=True)
            print(json.dumps(dict(status='synthetic_actor_and_torque_ok',**result),indent=2))
            return 0
        if args.command == "prepare":
            print(json.dumps(prepare_bundle(args.checkpoint, args.output), ensure_ascii=False, indent=2))
            return 0
        import torch
        torch.set_num_threads(1)
        policy = BundlePolicy(args.bundle)
        obs_file = getattr(args, "obs", None) or args.bundle / "synthetic_obs.json"
        values = json.loads(obs_file.read_text())["obs"]
        # Warm up CPU kernels BEFORE creating a timed session.
        policy(values)
        if args.command == "check":
            print(json.dumps(dict(status="offline_bundle_ok", iteration=policy.metadata["iteration"],
                                  raw_action=policy(values), hardware_approved=False), indent=2))
            return 0
        if not 1 <= args.steps <= 10000:
            raise ValueError("steps must be 1..10000")
        session, rx, tx, wire = PolicySession(policy), OfflineJsonCodec(), OfflineJsonCodec(), MemoryTransport()
        for index in range(args.steps):
            message = dict(kind="observation", seq=index, device_time_us=index*round(policy.metadata["policy_period_s"]*1e6),
                           schema_sha256=policy.schema["sha256"], obs=values)
            frame = rx.encode(message)
            incoming = rx.feed(frame[:17]) + rx.feed(frame[17:])
            response = session.handle(incoming[0])
            wire.write(tx.encode(response))
            print(json.dumps(tx.feed(wire.sent[-1])[0], ensure_ascii=False), flush=True)
            if response["kind"] != "reference_request":
                return 2
            # A repeated synthetic observation is a pipeline test, NOT closed-
            # loop motion or a test of the MCU's effective previous action.
            time.sleep(policy.metadata["policy_period_s"])
        return 0
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
