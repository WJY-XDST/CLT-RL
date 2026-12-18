"""MCU-owned observation and execution, with an inference-only host."""
import hashlib
import json
import math
import secrets
import struct
import time

from .hardware_pd import _frame, c_configuration as pd_configuration
from .numpy_policy import canonical
from .schema import finite_vector
from .serial_probe import PhysicalTelemetryCodec
from .targets import wheel_action_limit
from .transport import SerialWriteBusy
from .wire import newer32


OBSERVATION_KIND = 7
ACTION_KIND = 8
ACTOR_PERIOD_MS = 10
ACTOR_PERIOD_S = ACTOR_PERIOD_MS / 1000
# A 10 ms MCU release can be stamped 1 ms late while UART8 is busy.
SOURCE_JITTER_MS = 1
HOST_IO_HZ = 500
HOST_IO_PERIOD_S = 1. / HOST_IO_HZ
OBSERVATION_PERIOD_MS = 5
FRAME_DEADLINE_S = .03
BOOT_OBSERVATION_TIMEOUT_S = 2.
BOOT_REPORT_PERIOD_S = 5.


def contract(policy, observation_period_ms=ACTOR_PERIOD_MS):
    spec = dict(
        revision='utst_mcu_control_actor_only_v1',
        policy_contract=policy.metadata['contract_sha256'],
        observation='MCU 27 scaled floats with ready flag',
        action='raw Actor 6 floats; motor modes and targets owned by MCU',
        observation_period_ms=observation_period_ms,
    )
    history = policy.metadata.get('history_velocity')
    if history is not None:
        spec['revision'] = 'utst_mcu_control_actor_history_velocity_v2'
        spec['observation'] = 'MCU 27 scaled floats, slots 17/18 reserved for NX velocity, ready flag'
    return hashlib.sha256(canonical(spec)).digest()


def c_configuration(policy, observation_period_ms=None):
    cfg = policy.cfg
    history = policy.metadata.get('history_velocity')
    if observation_period_ms is None:
        observation_period_ms = ACTOR_PERIOD_MS if history is not None else OBSERVATION_PERIOD_MS
    if observation_period_ms not in (ACTOR_PERIOD_MS, OBSERVATION_PERIOD_MS):
        raise ValueError('The MCU Actor interface expects a 5 or 10 ms observation period')
    if cfg['leg_joint_gravity_feedforward']:
        raise ValueError('The MCU Actor interface currently supports pure PD bundles')
    if not math.isclose(policy.metadata['policy_period_s'], ACTOR_PERIOD_S, abs_tol=1e-9):
        raise ValueError('The MCU Actor interface expects a 10 ms policy period')
    if (any(scale <= 0 for scale in cfg['leg_joint_position_scale']) or
            any(not lo + cfg['leg_joint_target_limit_margin'] <= center <=
                    hi - cfg['leg_joint_target_limit_margin']
                for center, (lo, hi) in zip(cfg['leg_joint_position_offset'], cfg['leg_joint_position_limits']))):
        raise ValueError('Invalid joint action range')
    fmt = lambda value: format(float(value), '.9e') + 'f'
    array = lambda values: '{' + ','.join(map(fmt, values)) + '}'
    clip, scale = cfg['obs_clip'], cfg['obs_scales']
    cmd = cfg['commands']
    forward, reverse = cmd['ranges_lin_vel_x'], cmd['ranges_reverse_lin_vel_x']
    limits = (min(0., forward[0], reverse[0]), max(0., forward[1], reverse[1]),
              *cmd['ranges_ang_vel_yaw'], *cmd['ranges_height'])
    values = [
        array(cfg['leg_joint_position_offset']), array(cfg['leg_joint_position_scale']),
        ','.join(map(fmt, (cfg['leg_joint_target_limit_margin'], cfg['action_scale_vel'],
                           wheel_action_limit(cfg), cmd['linear_acceleration_limit'] * ACTOR_PERIOD_S))),
        ','.join(map(fmt, limits)),
        ','.join(fmt(clip[name]) for name in ('ang_vel', 'projected_gravity', 'theta',
                                             'theta_dot', 'lin_vel', 'wheel_vel', 'action')),
        ','.join(fmt(scale[name]) for name in ('ang_vel', 'dof_pos', 'dof_vel',
                                               'lin_vel', 'height_measurements')),
    ]
    digest = contract(policy, observation_period_ms)
    header = pd_configuration(policy, digest=digest).removesuffix('#endif\n')
    if history is not None:
        header += '#define CLT_ACTOR_ESTIMATE_VELOCITY_ON_NX 1\n'
    return (
        header
        + f'#define CLT_ACTOR_OBSERVATION_PERIOD_MS {observation_period_ms}u\n'
        + 'static const RL_ActorConfig clt_actor_config = {\n'
        + ',\n'.join(values)
        + '\n};\n#endif\n'
    )


class ActorStream:
    def __init__(self, policy, transport, *, reply=False, clock=time.monotonic,
                 velocity_estimator=None, fixed_frequency=False):
        self.policy = policy
        self.transport = transport
        self.reply = reply
        self.clock = clock
        self.fixed_frequency = fixed_frequency
        self.last_mismatched_observation = None
        history = policy.metadata.get('history_velocity')
        if history is not None and velocity_estimator is None:
            from .velocity_estimator import HistoryVelocityEstimator
            velocity_estimator = HistoryVelocityEstimator(None, policy)
        self.velocity_estimator = velocity_estimator
        self.fudan = policy.metadata.get('format') == 'fudan_flat_body_vxyz_v1'
        if self.fudan:
            if velocity_estimator is not None:
                raise ValueError('The Fudan Actor already includes its three-axis encoder')
            self.digest = bytes.fromhex(policy.metadata['contract_sha256'])
            # UTST v1 kind 10 identifies the fixed 25-float observation layout.
            # The field sent by existing firmware is echoed for its action routing.
            self.supported_digests = None
        else:
            self.digest = contract(policy)
            self.supported_digests = (self.digest, contract(policy, OBSERVATION_PERIOD_MS))
        self.codec = PhysicalTelemetryCodec()
        self.session = secrets.randbits(32) or 1
        self.sequence = 0
        self.write_busy_drops = 0
        self.last_observation = None
        self.last_inference_tick = None
        self.last_frame = None
        self.last_frame_at = None
        self.next_inference_at = None
        self.next_source_tick = None
        self.estimated_observation = None
        self.estimated_source = None
        self.ready = False

    def _scheduled_frame(self, selected, now):
        if selected is not None:
            self.last_frame_at = now
        if not self.ready or now - self.last_frame_at >= FRAME_DEADLINE_S:
            self.ready = False
            self.next_inference_at = None
            self.next_source_tick = None
            return None
        if self.fudan:
            # Kind 10 already has a 100 Hz MCU clock. Never replay a cached
            # observation on a host timer or catch up by sending old actions.
            if selected is None:
                return None
            tick = self.last_observation[1]
            due = self.next_source_tick
            if due is not None and newer32(due, (tick + SOURCE_JITTER_MS) & 0xffffffff):
                return None
            # Allow 11/9 ms pairs without accumulating a faster cadence.
            if due is None or newer32(tick, due):
                due = tick
            self.next_source_tick = (due + ACTOR_PERIOD_MS) & 0xffffffff
            return selected
        if selected is not None:
            self.last_frame = selected
        due = self.next_inference_at
        if due is not None and now < due:
            return None
        if due is None or now - due >= ACTOR_PERIOD_S:
            due = now
        self.next_inference_at = due + ACTOR_PERIOD_S
        return self.last_frame

    def _send_action(self, digest, source_sequence, source_tick, action, now):
        body = digest + struct.pack('<III6f', self.session, source_sequence, source_tick, *action)
        packet = _frame(ACTION_KIND, self.sequence, int(now * 1000) & 0xffffffff, body)
        try:
            sent = self.transport.write(packet)
        except SerialWriteBusy:
            self.write_busy_drops += 1
            return
        if sent != len(packet):
            raise OSError('Incomplete Actor reply')
        self.sequence = (self.sequence + 1) & 0xffffffff

    def step(self):
        started = self.clock()
        selected = None
        for frame in self.codec.feed(self.transport.read()):
            if frame[5] != (10 if self.fudan else OBSERVATION_KIND):
                continue
            sequence, tick = struct.unpack_from('<II', frame, 8)
            frame_digest = frame[16:48]
            if self.supported_digests is not None and frame_digest not in self.supported_digests:
                if self.fixed_frequency:
                    self.last_mismatched_observation = (frame_digest, sequence, tick)
                    continue
                raise ValueError('MCU Actor contract differs from selected policy')
            if self.last_observation and (
                    not newer32(sequence, self.last_observation[0]) or
                    not newer32(tick, self.last_observation[1])):
                continue
            self.last_observation = (sequence, tick)
            self.ready = struct.unpack_from('<I', frame, 48)[0] == 1
            if not self.ready and self.velocity_estimator is not None:
                self.velocity_estimator.reset()
            if self.fudan:
                if self.ready:
                    # A serial read can deliver multiple consecutive 100 Hz observations.
                    self.policy.observe(struct.unpack_from('<25f', frame, 52), tick)
                else:
                    self.policy.reset()
                    self.last_inference_tick = None
                    self.next_source_tick = None
            selected = frame
        if self.fixed_frequency or self.fudan:
            selected = self._scheduled_frame(selected, started)
        if selected is None or not self.ready:
            return None
        sequence, tick = self.last_observation
        if not self.fixed_frequency and not self.fudan and self.last_inference_tick is not None:
            elapsed_ms = (tick - self.last_inference_tick) & 0xffffffff
            if elapsed_ms < ACTOR_PERIOD_MS:
                return None
        self.last_inference_tick = tick
        if self.fudan:
            output = self.policy.predict()
        else:
            observation = struct.unpack_from('<27f', selected, 52)
            if self.velocity_estimator is not None:
                if self.estimated_source != self.last_observation:
                    self.estimated_observation = self.velocity_estimator(observation, tick)
                    self.estimated_source = self.last_observation
                observation = self.estimated_observation
            output = self.policy(observation)
        action = finite_vector(output, 6, 'Actor output')
        now = self.clock()
        if now-started > FRAME_DEADLINE_S:
            return None
        if self.fixed_frequency and now - self.last_frame_at >= FRAME_DEADLINE_S:
            return None
        if self.reply:
            self._send_action(selected[16:48], sequence, tick, action, now)
        return action


def run(policy, port, duration, *, reply=False, velocity_estimator=None):
    from .transport import SerialTransport
    if not math.isfinite(duration) or duration < 0:
        raise ValueError('Duration must be nonnegative and finite')
    if reply and not policy.metadata.get('hardware_approved', False):
        raise ValueError('Selected policy has not passed physical hardware alignment/approval')
    continuous = duration == 0
    transport = SerialTransport(dict(port=port, baudrate=2000000, exclusive=continuous))
    count = 0
    try:
        stream = ActorStream(policy, transport, reply=reply, velocity_estimator=velocity_estimator,
                             fixed_frequency=continuous)
        parking = policy.parking if policy.metadata.get('parking_drift_correction') is not None else None
        started = last_observation_at = time.monotonic()
        next_cycle = started
        deadline = math.inf if continuous else started + duration
        next_report = started + BOOT_REPORT_PERIOD_S
        if continuous:
            print(json.dumps(dict(port=port, contract=stream.digest.hex(),
                                  timing_source='mcu_observation' if stream.fudan else 'host_timer',
                                  io_hz=HOST_IO_HZ, policy_hz=1000 // ACTOR_PERIOD_MS,
                                  action_hz=1000 // ACTOR_PERIOD_MS if reply else 0,
                                  reply_enabled=reply, parking_enabled=parking is not None,
                                  status='waiting_for_mcu')), flush=True)
        while time.monotonic() < deadline:
            previous_observation = stream.last_observation or stream.last_mismatched_observation
            if stream.step() is not None:
                count += 1
            if continuous:
                now = time.monotonic()
                latest_observation = stream.last_observation or stream.last_mismatched_observation
                if latest_observation != previous_observation:
                    last_observation_at = now
                elif now - last_observation_at >= BOOT_OBSERVATION_TIMEOUT_S:
                    raise TimeoutError('No new matching MCU observations; reopen the link')
                if now >= next_report:
                    mismatch = stream.last_mismatched_observation
                    status = 'receiving' if stream.last_observation else 'waiting_for_matching_mcu'
                    report = dict(status=status, mcu_ready=stream.ready, inferences=count, replies=stream.sequence,
                                  write_busy_drops=stream.write_busy_drops,
                                  mismatched_contract=mismatch[0].hex() if mismatch else None)
                    if parking is not None:
                        report.update(parking.status())
                    print(json.dumps(report), flush=True)
                    next_report = now + BOOT_REPORT_PERIOD_S
                next_cycle += HOST_IO_PERIOD_S
                now = time.monotonic()
                if next_cycle < now:
                    next_cycle = now + HOST_IO_PERIOD_S
                time.sleep(next_cycle - now)
            else:
                time.sleep(.001)
    finally:
        transport.close()
    return dict(inferences=count, replies=stream.sequence, mcu_ready=stream.ready,
                write_busy_drops=stream.write_busy_drops,
                observation_seen=stream.last_observation is not None)
