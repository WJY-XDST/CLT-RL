"""Local-MCU PD contract, inspired by SCUT's q/dq/effort/kp/kd interface.

UTST is retained: no HELLO, no network clock synchronization assumption.
Default run is read-only. No legacy final-torque frame is sent on this path.
"""
import hashlib
import json
import math
import secrets
import struct
import time
import zlib

from .schema import finite_vector, validate_observation
from .observation import build_observation, CommandRamp
from .targets import clip_action
from .torque_control import gravity_effort, LEG_COLUMNS
from .serial_probe import PhysicalTelemetryCodec
from .wire import newer32

COMMAND_BYTES = 216
STATE_BYTES = 204
STATE_TIMEOUT_S = .100
CONTROL_PERIOD_S = .002  # 500Hz reference stream; inference uses the model period.
SENSOR_VALID, VELOCITY_VALID, CALIBRATED, LOCAL_ENABLED, ACTIVE, FAULT = 1, 2, 4, 8, 16, 32
REMOTE_COMMAND_VALID = 128
REMOTE_MAX_AGE_MS = 30
VY_FIXED_ZERO = 64  # Explicit deployment assumption; not a lateral measurement.


def contract(policy):
    spec = dict(revision='utst_local_pd_stream_v3_et08_commands', policy_contract=policy.metadata['contract_sha256'],
                order=['LB', 'LL', 'LW', 'RB', 'RL', 'RW'],
                equation='kp*(q_ref-q)+kd*(dq_ref-dq)+effort; final clamp on MCU',
                previous_action='previous clipped policy reference; no execution acknowledgement',
                communication='independent streams; valid state gate; 100ms receive timeout')
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(',', ':')).encode()).digest()


def _frame(kind, sequence, tick, body):
    head = struct.pack('<4sBBHII', b'UTST', 1, kind, 20+len(body), sequence, tick)
    data = head+body
    return data+struct.pack('<I', zlib.crc32(data)&0xffffffff)


def encode_targets(*, sequence, tick, session, source_sequence, source_tick, mode,
                   contract_hash, targets, action, timeout_ms=100):
    if mode not in (0, 1, 2) or not 1 <= timeout_ms <= 100 or not session:
        raise ValueError('Invalid PD mode/session/timeout')
    if len(contract_hash) != 32 or len(targets) != 6:
        raise ValueError('Expected contract SHA256 and six motor targets')
    body = struct.pack('<5I', session, source_sequence, source_tick, mode, timeout_ms)+contract_hash
    for row in targets:
        values = finite_vector(row, 5, 'position velocity effort kp kd')
        if values[3] < 0 or values[4] < 0:
            raise ValueError('PD gains must be nonnegative')
        body += struct.pack('<5f', *values)
    body += struct.pack('<6f', *finite_vector(action, 6, 'effective action'))
    return _frame(5, sequence, tick, body)


def decode_state(frame):
    if (len(frame) != STATE_BYTES or frame[:8] != b'UTST\x01\x06\xcc\x00'
            or zlib.crc32(frame[:-4])&0xffffffff != struct.unpack_from('<I', frame, 200)[0]):
        raise ValueError('Invalid local-PD state frame')
    seq, tick = struct.unpack_from('<II', frame, 8)
    session, received, pd_cycles, flags, blockers, sample_ms = struct.unpack_from('<6I', frame, 48)
    values = finite_vector(struct.unpack_from('<18f', frame, 72), 18, 'PD state')
    effort = finite_vector(struct.unpack_from('<6f', frame, 168), 6, 'PD effort')
    remote = None
    remote_ms = None
    if flags & REMOTE_COMMAND_VALID:
        remote = finite_vector(struct.unpack_from('<3f', frame, 144), 3, 'ET08 command')
        remote_ms = struct.unpack_from('<I', frame, 156)[0]
    if flags & VY_FIXED_ZERO and values[15] != 0.:
        raise ValueError('Fixed-zero vy contract contains nonzero lateral velocity')
    rejected, host_time_ms = struct.unpack_from('<II', frame, 192)
    return dict(sequence=seq, tick=tick, contract=frame[16:48], session=session,
                received=received, pd_cycles=pd_cycles, flags=flags, blockers=blockers,
                sample_ms=sample_ms, physical=values+[0.]*6, effort=effort,
                remote_command=remote, remote_ms=remote_ms,
                rejected=rejected, echoed_host_time_ms=host_time_ms,
                vy_source='fixed_zero_assumption' if flags & VY_FIXED_ZERO else 'estimator_or_unavailable')


class ReferenceController:
    """Only map actions to references; do not compute PD on the NX."""
    def __init__(self, policy):
        self.policy, self.cfg = policy, policy.cfg
        self.action = [0.]*6
        self.positions = list(self.cfg['leg_joint_position_offset'])
        self.wheels = [0., 0.]

    def step(self, observation, raw, *, infer, previous_action):
        cfg = self.cfg
        obs = list(observation)
        raw = finite_vector(raw, 10, 'raw q4 dq4 wheels2')
        c = cfg['obs_clip']['action']
        obs[21:27] = [max(-c, min(c, a)) for a in finite_vector(previous_action, 6, 'previous policy reference')]
        validate_observation(obs, self.policy.schema, cfg)
        if infer:
            self.action = clip_action(self.policy(obs), cfg)
            for j, column in enumerate(LEG_COLUMNS):
                offset, scale = cfg['leg_joint_position_offset'][j], cfg['leg_joint_position_scale'][j]
                low, high = cfg['leg_joint_position_limits'][j]
                margin = cfg['leg_joint_target_limit_margin']
                low, high = max(low+margin, offset-scale), min(high-margin, offset+scale)
                if not low <= offset <= high:
                    raise ValueError('Invalid motor target limits')
                self.positions[j] = max(low, min(high, offset+scale*self.action[column]))
                self.action[column] = (self.positions[j]-offset)/scale
            self.wheels = [self.action[i]*cfg['action_scale_vel'] for i in (2, 5)]
        ff = (gravity_effort(raw[:4], math.asin(max(-1., min(1., obs[3]))), cfg)
              if cfg['leg_joint_gravity_feedforward'] else [0.]*4)
        targets = [[0.]*5 for _ in range(6)]
        for j, column in enumerate(LEG_COLUMNS):
            effort = max(-cfg['leg_effort_limit'], min(cfg['leg_effort_limit'], ff[j]))
            targets[column] = [self.positions[j], 0., effort,
                               cfg['leg_joint_stiffness'], cfg['leg_joint_damping']]
        for j, column in enumerate((2, 5)):
            targets[column] = [0., self.wheels[j], 0., 0., cfg['wheel_damping']]
        return dict(targets=targets, effective_action=list(self.action))


def c_configuration(policy, *, digest=None):
    cfg = policy.cfg
    low, high, velocity, effort, kp, kd = ([] for _ in range(6))
    for i in range(6):
        if i in LEG_COLUMNS:
            j = LEG_COLUMNS.index(i)
            lo, hi = cfg['leg_joint_position_limits'][j]
            low.append(lo); high.append(hi); velocity.append(0.)
            effort.append(cfg['leg_effort_limit']); kp.append(cfg['leg_joint_stiffness']); kd.append(cfg['leg_joint_damping'])
        else:
            low.append(0.); high.append(0.)
            velocity.append(cfg['action_scale_vel']*cfg.get('wheel_action_limit', 1.))
            effort.append(cfg['wheel_effort_limit']); kp.append(0.); kd.append(cfg['wheel_damping'])
    array = lambda values: '{'+','.join(format(float(v), '.9e')+'f' for v in values)+'}'
    return ('/* Generated for the installed Actor; motor calibration remains independent. */\n'
            '#ifndef CLT_RL_PD_CONFIG_H\n#define CLT_RL_PD_CONFIG_H\n#include "rl_pd.h"\n'
            'static const RL_PDConfig clt_pd_config = {\n{'+','.join(str(v) for v in (contract(policy) if digest is None else digest))+'},\n'
            +',\n'.join(array(v) for v in (low, high, velocity, effort, kp, kd))+'\n};\n#endif\n')


class HardwarePDSession:
    def __init__(self, policy, transport, *, execute=False, command=None, clock=time.monotonic):
        self.policy, self.transport, self.execute, self.clock = policy, transport, execute, clock
        self.codec = PhysicalTelemetryCodec()
        self.controller = ReferenceController(policy)
        self.digest = contract(policy)
        self.session = secrets.randbits(32) or 1
        self.sequence = 1
        self.latest = None
        self.received_at = clock()
        self.started = clock()
        self.period = float(policy.metadata['policy_period_s'])
        self.next_inference = None
        self.ramp = CommandRamp(policy.cfg)
        if execute and command is not None:
            raise ValueError('Execute mode takes its command from the MCU remote')
        self.request = command
        self.command = None
        self.previous_action = [0.]*6
        self.fault = None
        self.last_step = None
        self.waiting_for = ['MCU state']
        self.control_started = False
        self.reference_attempted = False

    def _send(self, result, mode):
        s = self.latest
        packet = encode_targets(sequence=self.sequence, tick=int(self.clock()*1000)&0xffffffff,
            session=self.session, source_sequence=s['sequence'] if s else 0, source_tick=s['tick'] if s else 0,
            mode=mode, contract_hash=self.digest, targets=result['targets'], action=result['effective_action'])
        if self.transport.write(packet) != len(packet):
            raise OSError('Incomplete PD target frame write')
        seq = self.sequence
        self.sequence = (seq+1)&0xffffffff
        return seq

    def stop(self):
        if self.execute and self.reference_attempted:
            self._send(dict(targets=[[0.]*5 for _ in range(6)], effective_action=[0.]*6), 2)
            self.reference_attempted = False

    def _readiness(self, state, now):
        if state['flags'] & FAULT:
            raise RuntimeError('MCU PD fault')
        missing = []
        source_age_ms = ((state['tick']-state['sample_ms']) & 0xffffffff) + (now-self.received_at)*1000.
        if source_age_ms > 30:
            missing.append('MCU source sample stale')
        for flag, name in ((SENSOR_VALID, 'sensors'), (VELOCITY_VALID, 'velocity'),
                           (CALIBRATED, 'physical alignment')):
            if not state['flags'] & flag:
                missing.append(name)
        if self.execute:
            if not state['flags'] & LOCAL_ENABLED:
                missing.append('local permission')
            if state['flags'] & SENSOR_VALID:
                for joint, position, (lower, upper) in zip(
                        self.policy.cfg['leg_joint_names'], state['physical'][6:10],
                        self.policy.cfg['leg_joint_position_limits']):
                    if not lower <= position <= upper:
                        missing.append(f'{joint} feedback outside policy angle limits ({position:+.3f} rad)')
        if self.request is None:
            if state['remote_command'] is None:
                missing.append('remote command unavailable')
            else:
                remote_age_ms = ((state['tick']-state['remote_ms']) & 0xffffffff) + (now-self.received_at)*1000.
                if remote_age_ms > REMOTE_MAX_AGE_MS:
                    missing.append('remote command stale')
        return missing

    def step(self):
        if self.fault:
            raise RuntimeError(self.fault)
        now = self.clock()
        try:
            if self.last_step is not None and now-self.last_step > STATE_TIMEOUT_S:
                raise RuntimeError('Host scheduling timeout')
            self.last_step = now
            for f in self.codec.feed(self.transport.read()):
                if f[5] != 6:
                    continue
                state = decode_state(f)
                if state['contract'] != self.digest:
                    raise RuntimeError('MCU local-PD contract differs from selected Actor')
                if self.latest and (not newer32(state['sequence'], self.latest['sequence']) or
                                    not newer32(state['tick'], self.latest['tick'])):
                    continue
                self.latest = state
                self.received_at = now
            if not self.latest:
                if now-self.started > 1.:
                    raise RuntimeError('No local-PD state within one second')
                return None
            s = self.latest
            if now-self.received_at > STATE_TIMEOUT_S:
                raise RuntimeError('Feedback timeout')
            self.waiting_for = self._readiness(s, now)
            if self.waiting_for:
                if self.control_started:
                    raise RuntimeError(', '.join(self.waiting_for))
                return None
            request = s['remote_command'] if self.request is None else self.request
            infer = self.next_inference is None or now >= self.next_inference
            if infer:
                self.command = self.ramp.step(request, self.period)
                self.next_inference = now+self.period
            obs = build_observation(s['physical'], self.command, self.policy.cfg, self.policy.schema)
            raw = s['physical'][6:14]+s['physical'][16:18]
            result = self.controller.step(obs, raw, infer=infer, previous_action=self.previous_action)
            if self.clock()-now > STATE_TIMEOUT_S or self.clock()-self.received_at > STATE_TIMEOUT_S:
                raise RuntimeError('Control computation deadline missed')
            if self.execute:
                self.reference_attempted = True
                self._send(result, 1)
            self.control_started = True
            if infer:
                self.previous_action = result['effective_action']
            return dict(result, state_sequence=s['sequence'], execute=self.execute,
                        requested_command=list(request), policy_command=list(self.command),
                        inference_performed=infer, pd_cycles=s['pd_cycles'])
        except (ValueError, RuntimeError, OSError) as error:
            self.fault = str(error)
            try:
                self.stop()
            except (OSError, ValueError):
                pass
            raise


def run(policy, port, duration, command=None, execute=False):
    from .transport import SerialTransport
    from .nx_runtime import warmup
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('Duration must be positive and finite')
    if execute and not policy.metadata.get('hardware_approved', False):
        raise ValueError('Selected policy has not passed physical hardware alignment/approval')
    if command is not None:
        if execute:
            raise ValueError('Execute mode takes its command from the MCU remote')
        CommandRamp(policy.cfg).step(command, float(policy.metadata['policy_period_s']))
    warmup(policy)
    transport = SerialTransport(dict(port=port, baudrate=2000000))
    session = HardwarePDSession(policy, transport, execute=execute, command=command)
    deadline = time.monotonic()+duration
    count = 0
    try:
        while time.monotonic() < deadline:
            start = time.monotonic()
            if session.step() is not None:
                count += 1
            time.sleep(max(0., CONTROL_PERIOD_S-(time.monotonic()-start)))
    finally:
        try:
            session.stop()
        finally:
            transport.close()
    return dict(control_steps=count, execute=execute, state_timeout_ms=100,
                waiting_for=session.waiting_for, hardware_approved=policy.metadata.get('hardware_approved', False),
                last_state_flags=session.latest['flags'] if session.latest else None,
                last_remote_command=session.latest['remote_command'] if session.latest else None,
                handshake=False, per_command_ack=False)
