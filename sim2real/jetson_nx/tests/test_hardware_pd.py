"""Streaming policy references and real C PD core; all IO uses memory/stubs."""
import ctypes as C
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch
import zlib

import numpy as np

from test_nx_runtime import BUNDLE, FakePolicy, Clock, Link, sample
from wheelleg_deploy import actor_link, hardware_pd as h
from wheelleg_deploy.fudan_parking import ParkingDriftCorrection
from wheelleg_deploy.fudan_policy import FORMAT, FudanPolicy
from wheelleg_deploy.serial_probe import PhysicalTelemetryCodec
from wheelleg_deploy.torque_control import TorqueController
from wheelleg_deploy.transport import SerialWriteBusy

ROOT=Path(__file__).resolve().parents[1]


class ParkingTrimTests(unittest.TestCase):
    def test_forward_gain_only_changes_longitudinal_trim(self):
        config = json.loads((ROOT/'config/parking_trim.json').read_text())
        config.pop('forward_integral_gain', None)
        config['forward_trim_enabled'] = True
        old = ParkingDriftCorrection(config)
        slow = ParkingDriftCorrection(dict(config, forward_integral_gain=.0035))
        frame = np.zeros(25, dtype=np.float32)
        frame[[2, 5, 8, 15, 18, 19]] = [.02, -1., 1.3, -.03, -.03, .1]
        for trim in (old, slow):
            with patch.object(trim, 'standing_geometry', return_value=True):
                for tick in range(0, 800, 10):
                    trim.update(frame, 0., tick)
        self.assertGreater(old.applied_offset[0], 0.)
        self.assertLess(old.applied_offset[1], 0.)
        np.testing.assert_allclose(slow.applied_offset, old.applied_offset * [.25, 1.])

    def test_trim_survives_height_change_and_only_yaw_is_used_for_forward(self):
        trim = ParkingDriftCorrection(dict(
            wheel_radius_m=.06, hip_z_m=.025, joint_zero_rad=[0.] * 4,
            five_bar_geometry=dict(upper=[.21] * 2, lower=[.25] * 2,
                                  offsets=[-1.98, 2.08], scale=1., branch=1),
        ))
        frame = np.zeros(25, dtype=np.float32)
        frame[2] = .02
        frame[5] = -1.
        frame[8] = 1.3
        frame[[15, 18]] = .03
        frame[19] = .1

        with patch.object(trim, 'standing_geometry', return_value=True):
            for tick in range(0, 800, 10):
                trim.observe(frame)
                trim.update(frame, .24, tick)
        self.assertEqual(trim.mode, 'stationary')
        learned = trim.applied_offset.copy()
        self.assertTrue((learned < 0.).all())

        frame[8] = 1.4
        trim.observe(frame)
        trim.update(frame, .24, 800)
        self.assertEqual(trim.mode, 'height_change')
        np.testing.assert_array_equal(trim.applied_offset, learned)
        with patch.object(trim, 'standing_geometry', return_value=False):
            trim.observe(frame)
            trim.update(frame, .24, 810)
        self.assertEqual(trim.mode, 'height_change')
        np.testing.assert_array_equal(trim.applied_offset, learned)

        frame[6] = 1.
        trim.observe(frame)
        trim.update(frame, .24, 820)
        self.assertEqual(trim.mode, 'forward_yaw')
        np.testing.assert_array_equal(trim.applied_offset, [0., learned[1]])

        frame[7] = .1
        trim.observe(frame)
        trim.update(frame, .24, 830)
        self.assertFalse(trim.active)
        np.testing.assert_array_equal(trim.applied_offset, [0., 0.])

        frame[19] = 0.
        trim.observe(frame)
        self.assertFalse(trim.have_trim)
        np.testing.assert_array_equal(trim.offset, [0., 0.])


class FudanActorStreamTests(unittest.TestCase):
    def setUp(self):
        self.policy = Mock(spec=FudanPolicy)
        self.policy.metadata = {'format': FORMAT, 'contract_sha256': '22' * 32}
        self.policy.predict.return_value = [0.] * 6
        self.link, self.clock = Link(), Clock()
        self.stream = actor_link.ActorStream(self.policy, self.link, reply=True,
                                             clock=self.clock, fixed_frequency=True)

    @staticmethod
    def frame(seq, tick, valid=True):
        return h._frame(10, seq, tick, bytes.fromhex('11' * 32)
                        + struct.pack('<I25f', valid, *([0.] * 25)))

    def sources(self):
        return [struct.unpack_from('<II', frame, 52) for frame in self.link.sent]

    def test_host_timer_cannot_reuse_a_frame_when_mcu_phase_drifts(self):
        for ms, packet in [(0, self.frame(1, 100)), (10, b''), (12, self.frame(2, 110)),
                           (20, self.frame(3, 120)), (30, self.frame(3, 120)),
                           (32, self.frame(2, 110)), (40, b''), (52, b'')]:
            self.clock.now = ms / 1000
            self.link.incoming = packet
            self.stream.step()
        self.assertEqual(self.sources(), [(1, 100), (2, 110), (3, 120)])
        self.assertEqual(self.policy.predict.call_count, 3)
        self.assertFalse(self.stream.ready)

    def test_source_jitter_wrap_and_faster_observations(self):
        ticks = [0xfffffff6, 1, 10, 20, 25, 30, 35, 40]
        for i, tick in enumerate(ticks):
            self.clock.now = i * .008
            self.link.incoming = self.frame(i, tick)
            self.stream.step()
        self.assertEqual(self.sources(), [(i, ticks[i]) for i in (0, 1, 2, 3, 5, 7)])

    def test_batched_observations_update_history_once_each_but_only_reply_to_latest(self):
        self.link.incoming = self.frame(1, 10) + self.frame(2, 20)
        self.stream.step()
        self.assertEqual([call.args[1] for call in self.policy.observe.call_args_list], [10, 20])
        self.clock.now = .01
        self.link.incoming = self.frame(3, 30) + self.frame(4, 40, False)
        self.assertIsNone(self.stream.step())
        self.policy.reset.assert_called_once()
        self.clock.now = .02
        self.link.incoming = self.frame(5, 50)
        self.stream.step()
        self.assertEqual(self.sources(), [(2, 20), (5, 50)])

    def test_matching_observations_work_with_different_model_weights(self):
        policy = Mock(spec=FudanPolicy)
        policy.metadata = {'format': FORMAT, 'contract_sha256': '22' * 32}
        policy.predict.return_value = [0.] * 6
        link = Link()
        clock = Clock()
        stream = actor_link.ActorStream(policy, link, reply=True, clock=clock, fixed_frequency=True)
        board_id = bytes.fromhex('11' * 32)
        observation = tuple(map(float, range(25)))
        payload = struct.pack('<25f', *observation)
        not_ready = h._frame(10, 1, 10, board_id + struct.pack('<I', 0) + payload)
        ready = h._frame(10, 2, 20, board_id + struct.pack('<I', 1) + payload)
        wrong_type = h._frame(7, 2, 20, board_id + struct.pack('<I27f', 1, *observation, 0., 0.))
        link.incoming = not_ready + wrong_type + ready[:-1] + bytes([ready[-1] ^ 1])
        self.assertIsNone(stream.step())
        policy.observe.assert_not_called()
        policy.predict.assert_not_called()
        self.assertFalse(link.sent)

        clock.now = .010
        link.incoming = ready
        self.assertEqual(stream.step(), [0.] * 6)
        policy.observe.assert_called_once_with(observation, 20)
        self.assertEqual(link.sent[-1][16:48], board_id)
        self.assertEqual(struct.unpack_from('<II', link.sent[-1], 52), (2, 20))
        for tick in (.012, .014, .016, .018):
            clock.now = tick
            self.assertIsNone(stream.step())
        self.assertEqual(len(link.sent), 1)
        policy.predict.assert_called_once()

        clock.now = .020
        link.incoming = h._frame(10, 3, 30, board_id + struct.pack('<I', 1) + payload)
        self.assertEqual(stream.step(), [0.] * 6)
        self.assertEqual(len(link.sent), 2)
        self.assertEqual(struct.unpack_from('<II', link.sent[-1], 52), (3, 30))

    def test_busy_action_is_dropped_and_next_observation_is_used(self):
        policy = Mock(spec=FudanPolicy)
        policy.metadata = {'format': FORMAT, 'contract_sha256': '22' * 32}
        policy.predict.side_effect = [[1.] * 6, [2.] * 6]
        link, clock = Link(), Clock()
        stream = actor_link.ActorStream(policy, link, reply=True, clock=clock, fixed_frequency=True)
        payload = bytes.fromhex('11' * 32) + struct.pack('<I25f', 1, *([0.] * 25))

        link.incoming = h._frame(10, 1, 10, payload)
        with patch.object(link, 'write', side_effect=SerialWriteBusy):
            stream.step()
        self.assertEqual(stream.write_busy_drops, 1)
        self.assertEqual(stream.sequence, 0)

        clock.now = .010
        link.incoming = h._frame(10, 2, 20, payload)
        stream.step()
        self.assertEqual(stream.sequence, 1)
        self.assertEqual(len(link.sent), 1)
        self.assertEqual(struct.unpack_from('<II6f', link.sent[0], 52), (2, 20, *([2.] * 6)))


@unittest.skipUnless((BUNDLE/'runtime_config.json').exists(), 'Portable bundle required')
class StreamingPDTests(unittest.TestCase):
    def setUp(self):
        self.policy=FakePolicy(json.loads((BUNDLE/'runtime_config.json').read_text()), [.1,-.1,.2,-.1,.1,.2])
        self.policy.metadata['contract_sha256']='11'*32
        self.link=Link();self.clock=Clock()
        self.session=h.HardwarePDSession(self.policy,self.link,execute=True,clock=self.clock)

    def state(self,seq=1,tick=None,flags=15,remote=(0.,0.,.3),remote_ms=None):
        tick=round(10000+self.clock.now*1000) if tick is None else tick
        physical=[0,0,0,0,0,-1]+self.policy.cfg['leg_joint_position_offset']+[0]*14
        # Session, RX sequence, PD counter all remain zero: not an execution ACK.
        body=h.contract(self.policy)+struct.pack('<6I',0,0,0,flags,0,tick)+struct.pack('<30f',*(physical+[0]*6))+struct.pack('<II',0,0)
        if remote is not None:
            body = bytearray(body)
            struct.pack_into('<I',body,44,flags|h.REMOTE_COMMAND_VALID)
            struct.pack_into('<3fI',body,128,*remote,tick if remote_ms is None else remote_ms)
        return h._frame(6,seq,tick,body)

    def test_no_handshake_no_ack_wait_continuous_sending_and_local_history(self):
        self.assertIsNone(self.session.step());self.assertEqual(self.link.sent,[])
        for i in range(40):
            self.clock.now=i*.005
            self.link.incoming=self.state(i+1)
            self.session.step()
        self.assertEqual(len(self.link.sent),40)
        self.assertTrue(all(p[5]==5 for p in self.link.sent))
        self.assertEqual(struct.unpack_from('<I',self.link.sent[-1],20)[0],40)
        self.assertEqual(struct.unpack_from('<I',self.link.sent[-1],24)[0],10195)
        for actual,expected in zip(self.policy.inputs[1][21:27],self.policy.action):
            self.assertAlmostEqual(actual,expected)

    def test_start_waits_for_local_readiness_without_sending_targets_or_stop(self):
        self.link.incoming=self.state(flags=1,remote=None)
        self.assertIsNone(self.session.step())
        self.assertIn('physical alignment',self.session.waiting_for)
        self.assertIn('local permission',self.session.waiting_for)
        self.session.stop()
        self.assertEqual(self.link.sent,[])
        self.clock.now=.01
        self.link.incoming=self.state(2,remote=(0.,0.,.24))
        self.assertIsNotNone(self.session.step())
        self.assertEqual(self.session.waiting_for,[])
        self.assertEqual(struct.unpack_from('<I',self.link.sent[-1],28)[0],1)
        self.clock.now=.015
        self.link.incoming=self.state(3,flags=7)
        with self.assertRaisesRegex(RuntimeError,'local permission'):
            self.session.step()
        self.assertEqual(struct.unpack_from('<I',self.link.sent[-1],28)[0],2)

    def test_outside_joint_range_waits_at_start_and_stops_active_output(self):
        def with_overlimit_legs(seq):
            frame=bytearray(self.state(seq))
            struct.pack_into('<f',frame,72+7*4,1.646)
            struct.pack_into('<f',frame,72+9*4,-1.646)
            struct.pack_into('<I',frame,len(frame)-4,zlib.crc32(frame[:-4])&0xffffffff)
            return bytes(frame)

        self.link.incoming=with_overlimit_legs(1)
        self.assertIsNone(self.session.step())
        self.assertEqual(self.link.sent,[])
        self.assertTrue(any('LL_joint' in reason for reason in self.session.waiting_for))
        self.assertTrue(any('RL_joint' in reason for reason in self.session.waiting_for))
        self.clock.now=.005
        self.link.incoming=self.state(2)
        self.assertIsNotNone(self.session.step())
        self.clock.now=.010
        self.link.incoming=with_overlimit_legs(3)
        with self.assertRaisesRegex(RuntimeError,'feedback outside policy angle limits'):
            self.session.step()
        self.assertEqual(struct.unpack_from('<I',self.link.sent[-1],28)[0],2)

    def test_duplicate_state_cannot_keep_remote_command_alive(self):
        frame=self.state();self.link.incoming=frame;self.session.step()
        for i in range(1,6):
            self.clock.now=i*.005;self.link.incoming=frame;self.session.step()
        self.assertEqual(len(self.link.sent),6)
        self.clock.now=.031
        with self.assertRaisesRegex(RuntimeError,'remote command stale'):self.session.step()
        # One stop packet then no further output from the faulted session.
        self.assertEqual(struct.unpack_from('<I',self.link.sent[-1],28)[0],2)
        n=len(self.link.sent)
        with self.assertRaises(RuntimeError):self.session.step()
        self.assertEqual(len(self.link.sent),n)

    def test_read_only_never_writes_even_on_invalid_flags_or_close(self):
        self.session=h.HardwarePDSession(self.policy,self.link,command=[0,0,.3],clock=self.clock)
        self.link.incoming=self.state();self.session.step();self.session.stop()
        self.clock.now=.005;self.link.incoming=self.state(2,flags=0)
        with self.assertRaises(RuntimeError):self.session.step()
        self.assertEqual(self.link.sent,[])

    def test_fixed_zero_vy_provenance_and_nonzero_value_are_checked(self):
        frame=self.state(flags=15|h.VY_FIXED_ZERO)
        self.assertEqual(h.decode_state(frame)['vy_source'],'fixed_zero_assumption')
        bad=bytearray(frame);struct.pack_into('<f',bad,72+15*4,.1)
        struct.pack_into('<I',bad,len(bad)-4,zlib.crc32(bad[:-4])&0xffffffff)
        with self.assertRaisesRegex(ValueError,'Fixed-zero vy'):
            h.decode_state(bytes(bad))

    def test_source_age_clock_wrap_crc_fragmentation_and_contract(self):
        frame=self.state(tick=0xfffffffe);codec=PhysicalTelemetryCodec();frames=[]
        for b in b'noise'+frame:frames+=codec.feed(bytes([b]))
        self.assertEqual(frames,[frame]);self.link.incoming=frame;self.session.step()
        self.clock.now=.005;self.link.incoming=self.state(2,tick=3);self.session.step()
        damaged=bytearray(self.state(3,tick=8));damaged[68:72]=struct.pack('<I',0xffffff00)
        damaged[-4:]=struct.pack('<I',zlib.crc32(damaged[:-4])&0xffffffff)
        self.clock.now=.01;self.link.incoming=bytes(damaged)
        with self.assertRaisesRegex(RuntimeError,'source sample stale'):self.session.step()

    def test_remote_commands_reach_actor_and_loss_requests_stop(self):
        self.link.incoming=self.state(remote=(1.0,-.45,.36))
        result=self.session.step()
        scale=self.policy.cfg['obs_scales']
        self.assertGreater(result['policy_command'][0],0.)
        self.assertAlmostEqual(self.policy.inputs[-1][6],result['policy_command'][0]*scale['lin_vel'])
        self.assertAlmostEqual(self.policy.inputs[-1][7],-.45*scale['ang_vel'])
        self.assertAlmostEqual(self.policy.inputs[-1][8],.36*scale['height_measurements'],places=6)
        self.clock.now=.005
        self.link.incoming=self.state(2,remote=None)
        with self.assertRaisesRegex(RuntimeError,'remote command unavailable'):
            self.session.step()
        self.assertEqual(struct.unpack_from('<I',self.link.sent[-1],28)[0],2)

    def test_reference_mapping_preserves_selected_pd_target_and_limits(self):
        obs,raw=sample(self.policy)
        for action in ([2,-2,10,-2,2,-10],[0]*6,[.2]*6):
            self.policy.action=action
            old=TorqueController(self.policy).step(obs,raw,infer=True)
            new=h.ReferenceController(self.policy).step(obs,raw,infer=True,previous_action=[0]*6)
            self.assertEqual([new['targets'][i][0] for i in (0,1,3,4)],old['position_target_rad'])
            self.assertEqual([new['targets'][i][1] for i in (2,5)],old['wheel_target_rad_s'])

    def test_unapproved_bundle_fails_before_opening_uart(self):
        with patch('wheelleg_deploy.transport.SerialTransport') as serial:
            with self.assertRaisesRegex(ValueError,'approval'):h.run(self.policy,'never-open',1,[0,0,.3],True)
            serial.assert_not_called()

    def test_actor_stream_relays_raw_inference_only_when_mcu_ready(self):
        stream = actor_link.ActorStream(self.policy, self.link, reply=True, clock=self.clock)
        raw_action = [3., -2., 8., -4., 2., -9.]
        self.policy.action = raw_action
        observation = [0.]*27
        observation[5] = -1.
        observation[8] = 1.2
        payload = struct.pack('<27f', *observation)
        self.link.incoming = h._frame(7, 1, 10, stream.digest + struct.pack('<I', 0) + payload)
        self.assertIsNone(stream.step())
        self.assertFalse(self.link.sent)
        self.link.incoming = h._frame(7, 2, 20, stream.digest + struct.pack('<I', 1) + payload)
        self.assertEqual(stream.step(), raw_action)
        frame = self.link.sent[-1]
        self.assertEqual(len(frame), 88)
        self.assertEqual(frame[5], 8)
        self.assertEqual(struct.unpack_from('<II6f', frame, 52), (2, 20, *raw_action))
        self.link.incoming = h._frame(7, 3, 30, stream.digest + struct.pack('<I', 0) + payload)
        self.assertIsNone(stream.step())
        self.assertEqual(len(self.link.sent), 1)
        with patch('wheelleg_deploy.transport.SerialTransport') as serial:
            with self.assertRaisesRegex(ValueError,'approval'):
                actor_link.run(self.policy, 'never-open', 1, reply=True)
            serial.assert_not_called()

    def test_200hz_observations_keep_100hz_inference_and_echo_selected_frame(self):
        stream = actor_link.ActorStream(self.policy, self.link, reply=True, clock=self.clock)
        digest = actor_link.contract(self.policy, actor_link.OBSERVATION_PERIOD_MS)
        obs = struct.pack('<27f', *([0.] * 27))
        for i in range(400):
            self.clock.now = i * .005
            tick = (0xfffffff0 + 5 * i) & 0xffffffff
            self.link.incoming = h._frame(7, i, tick, digest + struct.pack('<I', 1) + obs)
            stream.step()
        self.assertEqual(len(self.policy.inputs), 200)
        self.assertEqual(len(self.link.sent), 200)
        self.assertTrue(all(frame[16:48] == digest for frame in self.link.sent))
        self.assertEqual([struct.unpack_from('<I', frame, 52)[0] for frame in self.link.sent],
                         list(range(0, 400, 2)))
        self.assertEqual(stream.last_observation[0], 399)

    def test_actor_stream_prefers_latest_observation_in_a_read(self):
        stream = actor_link.ActorStream(self.policy, self.link, reply=True, clock=self.clock)
        digest = actor_link.contract(self.policy, actor_link.OBSERVATION_PERIOD_MS)
        obs = struct.pack('<27f', *([0.] * 27))
        def observation(sequence, tick, valid):
            return h._frame(7, sequence, tick, digest + struct.pack('<I', valid) + obs)

        self.link.incoming = observation(1, 5, 1) + observation(2, 10, 1)
        stream.step()
        self.assertEqual(struct.unpack_from('<II', self.link.sent[-1], 52), (2, 10))
        self.link.incoming = observation(3, 15, 1) + observation(4, 20, 0)
        self.assertIsNone(stream.step())
        self.assertEqual(len(self.link.sent), 1)

    def test_real_c_pd_receives_without_echo_ack_bounds_timeout_and_zero(self):
        cc=shutil.which('cc');base=ROOT.parent/'new/series_balance_rtos/control'
        if not cc or not base.exists():self.skipTest('Firmware source/compiler absent on this machine')
        wrapper='''
#include "rl_pd.h"
#include "test_config.h"
static RL_PD p;
void init(void){RL_PDInit(&p,&clt_pd_config);}
int accept(const unsigned char *b,unsigned n,unsigned now){return RL_PDAccept(&p,b,n,now);}
int step(unsigned now,int enabled,int valid){float q[6]={0},dq[6]={0};return RL_PDStep(&p,q,dq,now,enabled,valid);}
float effort(unsigned i){return p.effort[i];}
unsigned fault(void){return p.fault;}
unsigned cycles(void){return p.pd_cycles;}
'''
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);(d/'test_config.h').write_text(h.c_configuration(self.policy));(d/'wrapper.c').write_text(wrapper)
            build=subprocess.run([cc,'-std=c99','-Wall','-Wextra','-Werror','-shared','-fPIC','-I'+str(base),'-I'+str(d),str(base/'rl_pd.c'),str(d/'wrapper.c'),'-lm','-o',str(d/'pd.so')],capture_output=True,text=True)
            self.assertEqual(build.returncode,0,build.stderr)
            lib=C.CDLL(str(d/'pd.so'));lib.effort.restype=C.c_float
            obs,raw=sample(self.policy);targets=h.ReferenceController(self.policy).step(obs,raw,infer=True,previous_action=[0]*6)
            def send(seq=1,now=100,mode=1,change=None):
                data=dict(targets=targets['targets'],action=targets['effective_action'])
                if change:change(data)
                p=h.encode_targets(sequence=seq,tick=0xf0000000,session=10,source_sequence=999,source_tick=0,mode=mode,contract_hash=h.contract(self.policy),**data)
                return lib.accept(p,len(p),now)
            lib.init();self.assertEqual(send(),1) # No prior state/HELLO required.
            self.assertEqual(lib.step(100,0,1),0)
            self.assertTrue(all(lib.effort(i)==0 for i in range(6)))
            self.assertEqual(lib.step(100,1,1),1)
            expected=targets['targets'][0][0]*targets['targets'][0][3]+targets['targets'][0][2]
            limit=self.policy.cfg['leg_effort_limit'];expected=max(-limit,min(limit,expected))
            self.assertAlmostEqual(lib.effort(0),expected,places=4)
            self.assertEqual(lib.step(200,1,1),1);self.assertEqual(lib.step(201,1,1),0)
            self.assertEqual(lib.fault(),1);self.assertTrue(all(lib.effort(i)==0 for i in range(6)))
            self.assertEqual(send(2,202),1);self.assertEqual(lib.step(202,1,1),0) # Fault latches.
            lib.init();self.assertEqual(send(),1);self.assertEqual(send(),0) # Duplicate rejected.
            self.assertEqual(send(2,change=lambda d:d['targets'][0].__setitem__(3,100000)),0)
            targets=h.ReferenceController(self.policy).step(obs,raw,infer=True,previous_action=[0]*6)
            self.assertEqual(send(2,mode=2),1);self.assertEqual(lib.step(100,1,1),0)

if __name__=='__main__':unittest.main()
