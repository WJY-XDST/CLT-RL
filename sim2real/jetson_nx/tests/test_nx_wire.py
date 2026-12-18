"""Binary ABI, real PTY transport, and the actual two-file MCU state machine."""
import ctypes as C
import importlib.util
import json
import os
from pathlib import Path
import select
import shutil
import struct
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch
import zlib

from wheelleg_deploy import wire as w
from wheelleg_deploy.serial_interface import RobotSerialInterface, open_robot_serial

ROOT = Path(__file__).resolve().parents[1]
MCU_SOURCE = ROOT.parent/"series_balance_rtos/control"
if not MCU_SOURCE.exists():
    MCU_SOURCE = ROOT/"mcu_reference"
CONTRACT = "11" * 32


MCU_UART_TEST_STUB=r'''
#include <stdint.h>
#include <stddef.h>
typedef int StaticQueue_t; typedef int StaticTask_t; typedef int BaseType_t;
typedef uint32_t StackType_t; typedef uint32_t TickType_t; typedef void* TaskHandle_t;
typedef struct {uint8_t *Data;uint16_t Size;} UART_RxBuffer;
typedef struct {uint8_t *Data;uint16_t Size;} UART_TxBuffer;
typedef struct {int gState;} Handle;
typedef struct {void *g_xQueueUart;int RxStatus;} Uart;
static Handle huart8;static Uart uart8;static int depth;static uint32_t now;
#define HAL_UART_STATE_READY 0
#define HAL_OK 0
#define HAL_ERROR 1
#define pdPASS 1
#define pdFAIL 0
#define tskIDLE_PRIORITY 0
#define pdMS_TO_TICKS(x) (x)
#define taskENTER_CRITICAL() (++depth)
#define taskEXIT_CRITICAL() (--depth)
#define xQueueSendFromISR(...) 1
#define xQueueReceive(...) 0
#define xTaskCreateStatic(...) ((TaskHandle_t)1)
#define xTaskGetTickCount() 0
#define vTaskDelayUntil(...) ((void)0)
#define pdTRUE 1
#define pdFALSE 0
#define vTaskNotifyGiveFromISR(...) ((void)0)
#define portYIELD_FROM_ISR(...) ((void)0)
#define ulTaskNotifyTake(...) 0
static uint32_t test_get_tick(void){return now;}
#define HAL_GetTick() test_get_tick()
#define HAL_UART_AbortReceive(...) 0
#define UART_RecoverReceive(...) ((void)0)
#define UART_ENABLE_IT(...) 0
static int UART_Send(Uart*,UART_TxBuffer*);
'''


def firmware_estimates_velocity_on_nx():
    header = ROOT.parent/'new/series_balance_rtos/control/rl_pd_config.h'
    return '#define CLT_ACTOR_ESTIMATE_VELOCITY_ON_NX 1' in header.read_text()


class Clock:
    now = 0.
    def __call__(self):
        return self.now


class Link:
    def __init__(self):
        self.incoming = b""
        self.sent = []
        self.closed = False
    def read(self):
        data, self.incoming = self.incoming, b""
        return data
    def write(self, data):
        self.sent.append(data)
        return len(data)
    def close(self):
        self.closed = True


def status(sequence=1, tick=1000, session=7, contract=CONTRACT, ack=0):
    obs = [0.] * 27
    obs[5], obs[8] = -1., 1.5
    return w.Packet(w.STATUS, session, sequence, tick,
                    w.status_payload(contract, 3, ack, obs, [0.] * 10))


class PhysicalTelemetryTests(unittest.TestCase):
    def test_actor_round_trip_and_remote_disable_do_not_depend_on_nx(self):
        from wheelleg_deploy.serial_probe import PhysicalTelemetryCodec
        cc=shutil.which('cc')
        source=ROOT.parent/'new/series_balance_rtos/Usr/Module_task/host_link.c'
        if not cc or not source.exists():
            self.skipTest('Native source/compiler unavailable')
        harness=r'''
#include <assert.h>
#include <stdio.h>
static uint8_t captured[224];
static int writes, nonzero_writes;
static int UART_Send(Uart *u, UART_TxBuffer *tx)
{
    assert(!depth);
    memcpy(captured,tx->Data,tx->Size);
    return HAL_OK;
}
static int motor(const float efforts[6])
{
    unsigned i;
    ++writes;
    for (i=0;i<6;i++) if (efforts[i]!=0.f) {++nonzero_writes;break;}
    return 1;
}
static void reply(uint8_t *packet, const uint8_t *observation)
{
    const float actions[6]={3.f,-2.f,8.f,-4.f,2.f,-9.f};
    unsigned i;
    memcpy(packet,"UTST\x01\x08\x58\x00",8);
    put_u32(packet+8,1); put_u32(packet+12,1);
    memcpy(packet+16,clt_pd_config.contract,32);
    put_u32(packet+48,12); put_u32(packet+52,get_u32(observation+8));
    put_u32(packet+56,get_u32(observation+12));
    for (i=0;i<6;i++) put_float(packet+60+4*i,actions[i]);
    put_u32(packet+84,crc32(packet,84));
}
int main(void)
{
    uint8_t sw[4]={1,3,2,0};
    uint16_t channels[4]={1024,1024,1125,1250};
    float feedback[18]={30.f,-24.f,2.f,0,0,-1,.9f,-.4f,-.1f,.2f,60.f,-55.f,3.f,4.f,6.f,0,120.f,-98.f};
    HostLink_RxMessage m={0};
    HostLink_Init();
    assert(HostLink_BindPDOutput(motor));
    now=100;
    HostLink_RecordRemote(channels,sw,1,now);
    HostLink_RecordPDFeedback(feedback,7u,now);
    send_actor_state(now);
    assert(!get_u32(captured+48));
    reply(m.data,captured); m.size=RL_PD_ACTION_BYTES; m.received_ms=now;
    receive_bytes(&m);
    assert(!pd.have_command && writes==0);

    HostLink_SetPDPermission(1u);
    send_actor_state(now);
    assert(get_u32(captured+48)==1);
    fwrite(captured,1,HOST_LINK_ACTOR_STATE_BYTES,stdout);
    reply(m.data,captured);
    receive_bytes(&m);
    assert(pd.have_command && !pd.active);
    assert(pd.target[0].kp==20.f && pd.target[2].kp==0.f && pd.target[2].kd==.2f);
    assert(pd.target[2].velocity==45.f && pd.target[5].velocity==-45.f);
    assert(fabsf(pd.target[0].position-(clt_actor_config.joint_offset[0]+1.2f))<1.e-6f);
    receive_bytes(&m);
    assert(pd.rejected==2u); /* disarmed and duplicate packets */
    update_pd(now);
    assert(pd.active && nonzero_writes==1);
    now=110;
    HostLink_RecordPDFeedback(feedback,7u,now);
    send_actor_state(now);
    assert(get_u32(captured+48)==1);
    fwrite(captured,1,HOST_LINK_ACTOR_STATE_BYTES,stdout);
    HostLink_InvalidateRemote(); /* isOnline false before the next local servo tick */
    update_pd(now);
    assert(!pd.active && nonzero_writes==1 && writes==2);
    send_actor_state(now);
    assert(!get_u32(captured+48));
    HostLink_RecordRemote(channels,sw,1,now);
    send_actor_state(now);
    assert(!get_u32(captured+48)); /* restoring the link alone cannot re-arm */
    HostLink_SetPDPermission(0u);
    sw[1]=2u;
    HostLink_RecordRemote(channels,sw,1,++now);
    update_pd(now);
    assert(!pd.fault && !pd.have_command);
    sw[1]=3u;
    HostLink_RecordRemote(channels,sw,1,++now);
    HostLink_SetPDPermission(1u);
    send_actor_state(now);
    assert(get_u32(captured+48)==1);
    reply(m.data,captured);
    put_u32(m.data+8,2u);
    put_u32(m.data+84,crc32(m.data,84));
    m.received_ms=now;
    receive_bytes(&m);
    update_pd(now);
    assert(pd.active && nonzero_writes==2 && writes==3);
    sw[1]=2u;
    HostLink_RecordRemote(channels,sw,1,++now);
    update_pd(now); /* The fresh SB=2 stops PD even before chassis permission is updated. */
    assert(!pd.active && !pd.have_command && nonzero_writes==2 && writes==4);
    return 0;
}
'''
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            (path/'uart_base.h').write_text(MCU_UART_TEST_STUB)
            (path/'all_init.h').write_text('#define CLT_PRIORITY_UART 2\n')
            (path/'check.c').write_text('#include "'+str(source)+'"\n'+harness)
            build=subprocess.run([cc,'-std=c99','-Wno-attributes','-I'+str(path),str(path/'check.c'),
                str(source.parents[2]/'control/rl_pd.c'),'-lm','-o',str(path/'check')],capture_output=True,text=True)
            self.assertEqual(build.returncode,0,build.stderr)
            result=subprocess.run([str(path/'check')],capture_output=True)
            self.assertEqual(result.returncode,0,result.stderr)
        frames=PhysicalTelemetryCodec().feed(result.stdout)
        self.assertEqual([frame[5] for frame in frames],[7,7])
        first,second=(struct.unpack_from('<27f',frame,52) for frame in frames)
        self.assertAlmostEqual(first[0],5.)
        self.assertAlmostEqual(first[6],.024)
        self.assertAlmostEqual(first[7],-.12625)
        self.assertAlmostEqual(first[8],1.15 if firmware_estimates_velocity_on_nx() else 1.2,places=6)
        if firmware_estimates_velocity_on_nx():
            self.assertEqual(first[17:19], (0., 0.))
        self.assertEqual(first[21:],(0.,)*6)
        self.assertAlmostEqual(second[6],.048)
        for actual, expected in zip(second[21:], (1.,-1.,1.,-1.,1.,-1.)):
            self.assertAlmostEqual(actual, expected, places=6)

    def reference(self):
        return dict(format='imu_world_level_rp_offset_v1',scope='physical_telemetry_alignment_only',
                    offset_deg=dict(roll=10.,pitch=-20.,yaw=0.),yaw_reference='INS_reset_heading_unchanged')

    def frame(self, kind=3, seq=1, tick=100, flags=0x1737):
        size=192 if kind==3 else 64
        data=bytearray(size)
        struct.pack_into('<4sBBHII',data,0,b'UTST',1,kind,size,seq,tick)
        if kind==3:
            struct.pack_into('<I9I',data,16,flags,*([95]*9))
            values=[1.,-2.,.5, 10.,-20.,179., 1.,0.,0.,0., .1,.2,9.8,
                    10.,20.,30.,40., 1.,2.,3.,4., 123.,-456., .25,0.]
            struct.pack_into('<25f',data,56,*values)
            struct.pack_into('<4H',data,156,1024,1025,1026,1027)
            data[164:168]=bytes([1,2,3,0])
            struct.pack_into('<4H4hI',data,168,100,101,102,103,-300,-299,-298,-297,3)
        struct.pack_into('<I',data,size-4,zlib.crc32(data[:-4])&0xffffffff)
        return bytes(data)

    def leg_frame(self,seq=1,tick=100,flags=127):
        data=bytearray(160)
        struct.pack_into('<4sBBHIII',data,0,b'UTST',1,4,160,seq,tick,flags)
        struct.pack_into('<7I',data,20,95,94,94,94,94,94,2)
        struct.pack_into('<12f',data,48,.3,.02,1.5,.1,.05,.03,.31,-.02,1.6,-.1,-.05,-.03)
        struct.pack_into('<I',data,96,95)
        data[100:106]=bytes([1]*6)
        data[106:109]=struct.pack('<3b',0,-1,1)
        struct.pack_into('<I',data,132,1)
        struct.pack_into('<I',data,156,zlib.crc32(data[:-4])&0xffffffff)
        return bytes(data)

    def test_leg_rl_frame_units_validity_and_independent_stream_sequences(self):
        from wheelleg_deploy.serial_probe import decode_leg_telemetry,observe_physical_link,PhysicalTelemetryCodec
        v=decode_leg_telemetry(self.leg_frame())
        self.assertAlmostEqual(v['left']['length_m'],.3)
        self.assertAlmostEqual(v['right']['u0_rad'],1.6)
        self.assertTrue(v['left']['valid']['rates']);self.assertTrue(v['right']['valid']['legacy_theta'])
        self.assertEqual(v['robot_status']['off_ground_left'],-1)
        self.assertTrue(v['model_inference_allowed']);self.assertFalse(v['motor_execution_feedback_available'])
        link=Link();link.incoming=self.frame(2)+self.leg_frame()+self.frame()+self.leg_frame(seq=3)
        clock=Clock()
        result=observe_physical_link('fake',duration_s=.005,transport_factory=lambda c:link,clock=clock,sleep=lambda dt:setattr(clock,'now',clock.now+dt))
        self.assertEqual(result['missing_by_kind'],{'2':0,'3':0,'4':1,'6':0})
        self.assertEqual(result['physical_frames'],1);self.assertEqual(result['leg_frames'],2)
        self.assertEqual(link.sent,[])
        codec=PhysicalTelemetryCodec();frames=[]
        for value in link.incoming+self.leg_frame():frames+=codec.feed(bytes([value]))
        self.assertEqual(len(frames),1)

    def test_leg_stale_sources_nonfinite_values_and_invalid_permission(self):
        from wheelleg_deploy.serial_probe import decode_leg_telemetry
        for offset,value,expected in [(24,0,'left_geometry'),(40,0,'legacy'),(96,0,'status')]:
            data=bytearray(self.leg_frame());struct.pack_into('<I',data,offset,value)
            struct.pack_into('<I',data,156,zlib.crc32(data[:-4])&0xffffffff)
            v=decode_leg_telemetry(bytes(data))
            if expected=='left_geometry':self.assertFalse(v['left']['valid']['geometry']);self.assertTrue(v['right']['valid']['geometry'])
            elif expected=='legacy':self.assertFalse(v['left']['valid']['legacy_theta']);self.assertTrue(v['left']['valid']['geometry'])
            else:self.assertFalse(v['robot_status_valid']);self.assertFalse(v['model_inference_allowed'])
        data=bytearray(self.leg_frame());struct.pack_into('<f',data,48,float('nan'))
        struct.pack_into('<II',data,112,16,0);struct.pack_into('<I',data,128,16)
        struct.pack_into('<I',data,156,zlib.crc32(data[:-4])&0xffffffff)
        v=decode_leg_telemetry(bytes(data));self.assertIsNone(v['left']['length_m'])
        self.assertFalse(v['left']['valid']['geometry']);self.assertFalse(v['model_inference_allowed'])
        self.assertEqual(v['inference_input_problems'],['vy']);json.dumps(v,allow_nan=False)

    def test_fragmented_mixed_frames_crc_and_resynchronization(self):
        from wheelleg_deploy.serial_probe import PhysicalTelemetryCodec
        codec=PhysicalTelemetryCodec();bad=bytearray(self.frame());bad[72]^=1
        stream=b'noise'+self.frame(2)+bytes(bad)+self.frame(seq=3)
        received=[]
        for b in stream:
            received+=codec.feed(bytes([b]));self.assertLess(len(codec.pending),193)
        self.assertEqual([f[5] for f in received],[2,3])
        self.assertEqual(codec.crc_errors,1)
        invalid=bytearray(self.frame());invalid[6:8]=b'\xff\xff'
        self.assertEqual(codec.feed(bytes(invalid)+self.frame()),[self.frame()])
        self.assertGreater(codec.header_errors,0)

    def test_source_units_order_missing_vy_and_unverified_zero_are_explicit(self):
        from wheelleg_deploy.serial_probe import decode_physical_telemetry
        v=decode_physical_telemetry(self.frame(flags=0x1737 & ~(1<<11)))
        self.assertEqual(v['gyro_rad_s'],[1.,-2.,.5])
        self.assertEqual(v['rpy_deg'],[10.,-20.,179.])
        self.assertAlmostEqual(v['rpy_rad'][0],__import__('math').pi/18)
        self.assertEqual(v['joint_name_order'],['LB','LL','RL','RB'])
        self.assertEqual(v['actor_joint_id_order'],[1,2,4,3])
        self.assertAlmostEqual(v['joint_output_speed_rad_s'][0],__import__('math').radians(-50))
        self.assertIsNone(v['velocity_valid_m_s'][1])
        self.assertFalse(v['joint_angle_zero_and_sign_verified'])
        self.assertEqual(v['source_update_age_ms']['imu'],5)

    def test_fixed_level_reference_only_changes_display_roll_pitch_and_never_rezeros_motion(self):
        from wheelleg_deploy.serial_probe import decode_physical_telemetry,apply_level_reference
        raw=decode_physical_telemetry(self.frame());original=json.dumps(raw,sort_keys=True)
        aligned=apply_level_reference(raw,self.reference())
        self.assertEqual(aligned['rpy_level_deg'],[0.,0.,179.])
        self.assertEqual(json.dumps(raw,sort_keys=True),original)
        self.assertEqual(aligned['gyro_rad_s'],raw['gyro_rad_s'])
        self.assertEqual(aligned['quaternion_wxyz'],raw['quaternion_wxyz'])
        raw['rpy_deg']=[25.,-12.,-179.]
        aligned=apply_level_reference(raw,self.reference())
        self.assertEqual(aligned['rpy_level_deg'],[15.,8.,-179.])

    def test_level_reference_rejects_yaw_bias_and_invalid_data_before_opening_serial(self):
        from wheelleg_deploy.serial_probe import observe_physical_link
        for value in [.1,float('nan'),True]:
            ref=self.reference();ref['offset_deg']['yaw']=value
            with patch('wheelleg_deploy.serial_probe.SerialTransport') as transport:
                with self.assertRaises(ValueError):
                    observe_physical_link('never-opened',level_reference=ref,transport_factory=transport)
                transport.assert_not_called()

    def test_invalid_numeric_data_cannot_become_valid_by_flag_alone(self):
        from wheelleg_deploy.serial_probe import decode_physical_telemetry
        data=bytearray(self.frame());struct.pack_into('<f',data,56,float('nan'))
        struct.pack_into('<I',data,188,zlib.crc32(data[:-4])&0xffffffff)
        v=decode_physical_telemetry(bytes(data))
        self.assertIsNone(v['gyro_rad_s'][0]);self.assertFalse(v['valid']['imu'])
        json.dumps(v,allow_nan=False)

    def test_monitor_never_writes_including_close_and_counts_each_kind_separately(self):
        from wheelleg_deploy.serial_probe import observe_physical_link
        link=Link();link.incoming=self.frame(2,1)+self.frame(3,1)+self.frame(3,3)+self.frame(3,3)
        clock=Clock()
        def sleep(dt):clock.now+=dt
        result=observe_physical_link('fake',duration_s=.005,transport_factory=lambda c:link,
                                     clock=clock,sleep=sleep)
        self.assertEqual(result['physical_frames'],2)
        self.assertEqual(result['diagnostic_frames'],1)
        self.assertEqual(result['missing_by_kind'],{'2':0,'3':1,'4':0,'6':0})
        self.assertEqual(result['duplicates'],1)
        self.assertEqual(link.sent,[]);self.assertTrue(link.closed)
        self.assertEqual(result['tx_bytes'],0);self.assertFalse(result['inference_executed'])

    def test_diagnostic_only_is_not_reported_as_physical_values(self):
        from wheelleg_deploy.serial_probe import observe_physical_link
        link=Link();link.incoming=self.frame(2)
        clock=Clock()
        def sleep(dt):clock.now+=dt
        r=observe_physical_link('fake',duration_s=.005,transport_factory=lambda c:link,clock=clock,sleep=sleep)
        self.assertEqual(r['status'],'diagnostics_only_no_physical_values')
        self.assertIsNone(r['last_physical']);self.assertEqual(link.sent,[])

    def test_legacy_wlrl_placeholder_is_reported_without_becoming_physical_telemetry(self):
        from wheelleg_deploy.serial_probe import observe_physical_link
        packet=status();obs=[0.]*27;obs[5]=-1.
        link=Link();link.incoming=w.Packet(w.STATUS,packet.session,packet.sequence,packet.time_us,
            w.status_payload(CONTRACT,0,0,obs,[0.]*10)).encode()
        clock=Clock()
        def sleep(dt):clock.now+=dt
        r=observe_physical_link('fake',duration_s=.005,transport_factory=lambda c:link,clock=clock,sleep=sleep)
        self.assertEqual(r['status'],'legacy_WLRL_STATUS_not_current_physical_protocol')
        self.assertEqual(r['legacy_wlrl_status_frames'],1)
        self.assertEqual(r['legacy_wlrl_sensor_valid_frames'],0)
        self.assertEqual(r['physical_frames'],0);self.assertEqual(link.sent,[])

    def test_real_et08_height_moves_with_elapsed_time_and_holds_at_neutral(self):
        from wheelleg_deploy.hardware_pd import decode_state
        source=ROOT.parent/'new/series_balance_rtos/Usr/Module_task/host_link.c'
        if not shutil.which('cc') or not source.exists():
            self.skipTest('Native firmware source/compiler unavailable')
        harness=r"""
#include <stdio.h>
#include <assert.h>
static int UART_Send(Uart *u,UART_TxBuffer *tx){fwrite(tx->Data,1,tx->Size,stdout);return 0;}
static uint16_t ch[4]={1024,1024,1024,1024};
static uint8_t sw[4];
static void sample(unsigned dt,int height){
    now+=dt; ch[0]=height; HostLink_RecordRemote(ch,sw,1,now);
}
int main(void){
    unsigned i;
    HostLink_Init(); now=0xffffff00u;
    ch[2]=900; ch[3]=1524;
    sample(0,1600); send_pd_state(now);
    for(i=0;i<50;++i) sample(20,1600);
    sample(0,1024); send_pd_state(now);
    ch[2]=1200; ch[3]=524;
    for(i=0;i<100;++i) sample(10,1024);
    send_pd_state(now);
    sample(0,600); for(i=0;i<200;++i) sample(20,600);
    send_pd_state(now);
    sample(0,1500); for(i=0;i<500;++i) sample(10,1500);
    send_pd_state(now);
    HostLink_SetPDPermission(1); send_pd_state(now);
    for(i=0;i<50;++i) {
        sample(20,1600);
        HostLink_SetPDPermission(1);
    }
    sample(20,1024); send_pd_state(now);
    send_pd_state(now+31);
    sample(100,1024); send_pd_state(now);
    HostLink_InvalidateRemote(); send_pd_state(now);
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder)
            (d/'uart_base.h').write_text(MCU_UART_TEST_STUB)
            (d/'all_init.h').write_text('#define CLT_PRIORITY_UART 2\n')
            (d/'test.c').write_text('#include "'+str(source)+'"\n'+harness)
            subprocess.run(['cc','-std=c99','-Wno-attributes','-I'+folder,str(d/'test.c'),
                            str(source.parents[2]/'control/rl_pd.c'),'-lm','-o',str(d/'test')],check=True)
            frames=subprocess.check_output([str(d/'test')])
        self.assertEqual(len(frames),10*204)
        states=[decode_state(frames[i:i+204]) for i in range(0,len(frames),204)]
        commands=[state['remote_command'] for state in states]
        nx_estimates_velocity = firmware_estimates_velocity_on_nx()
        low, high, negative_yaw = (.23,.37,-.88) if nx_estimates_velocity else (.24,.36,-.65)
        for command,height in zip(commands[:7],[low,low+.03,low+.03,low,high,low,low+.03]):
            self.assertAlmostEqual(command[2],height,places=5)
        self.assertEqual(commands[1][2],commands[2][2])
        self.assertAlmostEqual(commands[0][0],1.)
        self.assertAlmostEqual(commands[0][1],.62)
        self.assertAlmostEqual(commands[2][0],-1.)
        self.assertAlmostEqual(commands[2][1],negative_yaw)
        self.assertIsNone(commands[7])
        self.assertAlmostEqual(commands[8][2],low)
        self.assertIsNone(commands[9])

    def test_actual_mcu_packing_matches_python_and_busy_dma_is_immutable(self):
        from wheelleg_deploy.serial_probe import decode_physical_telemetry,decode_leg_telemetry,PhysicalTelemetryCodec
        cc=shutil.which('cc')
        if not cc:self.skipTest('C compiler unavailable')
        source=ROOT.parent/'new/series_balance_rtos/Usr/Module_task/host_link.c'
        if not source.exists():self.skipTest('New MCU source is not packaged on NX')
        stub=MCU_UART_TEST_STUB
        harness=r'''
#include <stdio.h>
#include <assert.h>
static uint8_t captured[224];static uint16_t captured_size;
static int UART_Send(Uart *u,UART_TxBuffer *tx){assert(depth==0);captured_size=tx->Size;memcpy(captured,tx->Data,tx->Size);return 0;}
int main(void){
 float gyro[3]={1,-2,.5f},rpy[3]={10,-20,179},q[4]={1,0,0,0},acc[3]={.1f,.2f,9.8f};
 uint16_t ch[4]={1024,1025,1026,1027};uint8_t sw[4]={1,2,3,0};uint8_t prior[192];int i;
 float left[6]={.3f,.02f,1.5f,.1f,.05f,.03f},right[6]={.31f,-.02f,1.6f,-.1f,-.05f,-.03f};
 HostLink_LegSources sources;HostLink_RobotStatus robot={0};
 HostLink_Init();now=100;
 HostLink_RecordIMU(gyro,rpy,q,acc,0.f,100);
 for(i=0;i<4;i++)HostLink_RecordJoint(i,10.f*(i+1),11.f*(i+1),100+i,-300+i,100,48000000u);
 HostLink_RecordWheel(0,123,100);HostLink_RecordWheel(1,-456,100);
 HostLink_RecordVelocity(.25f,1,100);HostLink_RecordRemote(ch,sw,1,100);
 assert(HostLink_InferenceInputProblems(105)==0u);
 send_telemetry(105);assert(captured_size==192);fwrite(captured,1,192,stdout);
 memcpy(prior,tx_dma,192);huart8.gState=1;send_telemetry(106);
 assert(HostLinkStats.telemetry_skipped==1);assert(memcmp(prior,tx_dma,192)==0);
 huart8.gState=0;HostLink_RecordVelocity(0,0,110);send_telemetry(110);fwrite(captured,1,192,stdout);
 send_telemetry(200);fwrite(captured,1,192,stdout);
 assert(HostLinkStats.telemetry_frames==3);assert(depth==0);
 assert(HostLink_InferenceInputProblems(110)==(CLT_ACTOR_ESTIMATE_VELOCITY_ON_NX ? 0u : HOST_INPUT_VX));
 robot.rl_requested=1;robot.rl_standing=1;robot.rl_pose_ready=1;robot.remote_online=1;
 robot.inference_blockers=24;robot.input_problems=16;
 HostLink_RecordRobotStatus(&robot,110);
 HostLink_CaptureLegSources(&sources);sources.computed_valid=3u;HostLink_RecordLegState(&sources,left,right,110);
 send_leg_state(110);assert(captured_size==160);fwrite(captured,1,160,stdout);
 HostLink_CaptureLegSources(&sources);sources.computed_valid=63u;sources.derivative_interval_us=4000u;HostLink_RecordLegState(&sources,left,right,111);
 send_leg_state(111);fwrite(captured,1,160,stdout);
 memcpy(prior,tx_dma,192);huart8.gState=1;send_leg_state(112);
 assert(HostLinkStats.leg_skipped==1);assert(memcmp(prior,tx_dma,192)==0);huart8.gState=0;
 HostLink_CaptureLegSources(&sources);
 HostLink_RecordJoint(0,99,11,100,-300,100,48000000u); /* Live cache may advance after capture. */
 assert(sources.joint_angle_deg[0]==10.f);sources.computed_valid=63u;
 HostLink_RecordLegState(&sources,left,right,112);send_leg_state(112);fwrite(captured,1,160,stdout);
 send_leg_state(200);fwrite(captured,1,160,stdout);
 assert(HostLinkStats.leg_frames==4);assert(depth==0);
 /* Actual new kind6 emits without any host request and remains invalid until
  * a verified feedback producer exists. UART target reception cannot arm it. */
 now=210;send_pd_state(now);assert(captured_size==204);fwrite(captured,1,204,stdout);
 {uint8_t packet[216]={0};HostLink_RxMessage m;unsigned off,n;
 memcpy(packet,"UTST\x01\x05\xd8\x00",8);put_u32(packet+8,1);put_u32(packet+12,4000000000u);
 put_u32(packet+16,77);put_u32(packet+28,1);put_u32(packet+32,100);
 memcpy(packet+36,clt_pd_config.contract,32);put_u32(packet+212,crc32(packet,212));
 for(off=0;off<216;off+=n){n=216-off;if(n>13)n=13;m.size=n;m.received_ms=210;memcpy(m.data,packet+off,n);receive_bytes(&m);}
 assert(!pd.have_command && pd.rejected==1);
 put_u32(packet+28,2);put_u32(packet+212,crc32(packet,212));
 m.size=216;memcpy(m.data,packet,216);receive_bytes(&m);
 assert(!pd.have_command && pd.rejected==2);
 update_pd(now);assert(!pd.active && pd.pd_cycles==0 && pd_writer==NULL);
 send_pd_state(now+1);fwrite(captured,1,204,stdout);
 assert(pd.blockers&RL_PD_BLOCK_LOCAL);assert(pd.blockers&RL_PD_BLOCK_SENSOR);}
 /* CRC resync must drain a complete shorter TEST hidden inside a damaged
  * 216-byte reference before appending the next bytes. No motor output. */
 {uint8_t damaged[216]={0},test[64]={0};HostLink_RxMessage m;
 memcpy(damaged,"UTST\x01\x05\xd8\x00",8);
 memcpy(test,"UTST\x01\x01\x40\x00",8);put_u32(test+8,123);
 put_u32(test+60,crc32(test,60));memcpy(damaged+40,test,64);
 put_u32(damaged+212,crc32(damaged,212)^1u);
 m.received_ms=211;m.size=216;memcpy(m.data,damaged,216);receive_bytes(&m);
 assert(HostLinkStats.rx_crc_errors==1 && HostLinkStats.rx_frames==1);
 assert(HostLinkStats.last_rx_seq==123 && frame_used<sizeof(frame));
 put_u32(test+8,124);put_u32(test+60,crc32(test,60));
 m.size=64;memcpy(m.data,test,64);receive_bytes(&m);
 assert(HostLinkStats.rx_frames==2 && HostLinkStats.last_rx_seq==124);
 assert(!pd.active && pd.pd_cycles==0 && pd_writer==NULL);}
 assert(depth==0);return 0;
}
'''
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder);(d/'uart_base.h').write_text(stub);(d/'all_init.h').write_text('#define CLT_PRIORITY_UART (tskIDLE_PRIORITY+2u)\n')
            (d/'test.c').write_text('#include "'+str(source)+'"\n'+harness)
            result=subprocess.run([cc,'-std=c99','-Wno-attributes','-I'+str(d),str(d/'test.c'),str(source.parents[2]/'control/rl_pd.c'),'-lm','-o',str(d/'test')],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            result=subprocess.run([str(d/'test')],capture_output=True)
            self.assertEqual(result.returncode,0,result.stderr)
        packets=PhysicalTelemetryCodec().feed(result.stdout)
        frames=[decode_physical_telemetry(f) for f in packets if f[5]==3]
        legs=[decode_leg_telemetry(f) for f in packets if f[5]==4]
        from wheelleg_deploy.hardware_pd import decode_state
        control=[decode_state(f) for f in packets if f[5]==6]
        self.assertEqual(len(control),2)
        self.assertEqual(control[0]['flags'],0)
        self.assertEqual(control[1]['session'],0)
        self.assertEqual(control[1]['received'],0)
        self.assertEqual(control[1]['rejected'],2)
        self.assertEqual(control[1]['pd_cycles'],0)
        self.assertEqual(control[1]['effort'],[0.]*6)
        self.assertEqual(len(frames),3)
        self.assertEqual(frames[0]['gyro_rad_s'],[1.,-2.,.5])
        self.assertEqual(frames[0]['joint_driver_speed'],[11.,22.,33.,44.])
        self.assertTrue(frames[0]['valid']['imu']);self.assertTrue(all(frames[0]['valid']['joints']))
        self.assertTrue(frames[0]['valid']['vx']);self.assertFalse(frames[0]['valid']['vy'])
        self.assertEqual(frames[0]['joint_encoder_raw'],[100,101,102,103])
        self.assertFalse(frames[1]['valid']['vx']);self.assertEqual(frames[1]['source_updated_ms']['vx'],100)
        self.assertFalse(frames[2]['valid']['imu']);self.assertFalse(any(frames[2]['valid']['joints']))
        self.assertEqual([f['sequence'] for f in frames],[0,2,3])
        self.assertEqual(len(legs),4)
        self.assertEqual(legs[1]['derivative_interval_us'],4000)
        self.assertTrue(legs[0]['left']['valid']['geometry']);self.assertFalse(legs[0]['left']['valid']['rates'])
        self.assertTrue(legs[1]['left']['valid']['rates']);self.assertTrue(legs[1]['right']['valid']['legacy_theta'])
        self.assertTrue(legs[2]['left']['valid']['geometry']);self.assertTrue(legs[2]['right']['valid']['geometry'])
        self.assertFalse(legs[3]['right']['valid']['geometry']);self.assertFalse(legs[3]['robot_status_valid'])
        self.assertEqual([f['sequence'] for f in legs],[0,1,3,4])
        self.assertEqual(legs[1]['inference_input_problems'],['vy'])
        self.assertFalse(legs[1]['model_inference_allowed'])


    def test_actual_aligned_feedback_fixed_vy_running_vx_and_output_stays_unbound(self):
        from wheelleg_deploy.hardware_pd import decode_state
        cc=shutil.which('cc')
        source=ROOT.parent/'new/series_balance_rtos/Usr/Module_task/host_link.c'
        if not cc or not source.exists():self.skipTest('Native source/compiler unavailable')
        harness=r'''
#include <stdio.h>
#include <assert.h>
static uint8_t captured[224];static uint16_t captured_size;
static int UART_Send(Uart *u,UART_TxBuffer *tx){assert(depth==0);captured_size=tx->Size;memcpy(captured,tx->Data,tx->Size);return 0;}
static void sources(uint32_t ms,float tilt){
 float rx=3.393507719039917f*.01745329251994329577f;
 float ry=2.7236194610595703f*.01745329251994329577f;
 float a=cosf(ry/2)*cosf(rx/2),b=cosf(ry/2)*sinf(rx/2);
 float c=sinf(ry/2)*cosf(rx/2),d=-sinf(ry/2)*sinf(rx/2);
 float ct=cosf(tilt/2),st=sinf(tilt/2);
 /* Nose-up in the physical test was native +X rotation. Independently
  * compose Rx(tilt)*Ry(level_roll)*Rx(level_pitch), not MCU matrix inverse. */
 float q[4]={ct*a-st*b,ct*b+st*a,ct*c-st*d,ct*d+st*c};
 float gyro[3]={1,2,3},rpy[3]={0},acc[3]={0,0,9.81f};int i;
 for(i=0;i<4;i++)q[i]*=.9983f; /* match measured EKF normalization drift */
 HostLink_RecordIMU(gyro,rpy,q,acc,0,ms);
 for(i=0;i<4;i++)HostLink_RecordJoint(i,10.f*(i+1),999.f,0,(int16_t)((i+1)*600*(i%2?-1:1)),ms,0);
 HostLink_RecordWheel(0,-500,ms);HostLink_RecordWheel(1,600,ms);
}
int main(void){
 HostLink_RobotStatus robot={0};float r=.01745329251994329577f;
 float sx=sinf(3.393507719039917f*r),cx=cosf(3.393507719039917f*r);
 float sy=sinf(2.7236194610595703f*r),cy=cosf(2.7236194610595703f*r);
 HostLink_Init();now=100;publish_aligned_feedback(now);
 assert(pd_feedback.flags==64u && pd_writer==NULL && !pd_enabled);
 sources(100,0);physical.joint_ms[0]=96;physical.wheel_ms[0]=98;
 HostLink_RecordVelocity(.37f,1,94);now=105;publish_aligned_feedback(now);
 assert(pd_feedback.flags==67u && pd_feedback.source_ms==(CLT_ACTOR_ESTIMATE_VELOCITY_ON_NX ? 96u : 94u));
 assert(fabsf(pd_feedback.values[0]-(2*cx-3*sx))<1.e-6f);
 assert(fabsf(pd_feedback.values[1]-(-cy-2*sy*sx-3*sy*cx))<1.e-6f);
 assert(fabsf(pd_feedback.values[2]-(-sy+2*cy*sx+3*cy*cx))<1.e-6f);
 assert(fabsf(pd_feedback.values[3])<1.e-6f && fabsf(pd_feedback.values[4])<1.e-6f);
 assert(fabsf(pd_feedback.values[5]+1)<1.e-6f);
 assert(fabsf(pd_feedback.values[6]-(.41242864892794984f-10*r))<1.e-6f);
 assert(fabsf(pd_feedback.values[7]-(-.5168675609669622f-20*r))<1.e-6f);
 assert(fabsf(pd_feedback.values[8]-(-.41242864892794984f-40*r))<1.e-6f);
 assert(fabsf(pd_feedback.values[9]-(.5168675609669622f-30*r))<1.e-6f);
 assert(fabsf(pd_feedback.values[10]+100*r)<1.e-6f);
 assert(fabsf(pd_feedback.values[11]-200*r)<1.e-6f);
 assert(fabsf(pd_feedback.values[12]-400*r)<1.e-6f);
 assert(fabsf(pd_feedback.values[13]+300*r)<1.e-6f);
 assert(pd_feedback.values[14]==.37f && pd_feedback.values[15]==0.f);
 assert(fabsf(pd_feedback.values[16]-3.32133551685f)<1.e-6f);
 assert(fabsf(pd_feedback.values[17]-3.98560262023f)<1.e-6f);
 assert(HostLink_LegAnglesInBounds(100));
 physical.joint_angle[2]=123.92f; /* ID3 is RL. */
 assert(!HostLink_LegAnglesInBounds(100));
 physical.joint_angle[2]=30.f;
 assert(!HostLink_LegAnglesInBounds(131));
 /* Publication itself never sets calibration approval, source time or output. */
 publish_aligned_feedback(110);assert(pd_feedback.source_ms==(CLT_ACTOR_ESTIMATE_VELOCITY_ON_NX ? 96u : 94u));
 robot.rl_alignment_verified=1;HostLink_RecordRobotStatus(&robot,110);
 publish_aligned_feedback(110);assert(pd_feedback.flags==71u);
 send_pd_state(110);assert(captured_size==204);fwrite(captured,1,204,stdout);
 update_pd(110);assert(pd_writer==NULL && !pd_enabled && !pd.active && pd.pd_cycles==0);
 /* A stale/invalid vx cannot become valid by periodic transmission or vy=0. */
 publish_aligned_feedback(125);assert(!(pd_feedback.flags&2u));assert(pd_feedback.values[14]==0);
 assert(physical.vx_ms==94u && physical.vx==.37f);
 HostLink_RecordVelocity(0,0,126);publish_aligned_feedback(126);assert(!(pd_feedback.flags&2u));
 sources(130,.4f);HostLink_RecordVelocity(.5f,1,130);HostLink_RecordRobotStatus(&robot,130);
 publish_aligned_feedback(130);
 assert(fabsf(pd_feedback.values[3]+sinf(.4f))<1.e-6f);
 assert(fabsf(pd_feedback.values[4])<1.e-6f && fabsf(pd_feedback.values[5]+cosf(.4f))<1.e-6f);
 assert(physical.gyro[0]==1 && physical.gyro[1]==2 && physical.gyro[2]==3);
 HostLink_RecordVelocity(NAN,1,130);publish_aligned_feedback(130);
 assert(!(pd_feedback.flags&2u) && pd_feedback.values[14]==0);
 physical.quaternion[0]=NAN;publish_aligned_feedback(130);assert(!(pd_feedback.flags&1u));
 assert(pd_writer==NULL && !pd_enabled && !pd.active && depth==0);return 0;
}
'''
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder);(d/'uart_base.h').write_text(MCU_UART_TEST_STUB);(d/'all_init.h').write_text('#define CLT_PRIORITY_UART 2\n')
            (d/'test.c').write_text('#include "'+str(source)+'"\n'+harness)
            result=subprocess.run([cc,'-std=c99','-Wno-attributes','-I'+str(d),str(d/'test.c'),str(source.parents[2]/'control/rl_pd.c'),'-lm','-o',str(d/'test')],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            run=subprocess.run([str(d/'test')],capture_output=True)
            self.assertEqual(run.returncode,0,run.stderr)
        state=decode_state(run.stdout)
        self.assertEqual(state['vy_source'],'fixed_zero_assumption')
        self.assertEqual(state['sample_ms'],96 if firmware_estimates_velocity_on_nx() else 94)
        self.assertEqual(state['physical'][15],0.)
        self.assertEqual(state['effort'],[0.]*6)
        self.assertFalse(state['flags']&8)

    def test_read_only_monitor_receives_native_legs_and_formal_state_together(self):
        from wheelleg_deploy.serial_probe import observe_physical_link
        from wheelleg_deploy import hardware_pd as h
        link=Link();clock=Clock();values=[0.]*30;values[5]=-1.
        body=bytes(32)+struct.pack('<6I',0,0,0,65,0,95)+struct.pack('<30f',*values)+struct.pack('<II',0,0)
        link.incoming=self.frame()+self.leg_frame()+h._frame(6,1,100,body)
        def sleep(dt):clock.now+=dt
        result=observe_physical_link('fake',duration_s=.005,transport_factory=lambda c:link,clock=clock,sleep=sleep)
        self.assertEqual((result['physical_frames'],result['leg_frames'],result['pd_frames']),(1,1,1))
        self.assertEqual(result['last_pd']['vy_source'],'fixed_zero_assumption')
        self.assertEqual(result['last_pd']['source_age_ms'],5)
        self.assertFalse(result['last_pd']['observation_inputs_valid'])
        self.assertGreater(result['last_leg']['left']['length_m'],0.)
        self.assertEqual(link.sent,[])
        self.assertFalse(result['inference_executed'])
        json.dumps(result,allow_nan=False)

    def test_actual_tx_scheduler_async_completion_fairness_and_busy_recovery(self):
        from wheelleg_deploy.serial_probe import PhysicalTelemetryCodec
        cc=shutil.which('cc')
        if not cc:self.skipTest('C compiler unavailable')
        source=ROOT.parent/'new/series_balance_rtos/Usr/Module_task/host_link.c'
        if not source.exists():self.skipTest('MCU source unavailable')
        stub=MCU_UART_TEST_STUB.replace('#define ulTaskNotifyTake(...) 0',
            'static unsigned simulated_wait(void);\n#define ulTaskNotifyTake(...) simulated_wait()')
        stub=stub.replace('#define vTaskNotifyGiveFromISR(...) ((void)0)',
            '#define vTaskNotifyGiveFromISR(...) (++notification)')
        stub=stub.replace('static Handle huart8;', 'static unsigned notification;\nstatic Handle huart8;')
        harness=r"""
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <setjmp.h>
static jmp_buf done;
static unsigned us,busy_until,overhead,mode,failed,paused;
static uint8_t copy[224],*active;static unsigned active_size;
static void finish(void){
 assert(huart8.gState && active_size && memcmp(active,copy,active_size)==0);
 fwrite(copy,1,active_size,stdout);active_size=0;huart8.gState=0;
 HostLink_TxCompleteFromISR();
}
static unsigned simulated_wait(void){
 unsigned next;
 assert(depth==0);
 if(notification){notification=0;return 1;}
 next=((us/1000u)+1u)*1000u;
 if(mode==1 && !paused && us>=400000u){
  paused=1;next=us+20000u;
  if(active_size && busy_until<=next){us=busy_until;now=us/1000u;finish();}
  us=next;now=us/1000u;return 0;
 }
 if(active_size && busy_until<=next){us=busy_until;now=us/1000u;finish();return 1;}
 us=next;now=us/1000u;
 if(us>=1000000u)longjmp(done,1);
 return 0;
}
static int UART_Send(Uart *u,UART_TxBuffer *tx){
 assert(!depth && !huart8.gState && !active_size);
 if(mode==2 && !failed && us>=250000u){failed=1;return HAL_ERROR;}
 assert(tx->Size<=224);active=tx->Data;active_size=tx->Size;memcpy(copy,active,active_size);
 huart8.gState=1;busy_until=us+tx->Size*5u+overhead;return HAL_OK;
}
int main(int argc,char **argv){
 mode=argc>1?(unsigned)atoi(argv[1]):0;overhead=mode==3?1200u:80u;
 HostLink_Init();HostLink_StartTask();if(!setjmp(done))host_link_task(NULL);
 fprintf(stderr,"{\"counts\":[%u,%u,%u,%u,%u],\"completed\":[%u,%u,%u,%u,%u],\"skipped\":[%u,%u,%u,%u,%u],\"errors\":%u,\"busy\":%u}\n",
 HostLinkStats.tx_frames,HostLinkStats.telemetry_frames,HostLinkStats.leg_frames,HostLinkStats.pd_frames,HostLinkStats.actor_frames,
 HostLinkStats.tx_completed,HostLinkStats.telemetry_completed,HostLinkStats.leg_completed,HostLinkStats.pd_completed,HostLinkStats.actor_completed,
 HostLinkStats.tx_skipped,HostLinkStats.telemetry_skipped,HostLinkStats.leg_skipped,HostLinkStats.pd_skipped,HostLinkStats.actor_skipped,
 HostLinkStats.tx_errors+HostLinkStats.telemetry_errors+HostLinkStats.leg_errors+HostLinkStats.pd_errors+HostLinkStats.actor_errors,
 HostLinkStats.tx_busy_waits);
 assert(pd_writer==NULL && !pd_enabled && pd.pd_cycles==0);return 0;
}
"""
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder);(d/'uart_base.h').write_text(stub)
            (d/'all_init.h').write_text('#define CLT_PRIORITY_UART 2u\n')
            (d/'test.c').write_text('#include "'+str(source)+'"\n'+harness)
            build=subprocess.run([cc,'-std=c99','-Wno-attributes','-I'+str(d),str(d/'test.c'),
                str(source.parents[2]/'control/rl_pd.c'),'-lm','-o',str(d/'test')],capture_output=True,text=True)
            self.assertEqual(build.returncode,0,build.stderr)
            for mode in range(4):
                with self.subTest(mode=mode):
                    result=subprocess.run([str(d/'test'),str(mode)],capture_output=True,timeout=5)
                    self.assertEqual(result.returncode,0,result.stderr)
                    stats=json.loads(result.stderr);codec=PhysicalTelemetryCodec();frames=codec.feed(result.stdout)
                    self.assertEqual(codec.crc_errors,0);self.assertEqual(codec.discarded_bytes,0)
                    self.assertFalse(codec.pending)
                    self.assertEqual([sum(f[5]==k for f in frames) for k in (2,3,4,6,7)],stats['completed'])
                    self.assertTrue(all(c>0 for c in stats['completed']),stats)
                    for accepted,completed in zip(stats['counts'],stats['completed']):
                        self.assertIn(accepted-completed,(0,1))
                    if mode==0:
                        self.assertEqual(stats['completed'][:3],[10,100,100])
                        self.assertEqual(stats['completed'][3],500,stats)
                        self.assertEqual(stats['completed'][4],100,stats)
                        self.assertEqual(sum(stats['skipped']),0,stats)
                    elif mode==1:
                        self.assertGreater(sum(stats['skipped']),0)
                        self.assertGreater(stats['completed'][3],450,stats)
                    elif mode==2:self.assertEqual(stats['errors'],1)
                    else:self.assertGreater(sum(stats['skipped']),0)

    def test_actual_rl_state_machine_permission_and_sensor_loss(self):
        cc=shutil.which('cc');source=ROOT.parent/'new/series_balance_rtos/control/WBR.c'
        if not cc or not source.exists():self.skipTest('Native source/compiler unavailable')
        environment=r'''
#ifndef TEST_ENV_H
#define TEST_ENV_H
#include <stdint.h>
#define __VMC_H_
static struct {uint8_t isOnline;uint32_t fault_sequence;struct {uint8_t s1,s1_last;} rc;} rc_Ctrl;
static uint8_t leg_reset_flag,posture_valid=1,angles_in_bounds=1;
static uint32_t inputs,tick;
static uint32_t HAL_GetTick(void){return tick;}
static uint32_t HostLink_InferenceInputProblems(uint32_t now){(void)now;return inputs;}
static uint8_t HostLink_LegAnglesInBounds(uint32_t now){(void)now;return angles_in_bounds;}
static uint8_t HostLink_CapturePosture(float *pitch,float angles[2],uint32_t now){(void)now;*pitch=0;angles[0]=angles[1]=0;return posture_valid;}
#define HOST_INPUT_IMU 1u
#define HOST_INPUT_JOINTS 2u
#define HOST_INPUT_WHEELS 4u
#define HOST_INPUT_REMOTE 32u
#endif
'''
        harness=r'''
#include <assert.h>
static void step(void){tick+=2;RL_StateUpdate();}
int main(void){int i;
 RL_StateInit();assert(!rl_requested_flag && !rl_inference_allowed && !rl_alignment_verified);
 inputs=16;rc_Ctrl.isOnline=1;rc_Ctrl.rc.s1=3;rc_Ctrl.rc.s1_last=3;
 for(i=0;i<51;i++)step();
 assert(rl_pose_ready_flag && !rl_standing_flag && !rl_requested_flag && !rl_inference_allowed);
 rc_Ctrl.rc.s1=2;step();rc_Ctrl.rc.s1=3;step();
 assert(rl_requested_flag && rl_standing_flag && !rl_inference_allowed);
 rl_alignment_verified=1;step();assert(!rl_inference_allowed && (rl_inference_blockers&RL_BLOCK_INPUTS));
 inputs=0;step();assert(rl_inference_allowed && rl_inference_blockers==0);
 inputs=HOST_INPUT_REMOTE;step();
 assert(rl_requested_flag && rl_standing_flag && !rl_inference_allowed);
 inputs=0;step();assert(rl_inference_allowed);
 inputs=HOST_INPUT_IMU;step();assert(!rl_standing_flag && !rl_inference_allowed);
 inputs=0;for(i=0;i<51;i++)step();assert(rl_pose_ready_flag && !rl_inference_allowed);
 rc_Ctrl.rc.s1=2;step();angles_in_bounds=0;rc_Ctrl.rc.s1=3;step();
 assert(rl_requested_flag && rl_prepare_flag && !rl_standing_flag && !rl_inference_allowed &&
        (rl_inference_blockers&RL_BLOCK_JOINT_RANGE));
 angles_in_bounds=1;step();assert(rl_requested_flag && !rl_prepare_flag && rl_inference_allowed);
 rc_Ctrl.rc.s1=2;step();assert(!rl_requested_flag && !rl_prepare_flag && !rl_inference_allowed);
 rc_Ctrl.rc.s1=2;step();rc_Ctrl.rc.s1=3;step();assert(rl_inference_allowed);
 rc_Ctrl.rc.s1=1;step();assert(!rl_requested_flag && !rl_inference_allowed);
 rc_Ctrl.rc.s1=3;step();assert(!rl_requested_flag);
 rc_Ctrl.rc.s1=2;step();rc_Ctrl.rc.s1=3;step();assert(rl_inference_allowed);
 ++rc_Ctrl.fault_sequence;step();assert(!rl_requested_flag && !rl_inference_allowed);
 rc_Ctrl.rc.s1=2;step();rc_Ctrl.rc.s1=3;step();assert(rl_inference_allowed);
 rc_Ctrl.isOnline=0;step();assert(!rl_requested_flag && !rl_inference_allowed);
 rc_Ctrl.isOnline=1;step();assert(!rl_requested_flag);
 return 0;}
'''
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder)
            (d/'environment.h').write_text(environment)
            for name in ('arm_math.h','et08.h','all_init.h','ins.h','online_check_task.h','host_link.h'):
                (d/name).write_text('#include "environment.h"\n')
            (d/'test.c').write_text('#include "environment.h"\n#include "'+str(source)+'"\n'+harness)
            compiled=subprocess.run([cc,'-std=c99','-Wall','-Wextra','-Werror','-I'+str(d),str(d/'test.c'),'-lm','-o',str(d/'test')],capture_output=True,text=True)
            self.assertEqual(compiled.returncode,0,compiled.stderr)
            run=subprocess.run([str(d/'test')],capture_output=True,text=True)
            self.assertEqual(run.returncode,0,run.stderr)

    def test_actual_joint_task_only_polls_read_status_without_torque_or_speed_commands(self):
        cc=shutil.which('cc');source=ROOT.parent/'new/series_balance_rtos/Usr/Module_task/joint_task.c'
        if not cc or not source.exists():self.skipTest('Native source/compiler unavailable')
        environment=r'''
#ifndef TEST_ENV_H
#define TEST_ENV_H
#include <stdint.h>
#include <stddef.h>
#include <assert.h>
#include <setjmp.h>
typedef unsigned UBaseType_t;typedef uint32_t TickType_t;
typedef struct {unsigned index;} TestCan;
typedef struct {uint32_t Identifier;uint8_t Data[8];} TestTx;
static struct {TestCan *can;TestTx txBufferforData;} lkmotor[4];
static TestCan can;
static unsigned reads,ticks;
static jmp_buf done;
#define pdMS_TO_TICKS(x) (x)
static TickType_t xTaskGetTickCount(void){return 0;}
static UBaseType_t uxTaskGetStackHighWaterMark(void *task){(void)task;return 100;}
static void vTaskDelayUntil(TickType_t *last,unsigned delay){assert(delay==1);*last+=delay;if(++ticks==8)longjmp(done,1);}
static unsigned CAN_Send(TestCan *bus,TestTx *tx){
 unsigned i;assert(bus==&can);assert(tx->Identifier==0x141u+reads%4u);
 assert(tx->Data[0]==0x9Cu);for(i=1;i<8;i++)assert(tx->Data[i]==0);
 ++reads;return 1;}
#endif
'''
        harness=r'''
int main(void){unsigned i;
 for(i=0;i<4;i++){lkmotor[i].can=&can;lkmotor[i].txBufferforData.Identifier=0x141u+i;lkmotor[i].txBufferforData.Data[0]=0x9C;}
 if(!setjmp(done))joint_task(NULL);
 assert(reads==8 && joint_count==8);return 0;}
'''
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder);(d/'environment.h').write_text(environment)
            for name in ('FreeRTOS.h','task.h','LK_motor.h'):(d/name).write_text('#include "environment.h"\n')
            (d/'test.c').write_text('#include "'+str(source)+'"\n'+harness)
            compiled=subprocess.run([cc,'-std=c99','-Wall','-Wextra','-Werror','-I'+str(d),str(d/'test.c'),'-o',str(d/'test')],capture_output=True,text=True)
            self.assertEqual(compiled.returncode,0,compiled.stderr)
            run=subprocess.run([str(d/'test')],capture_output=True,text=True)
            self.assertEqual(run.returncode,0,run.stderr)


class McuSensorReliabilityTests(unittest.TestCase):
    def native_run(self, source_names, headers, environment, harness):
        cc=shutil.which('cc');base=ROOT.parent/'new/series_balance_rtos'
        if not cc or not base.exists():self.skipTest('Native source/compiler unavailable')
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder);(d/'environment.h').write_text(environment)
            for name in headers:(d/name).write_text('#include "environment.h"\n')
            # Include real public types; peripheral dependencies are replaced by small CPU stubs.
            harness=harness.replace('@BASE@',str(base))
            if 'Usr/Module_task/host_link.c' in harness:
                source_names=[*source_names,'control/rl_pd.c']
            (d/'test.c').write_text(harness)
            args=[cc,'-std=c99','-Wall','-Wextra','-Werror','-Wno-unused-function',
                  '-Wno-unused-variable','-Wno-unused-parameter','-Wno-attributes',
                  '-fsanitize=address,undefined','-fno-omit-frame-pointer','-I'+str(d),
                  '-I'+str(base/'Usr/Module_task'),'-I'+str(base/'control')]
            args += [str(base/name) for name in source_names]
            args += [str(d/'test.c'),'-lm','-o',str(d/'test')]
            build=subprocess.run(args,capture_output=True,text=True)
            self.assertEqual(build.returncode,0,build.stderr)
            run=subprocess.run([str(d/'test')],capture_output=True,text=True,env=os.environ|{'ASAN_OPTIONS':'detect_leaks=0'},timeout=10)
            self.assertEqual(run.returncode,0,run.stdout+run.stderr)

    def test_real_uart_copy_queues_sbus_stream_failsafe_timeout_and_range_checksum(self):
        environment=r"""
#ifndef ENV_H
#define ENV_H
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <assert.h>
typedef int BaseType_t;typedef int StaticQueue_t;typedef uint32_t TickType_t;typedef unsigned UBaseType_t;
typedef struct {uint8_t *Data;uint16_t Size;} UART_RxBuffer;
typedef struct {void *g_xQueueUart;int RxStatus;} UART_Object;
extern UART_Object uart1,uart7;extern int huart1,huart7;
extern uint32_t fake_ms,published_ms,published_count,invalid_count,yields;
#define pdFALSE 0
#define pdPASS 1
#define HAL_OK 0
#define HAL_ERROR 1
#define pdMS_TO_TICKS(x) (x)
#define HAL_GetTick() fake_ms
#define portYIELD_FROM_ISR(x) (yields+=(x))
#define taskENTER_CRITICAL() ((void)0)
#define taskEXIT_CRITICAL() ((void)0)
int FakeSend(void*,const void*,BaseType_t*);
#define xQueueSendFromISR(q,p,h) FakeSend(q,p,h)
#define xQueueReceive(...) 0
#define HAL_UART_AbortReceive(...) 0
#define UART_RecoverReceive(...) ((void)0)
#define UART_ENABLE_IT(...) ((void)0)
#define uxTaskGetStackHighWaterMark(...) 100
void HostLink_InvalidateRemote(void);
void HostLink_RecordRemote(const uint16_t*,const uint8_t*,uint8_t,uint32_t);
#endif
"""
        harness=r"""
#include "environment.h"
#include "@BASE@/cubotMiddleware/Devices/et08.h"
#include "@BASE@/Usr/Module_task/stp_task.h"
UART_Object uart1,uart7;int huart1,huart7;
uint32_t fake_ms,published_ms,published_count,invalid_count,yields;
struct Queue {size_t size;uint8_t bytes[64];int fail;} q1,q7;
int FakeSend(void *ptr,const void *msg,BaseType_t *higher){
 struct Queue *q=ptr;assert(q->size<=sizeof(q->bytes));if(q->fail)return 0;
 memcpy(q->bytes,msg,q->size);*higher=1;return 1;}
void HostLink_InvalidateRemote(void){++invalid_count;}
void HostLink_RecordRemote(const uint16_t *ch,const uint8_t *sw,uint8_t online,uint32_t ms){
 assert(ch[0]==1100 && ch[1]==900 && ch[2]==1200 && ch[3]==800);assert(sw[1]==3 && sw[2]==2);assert(online==1);
 published_ms=ms;++published_count;}
static void sbus(uint8_t data[25]){
 uint16_t ch[16]={1100,900,1200,800,1024,353,1024,1694,1800,400,1900,300,1400,700,600,1500};
 unsigned i,b,p;memset(data,0,25);data[0]=0x0F;
 for(i=0;i<16;i++)for(b=0;b<11;b++){p=i*11+b;data[1+p/8]|=((ch[i]>>b)&1u)<<(p%8);}}
static void chunk(const uint8_t *bytes,unsigned size,unsigned seq,unsigned ms){
 ET08_RxMessage m={0};m.sequence=seq;m.received_ms=ms;m.size=size;memcpy(m.data,bytes,size);ET08_ProcessChunk(&m,ms);}
int main(void){
 uint8_t good[25],data[50],dma[35],range[9]={0x59,0x59,0x10,0,255,0,0,8,0};
 ET08_RxMessage owned;STP_RxMessage stp={0};unsigned i;uint32_t before;
 q1.size=sizeof(ET08_RxMessage);q7.size=sizeof(STP_RxMessage);uart1.g_xQueueUart=&q1;uart7.g_xQueueUart=&q7;
 ET08Init(&rc_Ctrl);sbus(good);memcpy(dma,good,25);fake_ms=1000;
 assert(ET08_callback(dma,25)==0);memcpy(&owned,q1.bytes,sizeof(owned));memset(dma,0,sizeof(dma));
 ET08_ProcessChunk(&owned,1000);assert(published_count==1 && rc_Ctrl.isOnline);
 assert(rc_Ctrl.sbus_channels[8]==1800 && rc_Ctrl.sbus_channels[15]==1500 && yields==1);
 assert(ET08_callback(good,36)==1 && ET08Stats.bad_lengths==1);
 ET08Init(&rc_Ctrl);published_count=0;chunk(good,10,0,1000);assert(!published_count);
 chunk(good+10,15,1,1002);assert(published_count==1 && published_ms==1002);
 memcpy(data,good,25);memcpy(data+25,good,25);chunk(data,35,2,1004);chunk(data+35,15,3,1005);
 assert(published_count==3);
 before=invalid_count;memcpy(data,good,25);data[23]=4;data[1]^=1;
 chunk(data,25,4,1019);
 assert(rc_Ctrl.isOnline && invalid_count==before && published_count==3 &&
        published_ms==1005 && ET08Stats.last_valid_ms==1005 && ET08Stats.lost_frames==1 &&
        rc_Ctrl.rc.ch0==1100);
 before=published_ms;good[23]=12;chunk(good,25,5,1020);
 assert(!rc_Ctrl.isOnline && ET08Stats.lost_frames==2 && ET08Stats.failsafe_frames==1);
 good[23]=0;good[24]=1;chunk(good,25,6,1021);assert(!rc_Ctrl.isOnline && published_ms==before);
 good[24]=0;chunk(good,25,7,1022);assert(rc_Ctrl.isOnline && published_ms==1022);
 ET08_CheckTimeout(1123);assert(!rc_Ctrl.isOnline && ET08Stats.timeouts==1 && published_ms==1022);
 ET08Init(&rc_Ctrl);published_count=0;chunk(good,10,0,1200);chunk(good+10,15,2,1202);assert(!published_count);
 chunk(good,25,3,1204);assert(published_count==1);
 q1.fail=1;assert(ET08_callback(good,25)==1 && ET08Stats.queue_drops==1);
 for(i=0;i<8;i++){range[8]=(uint8_t)(range[8]+range[i]);}
 assert(range[8]>=128);
 fake_ms=1300;assert(stp_callback(range,9)==0);memcpy(&stp,q7.bytes,sizeof(stp));memset(range,0,9);
 STP_ProcessChunk(&stp,1300);assert(STPStats.valid_frames==1 && Pack_Data.distance==16 && STPStats.range_valid);
 memcpy(range,stp.data,9);range[1]=0x58;range[8]=0;for(i=0;i<8;i++)range[8]=(uint8_t)(range[8]+range[i]);
 assert(!stp_modify(range,9,1301));assert(STPStats.last_valid_ms==1300);
 range[1]=0x59;range[8]=0;for(i=0;i<8;i++)range[8]=(uint8_t)(range[8]+range[i]);
 stp.sequence=1;stp.size=3;stp.received_ms=1302;memcpy(stp.data,range,3);STP_ProcessChunk(&stp,1302);
 stp.sequence=2;stp.size=6;stp.received_ms=1303;memcpy(stp.data,range+3,6);STP_ProcessChunk(&stp,1303);
 assert(STPStats.valid_frames==2 && STPStats.last_valid_ms==1303);
 range[8]^=1;assert(!stp_modify(range,9,1304));assert(!stp_modify(range,8,1304));
 return 0;}
"""
        self.native_run(['cubotMiddleware/Devices/et08.c','Usr/Module_task/stp_task.c'],
            ['stm32h7xx_hal.h','usart.h','uart_base.h','all_init.h','host_link.h'],environment,harness)

    def test_real_geometry_snapshot_derivative_intervals_and_observer_source_validity(self):
        environment=r"""
#ifndef ENV_H
#define ENV_H
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <string.h>
#include <assert.h>
typedef int StaticQueue_t;typedef int StaticTask_t;typedef int BaseType_t;typedef unsigned UBaseType_t;
typedef uint32_t StackType_t;typedef uint32_t TickType_t;typedef void *TaskHandle_t;
typedef struct {uint8_t *Data;uint16_t Size;} UART_RxBuffer;
typedef struct {uint8_t *Data;uint16_t DataSize;} UART_TxBuffer;
typedef struct {int gState;} Handle;
typedef struct {void *g_xQueueUart;int RxStatus;} Uart;
static Handle huart8;static Uart uart8;static int depth;static uint32_t now, SystemCoreClock=480000000u;
typedef struct {float unused;} BasePID_Object;
#define HAL_UART_STATE_READY 0
#define HAL_OK 0
#define HAL_ERROR 1
#define pdPASS 1
#define pdFAIL 0
#define tskIDLE_PRIORITY 0
#define CLT_PRIORITY_UART 2
#define AtR .0174532f
#define ARM_MATH_SUCCESS 0
#define pdMS_TO_TICKS(x) (x)
#define taskENTER_CRITICAL() (++depth)
#define taskEXIT_CRITICAL() (--depth)
#define xQueueSendFromISR(...) 1
#define xQueueReceive(...) 0
#define xTaskCreateStatic(...) ((TaskHandle_t)1)
#define xTaskGetTickCount() now
#define vTaskDelayUntil(...) ((void)0)
#define pdTRUE 1
#define pdFALSE 0
#define vTaskNotifyGiveFromISR(...) ((void)0)
#define portYIELD_FROM_ISR(...) ((void)0)
#define ulTaskNotifyTake(...) 0
#define uxTaskGetStackHighWaterMark(...) 100
static uint32_t test_get_tick(void){return now;}
#define HAL_GetTick() test_get_tick()
#define HAL_UART_AbortReceive(...) 0
#define UART_RecoverReceive(...) ((void)0)
#define UART_ENABLE_IT(...) ((void)0)
static int UART_Send(Uart *u,UART_TxBuffer *tx){assert(depth==0);return 0;}
static float arm_cos_f32(float x){return cosf(x);}
static float arm_sin_f32(float x){return sinf(x);}
static int arm_sqrt_f32(float x,float *r){if(x<0){*r=0;return -1;}*r=sqrtf(x);return 0;}
static struct {uint8_t isOnline;uint32_t fault_sequence;struct{uint8_t s1,s1_last;}rc;} rc_Ctrl;
static int8_t groundoff_flag,jump_flag;static uint8_t leg_reset_flag;
typedef struct {float F_data[4],P_data[4],Q_data[4],R_data[4],H_data[4];
 float xhat_data[2],FilteredValue[2],MeasuredVector[2];} KalmanFilter_t;
static unsigned filter_allocations,filter_updates;
static void Kalman_Filter_Init(KalmanFilter_t *f,int a,int b,int c){++filter_allocations;memset(f,0,sizeof(*f));}
/* Mock only the filter math; exercise the real observer's timing and dependencies. */
static void Kalman_Filter_Update(KalmanFilter_t *f){++filter_updates;memcpy(f->FilteredValue,f->MeasuredVector,sizeof(f->FilteredValue));}
#endif
"""
        harness=r"""
#include "environment.h"
#include "@BASE@/Usr/Module_task/host_link.c"
#include "@BASE@/control/vmc.c"
#include "@BASE@/control/WBR.c"
#include "@BASE@/Usr/Module_task/observe_task.c"
static HostLink_LegSources src;
static void other_sources(uint32_t ms){
 float z[3]={0},q[4]={1,0,0,0};uint16_t ch[4]={1024,1024,1024,1024};uint8_t sw[4]={1,3,3,0};
 HostLink_RecordIMU(z,z,q,z,0.f,ms);HostLink_RecordWheel(0,-1000.f,ms);HostLink_RecordWheel(1,1000.f,ms);
 HostLink_RecordRemote(ch,sw,1,ms);}
static void joints(uint32_t ms,uint32_t cycles,float angle){
 unsigned i;for(i=0;i<4;i++)HostLink_RecordJoint(i,angle,0,0,0,ms,cycles);}
static void publish(uint32_t ms){
 float l[6]={VMC_joint_left.L,VMC_joint_left.L_dot,VMC_joint_left.u0,VMC_joint_left.u0_dot,VMC_joint_left.theta0,VMC_joint_left.theta0_speed};
 float r[6]={VMC_joint_right.L,VMC_joint_right.L_dot,VMC_joint_right.u0,VMC_joint_right.u0_dot,VMC_joint_right.theta0,VMC_joint_right.theta0_speed};
 HostLink_RecordLegState(&src,l,r,ms);}
static void batch(uint32_t ms,uint32_t cycles,float angle){
 now=ms;other_sources(ms);joints(ms,cycles,angle);HostLink_CaptureLegSources(&src);
 assert(VMC_Count(&VMC_joint_left,&VMC_joint_right,&src,ms));publish(ms);}
static void geometry_matches_old_branch(void){
 VMC_joint v={0},r={0};int i;link_length_init(&v,&r);
 for(i=0;i<100;i++){
  float xb,yb,xd,yd,a,b,c,s,u2,expected_l,expected_u0,xc,yc;
  v.theta1=1.7f+i*.013f;v.theta2=-.4f+i*.007f;
  xb=.21f*cosf(v.theta1);yb=.21f*sinf(v.theta1);xd=.21f*cosf(v.theta2);yd=.21f*sinf(v.theta2);
  a=.5f*(xd-xb);b=.5f*(yd-yb);c=(xd-xb)*(xd-xb)+(yd-yb)*(yd-yb);
  s=sqrtf(a*a+b*b-c*c);u2=2.f*atan2f(b+s,a+c);
  xc=xb+.25f*cosf(u2);yc=yb+.25f*sinf(u2);expected_l=sqrtf(xc*xc+yc*yc);expected_u0=atan2f(yc,xc);
  assert(geometry(&v,0));assert(fabsf(v.L-expected_l)<2.e-6f);
  assert(fabsf(atan2f(sinf(v.u0-expected_u0),cosf(v.u0-expected_u0)))<2.e-5f);
 }
}
int main(void){
 float previous_l,previous_rate,hold;uint32_t seq,cycles=100000000u;unsigned allocations;
 geometry_matches_old_branch();HostLink_Init();link_length_init(&VMC_joint_left,&VMC_joint_right);
 now=100;other_sources(100);joints(100,cycles,0);HostLink_CaptureLegSources(&src);
 /* A later live publication must not change the captured values or source clocks. */
 HostLink_RecordJoint(0,90,0,0,0,101,cycles+480000u);
 assert(VMC_Count(&VMC_joint_left,&VMC_joint_right,&src,100));publish(100);
 assert(fabsf(VMC_joint_left.L-sqrtf(.25f*.25f-.21f*.21f))<2.e-6f);
 assert((src.computed_valid&3u)==3u && !(src.computed_valid&12u));
 assert(fabsf(VMC_joint_left.theta1-180.f*AtR)<1.e-6f);previous_l=VMC_joint_left.L;
 batch(104,cycles+1920000u,1.f);assert(src.computed_valid==63u);
 assert(src.derivative_interval_us>=3999u && src.derivative_interval_us<=4001u);
 assert(fabsf(VMC_joint_left.L_dot-(VMC_joint_left.L-previous_l)/.004f)<1.e-4f);
 previous_rate=VMC_joint_left.L_dot;seq=legs.calculation_sequence;
 HostLink_CaptureLegSources(&src);assert(!VMC_Count(&VMC_joint_left,&VMC_joint_right,&src,106));
 assert(VMC_joint_left.L_dot==previous_rate && legs.calculation_sequence==seq && legs.sources.joint_ms[0]==104u);
 HostLink_RecordJoint(0,2,0,0,0,106,cycles+2880000u);HostLink_CaptureLegSources(&src);
 assert(!VMC_Count(&VMC_joint_left,&VMC_joint_right,&src,106));assert(VMC_joint_left.L_dot==previous_rate);
 previous_l=VMC_joint_left.L;batch(110,cycles+4800000u,2.f);
 assert(src.derivative_interval_us>=5999u && src.derivative_interval_us<=6001u);
 assert(fabsf(VMC_joint_left.L_dot-(VMC_joint_left.L-previous_l)/.006f)<1.e-4f);
 /* A joint source gap invalidates geometry and rate baselines. */
 HostLink_CaptureLegSources(&src);assert(VMC_Count(&VMC_joint_left,&VMC_joint_right,&src,141));publish(141);
 assert(!legs.valid);batch(144,cycles+21120000u,2.f);assert(src.computed_valid==3u);
 batch(148,cycles+23040000u,2.f);assert(src.computed_valid==63u);
 /* Coincident closure endpoints cannot publish fresh valid geometry. */
 now=152;other_sources(152);joints(152,cycles+24960000u,0);
 HostLink_RecordJoint(0,180,0,0,0,152,cycles+24960000u);HostLink_CaptureLegSources(&src);
 assert(VMC_Count(&VMC_joint_left,&VMC_joint_right,&src,152));publish(152);assert(!(legs.valid&1u));
 /* Source-time skew over10ms is rejected even while all samples are under30ms old. */
 batch(156,cycles+26880000u,0);HostLink_CaptureLegSources(&src);src.joint_ms[0]=140;
 assert(VMC_Count(&VMC_joint_left,&VMC_joint_right,&src,156));assert(!src.computed_valid);
 /* Cycle counter wrap stays a4ms interval. */
 link_length_init(&VMC_joint_left,&VMC_joint_right);batch(200,0xffff0000u,0);
 batch(204,0xffff0000u+1920000u,1);assert(src.computed_valid==63u);
 assert(src.derivative_interval_us>=3999u && src.derivative_interval_us<=4001u);
 /* Angle wrap uses the small angular displacement, rather than a2pi jump. */
 {VMC_joint v={0},r={0};link_length_init(&v,&r);v.geometry_valid=1;v.L=.3f;v.u0=3.13f;
 assert(!rates(&v,10000000u,0));v.u0=-3.1331853f;
 assert(rates(&v,11920000u,0));assert(fabsf(v.u0_dot-5.f)<.01f);}
 /* Real observer depends on coherent legs, IMU, wheels, remote and standing MODE. */
 HostLink_Init();link_length_init(&VMC_joint_left,&VMC_joint_right);Observe_Init(0);
 rc_Ctrl.isOnline=1;rl_standing_flag=1;groundoff_flag=jump_flag=0;cycles=1500000000u;
 batch(2004,cycles,0);assert(!Observe_Update(2004));
 batch(2008,cycles+1920000u,0);assert(Observe_Update(2008));
 assert(vx_measurement_updates==1 && filter_updates==1 && filter_allocations==1);
 assert(fabsf(Real_real_xdot-.39858f)<1.e-5f && physical.vx_valid && physical.vx_ms==2008u);
 publish_aligned_feedback(2008);
 assert(pd_feedback.values[14]==Real_real_xdot && pd_feedback.values[15]==0.f && (pd_feedback.flags&2u));
 hold=Real_real_xdot;assert(Observe_Update(2009));assert(filter_updates==1 && physical.vx_ms==2008u);
 batch(2014,cycles+4800000u,0);assert(Observe_Update(2014));assert(fabsf(vx_last_dt_s-.006f)<1.e-6f);
 assert(fabsf(vaEstimateKF.F_data[1]-.006f)<1.e-6f && fabsf(vaEstimateKF.Q_data[0]-6.f)<1.e-4f);
 assert(!Observe_Update(2045));assert(!physical.vx_valid && physical.vx_ms==2014u && Real_real_xdot==hold);
 publish_aligned_feedback(2045);assert(!(pd_feedback.flags&2u) && pd_feedback.values[14]==0.f);
 allocations=filter_allocations;batch(2050,cycles+22080000u,0);assert(!Observe_Update(2050));
 batch(2054,cycles+24000000u,0);assert(Observe_Update(2054));assert(filter_allocations==allocations);
 /* Current remote invalidity cannot be hidden by the prior geometry snapshot. */
 HostLink_InvalidateRemote();assert(!Observe_Update(2055) && !physical.vx_valid && physical.vx_ms==2054u);
 assert(!rl_inference_allowed);assert(depth==0);return 0;
}
"""
        self.native_run([],['uart_base.h','all_init.h','pid.h','arm_math.h','et08.h','ins.h',
            'wheel.h','additional_con.h','online_check_task.h','cmsis_os.h','kalman_filter.h'],environment,harness)


    def test_hal_timeout_clock_preempts_uart_and_is_above_rtos_mask(self):
        import re
        base=ROOT.parent/'new/series_balance_rtos'
        if not base.exists():self.skipTest('New MCU source is not packaged on NX')
        text=lambda p:(base/p).read_bytes().decode('gb18030')
        tick=int(re.search(r'#define\s+TICK_INT_PRIORITY\s+\((\d+)UL\)',text('Core/Inc/stm32h7xx_hal_conf.h'))[1])
        ceiling=int(re.search(r'#define\s+configLIBRARY_MAX_SYSCALL_INTERRUPT_PRIORITY\s+(\d+)',text('Core/Inc/FreeRTOSConfig.h'))[1])
        priorities=re.findall(r'HAL_NVIC_SetPriority\((?:USART1|UART7|UART8)_IRQn,\s*(\d+),',text('Core/Src/usart.c'))
        self.assertEqual(len(priorities),3)
        self.assertLess(tick,ceiling)
        for priority in priorities:self.assertLess(tick,int(priority))
        main=text('Core/Src/main.c')
        callback=main.split('void HAL_TIM_PeriodElapsedCallback',1)[1].split('void Error_Handler',1)[0]
        self.assertIn('HAL_IncTick();',callback)
        self.assertNotRegex(callback,r'\b(?:xQueue\w*|xTask\w*|vTask\w*|portYIELD\w*)\s*\(')

    def test_real_uart_driver_keeps_dma_capacity_and_pads_cache_maintenance_only(self):
        environment=r"""
#ifndef ENV_H
#define ENV_H
#include <stdint.h>
#include <stddef.h>
#include <assert.h>
#include <string.h>
typedef int HAL_StatusTypeDef;typedef void *QueueHandle_t;
typedef struct {uint32_t NDTR;} DMA_Stream_TypeDef;
typedef struct {DMA_Stream_TypeDef *Instance;struct{int Mode;}Init;} DMA_HandleTypeDef;
typedef struct {void *Instance;DMA_HandleTypeDef *hdmarx;uint32_t flags;} UART_HandleTypeDef;
#define HAL_OK 0
#define HAL_ERROR 1
#define HAL_TIMEOUT 3
#define RESET 0
#define DMA_NORMAL 0
#define DMA_IT_HT 1
#define UART_FLAG_IDLE 1
#define UART_FLAG_ORE 2
#define UART_FLAG_NE 4
#define UART_FLAG_FE 8
#define UART_FLAG_PE 16
#define UART_IT_IDLE 1
#define USART1 ((void*)1)
#define USART2 ((void*)2)
#define USART3 ((void*)3)
#define UART4 ((void*)4)
#define UART5 ((void*)5)
#define USART6 ((void*)6)
#define UART7 ((void*)7)
#define UART8 ((void*)8)
typedef int IRQn_Type;
enum {USART1_IRQn,UART7_IRQn,UART8_IRQn,DMA1_Stream4_IRQn,DMA2_Stream0_IRQn,DMA1_Stream6_IRQn,TIM8_IRQn,TX_DMA_IRQn,CAN_IRQn};
extern DMA_Stream_TypeDef mock_stream4,mock_stream0,mock_stream6;
#define DMA1_Stream4 (&mock_stream4)
#define DMA2_Stream0 (&mock_stream0)
#define DMA1_Stream6 (&mock_stream6)
extern unsigned interrupt_enable[9],fake_tick,mask_basepri,mask_primask,current_ipsr;
#define __get_BASEPRI() mask_basepri
#define __get_PRIMASK() mask_primask
#define __get_IPSR() current_ipsr
#define NVIC_GetEnableIRQ(n) interrupt_enable[n]
#define NVIC_DisableIRQ(n) (interrupt_enable[n]=0)
#define NVIC_EnableIRQ(n) (interrupt_enable[n]=1)
#define __DSB() ((void)0)
#define __ISB() ((void)0)
#define assert_param(x) assert(x)
#define __HAL_UART_GET_FLAG(h,f) ((h)->flags&(f))
#define __HAL_UART_CLEAR_IDLEFLAG(h) ((h)->flags&=~UART_FLAG_IDLE)
#define __HAL_UART_CLEAR_OREFLAG(h) ((h)->flags&=~UART_FLAG_ORE)
#define __HAL_UART_ENABLE_IT(...) ((void)0)
#define __HAL_DMA_GET_COUNTER(h) ((h)->Instance->NDTR)
extern unsigned cache_clean,cache_invalidate,cache_clean_invalidate,cache_bytes,rx_starts,rx_aborts,dma_stops,half_disables;
extern uint16_t dma_bytes;extern uint8_t *dma_data;
void SCB_CleanInvalidateDCache_by_Addr(uint32_t*,uint32_t);
void SCB_InvalidateDCache_by_Addr(uint32_t*,uint32_t);
void SCB_CleanDCache_by_Addr(uint32_t*,uint32_t);
int HAL_UART_Receive_DMA(UART_HandleTypeDef*,uint8_t*,uint16_t);
int HAL_UART_AbortReceive(UART_HandleTypeDef*);
int HAL_UART_DMAStop(UART_HandleTypeDef*);
int HAL_UART_Transmit_DMA(UART_HandleTypeDef*,uint8_t*,uint16_t);
#define __HAL_DMA_DISABLE_IT(...) (++half_disables)
#endif
"""
        harness=r"""
#include "environment.h"
#include "@BASE@/cubotMiddleware/Drivers/uart_base.h"
unsigned cache_clean,cache_invalidate,cache_clean_invalidate,cache_bytes,rx_starts,rx_aborts,dma_stops,half_disables;
uint16_t dma_bytes;uint8_t *dma_data;static unsigned received,callback_calls;
DMA_Stream_TypeDef mock_stream4,mock_stream0,mock_stream6;
unsigned interrupt_enable[9]={1,1,1,1,1,1,1,1,1},fake_tick,mask_basepri,mask_primask,current_ipsr;
static unsigned recovery_test,timeout_abort;
void SCB_CleanInvalidateDCache_by_Addr(uint32_t *p,uint32_t n){assert(!((uintptr_t)p&31u));cache_bytes=n;++cache_clean_invalidate;}
void SCB_InvalidateDCache_by_Addr(uint32_t *p,uint32_t n){assert(!((uintptr_t)p&31u));cache_bytes=n;++cache_invalidate;}
void SCB_CleanDCache_by_Addr(uint32_t *p,uint32_t n){cache_bytes=n;++cache_clean;}
int HAL_UART_Receive_DMA(UART_HandleTypeDef *h,uint8_t *p,uint16_t n){dma_bytes=n;dma_data=p;h->hdmarx->Instance->NDTR=n;++rx_starts;return 0;}
int HAL_UART_AbortReceive(UART_HandleTypeDef *h){
 ++rx_aborts;
 if(recovery_test){
  unsigned start=fake_tick;
  int u=h->Instance==USART1?USART1_IRQn:h->Instance==UART7?UART7_IRQn:UART8_IRQn;
  int d=h->Instance==USART1?DMA1_Stream4_IRQn:h->Instance==UART7?DMA2_Stream0_IRQn:DMA1_Stream6_IRQn;
  assert(!mask_basepri && !mask_primask && !current_ipsr);
  assert(!interrupt_enable[u] && !interrupt_enable[d]);
  assert(interrupt_enable[TIM8_IRQn] && interrupt_enable[TX_DMA_IRQn] && interrupt_enable[CAN_IRQn]);
  if(timeout_abort){while(fake_tick-start<=5u){++fake_tick;}return HAL_TIMEOUT;}
 }
 return HAL_OK;}

int HAL_UART_DMAStop(UART_HandleTypeDef *h){++dma_stops;return 0;}
int HAL_UART_Transmit_DMA(UART_HandleTypeDef *h,uint8_t *p,uint16_t n){return 0;}
static uint8_t callback(uint8_t *p,uint16_t n){assert(p==dma_data);received=n;++callback_calls;return 0;}
int main(void){
 uint8_t owned[64] __attribute__((aligned(32)))={0};UART_RxBuffer b={owned,35};
 DMA_Stream_TypeDef *stream=&mock_stream4;DMA_HandleTypeDef dma={stream,{DMA_NORMAL}};UART_HandleTypeDef h={USART1,&dma,0};
 UARTx_Init(&h,callback);uart1.DmaCacheMaintenance=1;UART_ENABLE_IT(&uart1,&b);
 assert(uart1.RxStatus==HAL_OK && rx_starts==1 && dma_bytes==35 && cache_bytes==64 && half_disables==1);
 stream->NDTR=10;h.flags=UART_FLAG_IDLE;UART_Idle_Handler(&uart1,&b);
 assert(callback_calls==1 && received==25 && rx_aborts==1 && dma_stops==0 && dma_bytes==35 && cache_bytes==64);
 stream->NDTR=0;UART_RxComplete_Handler(&uart1,&b);
 assert(callback_calls==2 && received==35 && dma_bytes==35 && cache_invalidate==2);
 b.Size=9;UART_ENABLE_IT(&uart1,&b);assert(dma_bytes==9 && cache_bytes==32);
 stream->NDTR=0;UART_RxComplete_Handler(&uart1,&b);assert(received==9 && cache_bytes==32);
 h.flags=UART_FLAG_IDLE|UART_FLAG_ORE;UART_Idle_Handler(&uart1,&b);
 assert(uart1.RxStatus==HAL_ERROR && callback_calls==3 && dma_stops==0);
 b.Data=owned+1;UART_ENABLE_IT(&uart1,&b);assert(uart1.RxStatus==HAL_ERROR);
 assert(cache_clean==0);
 /* Recovery isolates only this UART/RX-DMA and restores prior enable states. */
 b.Data=owned;recovery_test=1;
 assert(UART_RecoverReceive(&uart1,&b)==HAL_OK && dma_bytes==9);
 assert(interrupt_enable[USART1_IRQn] && interrupt_enable[DMA1_Stream4_IRQn]);
 h.Instance=UART7;dma.Instance=&mock_stream0;UARTx_Init(&h,callback);uart7.DmaCacheMaintenance=1;
 assert(UART_RecoverReceive(&uart7,&b)==HAL_OK);
 assert(interrupt_enable[UART7_IRQn] && interrupt_enable[DMA2_Stream0_IRQn]);
 h.Instance=UART8;dma.Instance=&mock_stream6;UARTx_Init(&h,callback);uart8.DmaCacheMaintenance=1;
 interrupt_enable[DMA1_Stream6_IRQn]=0;
 assert(UART_RecoverReceive(&uart8,&b)==HAL_OK);
 assert(interrupt_enable[UART8_IRQn] && !interrupt_enable[DMA1_Stream6_IRQn]);
 {unsigned starts=rx_starts,tick=fake_tick;
  timeout_abort=1;assert(UART_RecoverReceive(&uart8,&b)==HAL_TIMEOUT);
  assert(rx_starts==starts && fake_tick-tick==6u && uart8.RxStatus==HAL_TIMEOUT);
  assert(interrupt_enable[UART8_IRQn] && !interrupt_enable[DMA1_Stream6_IRQn]);}
 /* A caller holding a global mask must be rejected before aborting anything. */
 {unsigned aborts=rx_aborts;mask_basepri=5;
  assert(UART_RecoverReceive(&uart8,&b)==HAL_ERROR && rx_aborts==aborts);mask_basepri=0;}
 return 0;
}
"""
        self.native_run(['cubotMiddleware/Drivers/uart_base.c'],['stm32h7xx_hal.h','usart.h',
            'freertos.h','FreeRTOS.h','task.h','queue.h','cmsis_os.h','dma.h','et08.h','HI04.h'],environment,harness)



class PythonWireTests(unittest.TestCase):
    def test_fragmentation_noise_corruption_and_frame_lengths(self):
        frames = [
            w.Packet(w.HELLO, 7, 0, 0, w.hello(CONTRACT)).encode(),
            status().encode(),
            w.Packet(w.ACTION, 7, 1, 1, w.action_payload(1, [0.]*6, [0.]*6, [0., 0., .3])).encode(),
            w.Packet(w.STOP, 7, 2, 2, w.STOP_BODY.pack(0)).encode(),
        ]
        self.assertEqual([len(f) for f in frames], [60, 212, 88, 28])
        broken = bytearray(frames[1])
        broken[-7] ^= 1
        codec, decoded = w.BinaryCodec(), []
        stream = b"garbageWLR" + bytes(broken) + b"".join(frames)
        for byte in stream:
            decoded += codec.feed(bytes([byte]))
            self.assertLessEqual(len(codec.pending), w.HEADER.size + w.MAX_PAYLOAD + 4)
        self.assertEqual([p.kind for p in decoded], [1, 2, 3, 4])
        self.assertGreaterEqual(codec.rejected, 1)

    def test_invalid_lengths_versions_and_sessions_resynchronize(self):
        original = status().encode()
        for offset, value in [(4, 9), (5, 9), (6, 255), (8, 0)]:
            bad = bytearray(original)
            bad[offset] = value
            decoded = w.BinaryCodec().feed(bytes(bad) + original)
            self.assertEqual(decoded, [status()])

    def test_integer_wrap_and_invalid_float_or_hash(self):
        self.assertTrue(w.newer32(0, 0xffffffff))
        for value, old in [(1, 1), (0, 1), (0x80000000, 0)]:
            self.assertFalse(w.newer32(value, old))
        for values in [[float("nan")]*6, [float("inf")]*6, [True]*6, [1e40]*6]:
            with self.assertRaises(ValueError):
                w.action_payload(1, values, [0.]*6, [0., 0., .3])
        for digest in [" "*64, "x"*64, "11"*31]:
            with self.assertRaises(ValueError):
                w.hello(digest)
        with patch("wheelleg_deploy.serial_interface.SerialTransport") as transport:
            with self.assertRaises(ValueError):
                open_robot_serial("/dev/not-opened", 2000000, " "*64)
            transport.assert_not_called()

    def test_duplicate_reordered_or_wrong_clock_never_refresh_age(self):
        clock, link = Clock(), Link()
        interface = RobotSerialInterface(link, CONTRACT, session=7, clock=clock)
        link.incoming = status().encode()
        first = interface.receive_observation()
        clock.now = .1
        for packet in [status(), status(0, 2000), status(2, 1000), status(2, 3000, session=9)]:
            link.incoming = packet.encode()
            self.assertIsNone(interface.receive_observation())
            self.assertEqual(interface.last_state, first)
        link.incoming = status(2, 3000).encode()
        self.assertEqual(interface.receive_observation().received_at, .1)
        with self.assertRaises(ValueError):
            interface.send_torques([0.]*6, state_sequence=1,
                                   effective_action=[0.]*6, command=[0., 0., .3])
        interface.send_torques([1., -1., .2, -2., 2., -.3], state_sequence=2,
                               effective_action=[0.]*6, command=[0., 0., .3])
        packet = w.BinaryCodec().feed(link.sent[-1])[0]
        self.assertEqual(w.read_action(packet)[0], 2)
        interface.close()
        self.assertTrue(link.closed)
        self.assertEqual(w.BinaryCodec().feed(link.sent[-1])[0].kind, w.STOP)

    def test_contract_mismatch_fails_before_accepting_state(self):
        link = Link()
        interface = RobotSerialInterface(link, CONTRACT.upper(), session=7)
        link.incoming = status(contract="22"*32).encode()
        with self.assertRaisesRegex(ValueError, "contract"):
            interface.receive_observation()
        self.assertIsNone(interface.last_state)


class CPacket(C.Structure):
    _fields_ = [("kind", C.c_uint8), ("size", C.c_uint16),
                ("session", C.c_uint32), ("sequence", C.c_uint32),
                ("time_us", C.c_uint32), ("payload", C.c_uint8 * 192)]


class CParser(C.Structure):
    _fields_ = [("data", C.c_uint8 * 216), ("used", C.c_uint16), ("rejected", C.c_uint32)]


class CConfig(C.Structure):
    _fields_ = [("contract", C.c_uint8 * 32), ("torque_limit", C.c_float * 6),
                ("action_limit", C.c_float * 6), ("command_min", C.c_float * 3),
                ("command_max", C.c_float * 3), ("obs_action_limit", C.c_float),
                ("timeout", C.c_uint32), ("source_age", C.c_uint32)]


class CCommand(C.Structure):
    _fields_ = [("sequence", C.c_uint32), ("source_sequence", C.c_uint32),
                ("source_time", C.c_uint32), ("received", C.c_uint32),
                ("torque", C.c_float * 6), ("action", C.c_float * 6),
                ("command", C.c_float * 3)]


@unittest.skipUnless(shutil.which("gcc") and (MCU_SOURCE/"rl_host.c").is_file(),
                     "Native C tests require gcc and the MCU source pair")
class McuWireTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        temp = Path(cls.temp.name)
        source = MCU_SOURCE
        wrapper = temp/"inspect.c"
        wrapper.write_text('#include "rl_host.h"\n'
                           'size_t context_size(void){return sizeof(RLHost_Context);}\n'
                           'int fault(const RLHost_Context*c){return c->fault_latched;}\n'
                           'int stopped(const RLHost_Context*c){return c->stop_requested;}\n'
                           'int reason(const RLHost_Context*c){return c->fault_reason;}\n')
        output = temp/"rl_host.so"
        subprocess.run(["gcc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                        "-DRL_HOST_PORTABLE_TEST", "-I"+str(source), str(source/"rl_host.c"),
                        str(wrapper), "-lm", "-o", str(output)], check=True, capture_output=True)
        cls.lib = C.CDLL(str(output))
        lib = cls.lib
        lib.context_size.restype = C.c_size_t
        lib.RLHost_Init.argtypes = [C.c_void_p, C.POINTER(CConfig)]
        lib.RLHost_SetPermission.argtypes = [C.c_void_p, C.c_int, C.c_int]
        lib.RLHost_DataUnpack.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_uint32]
        lib.RLHost_BuildStatus.argtypes = [C.c_void_p, C.POINTER(C.c_float), C.POINTER(C.c_float),
                                         C.c_uint32, C.c_uint32, C.c_void_p, C.c_size_t]
        lib.RLHost_BuildStatus.restype = C.c_size_t
        lib.RLHost_GetTorques.argtypes = [C.c_void_p, C.c_uint32, C.POINTER(CCommand)]
        lib.RLHost_MarkApplied.argtypes = [C.c_void_p, C.c_uint32, C.c_uint32]
        lib.RLHost_Poll.argtypes = [C.c_void_p, C.c_uint32]
        lib.RLHost_CRC32.argtypes = [C.c_void_p, C.c_size_t]
        lib.RLHost_CRC32.restype = C.c_uint32
        lib.RLHost_Encode.argtypes = [C.POINTER(CPacket), C.c_void_p, C.c_size_t]
        lib.RLHost_Encode.restype = C.c_size_t
        cls.callback_type = C.CFUNCTYPE(None, C.c_void_p, C.POINTER(CPacket))
        lib.RLHost_ParserFeed.argtypes = [C.POINTER(CParser), C.c_void_p, C.c_size_t,
                                        cls.callback_type, C.c_void_p]
        for name in ["fault", "stopped", "reason"]:
            getattr(lib, name).argtypes = [C.c_void_p]

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.cfg = CConfig()
        self.cfg.contract[:] = bytes.fromhex(CONTRACT)
        self.cfg.torque_limit[:] = [35.574, 35.574, 4.80944, 35.574, 35.574, 4.80944]
        self.cfg.action_limit[:] = [1., 1., 1.25, 1., 1., 1.25]
        self.cfg.command_min[:] = [-.8, -.3, .225]
        self.cfg.command_max[:] = [.8, .3, .376]
        self.cfg.obs_action_limit, self.cfg.timeout, self.cfg.source_age = 1., 30000, 30000
        self.ctx = C.create_string_buffer(self.lib.context_size())
        self.assertEqual(self.lib.RLHost_Init(self.ctx, C.byref(self.cfg)), 1)
        self.lib.RLHost_SetPermission(self.ctx, 1, 1)

    def receive(self, packet, now=1200):
        encoded = packet.encode()
        # Split even before the CRC to exercise the actual application parser.
        self.lib.RLHost_DataUnpack(self.ctx, encoded[:17], 17, now)
        self.lib.RLHost_DataUnpack(self.ctx, encoded[17:], len(encoded)-17, now)

    def publish(self, now=1000):
        obs = (C.c_float * 27)()
        obs[5], obs[8] = -1., 1.5
        raw, output = (C.c_float * 10)(), C.create_string_buffer(216)
        size = self.lib.RLHost_BuildStatus(self.ctx, obs, raw, 3, now, output, 216)
        self.assertEqual(size, 212)
        return w.BinaryCodec().feed(output.raw[:size])[0]

    def connect(self, execute=True, now=1000):
        self.receive(w.Packet(w.HELLO, 7, 0, 0, w.hello(CONTRACT, execute)), now-100)
        return self.publish(now)

    def torque(self, sequence=1, source=0, values=None):
        return w.Packet(w.ACTION, 7, sequence, 100,
                        w.action_payload(source, values or [1., -2., .3, -4., 5., -.6],
                                         [.2, -.3, 1.25, .4, -.5, -1.25], [0., 0., .3]))

    def test_python_and_c_codec_are_byte_identical(self):
        self.assertEqual(self.lib.RLHost_CRC32(b"123456789", 9), 0xcbf43926)
        packets = [status(), self.torque(), w.Packet(w.HELLO, 7, 0, 0, w.hello(CONTRACT, True)),
                   w.Packet(w.STOP, 7, 3, 100, w.STOP_BODY.pack(0))]
        received, parser = [], CParser()
        @self.callback_type
        def callback(_, packet):
            p = packet.contents
            received.append(w.Packet(p.kind, p.session, p.sequence, p.time_us, bytes(p.payload[:p.size])))
        for packet in packets:
            cp, out = CPacket(), C.create_string_buffer(216)
            cp.kind, cp.size, cp.session, cp.sequence, cp.time_us = packet.kind, len(packet.payload), 7, packet.sequence, packet.time_us
            cp.payload[:len(packet.payload)] = packet.payload
            size = self.lib.RLHost_Encode(C.byref(cp), out, 216)
            self.assertEqual(out.raw[:size], packet.encode())
            damaged = bytearray(packet.encode())
            damaged[-1] ^= 1
            data = b"noise" + bytes(damaged) + packet.encode()
            for i in range(0, len(data), 7):
                chunk = data[i:i+7]
                self.lib.RLHost_ParserFeed(C.byref(parser), chunk, len(chunk), callback, None)
        self.assertEqual(received, packets)
        self.assertGreaterEqual(parser.rejected, 4)

    def test_only_actual_application_produces_ack_and_action_history(self):
        self.connect()
        self.receive(self.torque())
        self.assertEqual(self.lib.RLHost_MarkApplied(self.ctx, 1, 1300), 0)
        command = CCommand()
        self.assertEqual(self.lib.RLHost_GetTorques(self.ctx, 1300, C.byref(command)), 1)
        self.assertAlmostEqual(command.torque[0], 1.)
        self.assertEqual(w.read_status(self.publish(1400))[2], 0)
        self.assertEqual(self.lib.RLHost_MarkApplied(self.ctx, 1, 1500), 1)
        _, flags, ack, obs, _ = w.read_status(self.publish(2000))
        self.assertTrue(flags & w.EXECUTION_ACTIVE)
        self.assertEqual(ack, 1)
        self.assertEqual(obs[23], 1.)
        self.assertEqual(obs[26], -1.)

    def test_shadow_never_exposes_a_motor_request(self):
        self.connect(execute=False)
        self.receive(self.torque())
        self.assertEqual(self.lib.RLHost_GetTorques(self.ctx, 1300, C.byref(CCommand())), 0)
        self.assertEqual(self.lib.RLHost_MarkApplied(self.ctx, 1, 1300), 0)
        self.assertFalse(w.read_status(self.publish(1400))[1] & w.EXECUTION_ACTIVE)

    def test_watchdog_latches_and_new_hello_does_not_clear_fault(self):
        self.connect()
        packet = self.torque()
        self.receive(packet)
        self.assertEqual(self.lib.RLHost_GetTorques(self.ctx, 1300, C.byref(CCommand())), 1)
        self.receive(packet, now=30000)  # Repeated frames cannot reset timeout.
        self.lib.RLHost_Poll(self.ctx, 32001)
        self.assertEqual(self.lib.fault(self.ctx), 1)
        self.assertEqual(self.lib.stopped(self.ctx), 1)
        self.receive(w.Packet(w.HELLO, 8, 0, 0, w.hello(CONTRACT, True)), now=33000)
        self.assertEqual(self.lib.fault(self.ctx), 1)
        self.assertEqual(self.lib.RLHost_GetTorques(self.ctx, 33001, C.byref(CCommand())), 0)

    def test_unknown_stale_or_invalid_sensor_source_rejected(self):
        for source, now in [(999, 1200), (0, 32000)]:
            with self.subTest(source=source, now=now):
                self.setUp()
                self.connect()
                self.receive(self.torque(source=source), now=now)
                self.assertEqual(self.lib.reason(self.ctx), 3)
                self.assertEqual(self.lib.RLHost_GetTorques(self.ctx, now, C.byref(CCommand())), 0)

    def test_excess_torque_nonfinite_config_and_command_are_rejected(self):
        for value in [36., float("nan"), float("inf")]:
            self.setUp()
            self.connect()
            payload = w.ACTION_BODY.pack(0, value, *([0.]*11), 0., 0., .3)
            self.receive(w.Packet(w.ACTION, 7, 1, 100, payload))
            self.assertEqual(self.lib.reason(self.ctx), 2)
        self.cfg.torque_limit[0] = float("nan")
        self.assertEqual(self.lib.RLHost_Init(self.ctx, C.byref(self.cfg)), 0)

    def test_stop_and_withdrawn_permission_remove_output(self):
        self.connect()
        self.receive(self.torque())
        self.assertEqual(self.lib.RLHost_GetTorques(self.ctx, 1300, C.byref(CCommand())), 1)
        self.receive(w.Packet(w.STOP, 7, 2, 100, w.STOP_BODY.pack(0)), now=1400)
        self.assertEqual(self.lib.RLHost_GetTorques(self.ctx, 1500, C.byref(CCommand())), 0)
        self.assertEqual(self.lib.stopped(self.ctx), 1)
        self.connect()
        self.receive(self.torque())
        self.lib.RLHost_SetPermission(self.ctx, 0, 1)
        self.assertEqual(self.lib.RLHost_GetTorques(self.ctx, 1500, C.byref(CCommand())), 0)


@unittest.skipUnless(os.name == "posix" and importlib.util.find_spec("serial"),
                     "PTY integration requires Linux/Unix and pyserial")
class PseudoTerminalTests(unittest.TestCase):
    def test_real_pyserial_hello_state_torque_and_stop_roundtrip(self):
        master, slave = os.openpty()
        interface = None
        def read_packet():
            codec, end = w.BinaryCodec(), time.monotonic()+1.
            while time.monotonic() < end:
                if select.select([master], [], [], .05)[0]:
                    packets = codec.feed(os.read(master, 4096))
                    if packets:
                        return packets[0]
            self.fail("Virtual STM32 did not receive a complete packet")
        try:
            interface = open_robot_serial(os.ttyname(slave), 2000000, CONTRACT)
            hello_packet = read_packet()
            self.assertEqual(hello_packet.kind, w.HELLO)
            self.assertEqual(w.HELLO_BODY.unpack(hello_packet.payload)[1], w.SHADOW)
            for n in range(1, 21):
                os.write(master, status(n, n*5000, session=interface.session).encode())
                end, frame = time.monotonic()+1., None
                while frame is None and time.monotonic() < end:
                    frame = interface.receive_observation()
                self.assertIsNotNone(frame)
                interface.send_torques([1., -2., .3, -4., 5., -.6], state_sequence=n,
                                       effective_action=[0.]*6, command=[0., 0., .3])
                reply = read_packet()
                self.assertEqual(reply.kind, w.ACTION)
                self.assertEqual(w.read_action(reply)[0], n)
            interface.close()
            self.assertEqual(read_packet().kind, w.STOP)
        finally:
            if interface is not None and not interface.closed:
                interface.close()
            os.close(master)
            os.close(slave)


if __name__ == "__main__":
    unittest.main()
