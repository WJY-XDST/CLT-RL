"""Inspect the physical UART protocol without inference or TORQUE packets."""
import math
import secrets
import time
import struct
import zlib

from .transport import SerialTransport
from .wire import (BinaryCodec, Packet, HELLO, STATUS, STOP, STOP_BODY,
                   SENSOR_VALID, VELOCITY_VALID, FAULT, EXECUTION_ACTIVE,
                   hello, read_status, newer32)


class PhysicalTelemetryCodec:
    """UTST framing shared by telemetry and the Actor stream."""
    sizes = {1:64, 2:64, 3:192, 4:160, 5:216, 6:204, 7:164, 8:88, 9:116, 10:156}

    def __init__(self):
        self.pending = bytearray()
        self.crc_errors = 0
        self.header_errors = 0
        self.discarded_bytes = 0

    def feed(self, chunk):
        frames = []
        for value in chunk:
            self.pending.append(value)
            while self.pending:
                if not b'UTST'.startswith(self.pending[:min(4,len(self.pending))]):
                    del self.pending[0]; self.discarded_bytes += 1
                    continue
                if len(self.pending) < 8:
                    break
                size = struct.unpack_from('<H',self.pending,6)[0]
                if self.pending[4] != 1 or self.sizes.get(self.pending[5]) != size:
                    self.header_errors += 1; del self.pending[0]
                    continue
                if len(self.pending) < size:
                    break
                frame = bytes(self.pending[:size])
                if zlib.crc32(frame[:-4])&0xffffffff != struct.unpack_from('<I',frame,size-4)[0]:
                    self.crc_errors += 1; del self.pending[0]
                    continue
                del self.pending[:size]; frames.append(frame)
        return frames


def decode_physical_telemetry(frame):
    if len(frame)!=192 or frame[:8]!=b'UTST\x01\x03\xc0\x00':
        raise ValueError('Expected UTST physical telemetry192B')
    if zlib.crc32(frame[:-4])&0xffffffff != struct.unpack_from('<I',frame,188)[0]:
        raise ValueError('Physical telemetry CRC mismatch')
    seq, tick, flags = struct.unpack_from('<III',frame,8)
    times = struct.unpack_from('<9I',frame,20)
    numeric = list(struct.unpack_from('<25f',frame,56))
    values = [v if math.isfinite(v) else None for v in numeric]
    gyro,rpy,quat,accel = values[:3],values[3:6],values[6:10],values[10:13]
    def finite_block(indices):
        return all(values[i] is not None for i in indices)
    def valid(bit, indices):
        return bool(flags & (1<<bit)) and finite_block(indices)
    qnorm = math.sqrt(sum(v*v for v in quat)) if all(v is not None for v in quat) else None
    imu_valid = valid(0,range(6))
    qvalid = valid(1,range(6,10)) and qnorm is not None and .9<=qnorm<=1.1
    valid_sources = dict(imu=imu_valid,quaternion=qvalid,accel=valid(2,range(10,13)),
        joints=[valid(4+i,[13+i,17+i]) for i in range(4)],
        wheels=[valid(8+i,[21+i]) for i in range(2)], vx=valid(10,[23]),
        vy=valid(11,[24]),remote=bool(flags&(1<<12)))
    alignment_mask=struct.unpack_from('<I',frame,184)[0]
    id_names=['LB','LL','RL','RB'] if alignment_mask&1 else None
    speed_words=list(struct.unpack_from('<4h',frame,176))
    joint_gear=6. if alignment_mask&2 else None
    names=['imu','joint_id1','joint_id2','joint_id3','joint_id4','wheel_can202','wheel_can201','vx','remote']
    return dict(sequence=seq,device_time_ms=tick,flags=flags,valid=valid_sources,
        source_updated_ms=dict(zip(names,times)),
        source_update_age_ms={name:((tick-t)&0xffffffff) for name,t in zip(names,times)},
        gyro_rad_s=gyro,gyro_deg_s=[math.degrees(v) if v is not None else None for v in gyro],
        rpy_deg=rpy,rpy_rad=[math.radians(v) if v is not None else None for v in rpy],
        quaternion_wxyz=quat,quaternion_norm=qnorm,accel_m_s2=accel,
        joint_id_order=[1,2,3,4],joint_name_order=id_names,
        actor_joint_id_order=[1,2,4,3] if id_names else None,
        joint_angle_deg=values[13:17],joint_driver_speed=values[17:21],joint_speed_reduction=joint_gear,
        joint_speed_unit='driver deg/s after reduction6; raw CAN speed word is motor deg/s',
        joint_output_speed_rad_s=[math.radians(v/joint_gear) for v in speed_words] if joint_gear else None,
        joint_angle_zero_and_sign_verified=False,
        wheel_can_id_order=[0x202,0x201],wheel_motor_rpm=values[21:23],
        velocity_reported_m_s=values[23:25],
        velocity_valid_m_s=[values[23] if valid_sources['vx'] else None,values[24] if valid_sources['vy'] else None],
        rc_channels=list(struct.unpack_from('<4H',frame,156)),rc_switches=list(frame[164:168]),
        joint_encoder_raw=list(struct.unpack_from('<4H',frame,168)),
        joint_feedback_speed_words=speed_words,
        alignment_verified_mask=alignment_mask,
        raw_ins_axes=True,physical_axis_alignment_verified=False,
        warning='Raw alignment telemetry, not Actor input. Timestamps mark producer updates, not hardware sampling/IRQ arrival; invalid numeric fields are null.')


def decode_motor_current(frame):
    """CAN-queued command and motor feedback, in signed protocol units."""
    size = PhysicalTelemetryCodec.sizes[9]
    if len(frame) != size or frame[:8] != b'UTST\x01\x09\x74\x00':
        raise ValueError('Expected UTST motor current telemetry')
    if zlib.crc32(frame[:-4]) & 0xffffffff != struct.unpack_from('<I', frame, size-4)[0]:
        raise ValueError('Motor current telemetry CRC mismatch')
    seq, tick = struct.unpack_from('<II', frame, 8)
    motors = {}
    for i, name in enumerate(('LB', 'LL', 'RL', 'RB', 'left_wheel', 'right_wheel')):
        tx, rx, command, feedback, mode, rx_seen = struct.unpack_from('<IIhhBB', frame, 16 + 16*i)
        tx_age = (tick-tx) & 0xffffffff
        rx_age = (tick-rx) & 0xffffffff
        mode_name = {1:'current', 2:'speed'}.get(mode) if tx_age <= 30 else None
        motors[name] = dict(mode=mode_name,
            command_raw=command if mode_name == 'current' else None,
            feedback_raw=feedback if rx_seen == 1 and rx_age <= 30 else None,
            command_age_ms=tx_age if mode else None,
            feedback_age_ms=rx_age if rx_seen == 1 else None)
    phase = {1:'idle', 2:'prepare_position', 3:'prepare_ready', 4:'rl', 5:'prepare_speed'}.get(frame[30])
    return dict(sequence=seq, device_time_ms=tick, motors=motors, control_phase=phase)


def decode_leg_telemetry(frame):
    """Native MCU kinematics plus RL readiness; never an Actor or torque frame."""
    if len(frame)!=160 or frame[:8]!=b'UTST\x01\x04\xa0\x00':
        raise ValueError('Expected UTST leg/RL telemetry160B')
    if zlib.crc32(frame[:-4])&0xffffffff != struct.unpack_from('<I',frame,156)[0]:
        raise ValueError('Leg telemetry CRC mismatch')
    seq,tick,flags,calculated=struct.unpack_from('<4I',frame,8)
    times=dict(zip(('joint_id1','joint_id2','joint_id3','joint_id4','imu'),struct.unpack_from('<5I',frame,24)))
    times.update(calculation=calculated,robot_status=struct.unpack_from('<I',frame,96)[0])
    ages={name:(tick-value)&0xffffffff for name,value in times.items()}
    values=[v if math.isfinite(v) else None for v in struct.unpack_from('<12f',frame,48)]
    names=('length_m','length_rate_m_s','u0_rad','u0_rate_rad_s','legacy_theta0_rad','legacy_theta0_rate_rad_s')
    result={}
    for side,name,ids in ((0,'left',(1,2)),(1,'right',(3,4))):
        v=values[side*6:side*6+6]
        fresh=ages['calculation']<=30 and all(ages['joint_id'+str(i)]<=30 for i in ids)
        geometry=bool(flags&(1<<side)) and fresh and v[0] is not None and v[0]>0 and v[2] is not None
        rates=geometry and bool(flags&(1<<(side+2))) and v[1] is not None and v[3] is not None
        absolute=rates and bool(flags&(1<<(side+4))) and ages['imu']<=30 and all(x is not None for x in v[4:])
        result[name]=dict(zip(names,v),valid=dict(geometry=geometry,rates=rates,legacy_theta=absolute))
    status_names=('rl_requested','rl_standing','rl_pose_ready','rl_inference_allowed','rl_alignment_verified','remote_online')
    status=dict(zip(status_names,frame[100:106]))
    status.update(zip(('off_ground','off_ground_left','off_ground_right'),struct.unpack_from('<3b',frame,106)))
    status.update(jump=frame[109],leg_reset=frame[110])
    blockers=struct.unpack_from('<I',frame,112)[0]
    inputs=struct.unpack_from('<I',frame,128)[0]
    capabilities=struct.unpack_from('<I',frame,132)[0]
    status_valid=bool(flags&64) and bool(capabilities&1) and ages['robot_status']<=30 and all(status[n] in (0,1) for n in status_names)
    allowed=status_valid and all(status[n]==1 for n in status_names) and blockers==0 and inputs==0 and not status['leg_reset']
    return dict(sequence=seq,device_time_ms=tick,flags=flags,**result,
        source_updated_ms=times,source_update_age_ms=ages,
        calculation_sequence=struct.unpack_from('<I',frame,44)[0],robot_status=status,
        derivative_interval_us=struct.unpack_from('<I',frame,136)[0],
        robot_status_valid=status_valid,model_inference_allowed=allowed,
        off_ground_flags_valid=status_valid and bool(capabilities&2),jump_flag_valid=status_valid and bool(capabilities&4),
        inference_blockers=[n for bit,n in enumerate(('not_requested','not_standing','pose_not_ready','alignment_unverified','inputs_invalid','joint_out_of_range')) if blockers&(1<<bit)],
        inference_input_problems=[n for bit,n in enumerate(('imu','joints','wheels','vx','vy','remote')) if inputs&(1<<bit)],
        last_uart_error=struct.unpack_from('<I',frame,116)[0],
        core_telemetry_skipped=struct.unpack_from('<I',frame,120)[0],leg_telemetry_skipped=struct.unpack_from('<I',frame,124)[0],
        physical_axis_alignment_verified=False,motor_execution_feedback_available=False,
        height_estimate_available=False,
        warning='Source-native geometry. Legacy theta0 includes INS pitch and compensation; not the trained body-relative angle. '
                'A nonzero derivative_interval_us reports the source interval used for rates; zero may indicate unavailable timing or older firmware. '
                'RL readiness is not motor permission or an execution acknowledgement.')


def validate_level_reference(reference):
    """Fixed, explicitly measured world-level R/P reference; never a yaw reset."""
    if not isinstance(reference,dict) or reference.get('format')!='imu_world_level_rp_offset_v1':
        raise ValueError('Unknown attitude reference format')
    if reference.get('scope')!='physical_telemetry_alignment_only':
        raise ValueError('Level reference is for alignment display only')
    offsets=reference.get('offset_deg',{})
    for name in ('roll','pitch','yaw'):
        value=offsets.get(name)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
            raise ValueError('Level offsets require finite degrees')
    if offsets['yaw']!=0. or reference.get('yaw_reference')!='INS_reset_heading_unchanged':
        raise ValueError('Roll/pitch calibration must preserve the original INS yaw reference')
    return reference


def apply_level_reference(sample,reference):
    """Add calibrated display fields; raw RPY, gyro and quaternion stay intact."""
    validate_level_reference(reference)
    result=dict(sample)
    r,p,y=sample['rpy_deg'];offsets=reference['offset_deg']
    def corrected(value,offset):
        return (value-offset+180.)%360.-180. if value is not None else None
    aligned=[corrected(r,offsets['roll']),corrected(p,offsets['pitch']),y]
    result.update(rpy_level_deg=aligned,
        rpy_level_rad=[math.radians(v) if v is not None else None for v in aligned],
        level_reference_offset_deg=dict(offsets),
        level_reference_scope='fixed native-INS Euler display offsets; no Actor/control or quaternion transformation',
        yaw_reference='INS_reset_heading_unchanged')
    return result


def observe_physical_link(port, baudrate=2000000, *, duration_s=30.,
                          transport_factory=SerialTransport, clock=time.monotonic,
                          sleep=time.sleep,on_sample=None,level_reference=None,on_leg_sample=None,on_pd_sample=None,
                          on_current_sample=None):
    """Receive only. No HELLO/STOP/ACTION, inference, commands or motor writes."""
    if isinstance(duration_s,bool) or not isinstance(duration_s,(int,float)) or not math.isfinite(duration_s) or not 0<duration_s<=600:
        raise ValueError('Duration must be in(0,600] seconds')
    if level_reference is not None:validate_level_reference(level_reference)
    codec=PhysicalTelemetryCodec();legacy=BinaryCodec()
    result=dict(mode='physical_receive_only',tx_bytes=0,action_frames_sent=0,torque_frames_sent=0,
        enable_requested=False,inference_executed=False,rx_bytes=0,diagnostic_frames=0,physical_frames=0,
        imu_valid_frames=0,leg_frames=0,leg_geometry_valid_frames=0,pd_frames=0,pd_valid_frames=0,
        pd_decode_errors=0,current_frames=0,
        device_restarts=0,duplicates=0,out_of_order=0,missing_by_kind={'2':0,'3':0,'4':0,'6':0},
        legacy_wlrl_status_frames=0,legacy_wlrl_sensor_valid_frames=0,
        last_physical=None,last_diagnostic=None,last_leg=None,last_pd=None,last_current=None,
        snapshots=[],leg_snapshots=[],pd_snapshots=[],physical_axis_alignment_verified=False)
    previous={};last_snapshot=None;last_leg_snapshot=None;last_pd_snapshot=None
    transport=transport_factory(dict(port=port,baudrate=baudrate));started=clock()
    try:
        while clock()-started<duration_s:
            chunk=transport.read();result['rx_bytes']+=len(chunk)
            for packet in legacy.feed(chunk):
                if packet.kind==STATUS:
                    try:_,flags,_,_,_=read_status(packet)
                    except ValueError:continue
                    result['legacy_wlrl_status_frames']+=1
                    result['legacy_wlrl_sensor_valid_frames']+=int(bool(flags&SENSOR_VALID))
            for frame in codec.feed(chunk):
                kind=frame[5]
                if kind not in (2,3,4,6,9):continue
                if kind == 9:
                    result['missing_by_kind'].setdefault('9', 0)
                seq,tick=struct.unpack_from('<II',frame,8)
                if kind in previous:
                    old_seq,old_tick=previous[kind];delta=(seq-old_seq)&0xffffffff
                    if delta==0:
                        result['duplicates']+=1;continue
                    if delta>=0x80000000:
                        if tick<old_tick and not newer32(tick,old_tick):
                            result['device_restarts']+=1
                        else:
                            result['out_of_order']+=1;continue
                    else:result['missing_by_kind'][str(kind)]+=delta-1
                previous[kind]=(seq,tick)
                if kind==9:
                    values=decode_motor_current(frame)
                    values['host_elapsed_s']=clock()-started
                    result['current_frames']+=1
                    result['last_current']=values
                    if on_current_sample is not None:on_current_sample(values)
                    continue
                if kind==6:
                    # Lazy import avoids the decoder/module dependency cycle.
                    from .hardware_pd import decode_state
                    try:values=decode_state(frame)
                    except ValueError:
                        result['pd_decode_errors']+=1
                        continue
                    values['contract']=values['contract'].hex()
                    values['source_age_ms']=(tick-values['sample_ms'])&0xffffffff
                    values['host_elapsed_s']=clock()-started
                    values['observation_inputs_valid']=(values['flags']&7)==7 and values['source_age_ms']<=30
                    result['pd_frames']+=1
                    result['pd_valid_frames']+=int(values['observation_inputs_valid'])
                    result['last_pd']=values
                    if last_pd_snapshot is None or clock()-last_pd_snapshot>=1.:
                        result['pd_snapshots'].append(values);last_pd_snapshot=clock()
                        if on_pd_sample is not None:on_pd_sample(values)
                    continue
                if kind==2:
                    result['diagnostic_frames']+=1
                    names=['last_host_sequence','rx_frames','rx_crc_errors','rx_lost','rx_seq_errors',
                           'rx_queue_drops','uart_errors','tx_skipped','tx_errors','rx_restarts','last_host_age_ms']
                    result['last_diagnostic']=dict(sequence=seq,device_time_ms=tick,
                        **dict(zip(names,struct.unpack_from('<11I',frame,16))))
                    continue
                if kind==4:
                    values=decode_leg_telemetry(frame)
                    values['host_elapsed_s']=clock()-started
                    result['leg_frames']+=1
                    result['leg_geometry_valid_frames']+=int(all(values[s]['valid']['geometry'] for s in ('left','right')))
                    result['last_leg']=values
                    if last_leg_snapshot is None or clock()-last_leg_snapshot>=1.:
                        result['leg_snapshots'].append(values);last_leg_snapshot=clock()
                        if on_leg_sample is not None:on_leg_sample(values)
                    continue
                values=decode_physical_telemetry(frame)
                if level_reference is not None:values=apply_level_reference(values,level_reference)
                values['host_elapsed_s']=clock()-started
                result['physical_frames']+=1
                result['imu_valid_frames']+=int(values['valid']['imu'])
                result['last_physical']=values
                if last_snapshot is None or clock()-last_snapshot>=1.:
                    result['snapshots'].append(values);last_snapshot=clock()
                    if on_sample is not None:on_sample(values)
            sleep(.001)
    finally:
        transport.close()  # This transport only closes the port; no protocol STOP.
    result.update(duration_s=clock()-started,crc_errors=codec.crc_errors,header_errors=codec.header_errors)
    result['status']=('physical_frames_received' if result['physical_frames'] else
        'pd_frames_received_without_native_physical' if result['pd_frames'] else
        'leg_frames_received_without_core' if result['leg_frames'] else
        'motor_current_frames_received_without_core' if result['current_frames'] else
        'diagnostics_only_no_physical_values' if result['diagnostic_frames'] else
        'legacy_WLRL_STATUS_not_current_physical_protocol' if result['legacy_wlrl_status_frames'] else 'no_UTST_frames')
    return result


def list_serial_ports():
    """Inventory only; never open or automatically select a device."""
    import os
    from serial.tools import list_ports
    return [dict(device=p.device, description=p.description, hwid=p.hwid,
                 serial_number=p.serial_number, access_rw=os.access(p.device, os.R_OK | os.W_OK))
            for p in list_ports.comports()]


def probe_serial_link(port, baudrate, contract_sha256, *, duration_s=5.,
                      transport_factory=SerialTransport, clock=time.monotonic,
                      sleep=time.sleep):
    """Send one shadow HELLO, observe STATUS, then STOP and close.

    Valid CRC alone is insufficient: contract, session and both advancing
    counters are checked. Sensor-invalid STATUS still proves a protocol link,
    but is reported separately and never used to calculate motor requests.
    """
    payload = hello(contract_sha256, False)
    if (isinstance(duration_s, bool) or not isinstance(duration_s, (int, float))
            or not math.isfinite(duration_s) or not 0 < duration_s <= 120):
        raise ValueError('Probe duration must be in (0, 120] seconds')
    if not isinstance(port, str) or not port:
        raise ValueError('An explicit serial port is required')
    if isinstance(baudrate, bool) or not isinstance(baudrate, int) or baudrate <= 0:
        raise ValueError('A positive integer baudrate is required')
    session = secrets.randbits(32) or 1
    codec = BinaryCodec()
    result = dict(port=port, baudrate=baudrate, requested_duration_s=duration_s,
                  contract_sha256=contract_sha256.lower(), execute_requested=False,
                  torque_packets_sent=0, inference_executed=False,
                  rx_bytes=0, accepted_status_frames=0, sensor_valid_status_frames=0,
                  wrong_session_frames=0, wrong_contract_frames=0,
                  non_status_frames=0, invalid_payload_frames=0,
                  repeated_or_reordered_frames=0, fault_status_frames=0,
                  execution_active_seen=False, last_status=None)
    transport = transport_factory(dict(port=port, baudrate=baudrate))
    started = clock()
    previous = None
    try:
        transport.write(Packet(HELLO, session, 0, int(clock()*1.e6) & 0xffffffff, payload).encode())
        while clock() - started < duration_s:
            chunk = transport.read()
            result['rx_bytes'] += len(chunk)
            for packet in codec.feed(chunk):
                if packet.session != session:
                    result['wrong_session_frames'] += 1
                    continue
                if packet.kind != STATUS:
                    result['non_status_frames'] += 1
                    continue
                try:
                    contract, flags, applied, obs, raw = read_status(packet)
                except ValueError:
                    result['invalid_payload_frames'] += 1
                    continue
                if contract != result['contract_sha256']:
                    result['wrong_contract_frames'] += 1
                    continue
                if previous is not None and (not newer32(packet.sequence, previous.sequence)
                                              or not newer32(packet.time_us, previous.time_us)):
                    result['repeated_or_reordered_frames'] += 1
                    continue
                previous = packet
                result['accepted_status_frames'] += 1
                result['fault_status_frames'] += int(bool(flags & FAULT))
                result['sensor_valid_status_frames'] += int(
                    flags & (SENSOR_VALID | VELOCITY_VALID) == (SENSOR_VALID | VELOCITY_VALID)
                    and not flags & FAULT)
                result['execution_active_seen'] |= bool(flags & EXECUTION_ACTIVE)
                result['last_status'] = dict(sequence=packet.sequence, device_time_us=packet.time_us,
                    flags=flags, last_applied_torque_sequence=applied, observation=obs,
                    actuator_state=raw)
            sleep(.001)
    finally:
        try:
            transport.write(Packet(STOP, session, 1, int(clock()*1.e6) & 0xffffffff,
                                   STOP_BODY.pack(0)).encode())
        finally:
            transport.close()
    result.update(duration_s=clock()-started, parser_rejected_frames=codec.rejected,
                  status_stream_received=result['accepted_status_frames'] >= 2,
                  closed_loop_control_validated=False)
    result['status'] = ('status_stream_received' if result['status_stream_received']
                        else 'no_advancing_status_stream')
    return result
