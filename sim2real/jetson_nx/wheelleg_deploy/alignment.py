"""Read-only geometry inspection; no Actor inference or motor commands."""
import math

from .schema import finite_vector
from .wire import SENSOR_VALID


def leg_geometry(q, cfg):
    q=finite_vector(q,4,'CAD joint angles LB/LL/RB/RL')
    g=cfg['five_bar_geometry']
    result=[]
    for side,sign in enumerate((1.,-1.)):
        b=g['offsets'][0]+sign*q[2*side]
        l=g['offsets'][1]+sign*q[2*side+1]
        c=[g['upper'][0]*math.cos(b),g['upper'][0]*math.sin(b)]
        a=[g['upper'][1]*math.cos(l),g['upper'][1]*math.sin(l)]
        delta=[a[i]-c[i] for i in range(2)]
        distance=math.hypot(*delta)
        if distance<=1e-5:
            raise ValueError('Invalid or singular five-bar geometry')
        along=(g['lower'][0]**2-g['lower'][1]**2+distance**2)/(2*distance)
        height2=g['lower'][0]**2-along**2
        if height2<=1e-10:
            raise ValueError('Five-bar closure unavailable for these angles')
        normal=[-delta[1]/distance,delta[0]/distance]
        p=[g['scale']*(c[i]+along*delta[i]/distance+
                      g['branch']*math.sqrt(height2)*normal[i]) for i in range(2)]
        length=math.hypot(*p)
        vertical=math.atan2(-p[1],-p[0])
        result.append(dict(side='left' if side==0 else 'right',length_m=length,
            RL_body_relative_vertical_angle_deg=math.degrees(vertical),
            phi0_from_AE_horizontal_deg=90.+math.degrees(vertical),
            wheel_body_X_m=p[1],wheel_body_Z_m=p[0]))
    return result


def encoder_joint_angles_to_cad(angle_deg, cfg):
    """ID1/2/3/4 output-shaft degrees -> CAD LB/LL/RB/RL radians.

    Diagnostic mapping from the firmware AE plane and CAD zero offsets, not
    verified physical calibration. Never divide output-shaft angles by6 again.
    Preserve measured values, including encoder wrap; do not clamp to policy limits.
    """
    angles=finite_vector(angle_deg,4,'ID1/2/3/4 encoder angles in degrees')
    b,l=finite_vector(cfg['five_bar_geometry']['offsets'],2,'CAD zero offsets')
    translation=(-math.pi/2-b, math.pi/2-l, math.pi/2+b, l-math.pi/2)
    return [zero-math.radians(angles[index])
            for zero,index in zip(translation,(0,1,3,2))]


def describe_encoder_geometry(angle_deg, cfg):
    """Reconstruct geometry without inference, writes, or validity promotion."""
    q=encoder_joint_angles_to_cad(angle_deg,cfg)
    return dict(CAD_joint_rad=q,geometry=leg_geometry(q,cfg),
        joint_order=['LB','LL','RB','RL'],source_motor_id_order=[1,2,3,4],
        physical_alignment_confirmed=False,motor_commands_sent=False,
        comparison='Compare wrapped phi0_from_AE_horizontal_deg with MCU u0; '
                   'compare length_m with MCU L. MCU theta0 includes pitch and '
                   'has the opposite body-relative sign. Match source timestamps.')


def describe_frame(frame,cfg):
    if not frame.flags&SENSOR_VALID:
        return dict(sequence=frame.sequence,device_time_us=frame.device_time_us,
            flags=frame.flags,sensor_valid=False,geometry=None,
            reason='No complete fresh physical feedback; diagnostic placeholders are not joint measurements.')
    return dict(sequence=frame.sequence,device_time_us=frame.device_time_us,
        flags=frame.flags,sensor_valid=True,CAD_joint_rad=list(frame.actuator_state[:4]),
        geometry=leg_geometry(frame.actuator_state[:4],cfg),
        comparison='Compare phi0 with MCU VMC.u0 in degrees; phi0 uses AE horizontal. '
                   'MCU theta0 also contains body pitch and the legacy1.57 offset.',
        physical_alignment_confirmed=False,motor_commands_sent=False)
