"""Gravity compensation for the calibrated closed-chain, two-wheel stance.

The wheel support term includes half the body and one complete leg. The
moving links' mass-moment derivative is then subtracted. Wheel mass cancels
through this term instead of being treated as a hip-supported point load.
Both NumPy deployment and Torch simulation use the same expression.
"""
import hashlib
import json
from pathlib import Path

LEGACY_JOINT_GRAVITY = 'legacy_radial_v1'
DISTRIBUTED_JOINT_GRAVITY = 'distributed_mass_joint_gravity_v1'


def gravity_contract(config):
    mode=config.get('leg_joint_gravity_compensation',LEGACY_JOINT_GRAVITY)
    if mode not in (LEGACY_JOINT_GRAVITY,DISTRIBUTED_JOINT_GRAVITY):
        raise ValueError('Unknown direct-joint gravity compensation mode')
    return mode,(config.get('leg_joint_gravity_model_sha256','') if mode==DISTRIBUTED_JOINT_GRAVITY else '')


def require_matching_joint_gravity_contract(saved,current,allow_change=False):
    before,after=gravity_contract(saved),gravity_contract(current)
    if before!=after and not allow_change:
        raise ValueError('Joint gravity compensation changed; explicitly qualify and allow the physics contract change')
    return dict(source=before,target=after,changed=before!=after)


def load_gravity_profile(path, expected_sha256):
    source=Path(path)
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    if digest!=expected_sha256:
        raise ValueError('Joint gravity profile does not match its saved fingerprint')
    model=json.loads(source.read_text())
    if model.get('profile')!=DISTRIBUTED_JOINT_GRAVITY:
        raise ValueError('Unsupported joint gravity profile')
    return model


class DistributedJointGravity:
    """Cached constants; compute() returns raw LB/LL/RB/RL torque in Nm."""
    def __init__(self,model,*,backend='numpy',device=None,dtype=None):
        import numpy as np
        if model.get('profile')!=DISTRIBUTED_JOINT_GRAVITY:
            raise ValueError('Require the calibrated distributed-mass profile')
        self.model=model
        self.degree=int(model['degree'])
        self.span=float(model['joint_half_span_rad'])
        if not 1<=self.degree<=16 or not self.span>0:
            raise ValueError('Invalid gravity polynomial envelope')
        if backend=='torch':
            import torch
            self.xp=torch
            dtype=dtype or torch.float32
            array=lambda x:torch.as_tensor(x,device=device,dtype=dtype)
        elif backend=='numpy':
            self.xp=np
            dtype=dtype or np.float64
            array=lambda x:np.asarray(x,dtype=dtype)
        else:
            raise ValueError('Unsupported gravity computation backend')
        self.backend=backend
        coefficients=[np.asarray(leg['derivative_coefficients']) for leg in model['legs']]
        if any(c.shape!=((self.degree+1)**2,6) or not np.isfinite(c).all() for c in coefficients):
            raise ValueError('Invalid gravity mass-moment coefficients')
        moments=[np.asarray(leg['mass_moment_coefficients']) for leg in model['legs']]
        if any(c.shape!=((self.degree+1)**2,3) or not np.isfinite(c).all() for c in moments):
            raise ValueError('Invalid gravity mass moments')
        self.coefficients=[array(np.concatenate([c,m],axis=1)) for c,m in zip(coefficients,moments)]
        self.body_moment=array(np.array(model['body_com_local'])*model['body_mass_kg'])
        self.total_mass=float(model['nominal_vehicle_mass_kg'])
        self.wheel_y=array([model['wheel_track_width']/2,-model['wheel_track_width']/2])
        if abs(model['body_mass_kg']+sum(l['leg_mass_kg'] for l in model['legs'])-self.total_mass)>2.e-5:
            raise ValueError('Gravity profile mass budget is inconsistent')

    def _basis(self,q):
        xp=self.xp
        # Bound evaluation only, never overwrite the physical state or target.
        value=q.clamp(-self.span,self.span)/self.span if self.backend=='torch' else xp.clip(q,-self.span,self.span)/self.span
        terms=[value*0+1,value]
        for _ in range(2,self.degree+1):terms.append(2*value*terms[-1]-terms[-2])
        return xp.stack(terms,-1)

    def compute(self,q,gravity_direction,length,angle,jacobian):
        if q.ndim!=2 or q.shape[1]!=4 or gravity_direction.shape!=(len(q),3):
            raise ValueError('Expected four motor positions and three body gravity coordinates')
        if length.shape!=(len(q),2) or angle.shape!=length.shape or jacobian.shape!=(len(q),2,2,2):
            raise ValueError('Expected the measured two-leg five-bar state')
        xp=self.xp
        moment_derivatives=[];moments=[]
        for side in (0,1):
            basis=self._basis(q[:,2*side:2*side+2])
            product=(basis[:,0,:,None]*basis[:,1,None,:]).reshape(len(q),-1)
            value=product@self.coefficients[side]
            moment_derivatives.append(value[:,:6].reshape(len(q),2,3))
            moments.append(value[:,6:])
        moment=xp.stack(moment_derivatives,1)
        jl,jtheta=jacobian[:,:,0,:],jacobian[:,:,1,:]
        dx=-xp.sin(angle)[:,:,None]*jl-length[:,:,None]*xp.cos(angle)[:,:,None]*jtheta
        dz=-xp.cos(angle)[:,:,None]*jl+length[:,:,None]*xp.sin(angle)[:,:,None]*jtheta
        wheel_projection=gravity_direction[:,0,None,None]*dx+gravity_direction[:,2,None,None]*dz
        # Balance the complete model's lateral gravity moment about the two
        # wheel supports. Distributed link COMs affect the load split too.
        mass_moment=moments[0]+moments[1]+self.body_moment[None,:]
        wheel_z=self.model['hip_z']-length*xp.cos(angle)
        arms=self.wheel_y[None,:]*gravity_direction[:,2,None]-wheel_z*gravity_direction[:,1,None]
        load_moment=mass_moment[:,1]*gravity_direction[:,2]-mass_moment[:,2]*gravity_direction[:,1]
        denominator=arms[:,0]-arms[:,1]
        safe=xp.where(xp.abs(denominator)>.05,denominator,denominator*0+1)
        left=(load_moment-self.total_mass*arms[:,1])/safe
        left=xp.where(xp.abs(denominator)>.05,left,left*0+self.total_mass/2)
        left=left.clamp(.05*self.total_mass,.95*self.total_mass) if self.backend=='torch' else xp.clip(left,.05*self.total_mass,.95*self.total_mass)
        support_mass=xp.stack([left,self.total_mass-left],-1)
        support=support_mass[:,:,None]*wheel_projection
        moving=(moment*gravity_direction[:,None,None,:]).sum(-1)
        return (self.model['gravity_m_s2']*(support-moving)).reshape(len(q),4)
