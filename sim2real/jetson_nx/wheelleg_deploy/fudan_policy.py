"""Five 100 Hz EGA frames to three body velocities and six motor requests."""
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

FORMAT = 'fudan_flat_body_vxyz_v1'
WEIGHTS = 'fudan_actor_encoder.npz'
LAYERS = {
    3: {'encoder': (125, 128, 64, 3), 'actor': (28, 128, 64, 32, 6)},
    9: {'encoder': (125, 128, 64, 9), 'actor': (34, 128, 64, 32, 6)},
}


def digest(weights):
    return hashlib.sha256(FORMAT.encode() + b'\0UTST10-156-100Hz\0' + weights).hexdigest()


def header(model_digest):
    values = ','.join(str(b) for b in bytes.fromhex(model_digest))
    return '#pragma once\n#define CLT_FUDAN_MODEL_DIGEST {' + values + '}\n'


class FudanPolicy:
    def __init__(self, folder, *, parking_config=None):
        self.folder = Path(folder)
        self.metadata = json.loads((self.folder/'manifest.json').read_text())
        self.height_command_map = None
        height_map = self.metadata.get('height_command_map_m')
        if height_map is not None:
            ranges = np.asarray([height_map['mcu'], height_map['policy']], dtype=np.float64)
            if (ranges.shape != (2, 2) or not np.isfinite(ranges).all()
                    or not (ranges[:, 0] < ranges[:, 1]).all()):
                raise ValueError('Expected increasing MCU and policy height command ranges')
            # Fudan observation field 8 stores the height command scaled by 5.
            self.height_command_map = ranges * 5.
        path = self.folder / WEIGHTS
        if self.metadata['format'] != FORMAT or self.metadata['contract_sha256'] != digest(path.read_bytes()):
            raise ValueError('Fudan Actor/encoder digest mismatch')
        self.vx_window = np.zeros(50, np.float32) if self.metadata.get('parking_vx_memory') else None
        self.layers = {}
        with np.load(path, allow_pickle=False) as data:
            dimensions_by_group = LAYERS.get(data['encoder.4.bias'].size)
            if dimensions_by_group is None:
                raise ValueError('Unsupported Fudan encoder output width')
            if self.vx_window is not None:
                if dimensions_by_group is not LAYERS[9]:
                    raise ValueError('Parking memory requires nine estimates')
                dimensions_by_group = dict(dimensions_by_group, actor=(35,128,64,32,6))
            for group, dimensions in dimensions_by_group.items():
                self.layers[group] = []
                for i, (ni, no) in enumerate(zip(dimensions, dimensions[1:])):
                    weight, bias = [data[f'{group}.{2*i}.{key}'] for key in ('weight','bias')]
                    if (weight.shape != (no,ni) or bias.shape != (no,) or weight.dtype != np.float32
                            or bias.dtype != np.float32 or not np.isfinite(weight).all() or not np.isfinite(bias).all()):
                        raise ValueError('Invalid Fudan weight tensor')
                    self.layers[group].append((weight,bias))
        self.history = np.zeros((5,25), dtype=np.float32)
        self.last_tick = None
        self.vx_tick = None
        if self.vx_window is not None:
            self.vx_window.fill(0.)
        self.velocity_m_s = np.zeros(3, dtype=np.float32)
        self.parking = None
        if parking_config is None:
            parking_config = self.metadata.get('parking_drift_correction')
        if parking_config is not None:
            from .fudan_parking import ParkingDriftCorrection
            self.parking = ParkingDriftCorrection(parking_config)
            self.metadata['parking_drift_correction'] = parking_config

    def reset(self):
        self.history.fill(0.)
        self.last_tick = None
        self.vx_tick = None
        if self.vx_window is not None:
            self.vx_window.fill(0.)
        if self.parking is not None:
            self.parking.reset()

    def _network(self, group, x):
        layers = self.layers[group]
        for i, (w,b) in enumerate(layers):
            x = w @ x + b
            if i+1 < len(layers):
                negative = x < 0
                x[negative] = np.expm1(x[negative])
        return x

    def observe(self, observation, tick):
        frame = np.asarray(observation, dtype=np.float32)
        if frame.shape != (25,) or not np.isfinite(frame).all():
            raise ValueError('Invalid Fudan proprioceptive frame')
        if self.height_command_map is not None:
            source, target = self.height_command_map
            frame = frame.copy()
            frame[8] = np.interp(frame[8], source, target)
        if self.last_tick is None or ((tick-self.last_tick)&0xffffffff) >= 20:
            self.history[:] = frame
            self.vx_tick = None
            if self.vx_window is not None:
                self.vx_window.fill(0.)
            if self.parking is not None:
                self.parking.reset()
        else:
            self.history[:-1] = self.history[1:]
            self.history[-1] = frame
        if self.parking is not None:
            self.parking.observe(frame)
        self.last_tick = tick

    def predict(self):
        frame = self.history[-1]
        latent = self._network('encoder', self.history.ravel())
        self.velocity_m_s = latent[:3] * .5
        if self.vx_window is not None and (self.vx_tick is None or self.vx_tick != self.last_tick):
            # Before trim, cache the mean of the preceding 50 estimates, in encoder units.
            self.vx_feature = self.vx_window.mean(keepdims=True)
            self.vx_window[:-1] = self.vx_window[1:]
            self.vx_window[-1] = latent[0]
            self.vx_tick = self.last_tick
        if self.parking is not None:
            self.parking.update(frame, self.velocity_m_s[0], self.last_tick)
            if self.parking.active:
                corrected = self.history.copy()
                forward_trim, yaw_trim = self.parking.applied_offset * self.parking.command_scale
                neutral_yaw = np.abs(corrected[:, 7]) < 1.e-6
                neutral_speed = np.abs(corrected[:, 6]) < 1.e-6
                corrected[neutral_yaw & neutral_speed, 6] += forward_trim
                corrected[neutral_yaw, 7] += yaw_trim
                frame = corrected[-1]
                latent = self._network('encoder', corrected.ravel())
        fields = [frame.clip(-100.,100.)]
        if self.vx_window is not None:
            fields.append(self.vx_feature)
        return self._network('actor', np.concatenate([*fields, latent])).tolist()

    def inference(self, observation, tick):
        self.observe(observation, tick)
        return self.predict()


def prepare(checkpoint, output):
    import torch
    checkpoint, output = Path(checkpoint), Path(output)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if state.get('format') != FORMAT:
        raise ValueError('Expected a Fudan three-axis training checkpoint')
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        folder = Path(temporary)/'bundle'
        folder.mkdir()
        arrays = {k: v.detach().numpy() for k,v in state['model_state_dict'].items()
                  if k.split('.')[0] in ('encoder', 'actor')}
        np.savez(folder/WEIGHTS, **arrays)
        signature = digest((folder/WEIGHTS).read_bytes())
        manifest = dict(format=FORMAT, contract_sha256=signature, completed_updates=state['completed_updates'],
                        policy_period_s=.01, hardware_approved=False)
        if state.get('parking_vx_memory'):
            manifest['parking_vx_memory'] = True
        (folder/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        (folder/'fudan_vxyz_model.h').write_text(header(signature))
        FudanPolicy(folder)
        folder.rename(output)
    return manifest
