"""Estimate heading-frame velocity from five 100 Hz policy observations."""

import numpy as np

from .numpy_policy import HISTORY_WEIGHTS, sha256
from .schema import OBS_DIM


class HistoryVelocityEstimator:
    def __init__(self, weights_path, policy):
        self.vx_scale = policy.cfg["obs_scales"]["lin_vel"]
        self.vx_limit = policy.cfg["obs_clip"]["lin_vel"]
        self.period_ms = round(1000 * policy.metadata["policy_period_s"])
        if self.period_ms != 10:
            raise ValueError("The five-frame velocity estimator is trained at 100 Hz")
        spec = policy.metadata.get("history_velocity")
        self.dimensions = spec["dimensions"] if spec is not None else 1
        self.zero_pad = spec is not None
        if spec is not None:
            if (spec["frames"] != 5 or spec["reset"] != "zero_pad" or
                    (self.dimensions, spec["reference"]) not in ((1, "base_link_com"), (2, "base_link_origin"))):
                raise ValueError("Unsupported history estimator contract")
            weights_path = policy.folder / HISTORY_WEIGHTS if weights_path is None else weights_path
            if sha256(weights_path) != spec["weights_sha256"]:
                raise ValueError("Velocity estimator and Actor contracts differ")
        with np.load(weights_path, allow_pickle=False) as saved:
            if spec is None and saved["actor_contract"].item() != policy.metadata["contract_sha256"]:
                raise ValueError("Velocity estimator and Actor contracts differ")
            layers = []
            widths = (125, 128, 64, self.dimensions)
            for index, (inputs, outputs) in enumerate(zip(widths, widths[1:])):
                weight, bias = saved[f"w{index}"], saved[f"b{index}"]
                if (weight.shape != (outputs, inputs) or bias.shape != (outputs,)
                        or weight.dtype != np.float32 or bias.dtype != np.float32
                        or not np.isfinite(weight).all() or not np.isfinite(bias).all()):
                    raise ValueError("Invalid velocity-estimator weights")
                layers.append((weight, bias))
        self.layers = layers
        self.reset()

    def reset(self):
        self.history = None
        self.last_tick_ms = None

    def __call__(self, observation, tick_ms):
        row = np.asarray(observation, dtype=np.float32)
        if row.shape != (OBS_DIM,) or not np.isfinite(row).all():
            raise ValueError("Velocity estimator expects a finite Actor observation")
        # Train and infer on the same already-scaled features. Both MCU velocity
        # slots are excluded so the estimate cannot learn to copy their values.
        features = np.concatenate((row[:17], row[19:]))
        if self.last_tick_ms is not None:
            elapsed_ms = (tick_ms - self.last_tick_ms) & 0xffffffff
            if not 0 < elapsed_ms < 2 * self.period_ms:
                self.reset()
        if self.history is None:
            if self.zero_pad:
                self.history = np.zeros((5, 25), dtype=np.float32)
                self.history[-1] = features
            else:
                self.history = np.tile(features, (5, 1))
        else:
            self.history[:-1] = self.history[1:]
            self.history[-1] = features
        self.last_tick_ms = tick_ms
        latent = self.history.reshape(-1)
        for index, (weight, bias) in enumerate(self.layers):
            latent = weight @ latent + bias
            if index < len(self.layers) - 1:
                negative = latent < 0
                latent[negative] = np.expm1(latent[negative])
        if not np.isfinite(latent).all():
            raise ValueError("Velocity estimate is not finite")
        filtered = list(observation)
        filtered[17:17+self.dimensions] = (
            np.clip(latent, -self.vx_limit, self.vx_limit) * self.vx_scale
        ).tolist()
        if self.zero_pad and self.dimensions == 1:
            filtered[18] = 0.
        return filtered
