"""Fudan plane observation interface, including the MCU-to-policy channel order."""
import torch
from torch import nn


def proprioception(gyro, gravity, command, leg_delta, motor_velocity, previous_request):
    scales = command.new_tensor((2., .25, 5.))
    return torch.cat((gyro * .25, gravity, command * scales, leg_delta, motor_velocity * .05,
                      previous_request.clamp(-100., 100.)), dim=-1)


def shift_history(history: torch.Tensor, current: torch.Tensor, reset_frame: torch.Tensor,
                  reset: torch.Tensor) -> torch.Tensor:
    older = torch.where(reset.reshape(-1, 1, 1), reset_frame.unsqueeze(1), history[:, 1:])
    return torch.cat((older, current.unsqueeze(1)), dim=1)


class FudanInferenceStep(nn.Module):
    """25 scaled proprioceptive fields, oldest-first history, body velocity in m/s."""
    def __init__(self, actor, encoder):
        super().__init__()
        self.actor = actor
        self.encoder = encoder

    def forward(self, frame: torch.Tensor, history: torch.Tensor, reset: torch.Tensor):
        history = shift_history(history, frame, frame, reset)
        latent = self.encoder(history.flatten(1))
        action = self.actor(torch.cat((frame.clamp(-100., 100.), latent), dim=1))
        return action, latent * .5, history


def from_mcu_fields(gyro, gravity, command, leg_delta, leg_speeds, wheel_speeds, previous_request):
    """Inputs are physical sensor values and the last accepted policy request, before PD limiting."""
    speeds = torch.cat((leg_speeds[:, :2], wheel_speeds[:, :1], leg_speeds[:, 2:], wheel_speeds[:, 1:]), dim=1)
    return proprioception(gyro, gravity, command, leg_delta, speeds, previous_request)
