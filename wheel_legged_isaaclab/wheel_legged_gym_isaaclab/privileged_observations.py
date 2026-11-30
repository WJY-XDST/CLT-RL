"""训练专用的 141 维 critic 观测；部署仍使用原来的 27 维 actor 输入。"""
from __future__ import annotations

import torch

PRIVILEGED_DIM = 141
PRIVILEGED_LAYOUT = (
    ('body_linear_velocity', 3), ('proprioception_without_duplicate_vxy', 25),
    ('previous_action', 6), ('previous_previous_action', 6),
    ('motor_acceleration', 6), ('ground_relative_heights', 77),
    ('motor_torque', 6), ('body_mass_deviation', 1), ('body_com_offset', 3),
    ('default_motor_position_offset', 6), ('friction', 1), ('restitution', 1),
)


def build_privileged_observation(actor_observation, *, body_velocity, previous_actions,
                                 motor_acceleration, height, motor_torque,
                                 body_mass_deviation, body_com_offset,
                                 default_motor_position_offset, friction, restitution,
                                 linear_velocity_scale=2., height_scale=5.):
    """参照复旦的 critic 信息组成；仅使用仿真真值和物理参数读回。

    actor 已有的 vx/vy 在前面的三维真值速度中提供，这里去掉重复的两列。
    当前任务只有平地，77 个采样点的地面高度都是零，因而它们的相对高度相同。
    高度中心化、加速度和力矩倍率与复旦平地版一致。
    """
    if actor_observation.ndim != 2 or actor_observation.shape[1] != 27:
        raise ValueError('Expected the unchanged 27-D actor observation')
    proprioception = torch.cat((actor_observation[:, :17], actor_observation[:, 19:]), dim=1)
    ground_relative_heights = (height[:, None] - .5).clamp(-1., 1.).expand(-1, 77) * height_scale
    result = torch.cat((
        body_velocity * linear_velocity_scale, proprioception,
        previous_actions[:, :, 0], previous_actions[:, :, 1],
        motor_acceleration * .0025, ground_relative_heights, motor_torque * .05,
        body_mass_deviation[:, None], body_com_offset, default_motor_position_offset,
        friction[:, None], restitution[:, None],
    ), dim=1)
    if result.shape[1] != PRIVILEGED_DIM:
        raise ValueError('Privileged observation layout changed')
    return torch.nan_to_num(result, nan=0., posinf=0., neginf=0.)
