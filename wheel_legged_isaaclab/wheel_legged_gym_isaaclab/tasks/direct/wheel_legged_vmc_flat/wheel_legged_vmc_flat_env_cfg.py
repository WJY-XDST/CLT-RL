# Copyright (c) 2026, Wheel-Legged-Gym Isaac Lab Migration
# SPDX-License-Identifier: BSD-3-Clause

"""用户新车的唯一平地环境配置；直接从此文件阅读和修改训练参数。"""

from __future__ import annotations

from isaaclab.actuators import ImplicitActuatorCfg
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg, ViewerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from wheel_legged_gym_isaaclab.robot_model import ASSETS, MANIFEST, MODEL, MAPPED_FIVE_BAR
from wheel_legged_gym_isaaclab.joint_reset import (
    DEFAULT_JOINT_OFFSETS, NOMINAL_JOINT_RESET, closed_chain_reset_pose,
)
from wheel_legged_gym_isaaclab.mcu_hardware import (
    HARDWARE_PROFILE, LEG_EFFORT_LIMIT, WHEEL_EFFORT_LIMIT, WHEEL_RADIUS,
    GRAVITY_FORCE_LIMIT, GRAVITY_ANGLE_BIAS,
)

_DIRECT_NOMINAL_RESET = closed_chain_reset_pose(DEFAULT_JOINT_OFFSETS, MAPPED_FIVE_BAR)


@configclass
class ObsScalesCfg:
    """Observation scales (mirrors `normalization.obs_scales` in the original project)."""

    lin_vel = 2.0
    ang_vel = 0.25
    dof_pos = 1.0
    dof_vel = 0.05
    height_measurements = 5.0
    l0 = 5.0
    l0_dot = 0.25


@configclass
class ObsClipCfg:
    """Physical bounds applied before observation scaling.

    These limits are deliberately wider than the normal operating envelope.
    They are numerical guards, not task constraints.
    """

    lin_vel = 5.0  # [m/s]
    ang_vel = 20.0  # [rad/s]
    projected_gravity = 1.0
    theta = 3.1415926536  # [rad]
    theta_dot = 50.0  # [rad/s]
    leg_length = 0.5  # [m]
    leg_length_dot = 5.0  # [m/s]
    wheel_vel = 100.0  # [rad/s]
    action = 1.0


@configclass
class CommandsCfg:
    """Command configuration (mirrors `commands` in the original project)."""

    resampling_time = 5.0  # [s]
    linear_acceleration_limit = 0.8  # [m/s^2], ramps abrupt speed changes
    # 训练转向指令默认不用航向保持；固定航向回放可开启。
    heading_command = False
    heading_kp = 1.5  # [1/s], heading error -> target yaw rate
    heading_rate_limit = 0.5  # [rad/s], maximum corrective yaw rate
    # 后续训练直接使用最大命令范围；固定静止／纯偏航组继续保留。
    # 历史模型回放从其 params 恢复范围，不使用这里的新训练默认值。
    ranges_lin_vel_x = (0.1, 2.0)  # [m/s], forward training commands
    ranges_reverse_lin_vel_x = (-2.0, -0.1)  # [m/s], reverse training commands
    speed_boundary_fraction = 0.3  # main-range samples explicitly at +/- maximum speed
    height_boundary_fraction = 0.4  # half at each height endpoint; remaining samples uniform
    # 显式启用后，固定速度（包括纯静止）分支也按上面的比例抽取高度端点。
    # 默认关闭，历史检查点仍沿用原来的均匀高度抽样及随机数顺序。
    fixed_speed_height_boundary_sampling: bool = False
    # Bridge the gap between standing and the positive/negative main ranges.
    ranges_transition_lin_vel_x = (-0.1, 0.1)  # [m/s]
    ranges_ang_vel_yaw = (-1.0, 1.0)  # [rad/s]
    yaw_min_abs_rate = 0.05  # [rad/s], before curriculum scaling
    yaw_boundary_fraction = 0.2
    yaw_start_steps = 0
    yaw_ramp_steps = 1
    grouped_training = True
    # 取消整组纯站立预训练，保留 15% 静止变高、10% 纯偏航、75% 混合组。
    fixed_standing_groups = True
    # 纯偏航组固定中间高度；混合组另外保留少量停车命令。
    fixed_spin_env_fraction: float = 0.10
    fixed_spin_height: float | None = 0.30
    mixed_stop_fraction: float = 0.10
    # 从混合组划出少量环境练习高位连续换向；默认0兼容历史抽样。
    high_turn_reversal_fraction: float = 0.0
    high_turn_reversal_hold_phases: int = 4
    grouped_low_speed_fraction = 1.0 / 3.0  # within each moving group, remaining samples cover main range
    # CAD 安全包络约 0.22535～0.37535 m，已含腿长限位余量。
    # 全范围仍在两端保留余量；这是机体高度，不是虚拟腿长。
    ranges_height: tuple[float, float] = (0.24, 0.36)
    # 显式解耦：完整高度可从首轮开启，不必跳过站立/速度/转向课程。
    full_height_range_from_start = True
    # 完整运动范围从首轮开启；新任务用 curriculum_step_offset=1 跳过第零控制步。
    # 仅缩放线速度/转向命令，不缩放高度，不改变固定命令回放。
    training_motion_scale: float = 1.0
    height_expansion_from: tuple[float, float] | None = None
    height_expansion_start_steps = 0
    height_expansion_ramp_steps = 48000
    standing_only_steps = 0
    motion_ramp_steps = 1
    # Explicit zero-speed population retained after motion is introduced.
    standing_env_fraction = 0.15
    # 前进与后退同时引入；后退幅度按自己的课程时钟增长。
    reverse_ramp_start_steps = 0
    reverse_ramp_steps = 1


@configclass
class RewardsCfg:
    """复旦平地奖励的系数；全部计算都在 env._get_rewards。"""

    # 唯一实现的配对配置标识，不用于切换另一套奖励。
    profile = 'fudan_flat_simple_v1'
    tracking_lin_vel = 1.0
    tracking_ang_vel = 1.0
    tracking_lin_vel_enhance = 1.0
    tracking_ang_vel_enhance = 1.0
    base_height = 1.0
    # 左右实际腿摆角差的平方惩罚（rad²）；负权重的绝对值越大，对称性惩罚越强。
    nominal_state = -5.0
    lin_vel_z = -1.0
    ang_vel_xy = -0.20
    orientation = -100.0
    dof_vel = -5e-5
    dof_acc = -2.5e-7
    torques = -0.0001
    action_rate = -0.01
    action_smooth = -0.01
    collision = -1.0
    dof_pos_limits = -1.0

    # 各项先乘权重和控制周期，再裁剪到 ±clip_single_reward*dt。
    clip_single_reward = 1.0
    # 历史配置默认保留逐项裁剪；修正试验显式关闭姿态这一项的裁剪。
    # orientation=-100 时原裁剪约在5.74°就封顶，无法继续区分更大的倾斜。
    # 关闭后仍用原重力投影平方和，扣分随倾角增加；其余各项裁剪不变。
    clip_orientation_reward = True
    # 小摆角差沿用原奖励，只在显式试验中解除大幅左右摆角分离的惩罚封顶。
    clip_nominal_state_reward = True
    soft_dof_pos_limit = 0.97

    # 跟踪核宽度；enhance 使用对应宽度的 10 倍。
    tracking_sigma = 0.25
    # 偏航角速度核 exp(-error²/sigma)，单位(rad/s)²；这不是固定容差。
    # 误差0.15rad/s时，主核由旧0.25下的0.914降为0.105；enhance仍使用10倍宽度。
    tracking_sigma_ang = 0.01
    # [m²]，实际高度奖励 exp(-(h-h_cmd)²/base_height_sigma)。
    # B 组已开始响应高度后，从 0.004 收窄至 0.002：30 mm 偏差的高度得分
    # 从约 80% 降至 64%，40 mm 从 67% 降至 45%；打开下方开关时也收紧运动得分。
    # 这不是高度容差；不约束目标腿长，最终仍须检查实际高度、震荡和跟踪时间。
    base_height_sigma = 0.002
    # 可选小误差扣分，直接并入高度项：-c*(1-exp(-e_h²/sigma_fine))。
    # 保留上面的宽核引导大误差，不用极窄的核替换整个高度奖励。
    # 默认0兼容历史模型；新试验显式设为0.3，10mm尺度下继续区分毫米级偏差。
    base_height_precision_penalty = 0.0
    base_height_precision_sigma = 0.0001  # m²，(10mm)²
    # 实际速度在零速命令下的精细扣分，合并到原track_lin_vel_enhance负项。
    # 纯偏航也要求原地转；不惩罚平衡所需的轮目标，不对策略输出硬置零。
    standing_speed_precision_penalty = 0.0
    standing_speed_precision_sigma = 0.0025  # (m/s)²，(0.05m/s)²
    # 零偏航命令下，惩罚时间平均后的有符号角速度。默认0保留旧奖励。
    zero_yaw_bias_penalty = 0.0
    # 偏航命令稳定后，惩罚实际角速度与命令之间持续存在的偏差。
    steady_yaw_bias_penalty = 0.0
    # 只在速度、高度及零偏航命令均稳定时施加稳态偏航代价。
    steady_yaw_bias_straight_only = False
    # 单项对照开关：高度偏离时降低速度／偏航正奖励，避免运动得分独立于高度。
    # 默认关闭，保留历史模型的奖励语义；试验请求显式打开，不改变原高度奖励。
    motion_height_gate = False
    # 0 沿用历史模型的高度核；新试验可单独收紧运动得分的高度条件，
    # 不收窄 base_height 的大误差引导，也不提高会被逐项裁剪截平的权重。
    motion_height_gate_sigma = 0.0  # m²；浮点哨兵兼容现有 Hydra 覆盖类型检查。
    # floor + (1-floor)*exp(-高度误差²/gate_sigma)。
    # 最低仍保留 20% 运动正奖励；姿态、动作等负项不随之减小。
    motion_height_gate_floor = 0.20
    base_height_target: float = 0.30

    # 可选实际高度 Huber 扣分，直接并入 base_height；开启后该项不再逐项裁剪。
    # u=abs(h-h_cmd)/scale；扣分为 coef*(0.5*u² if u<=1 else u-0.5)。
    # 默认0保证旧模型回放；系数和转折尺度由训练请求显式设置，不改变目标角或PD。
    base_height_large_error_coef = 0.0
    base_height_large_error_scale_m = 0.02

    # 每次真实失稳的事件扣分，不乘控制周期；正常超时不扣。
    # 默认0保留旧模型语义，新续训通过请求显式开启。
    termination = 0.0

    # 历史配对 env.yaml 的兼容字段；唯一奖励入口不读取以下参数。
    # 保留字段名以读取既有模型，不保留旧奖励计算或额外代价分支。
    tracking_lin_vel_precise = 0.0
    lin_vel_error_sq = 0.0
    lin_vel_error_lateral_multiplier = 1.0
    standing_velocity = 0.0
    base_height_error_sq = 0.0
    base_height_precision = 0.0
    base_height_precision_scale_m = 0.005
    joint_target_leg_length_error_sq = 0.0
    yaw_rate_error_sq = 0.0
    spin_center_velocity = 0.0
    standing_leg_angle = 0.0
    standing_wheel_tracking = 0.0
    leg_length_action_saturation = 0.0
    leg_length_action_difference = 0.0
    leg_length_target_underreach = 0.0
    joint_position_action_saturation = 0.0
    wheel_action_saturation = 0.0
    tracking_goal_violation = 0.0
    tracking_goal_penalty_clip = 40.0
    tracking_goal_component_violation = 0.0
    tracking_goal_component_penalty_clip = 200.0
    tracking_task_quality_gate_floor = 1.0
    nominal_state_penalty_clip = 3.0
    orientation_penalty_clip = 30.0
    base_height_penalty_clip = 30.0
    standing_leg_angle_penalty_clip = 3.0
    lin_vel_penalty_clip = 8.0
    yaw_rate_penalty_clip = 4.0
    standing_wheel_penalty_clip = 1.0
    action_rate_penalty_clip = 1.0
    action_smooth_penalty_clip = 3.0
    wheel_action_saturation_penalty_clip = 40.0
    action_smooth_wheel_multiplier = 5.0
    tracking_sigma_enhance = 0.025
    tracking_sigma_precise = 0.01
    # 只乘机体系重力gy的平方；默认1保留旧姿态代价，试验通过运行配置设为2。
    orientation_roll_multiplier = 1.0
    base_height_large_error_smoothing_m = 0.005
    base_height_relative_deadband = 0.0
    leg_length_action_soft_limit = 0.85
    joint_position_action_soft_limit = 0.85
    leg_length_target_height_offset: float = MODEL['hip_z'] - MODEL['wheel_radius']
    leg_length_target_cap: float = 0.32


@configclass
class WheelLeggedVMCFlatEnvCfg(DirectRLEnvCfg):
    """唯一环境配置：新车数据、执行器、观测、奖励、命令与物理设置。

    默认直接关节目标角加隐式 PD；explicit_vmc 模式保留在同一环境中。
    不继承旧车配置，不在 mine_env_cfg 或 reward profile 中二次覆写。
    """

    # -- env --
    episode_length_s = 20.0
    decimation = 2  # 物理 200 Hz、策略 100 Hz，与复旦平地版一致。
    action_space = 6
    observation_space = 27
    state_space = 141  # 特权 critic；actor 仍为 27 维，硬件通信不增加字段。
    leg_model: str = 'mine_five_bar'
    leg_joint_names: list[str] = MODEL['leg_joint_names']
    wheel_joint_names: list[str] = MODEL['wheel_joint_names']
    leg_body_names: list[str] = [s + n + '_link' for s in ('L', 'R') for n in ('B', 'S', 'L', 'L1', 'L2', 'L3')]
    penalised_body_pattern: str = '(base_link|[LR](B|S|L[123]?)_link)'
    five_bar_geometry: dict = MAPPED_FIVE_BAR
    leg_effort_limit: float = LEG_EFFORT_LIMIT
    wheel_effort_limit: float = WHEEL_EFFORT_LIMIT
    # Root linear [m/s] and angular [rad/s] velocity perturbations at reset.
    reset_velocity_initial = 0.05
    reset_velocity_final = 0.5
    # A nearly inverted body retains the original delayed failure condition.
    fail_to_terminal_time_s = 1.0
    # Base-link contact is unsafe even when the robot is not fully inverted.
    base_contact_terminal_time_s = 0.15  # [s]
    base_contact_force_threshold = 10.0  # [N]
    min_root_height: float = 0.22
    low_height_terminal_time_s = 0.15
    limit_block_collisions: bool = True
    # Sustained non-wheel leg-link contact is treated as a failure.
    leg_contact_terminal_time_s = 0.2
    leg_contact_force_threshold = 5.0  # [N]
    collision_force_threshold = 1.0  # [N]
    max_body_pitch = 0.5235987756  # [rad], 30 degrees
    body_pitch_terminal_time_s = 0.25
    # 不要求左右腿等长；只对持续过大的机身横滚角终止。
    max_body_roll = 0.3490658504  # [rad], 20 degrees
    body_roll_terminal_time_s = 0.2

    # Keep the interactive Isaac Sim viewport centered on env_0's robot.
    viewer = ViewerCfg(
        eye=(2.0, 2.0, 1.2), lookat=(0.0, 0.0, -0.08),
        origin_type="asset_root", env_index=0, asset_name="robot",
    )

    # -- virtual-coordinate controller --
    action_scale_theta = 0.2  # [rad] per action unit
    theta0_ref_min = -0.2  # [rad], hard VMC target bound
    theta0_ref_max = 0.2  # [rad], hard VMC target bound
    action_scale_l0: float = 0.09
    l0_offset: float = 0.27
    l0_ref_min: float = 0.18
    l0_ref_max: float = 0.36
    leg_length_height_offset: float = MODEL['hip_z'] - MODEL['wheel_radius']
    forward_support_speed_threshold = 0.6  # [m/s]
    forward_support_min_leg_length: float = 0.3
    forward_support_height_margin: float = leg_length_height_offset
    height_feedback_gain: float = 1.0
    height_feedback_max_adjustment: float = 0.03
    height_reference_blend: float = 0.75
    wheel_radius: float = WHEEL_RADIUS
    wheel_track_width: float = MODEL['wheel_track_width']
    # ±2 m/s 叠加 ±1 rad/s 偏航时，外侧轮需约36.83 rad/s；45保留目标余量。
    # 这是动作到轮速目标的尺度，电机力矩上限仍由原执行器配置约束。
    action_scale_vel: float = 45.0
    # Reference clamp is separate from scale and the motor's rated speed.
    # Historical checkpoints omitted this field and used a unit clamp.
    wheel_action_limit: float = 1.0
    # 新训练使用纯 PD。这里同时归零，防止切到 VMC 分支时重新叠加重力前馈。
    # 物理重力仍正常开启，整车质量仍为 14.2 kg。
    feedforward_force: float = 0.0
    hardware_profile: str | None = HARDWARE_PROFILE
    feedforward_mode = 'mcu_pitch_compensated'
    feedforward_angle_bias = GRAVITY_ANGLE_BIAS
    feedforward_force_limit = GRAVITY_FORCE_LIMIT
    kp_theta: float = 50.0
    kd_theta: float = 3.0
    kp_l0: float = 900.0
    kd_l0: float = 90.0
    wheel_damping: float = 0.2
    wheel_control_mode: str = 'implicit_velocity'
    leg_control_mode: str = 'implicit_joint_position'
    leg_joint_stiffness: float = 20.0
    leg_joint_damping: float = 1.0
    # Direct-joint mode: normalized columns 0/1/3/4 map to LB/LL/RB/RL.
    leg_joint_position_offset: tuple[float, float, float, float] = DEFAULT_JOINT_OFFSETS
    # Zero action and the actual reset pose agree, including passive loop joints.
    # Historical checkpoints explicitly retain cad_zero_v0 during replay.
    joint_reset_profile: str = NOMINAL_JOINT_RESET
    # 采用复旦的 0.5 rad 尺度，同时保留本车动作 ±1 和机械关节角限位。
    leg_joint_position_scale: tuple[float, float, float, float] = (0.5, 0.5, 0.5, 0.5)
    leg_joint_action_clip: float = 1.0  # Raw actor units, before applying the position scale.
    leg_joint_target_limit_margin = 0.01  # [rad] inside articulation hard stops
    # Direct motor-position mode: optional J^T [gravity force, 0] only.
    leg_joint_gravity_feedforward = False
    # 以下三个字段仅供旧模型恢复其配套控制约定；新训练不调用补偿模型。
    leg_joint_gravity_compensation = 'legacy_radial_v1'
    leg_joint_gravity_model_path = ''
    leg_joint_gravity_model_sha256 = ''

    # -- robot --
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            # 整车实测 12.34 kg；每侧整腿含轮 1.935 kg、不含机身上的髋电机。
            # 两轮各 0.665 kg；碳纤维腿部质量、质心和惯量按 CAD 体积估计。
            # 独立质量层保留闭链、几何与限位；各连杆参数尚非单独实测。
            # 两轮主惯量取右轮 CAD 值，并按左右坐标镜像；尚非实测惯量。
            # 旧权重回放使用其保存的配套资产。
            usd_path=str(ASSETS / MANIFEST.get("training_usd", MANIFEST["usd"].replace(
                'mine_closed_chain.usd', 'mine_closed_chain_training_protected_stops_v2.usd'))),
            activate_contact_sensors=True,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=128,
                solver_velocity_iteration_count=8,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0., 0., _DIRECT_NOMINAL_RESET['root_height_m']),
            joint_pos=dict(_DIRECT_NOMINAL_RESET['joint_positions']), joint_vel={".*": 0.},
        ),
        actuators={
            "legs": ImplicitActuatorCfg(
                joint_names_expr=MODEL["leg_joint_names"],
                stiffness=leg_joint_stiffness, damping=leg_joint_damping, effort_limit_sim=LEG_EFFORT_LIMIT,
            ),
            "wheels": ImplicitActuatorCfg(
                joint_names_expr=MODEL["wheel_joint_names"],
                stiffness=0., damping=wheel_damping, effort_limit_sim=WHEEL_EFFORT_LIMIT,
            ),
            "passive": ImplicitActuatorCfg(
                joint_names_expr=["[LR]L[123]_joint", "[LR]L3_[LR]S_closure"],
                stiffness=0., damping=0., effort_limit_sim=0.,
            ),
        },
    )

    # -- contact sensor (used for termination and collision penalty) --
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*",
        history_length=3,
        update_period=0.005,
        track_air_time=False,
    )

    # -- scene --
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=8192, env_spacing=4.0, replicate_physics=True, clone_in_fabric=False,
    )

    # -- simulation --
    enable_external_forces_every_iteration: bool = True
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 200,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=0.5,
            dynamic_friction=0.5,
            restitution=0.0,
        ),
    )

    # -- terrain (flat plane, matches `mesh_type = "plane"`) --
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=0.5,
            dynamic_friction=0.5,
            restitution=0.0,
        ),
        debug_vis=False,
    )

    # -- sub-configs --
    obs_scales: ObsScalesCfg = ObsScalesCfg()
    obs_clip: ObsClipCfg = ObsClipCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        # 只增大详细闭链碰撞的 GPU 缓冲容量，不改变接触力或物理参数。
        self.sim.physx.gpu_max_rigid_patch_count = 2**20
