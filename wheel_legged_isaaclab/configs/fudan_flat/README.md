# Fudan EGA 平地训练

本配置用于 15.85 kg 闭链轮腿车。平地策略以 25 维本体观测和三轴速度估计为输入，历史长度为 5 帧。

使用 Isaac Lab 2.3.1 和 Isaac Sim 5.1。将 Isaac Lab 安装在仓库的 `IsaacLab/`，并单独取得复旦的 [fudan_rl_wheel_leg](https://github.com/yly-true/fudan_rl_wheel_leg) 源码。本次训练使用其 `8204e853dfd2ed06d85a322e1a998c3d20a3be2c` 版本的 PPO 和估计器。下方的 `FUDAN_REFERENCE` 填这份复旦仓库的本地路径。

## 当前 DR0 训练

从仓库根目录执行。初始 500 轮的命令范围为前进 ±0.5 m/s、偏航 ±0.3 rad/s、高度 0.27–0.32 m，种子为 1。训练每 100 轮保存检查点。正常运动时，机身连续 0.15 秒低于 0.20 m 就重置。多姿态起立阶段允许机身从低位起步。

```bash
FUDAN_REFERENCE=/path/to/fudan_rl_wheel_leg
FUDAN_TRAINER=wheel_legged_isaaclab/scripts/rsl_rl/train_fudan_flat.py
FUDAN_RUN=IsaacLab/logs/rsl_rl/mine_wheel_legged_fudan_flat_vxyz/dr0_small500
./IsaacLab/isaaclab.sh -p "$FUDAN_TRAINER" --reference "$FUDAN_REFERENCE" \
    --headless --device cuda:0 --num-envs 8192 --seed 1 --no-domain-randomization --min-root-height 0.20 \
    --small-command-updates 500 --iterations 500 --output "$FUDAN_RUN"
```

第 300 轮站稳回放从零速直立起步，测试 0.27、0.30、0.32 m 三个高度。

```bash
./IsaacLab/isaaclab.sh -p "$FUDAN_TRAINER" --reference "$FUDAN_REFERENCE" \
    --headless --device cuda:0 --num-envs 18 --seed 1 --no-domain-randomization \
    --small-command-updates 500 --resume "$FUDAN_RUN/updates_000300.pt" \
    --upright-review --output "$FUDAN_RUN/upright_000300"
```

后续阶段每次使用 `--resume` 和新的输出目录。500→1000 轮使用本目录的 `recovery_reset_profile.json` 作为 `--recovery-profile`。1000→2000 轮在全命令范围训练。2000→2500 轮通过 `--full-transport-delay` 加入观测和动作延迟。各段的 `--iterations` 填累计轮次。
