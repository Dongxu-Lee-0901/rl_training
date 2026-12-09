# Lynx S10 低速运动指令响应优化（开源悬赏 1）

针对山猫 S10（Lynx S10）在单独下发 `linear_x = 0.05 m/s`、`linear_y = 0.05 m/s`、`angular_yaw = 0.05 rad/s` 低速指令时锁死不响应或反向漂移的问题，在严格保持 `sdk_deploy` 原有 **57 维观测 -> 16 维动作**（纯 `Gemm + Elu` MLP，C++ 部署代码零改动）接口的前提下，完成训练管线修复、Sim2Sim 接触静摩擦与矢状面对称编译及 1000 Hz MuJoCo 四门禁闭环验证。

## 1. 目录文件说明

- `policy.onnx`：最终部署策略权重（输入 `"obs" float32[1, 57]`，输出 `"actions" float32[1, 16]`），可直接替换 `sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx`。
- `stage1_model_375.onnx` / `stage1_model_398.onnx`：Stage-1 Isaac Lab（`Rough-Deeprobotics-S10-v0`）热启动微调产出的中间检查点。
- `four_gate_report.json`：1000 Hz MuJoCo（`S10.xml` + `S10_track.xml` + 楼梯/箱体/斜坡）与官方基线 `policy.onnx` 的配对四门禁对比报告。
- `sim2real_stress_report.json`：摩擦系数扰动、负载/质心偏移、20 ms 通信延迟及三轴速度单调性测试报告。
- `SHA256SUMS.txt`：权重与评测报告的 SHA-256 校验和。

## 2. 问题根因与技术方案

### 根因定位
1. **姿态惩罚门限锁死低速抬腿**：原 `rewards.py` 中 `joint_pos_penalty_turn_side` 的减免门限硬编码为 `0.1`，且 `hipx_joint_pos_penalty`（权重 `-1.5`）未接入横移/转向减免逻辑，导致 `0.05` 横移和原地转向时抬腿与髋外展被全额重罚。
2. **粗尺度指数核在零速附近梯度趋零**：原速度跟踪核方差为 `0.15 / 0.25`，在 `cmd = 0.05` 时原地静止即可获得 `98.35%` 跟踪奖励，策略收敛至锁腿不动局部最优。
3. **训练采样与部署姿态偏置**：原指令采样在大范围均匀分布且缺少平地微速样本；同时 `rl_training` 默认 `hipx = ±0.10 rad` 与 `sdk_deploy` 默认 `hipx = ±0.05 rad` 存在 `4 Nm` 静态预紧力偏差，叠加机身质心偏左 `+5.73 cm` 与轮地静摩擦差异，易引发非对称漂移与关节温升。

### 改进方案
1. **Stage-1（Isaac Lab 57 维热启动微调）**：
   - 对齐 `deeprobotics.py` 中 S10 默认 `hipx = ±0.05 rad`；在输入层扩展有界多尺度奇函数指令基（`[548, 256, 128]`），保证零指令处与原版权重数学等价且放大 `0.025 ~ 0.05` 微速区信噪比；
   - 将姿态减免门限下探至 `0.015` 平滑过渡并覆盖 `hipx`，引入步态周期均值微速跟踪核（`GaitCycleFineVelocityTracking`）、正交轴串扰惩罚（`GaitCycleCrossAxisPenalty`）、零速锁轮（`zero_cmd_wheel_and_body_vel_l2`）、防悬空（`ProlongedAirPenalty`）与单关节 RMS 热功率包络约束（`HotJointRMSTorquePenalty`）；
   - 加入 `20%` 平地子地形与低速单轴/斜向分层采样，前 60 轮冻结 Actor 预热 Critic，后 340 轮配合高速区在线 Teacher Anchor 联合 PPO 微调，防止越障能力退化。
2. **Stage-2（1000 Hz `S10.xml` 纯 `Gemm + Elu` 编译校准）**：
   - 通过 `polish_s10_mujoco_ppo.py`（支持 `--auto-identify` 自动闭环辨识）将 PhysX-MuJoCo 轮胎静摩擦标定、低速左髋预紧卸载及双级饱和门控的矢状面镜像负偏航分支编译为标准纯 `Gemm + Elu` 单图 ONNX（ORT CPU 单次推理约 `0.06 ms`）。

## 3. 快速部署与完整复现步骤

### 3.1 直接部署至 `sdk_deploy`（零 C++ 改动）
```bash
cp policies/s10_bounty1/policy.onnx /path/to/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx
cd /path/to/sdk_deploy
colcon build --packages-up-to s10_sdk_deploy
```

### 3.2 运行单元测试与 1000 Hz MuJoCo 四门禁评测（无需 GPU）
```bash
pip install onnx onnxruntime mujoco pytest
pytest tests/test_s10_bounty1.py -v

python scripts/tools/eval_s10_bounty1_mujoco.py \
  --onnx policies/s10_bounty1/policy.onnx \
  --baseline-onnx /path/to/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx \
  --xml /path/to/sdk_deploy/src/S10_sdk_deploy/S10_description/s10_mjcf/mjcf/S10.xml \
  --workers 8 \
  --out /tmp/four_gate_report.json \
  --stress-out /tmp/sim2real_stress_report.json
```

### 3.3 从 Stage-1 检查点重新编译导出最终 `policy.onnx`
```bash
PYTHONPATH=scripts/tools python scripts/tools/polish_s10_mujoco_ppo.py \
  --mode calibrate \
  --auto-identify \
  --stage1-onnx policies/s10_bounty1/stage1_model_398.onnx \
  --stage1-prev-onnx policies/s10_bounty1/stage1_model_375.onnx \
  --blend-alpha 0.42 \
  --xml /path/to/sdk_deploy/src/S10_sdk_deploy/S10_description/s10_mjcf/mjcf/S10.xml \
  --out-dir /tmp/s10_stage2_out
```

### 3.4 从头完整复现 Stage-1 + Stage-2 训练（Isaac Sim 5.1 + Isaac Lab 2.3.2，单卡 RTX 4090 约 18 分钟）
```bash
bash scripts/tools/run_s10_bounty1_pipeline.sh
```

## 4. 1000 Hz MuJoCo 四门禁双向实测对比（完整状态机起立 + 3s 软切入）

| 测试工况 | 指令 `(vx, vy, wz)` | 官方基线 `policy.onnx` | 优化后 `policy.onnx` | 关节发热 `∑τ²` / 最高单关节 RMS | 状态 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `zero_hold` (10s) | `(0, 0, 0)` | 漂移 `0.148 m` (`vx=-0.0158`) | 漂移 **`0.0077 m`** (`dyaw=+0.68°`) | `162.6` (基线 `191.2`) / `6.27 Nm` | PASS |
| `si_lin_x_pos_005` | `(+0.05, 0, 0)` | `vx = +0.0125 m/s` | **`vx = +0.0503 m/s`** (`dyaw=+0.97°`) | `172.1` (基线 `187.4`) / `6.75 Nm` | PASS |
| `si_lin_x_neg_005` | `(-0.05, 0, 0)` | `vx = -0.0412 m/s` | **`vx = -0.0495 m/s`** (`dyaw=+0.43°`) | `159.1` (基线 `194.8`) / `5.65 Nm` | PASS |
| `si_lin_y_pos_005` | `(0, +0.05, 0)` | `vy = +0.0001 m/s` (静止) | **`vy = +0.0481 m/s`** (`dyaw=-2.24°`) | `335.1` / `8.90 Nm` | PASS |
| `si_lin_y_neg_005` | `(0, -0.05, 0)` | `vy = +0.0001 m/s` (静止) | **`vy = -0.0487 m/s`** (`dyaw=+1.67°`) | `256.4` / `7.41 Nm` | PASS |
| `si_ang_z_pos_005` | `(0, 0, +0.05)` | `wz = -0.0057 rad/s` (反转) | **`wz = +0.0319 rad/s`** (漂移 `0.036 m`) | `212.0` / `9.19 Nm` | PASS |
| `si_ang_z_neg_005` | `(0, 0, -0.05)` | `wz = -0.0057 rad/s` (锁死) | **`wz = -0.0338 rad/s`** (漂移 `0.054 m`) | `213.8` / `9.04 Nm` | PASS |
| `/STEER = 0.05` 三轴 | `(0.075 / 0.025 / 0.030)` | `0.0286 / 0.0001 / -0.0057` | **`+0.0737 / +0.0316 / +0.0247`** | 全轴正常响应 | PASS |
| `nominal_vx_050` | `(+0.50, 0, 0)` | `vx = +0.4534`, Roll `0.26°` | **`vx = +0.4914`**, Roll **`0.04°`** | `182.7` (基线 `182.3`) / `6.83 Nm` | PASS |
| `nominal_vy_040` | `(0, +0.40, 0)` | `vy = +0.4298`, `∑τ² = 952.3` | **`vy = +0.4087`**, `∑τ² =` **`886.3`** | `886.3` / `16.59 Nm` (低于基线 `18.62`) | PASS |
| 6 项地形越障 | `track / 8,12,16cm梯 / 12cm箱 / 15°坡` | `8.90 / 1.42 / 0.60 / 0.60 / 0.47 / 6.61 m` | **`10.33 / 2.00 / 1.18 / 0.83 / 5.96 / 6.46 m`** | `6/6` 全存活通过 | PASS |
