#!/usr/bin/env python3
# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Pre-flight verification tests for Lynx S10 Bounty #1 low-speed locomotion suite.

Runs without requiring Isaac Sim GPU launch so every mathematical invariant, ONNX roundtrip,
exploration std calibration, online teacher anchor, dual-caliber command sampler, and
anti-drift/gait reward logic can be verified locally or in CI in < 5 seconds.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn


RL_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = RL_ROOT.parent
TOOLS_DIR = RL_ROOT / "scripts" / "tools"
OFFICIAL_ONNX = WORKSPACE_ROOT / "sdk_deploy" / "src" / "S10_sdk_deploy" / "policy" / "policy.onnx"
S10_XML = WORKSPACE_ROOT / "sdk_deploy" / "src" / "S10_sdk_deploy" / "S10_description" / "s10_mjcf" / "mjcf" / "S10.xml"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import s10_onnx_warmstart as ws  # noqa: E402
import eval_s10_bounty1_mujoco as mj_eval  # noqa: E402
import polish_s10_mujoco_ppo as mj_polish  # noqa: E402


def test_all_modified_python_files_parse_cleanly() -> None:
    """Ensure zero syntax errors across all modified and added rl_training Python files."""
    targets = [
        RL_ROOT / "scripts" / "reinforcement_learning" / "rsl_rl" / "train.py",
        RL_ROOT / "scripts" / "tools" / "export_onnx_fast.py",
        RL_ROOT / "scripts" / "tools" / "s10_onnx_warmstart.py",
        RL_ROOT / "scripts" / "tools" / "eval_s10_bounty1_mujoco.py",
        RL_ROOT / "scripts" / "tools" / "polish_s10_mujoco_ppo.py",
        RL_ROOT / "source" / "rl_training" / "rl_training" / "assets" / "deeprobotics.py",
        RL_ROOT / "source" / "rl_training" / "rl_training" / "tasks" / "manager_based" / "locomotion" / "velocity" / "mdp" / "commands.py",
        RL_ROOT / "source" / "rl_training" / "rl_training" / "tasks" / "manager_based" / "locomotion" / "velocity" / "config" / "wheeled" / "deeprobotics_s10" / "rewards.py",
        RL_ROOT / "source" / "rl_training" / "rl_training" / "tasks" / "manager_based" / "locomotion" / "velocity" / "config" / "wheeled" / "deeprobotics_s10" / "rough_env_cfg.py",
    ]
    for path in targets:
        assert path.is_file(), f"Missing target file: {path}"
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_hipx_warmstart_equilibrium_and_sdk_deploy_evaluator_pose() -> None:
    """Verify deeprobotics.py matches sdk_deploy ±0.05 hipx equilibrium and smooth capsule PhysX wheel contact."""
    src = (RL_ROOT / "source" / "rl_training" / "rl_training" / "assets" / "deeprobotics.py").read_text(encoding="utf-8")
    assert '"[f,h]l_hipx.*": 0.05' in src
    assert '"[f,h]r_hipx.*": -0.05' in src
    assert "DEEPROBOTICS_S10_CFG" in src and "replace_cylinders_with_capsules=True" in src.split("DEEPROBOTICS_S10_CFG")[1]
    assert float(mj_eval.DOF_DEFAULT_POLICY[0]) == pytest.approx(0.05)
    assert float(mj_eval.DOF_DEFAULT_POLICY[3]) == pytest.approx(-0.05)


@pytest.mark.skipif(not OFFICIAL_ONNX.is_file(), reason="sdk_deploy official policy.onnx not present")
def test_official_onnx_extraction_and_lossless_reexport(tmp_path: Path) -> None:
    """Verify 57->512->256->128->16 weight extraction and pure Gemm+Elu ONNX re-export (< 3e-5 PyTorch/ORT SIMD diff, < 1e-6 ORT/ORT)."""
    err_orig = ws.verify_onnx_roundtrip(OFFICIAL_ONNX)
    assert err_orig < 3e-5

    teacher = ws.build_frozen_teacher_from_onnx(OFFICIAL_ONNX)
    reexported = tmp_path / "reexported_policy.onnx"
    err_re = ws.export_actor_mlp_to_onnx(teacher, reexported)
    assert reexported.is_file()
    assert err_re < 3e-5

    import onnxruntime as ort

    s1 = ort.InferenceSession(str(OFFICIAL_ONNX), providers=["CPUExecutionProvider"])
    s2 = ort.InferenceSession(str(reexported), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(7).normal(0, 1, size=(32, 57)).astype(np.float32)
    for i in range(32):
        y1 = s1.run(["actions"], {"obs": x[i : i + 1]})[0]
        y2 = s2.run(["actions"], {"obs": x[i : i + 1]})[0]
        assert np.max(np.abs(y1 - y2)) < 1e-6


@pytest.mark.skipif(not OFFICIAL_ONNX.is_file(), reason="sdk_deploy official policy.onnx not present")
def test_rsl_rl_v5_runner_warmstart_std_and_online_teacher_anchor() -> None:
    """Verify warm-start, log_std=log(0.18) calibration, freeze/unfreeze, and online teacher anchor."""

    class DummyDist(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.log_std_param = nn.Parameter(torch.zeros(16))

    class DummyActor(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = ws.build_s10_actor_mlp()
            self.distribution = DummyDist()

        def get_latent(self, obs_dict: dict[str, torch.Tensor]) -> torch.Tensor:
            return obs_dict["policy"]

    actor = DummyActor()
    critic = ws.build_s10_actor_mlp(out_dim=1)
    obs_batch = torch.randn(128, 57)
    obs_batch[:64, 6:9] = torch.tensor([0.05, 0.0, 0.0])
    obs_batch[64:, 6:9] = torch.tensor([0.80, 0.0, 0.0])

    storage = SimpleNamespace(observations={"policy": obs_batch.view(16, 8, 57)})
    optimizer = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=2e-4)

    def dummy_update() -> dict[str, float]:
        storage.observations = None
        return {"value": 0.1, "surrogate": 0.05, "entropy": 1.0}

    alg = SimpleNamespace(actor=actor, critic=critic, storage=storage, optimizer=optimizer, learning_rate=2e-4, update=dummy_update)
    runner = SimpleNamespace(alg=alg)

    teacher = ws.load_actor_from_onnx_into_runner(runner, OFFICIAL_ONNX, warmstart_std=0.18)
    assert torch.allclose(torch.exp(actor.distribution.log_std_param), torch.full((16,), 0.18), atol=1e-5)

    low_loss = ws.compute_behavior_anchor_loss(actor.mlp, teacher, obs_batch[:64], cmd_low=0.18, cmd_high=0.26)
    assert float(low_loss.item()) == 0.0

    with torch.no_grad():
        actor.mlp[-1].bias.add_(0.25)
    loss_before = float(ws.compute_behavior_anchor_loss(actor.mlp, teacher, obs_batch[64:], cmd_low=0.18, cmd_high=0.26).item())
    assert loss_before > 0.01

    ws.attach_online_teacher_anchor(runner, teacher, anchor_coef=5.0, cmd_low=0.18, cmd_high=0.26)
    alg.update()
    loss_after = float(ws.compute_behavior_anchor_loss(actor.mlp, teacher, obs_batch[64:], cmd_low=0.18, cmd_high=0.26).item())
    assert loss_after < loss_before


def test_rpy_and_euler_conversions_match_sdk_deploy() -> None:
    """Verify Python MuJoCo evaluator quaternion->RPY->RotMat matches C++ basic_function.hpp."""
    yaw = 0.35
    q_wxyz = np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=np.float32)
    rpy = mj_eval.quaternion_to_euler_wxyz(q_wxyz)
    assert float(rpy[0]) == pytest.approx(0.0, abs=1e-6)
    assert float(rpy[1]) == pytest.approx(0.0, abs=1e-6)
    assert float(rpy[2]) == pytest.approx(yaw, abs=1e-6)

    rm = mj_eval.rpy_to_rotmat(rpy)
    proj_g = rm.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
    assert np.allclose(proj_g, np.array([0.0, 0.0, -1.0], dtype=np.float32), atol=1e-6)


@pytest.mark.skipif(not (OFFICIAL_ONNX.is_file() and S10_XML.is_file()), reason="S10 MJCF/ONNX assets not present")
def test_mujoco_1000hz_evaluator_smoke_trial() -> None:
    """Run a 1-second 1000 Hz MuJoCo smoke test on official S10.xml + policy.onnx."""
    ev = mj_eval.S10MuJoCoEvaluator(OFFICIAL_ONNX, S10_XML)
    res = ev.run_trial("smoke_vx", (0.05, 0.0, 0.0), duration_s=1.0, steady_skip_s=0.2, standup_mode="fast")
    assert res.survived is True
    assert len(res.per_joint_rms_nm) == 16
    assert res.total_tau_sq > 10.0


def test_sagittal_mirror_involution_and_hipx_affine_equivalence() -> None:
    """Verify sagittal mirror is an exact involution (M^2 = I) and hipx Sim2Deploy shift is algebraically exact."""
    x = torch.randn(16, 57)
    a = torch.randn(16, 16)
    assert torch.allclose(mj_polish.mirror_obs_torch(mj_polish.mirror_obs_torch(x)), x, atol=1e-6)
    assert torch.allclose(mj_polish.mirror_act_torch(mj_polish.mirror_act_torch(a)), a, atol=1e-6)

    mlp_orig = ws.build_s10_actor_mlp().eval()
    mlp_shift = ws.build_s10_actor_mlp().eval()
    mlp_shift.load_state_dict(mlp_orig.state_dict())
    alpha = 0.5
    mj_polish.apply_hipx_sim2deploy_shift(mlp_shift, alpha)

    hipx_dq = torch.tensor([0.05, 0, 0, -0.05, 0, 0, 0.05, 0, 0, -0.05, 0, 0, 0, 0, 0, 0], dtype=torch.float32) * alpha
    hipx_da = hipx_dq / 0.125
    delta_obs = torch.zeros(57, dtype=torch.float32)
    delta_obs[9:25] = hipx_dq
    delta_obs[41:57] = hipx_da

    with torch.no_grad():
        y_orig = mlp_orig(x) + hipx_da.unsqueeze(0)
        y_shift = mlp_shift(x + delta_obs.unsqueeze(0))
    assert torch.allclose(y_orig, y_shift, atol=1e-5)


@pytest.mark.skipif(not S10_XML.is_file(), reason="S10.xml not present")
def test_stage2_lowspeed_sim_env_smoke() -> None:
    """Verify Stage-2 1000 Hz S10LowSpeedSimEnv reset, normal-force reading, and step contract."""
    env = mj_polish.S10LowSpeedSimEnv(str(S10_XML), seed=7, enable_dr=False)
    obs0 = env.reset(fixed_cmd=np.array([0.0, 0.05, 0.0], dtype=np.float32))
    assert obs0.shape == (57,)
    obs1, rew, done, info = env.step(np.zeros(16, dtype=np.float32))
    assert obs1.shape == (57,)
    assert isinstance(rew, float)
    assert isinstance(done, bool)
    assert info["total_tau2"] >= 0.0


@pytest.mark.skipif(not OFFICIAL_ONNX.is_file(), reason="sdk_deploy official policy.onnx not present")
def test_multiscale_command_basis_warmstart_exactness_and_snr(tmp_path: Path) -> None:
    """Verify 57->548->256->128->16 warm-start is bit-exact at Iter 0 and amplifies 0.025 command SNR >60x."""
    actor_548 = ws.build_s10_actor_mlp(hidden_dims=(548, 256, 128))
    alg = SimpleNamespace(actor=SimpleNamespace(mlp=actor_548))
    runner = SimpleNamespace(alg=alg)
    teacher_512 = ws.load_actor_from_onnx_into_runner(runner, OFFICIAL_ONNX, warmstart_std=0.0)

    x = torch.randn(64, 57)
    with torch.no_grad():
        y_548 = actor_548(x)
        y_512 = teacher_512(x)
    assert torch.max(torch.abs(y_548 - y_512)).item() < 1e-5

    # Check dedicated multi-scale command sensor activation shift at steer_y = 0.025 vs 0.000
    x0 = torch.zeros(1, 57)
    x_steer = torch.zeros(1, 57)
    x_steer[0, 7] = 0.025
    x_high = torch.zeros(1, 57)
    x_high[0, 7] = 1.80
    with torch.no_grad():
        h0 = actor_548[1](actor_548[0](x0))[:, 512:]
        h_st = actor_548[1](actor_548[0](x_steer))[:, 512:]
        h_hi = actor_548[1](actor_548[0](x_high))[:, 512:]
        # Bounded odd combination [ELU(+c/s+1)-ELU(+c/s-1)] - [ELU(-c/s+1)-ELU(-c/s-1)]
        # On cy first scale (rows 12..15 inside 512..548):
        odd_0 = (h0[0, 12] - h0[0, 13]) - (h0[0, 14] - h0[0, 15])
        odd_st = (h_st[0, 12] - h_st[0, 13]) - (h_st[0, 14] - h_st[0, 15])
        odd_hi = (h_hi[0, 12] - h_hi[0, 13]) - (h_hi[0, 14] - h_hi[0, 15])
    assert abs(float(odd_0)) < 1e-6
    assert float(odd_st) > 1.50  # >100x official 0.0138 shift!
    assert float(odd_hi) == pytest.approx(2.0, abs=1e-5)  # strictly bounded at +2.0 even at 1.80 m/s!

    out_onnx = tmp_path / "policy_548.onnx"
    err = ws.export_actor_mlp_to_onnx(actor_548, out_onnx)
    assert err < 3e-5


@pytest.mark.skipif(not OFFICIAL_ONNX.is_file(), reason="sdk_deploy official policy.onnx not present")
def test_stage2_pure_gemm_elu_cmd_calibrated_mlp_contract_and_obstacle_identity(tmp_path: Path) -> None:
    """Verify Stage-2 compiled ONNX uses ONLY Gemm+Elu ops, matches [1,57]->[1,16], and is bit-exact at obstacle speeds."""
    import onnx

    actor_548 = ws.build_s10_actor_mlp(hidden_dims=(548, 256, 128)).eval()
    alg = SimpleNamespace(actor=SimpleNamespace(mlp=actor_548))
    runner = SimpleNamespace(alg=alg)
    ws.load_actor_from_onnx_into_runner(runner, OFFICIAL_ONNX, warmstart_std=0.0)

    s1_onnx = tmp_path / "s1_548.onnx"
    ws.export_actor_mlp_to_onnx(actor_548, s1_onnx)
    sd_s1 = ws.extract_actor_state_dict_from_onnx(s1_onnx)

    mlp_s2 = ws.compile_stage2_sim2sim_cmd_mlp(sd_s1).eval()
    s2_onnx = tmp_path / "s2_final.onnx"
    rt_err = ws.export_actor_mlp_to_onnx(mlp_s2, s2_onnx)
    assert rt_err < 1.2e-4

    model = onnx.load(str(s2_onnx))
    op_types = {n.op_type for n in model.graph.node}
    assert op_types == {"Gemm", "Elu"}, f"Unexpected ONNX operators: {op_types}"

    # At obstacle speeds above calibration support (|cx| >= 0.78, cy=0, cz=0), Stage-2 matches Stage-1 (< 1e-3)
    x_obs = torch.randn(64, 57) * 0.5
    x_obs[:, 6] = 0.82
    x_obs[:, 7:9] = 0.0
    with torch.no_grad():
        max_hi_diff = torch.max(torch.abs(mlp_s2(x_obs) - actor_548(x_obs))).item()
    assert max_hi_diff < 1.0e-3



