# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Low-speed reward terms, anti-hover symmetric gait, and thermal envelope guardrails for S10 Bounty #1."""

from __future__ import annotations

from typing import Sequence

import torch

from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import ManagerTermBase, RewardTermCfg as RewTerm, SceneEntityCfg
from isaaclab.sensors import ContactSensor, RayCaster

from rl_training.tasks.manager_based.locomotion.velocity.mdp.rewards import (
    get_gait_level_tensor,
    joint_pos_penalty,
)


def _is_low_roughness_terrain(
    env: ManagerBasedRLEnv,
    height_sensor_cfg: SceneEntityCfg | None,
    max_height_std: float = 0.055,
) -> torch.Tensor:
    """Return float mask [N] = 1.0 on flat / mild-rough ground, 0.0 on stairs / high boxes / steep slopes."""
    if height_sensor_cfg is None:
        return torch.ones(env.num_envs, dtype=torch.float32, device=env.device)
    height_sensor: RayCaster = env.scene[height_sensor_cfg.name]
    ray_z = height_sensor.data.ray_hits_w[..., 2]
    valid = torch.isfinite(ray_z) & (torch.abs(ray_z) <= 1e5)
    count = torch.clamp(torch.sum(valid, dim=1), min=1)
    safe_z = torch.where(valid, ray_z, torch.zeros_like(ray_z))
    mean_z = (torch.sum(safe_z, dim=1) / count).unsqueeze(1)
    var_z = torch.sum(torch.where(valid, torch.square(ray_z - mean_z), torch.zeros_like(ray_z)), dim=1) / count
    std_z = torch.sqrt(var_z + 1e-8)
    return (std_z < max_height_std).float()


def joint_pos_penalty_turn_side(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    stand_still_scale: float,
    velocity_threshold: float,
    command_threshold: float,
    ang_cmd_threshold: float = 0.1,
    y_cmd_threshold: float = 0.1,
    xy_norm_max: float = 0.1,
    xz_norm_max: float = 0.1,
    sensor_cfg: SceneEntityCfg | None = None,
    terrain_height_threshold: float = 0.05,
    high_terrain_penalty_scale: float = 0.5,
    smooth_transition_width: float = 0.0,
) -> torch.Tensor:
    """Retain 20% of the S10 posture penalty for turn and sideways commands."""
    reward = joint_pos_penalty(
        env=env,
        command_name=command_name,
        asset_cfg=asset_cfg,
        stand_still_scale=stand_still_scale,
        velocity_threshold=velocity_threshold,
        command_threshold=command_threshold,
    )

    cmd = env.command_manager.get_command(command_name)
    xy_norm = torch.linalg.norm(cmd[:, :2], dim=1)
    xz_norm = torch.linalg.norm(torch.stack((cmd[:, 0], cmd[:, 2]), dim=1), dim=1)

    if smooth_transition_width > 0.0:
        w = smooth_transition_width
        turn_primary = torch.clamp((torch.abs(cmd[:, 2]) - ang_cmd_threshold) / w, 0.0, 1.0)
        turn_ortho = torch.clamp((xy_norm_max - xy_norm) / max(0.5 * xy_norm_max, 1e-4), 0.0, 1.0)
        side_primary = torch.clamp((torch.abs(cmd[:, 1]) - y_cmd_threshold) / w, 0.0, 1.0)
        side_ortho = torch.clamp((xz_norm_max - xz_norm) / max(0.5 * xz_norm_max, 1e-4), 0.0, 1.0)
        reduction_alpha = torch.maximum(turn_primary * turn_ortho, side_primary * side_ortho)
        cmd_scale = 1.0 - 0.8 * reduction_alpha
        reward = reward * cmd_scale
    else:
        gate_turn = (torch.abs(cmd[:, 2]) > ang_cmd_threshold) & (xy_norm < xy_norm_max)
        gate_side = (torch.abs(cmd[:, 1]) > y_cmd_threshold) & (xz_norm < xz_norm_max)
        reduced_gate = gate_turn | gate_side
        reward = reward * (~reduced_gate).float() + reward * (reduced_gate).float() * 0.2

    if sensor_cfg is not None:
        height_sensor: RayCaster = env.scene[sensor_cfg.name]
        ray_hits = height_sensor.data.ray_hits_w[..., 2]
        valid_hits = torch.isfinite(ray_hits) & (torch.abs(ray_hits) <= 1e6)
        valid_count = torch.sum(valid_hits, dim=1)
        safe_hits = torch.where(valid_hits, ray_hits, torch.zeros_like(ray_hits))
        terrain_height = torch.sum(safe_hits, dim=1) / torch.clamp(valid_count, min=1)
        terrain_height = terrain_height - env.scene.env_origins[:, 2]
        high_terrain = (terrain_height > terrain_height_threshold) & (valid_count > 0)
        scale = torch.where(
            high_terrain,
            torch.full_like(reward, high_terrain_penalty_scale),
            torch.ones_like(reward),
        )
        reward = reward * scale

    return reward


def _smooth_band_window(
    mag: torch.Tensor,
    min_cmd: float = 0.014,
    max_cmd: float = 0.25,
    ramp_in: float = 0.008,
    fade_out: float = 0.10,
) -> torch.Tensor:
    """Smooth [0, 1] activation window reaching 1.0 at >= 0.022 (full weight on 0.025, 0.030, 0.050, 0.075)."""
    up = torch.clamp((mag - min_cmd) / max(ramp_in, 1e-4), 0.0, 1.0)
    down = torch.clamp((max_cmd - mag) / max(fade_out, 1e-4), 0.0, 1.0)
    return up * down


def track_lin_vel_xy_fine_exp(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    min_cmd: float = 0.014,
    max_cmd: float = 0.25,
    ramp_in: float = 0.008,
    fade_width: float = 0.10,
    laplace_scale: float = 0.030,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Broad-Gaussian (std=0.045, tolerating AC stepping pulses) + Laplace peak (sharp at 0.025..0.050)."""
    asset = env.scene[asset_cfg.name]
    cmd_xy = env.command_manager.get_command(command_name)[:, :2]
    cmd_norm = torch.linalg.norm(cmd_xy, dim=1)
    window = _smooth_band_window(cmd_norm, min_cmd=min_cmd, max_cmd=max_cmd, ramp_in=ramp_in, fade_out=fade_width)
    lin_vel_error_sq = torch.sum(torch.square(cmd_xy - asset.data.root_lin_vel_b[:, :2]), dim=1)
    lin_vel_error_l1 = torch.sqrt(lin_vel_error_sq + 1e-10)
    kernel = 0.65 * torch.exp(-lin_vel_error_sq / (std**2)) + 0.35 * torch.exp(-lin_vel_error_l1 / laplace_scale)
    return kernel * window


def track_ang_vel_z_fine_exp(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    min_cmd: float = 0.014,
    max_cmd: float = 0.25,
    ramp_in: float = 0.008,
    fade_width: float = 0.10,
    laplace_scale: float = 0.028,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Broad-Gaussian (std=0.045, tolerating AC yaw stepping ripple) + Laplace peak for 0.030 & 0.050."""
    asset = env.scene[asset_cfg.name]
    cmd_z = env.command_manager.get_command(command_name)[:, 2]
    cmd_abs = torch.abs(cmd_z)
    window = _smooth_band_window(cmd_abs, min_cmd=min_cmd, max_cmd=max_cmd, ramp_in=ramp_in, fade_out=fade_width)
    ang_vel_error_abs = torch.abs(cmd_z - asset.data.root_ang_vel_b[:, 2])
    kernel = 0.65 * torch.exp(-torch.square(ang_vel_error_abs) / (std**2)) + 0.35 * torch.exp(
        -ang_vel_error_abs / laplace_scale
    )
    return kernel * window


def low_speed_directional_progress(
    env: ManagerBasedRLEnv,
    command_name: str,
    min_cmd: float = 0.014,
    max_cmd: float = 0.22,
    ramp_in: float = 0.008,
    fade_width: float = 0.08,
    x_scale: float = 0.85,
    y_scale: float = 1.15,
    z_scale: float = 1.40,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Axis-calibrated stiction-breaking progress clamped strictly to [-0.5, 1.05]."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    vel_x = asset.data.root_lin_vel_b[:, 0]
    vel_y = asset.data.root_lin_vel_b[:, 1]
    vel_z = asset.data.root_ang_vel_b[:, 2]

    win_x = _smooth_band_window(torch.abs(cmd[:, 0]), min_cmd=min_cmd, max_cmd=max_cmd, ramp_in=ramp_in, fade_out=fade_width)
    ratio_x = (vel_x * cmd[:, 0]) / torch.clamp(torch.square(cmd[:, 0]), min=1e-6)
    prog_x = x_scale * torch.clamp(ratio_x, -0.5, 1.05) * win_x

    win_y = _smooth_band_window(torch.abs(cmd[:, 1]), min_cmd=min_cmd, max_cmd=max_cmd, ramp_in=ramp_in, fade_out=fade_width)
    ratio_y = (vel_y * cmd[:, 1]) / torch.clamp(torch.square(cmd[:, 1]), min=1e-6)
    prog_y = y_scale * torch.clamp(ratio_y, -0.5, 1.05) * win_y

    win_z = _smooth_band_window(torch.abs(cmd[:, 2]), min_cmd=min_cmd, max_cmd=max_cmd, ramp_in=ramp_in, fade_out=fade_width)
    ratio_z = (vel_z * cmd[:, 2]) / torch.clamp(torch.square(cmd[:, 2]), min=1e-6)
    prog_z = z_scale * torch.clamp(ratio_z, -0.5, 1.05) * win_z

    return prog_x + prog_y + prog_z


def zero_cmd_wheel_and_body_vel_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    command_threshold: float = 0.014,
    body_lin_scale: float = 5.0,
    body_ang_scale: float = 2.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize wheel spinning and residual body creep only when all commanded axes are near zero."""
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    cmd_norm = torch.linalg.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2])
    wheel_vel_l2 = torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1)
    body_vel_l2 = body_lin_scale * torch.sum(torch.square(asset.data.root_lin_vel_b[:, :2]), dim=1) + (
        body_ang_scale * torch.square(asset.data.root_ang_vel_b[:, 2])
    )
    return (wheel_vel_l2 + body_vel_l2) * (cmd_norm < command_threshold).float()


class GaitCycleFineVelocityTracking(ManagerTermBase):
    """0.32s Gait-cycle EMA DC velocity tracking + broad instantaneous kernel for low-speed commands."""

    def __init__(self, cfg: RewTerm, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.ema_vel = torch.zeros((env.num_envs, 3), dtype=torch.float32, device=env.device)
        self.prev_cmd = torch.zeros((env.num_envs, 3), dtype=torch.float32, device=env.device)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        idx = slice(None) if env_ids is None else env_ids
        if isinstance(idx, slice) or len(idx) > 0:
            self.ema_vel[idx] = 0.0
            self.prev_cmd[idx] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        axis: str = "xy",
        std: float = 0.055,
        ema_tau: float = 0.32,
        min_cmd: float = 0.014,
        max_cmd: float = 0.25,
        ramp_in: float = 0.008,
        fade_width: float = 0.10,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        asset: Articulation = env.scene[asset_cfg.name]
        cmd = env.command_manager.get_command(command_name)

        cmd_changed = torch.linalg.norm(cmd - self.prev_cmd, dim=1) > 1e-4
        if torch.any(cmd_changed):
            self.ema_vel[cmd_changed] = 0.0
        self.prev_cmd.copy_(cmd)

        cur_vel = torch.stack(
            (asset.data.root_lin_vel_b[:, 0], asset.data.root_lin_vel_b[:, 1], asset.data.root_ang_vel_b[:, 2]),
            dim=1,
        )
        alpha = float(env.step_dt) / (max(ema_tau, 1e-3) + float(env.step_dt))
        self.ema_vel.lerp_(cur_vel, alpha)

        if axis == "xy":
            cmd_xy = cmd[:, :2]
            mag = torch.linalg.norm(cmd_xy, dim=1)
            win = _smooth_band_window(mag, min_cmd=min_cmd, max_cmd=max_cmd, ramp_in=ramp_in, fade_out=fade_width)
            sig = torch.clamp(0.32 * mag, min=0.011)
            err_ema_sq = torch.sum(torch.square(cmd_xy - self.ema_vel[:, :2]), dim=1)
            err_ema_l1 = torch.sqrt(err_ema_sq + 1e-10)
            err_ins_sq = torch.sum(torch.square(cmd_xy - cur_vel[:, :2]), dim=1)
        else:
            cmd_z = cmd[:, 2]
            mag = torch.abs(cmd_z)
            win = _smooth_band_window(mag, min_cmd=min_cmd, max_cmd=max_cmd, ramp_in=ramp_in, fade_out=fade_width)
            sig = torch.clamp(0.32 * mag, min=0.011)
            err_ema_l1 = torch.abs(cmd_z - self.ema_vel[:, 2])
            err_ema_sq = torch.square(err_ema_l1)
            err_ins_sq = torch.square(cmd_z - cur_vel[:, 2])

        dc_kernel = 0.5 * torch.exp(-err_ema_sq / torch.square(sig)) + 0.5 * torch.exp(-err_ema_l1 / sig)
        ac_kernel = torch.exp(-err_ins_sq / (std**2))
        return (0.75 * dc_kernel + 0.25 * ac_kernel) * win


class GaitCycleCrossAxisPenalty(ManagerTermBase):
    """Bounded [0, 1] gait-cycle EMA anti-drift & pure-lateral wheel-brake guardrail."""

    def __init__(self, cfg: RewTerm, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.ema_vel = torch.zeros((env.num_envs, 3), dtype=torch.float32, device=env.device)
        self.prev_cmd = torch.zeros((env.num_envs, 3), dtype=torch.float32, device=env.device)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        idx = slice(None) if env_ids is None else env_ids
        if isinstance(idx, slice) or len(idx) > 0:
            self.ema_vel[idx] = 0.0
            self.prev_cmd[idx] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        min_cmd: float = 0.014,
        max_cmd: float = 0.22,
        ema_tau: float = 0.40,
        lin_std: float = 0.022,
        ang_std: float = 0.014,
        lateral_wheel_brake: float = 0.02,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        wheel_cfg: SceneEntityCfg | None = None,
    ) -> torch.Tensor:
        asset: Articulation = env.scene[asset_cfg.name]
        cmd = env.command_manager.get_command(command_name)

        cmd_changed = torch.linalg.norm(cmd - self.prev_cmd, dim=1) > 1e-4
        if torch.any(cmd_changed):
            self.ema_vel[cmd_changed] = 0.0
        self.prev_cmd.copy_(cmd)

        cur_vel = torch.stack(
            (asset.data.root_lin_vel_b[:, 0], asset.data.root_lin_vel_b[:, 1], asset.data.root_ang_vel_b[:, 2]),
            dim=1,
        )
        alpha = float(env.step_dt) / (max(ema_tau, 1e-3) + float(env.step_dt))
        self.ema_vel.lerp_(cur_vel, alpha)

        eps = 1e-3
        ax, ay, az = torch.abs(cmd[:, 0]), torch.abs(cmd[:, 1]), torch.abs(cmd[:, 2])
        pure_x = (ax >= min_cmd) & (ax <= max_cmd) & (ay < eps) & (az < eps)
        pure_y = (ay >= min_cmd) & (ay <= max_cmd) & (ax < eps) & (az < eps)
        pure_z = (az >= min_cmd) & (az <= max_cmd) & (ax < eps) & (ay < eps)

        pen_x = (1.0 - torch.exp(-((self.ema_vel[:, 1] / lin_std) ** 2 + (self.ema_vel[:, 2] / ang_std) ** 2))) * pure_x.float()
        pen_y = (1.0 - torch.exp(-((self.ema_vel[:, 0] / lin_std) ** 2 + (self.ema_vel[:, 2] / ang_std) ** 2))) * pure_y.float()
        pen_z = (1.0 - torch.exp(-((self.ema_vel[:, 0] / lin_std) ** 2 + (self.ema_vel[:, 1] / lin_std) ** 2))) * pure_z.float()
        total = pen_x + pen_y + pen_z

        if wheel_cfg is not None and lateral_wheel_brake > 0.0:
            wheel_sq = torch.mean(torch.square(asset.data.joint_vel[:, wheel_cfg.joint_ids]), dim=1)
            total = total + torch.clamp(lateral_wheel_brake * wheel_sq, max=0.5) * pure_y.float()

        return total


def turn_or_side_gait_status(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    group_a_body_names: list[str],
    group_b_body_names: list[str],
    target_height: float = 0.040,
    lin_vel_threshold: float = 0.35,
    ang_vel_threshold: float = 0.018,
    ang_vel_max: float = 0.30,
    y_vel_threshold: float = 0.018,
    y_vel_max: float = 0.26,
    side_ortho_threshold: float = 0.08,
    height_sensor_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Unhackable diagonal pair lift reward for BOTH rotation (``wz``) and low-speed lateral (``vy``).

    Requires BOTH feet of the lifted diagonal pair to be genuinely airborne (``(~contact).all()``)
    and uses ``min(z_lifted) - max(z_grounded)`` so lifting 1 single leg pays strictly 0.0.
    """
    cache_key = "_turn_or_side_gait_status_v2_cache"
    if not hasattr(env, cache_key):
        _sensor = env.scene.sensors[sensor_cfg.name]
        _asset = env.scene[asset_cfg.name]
        setattr(
            env,
            cache_key,
            {
                "group_a_sensor_ids": [_sensor.find_bodies(n)[0][0] for n in group_a_body_names],
                "group_b_sensor_ids": [_sensor.find_bodies(n)[0][0] for n in group_b_body_names],
                "group_a_body_ids": [_asset.find_bodies(n)[0][0] for n in group_a_body_names],
                "group_b_body_ids": [_asset.find_bodies(n)[0][0] for n in group_b_body_names],
            },
        )

    cache = getattr(env, cache_key)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: RigidObject = env.scene[asset_cfg.name]

    command = env.command_manager.get_command(command_name)
    lin_vel_cmd = torch.linalg.norm(command[:, :2], dim=1)
    ang_vel_cmd = torch.abs(command[:, 2])
    xz_norm = torch.linalg.norm(torch.stack((command[:, 0], command[:, 2]), dim=1), dim=1)
    y_abs = torch.abs(command[:, 1])

    gate_turn = (lin_vel_cmd < lin_vel_threshold) & (ang_vel_cmd > ang_vel_threshold) & (ang_vel_cmd <= ang_vel_max)
    gate_side = (y_abs > y_vel_threshold) & (y_abs <= y_vel_max) & (xz_norm < side_ortho_threshold)
    flat_mask = _is_low_roughness_terrain(env, height_sensor_cfg)
    gate = (gate_turn | gate_side).float() * flat_mask

    contact_time = contact_sensor.data.current_contact_time
    a_grounded = (contact_time[:, cache["group_a_sensor_ids"]] > 0).all(dim=1).float()
    b_grounded = (contact_time[:, cache["group_b_sensor_ids"]] > 0).all(dim=1).float()

    z_a = asset.data.body_pos_w[:, cache["group_a_body_ids"], 2]
    z_b = asset.data.body_pos_w[:, cache["group_b_body_ids"], 2]
    mean_z_a = z_a.mean(dim=1)
    mean_z_b = z_b.mean(dim=1)

    h_eff = max(target_height, 1e-3)
    # Dense continuous dual-foot clearance ramp (.min() across BOTH diagonal feet prevents 1-leg static hover,
    # while linear ramp from 0..h_eff gives immediate pre-liftoff and post-liftoff gradient without gait_level decay).
    b_air = (~(contact_time[:, cache["group_b_sensor_ids"]] > 0)).all(dim=1).float()
    a_air = (~(contact_time[:, cache["group_a_sensor_ids"]] > 0)).all(dim=1).float()
    clr_b = torch.clamp((z_b.min(dim=1).values - z_a.max(dim=1).values) / h_eff, 0.0, 1.0)
    clr_a = torch.clamp((z_a.min(dim=1).values - z_b.max(dim=1).values) / h_eff, 0.0, 1.0)
    pattern_1 = a_grounded * (0.40 * clr_b + 0.60 * b_air * clr_b)
    pattern_2 = b_grounded * (0.40 * clr_a + 0.60 * a_air * clr_a)

    return torch.maximum(pattern_1, pattern_2) * gate


class TurnOrSideGaitSymmetry(ManagerTermBase):
    """4-foot diagonal duty-cycle symmetry strictly gated so standing still (duty=1) and 1-leg hover pay 0.0."""

    def __init__(self, cfg: RewTerm, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.contact_sensor: ContactSensor = env.scene.sensors[cfg.params["sensor_cfg"].name]
        self.group_a_ids = [self.contact_sensor.find_bodies(n)[0][0] for n in cfg.params["group_a_body_names"]]
        self.group_b_ids = [self.contact_sensor.find_bodies(n)[0][0] for n in cfg.params["group_b_body_names"]]
        self.num_a = len(self.group_a_ids)
        self.all_ids = self.group_a_ids + self.group_b_ids

        # 2.4s rolling window at 50 Hz (120 steps = ~6 gait cycles), initialized to 1.0 (grounded)
        # so standing still NEVER crosses target_duty=0.62 during buffer warm-up!
        self.buffer_size = max(40, int(2.4 / float(env.step_dt)))
        self.contact_buffer = torch.ones(
            (env.num_envs, len(self.all_ids), self.buffer_size), dtype=torch.float32, device=env.device
        )
        self.buffer_idx = 0

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.contact_buffer.fill_(1.0)
        elif len(env_ids) > 0:
            self.contact_buffer[env_ids] = 1.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        sensor_cfg: SceneEntityCfg,
        group_a_body_names: list[str],
        group_b_body_names: list[str],
        target_duty: float = 0.62,
        std: float = 0.18,
        lin_vel_threshold: float = 0.35,
        ang_vel_threshold: float = 0.018,
        ang_vel_max: float = 0.30,
        y_vel_threshold: float = 0.018,
        y_vel_max: float = 0.26,
        side_ortho_threshold: float = 0.08,
        height_sensor_cfg: SceneEntityCfg | None = None,
    ) -> torch.Tensor:
        del sensor_cfg, group_a_body_names, group_b_body_names
        in_contact = (self.contact_sensor.data.current_contact_time[:, self.all_ids] > 0).float()
        self.contact_buffer[:, :, self.buffer_idx] = in_contact
        self.buffer_idx = (self.buffer_idx + 1) % self.buffer_size

        command = env.command_manager.get_command(command_name)
        lin_vel_cmd = torch.linalg.norm(command[:, :2], dim=1)
        ang_vel_cmd = torch.abs(command[:, 2])
        xz_norm = torch.linalg.norm(torch.stack((command[:, 0], command[:, 2]), dim=1), dim=1)
        y_abs = torch.abs(command[:, 1])

        gate_turn = (lin_vel_cmd < lin_vel_threshold) & (ang_vel_cmd > ang_vel_threshold)
        gate_side = (y_abs > y_vel_threshold) & (y_abs <= y_vel_max) & (xz_norm < side_ortho_threshold)
        flat_mask = _is_low_roughness_terrain(env, height_sensor_cfg)
        gate = (gate_turn | gate_side).float() * flat_mask

        duty_each = self.contact_buffer.mean(dim=2)  # [N, 4]
        # Degree-1 .min() across all 4 feet avoids the 4th-order (0.1^4 = 1e-4) saddle of torch.prod
        # while still paying strictly 0.0000 for standing frozen (duty=1.0) or 1-leg hover (duty<=0.15).
        lift_each = torch.clamp((0.996 - duty_each) / 0.20, 0.0, 1.0)
        plant_each = torch.clamp((duty_each - 0.15) / 0.20, 0.0, 1.0)
        all_four_active = torch.min(lift_each * plant_each, dim=1).values

        err_a_sq = torch.mean(torch.square(duty_each[:, : self.num_a] - target_duty), dim=1)
        err_b_sq = torch.mean(torch.square(duty_each[:, self.num_a :] - target_duty), dim=1)
        reward = all_four_active * torch.exp(-err_a_sq / (std**2)) * torch.exp(-err_b_sq / (std**2))
        return reward * gate


class ProlongedAirPenalty(ManagerTermBase):
    """Anti-limp guardrail: penalizes any single foot held continuously airborne > max_air_time."""

    def __init__(self, cfg: RewTerm, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.contact_sensor: ContactSensor = env.scene.sensors[cfg.params["sensor_cfg"].name]
        body_ids = cfg.params["sensor_cfg"].body_ids
        self.body_ids = slice(None) if body_ids is None else body_ids
        n_feet = self.contact_sensor.num_bodies if isinstance(self.body_ids, slice) else len(self.body_ids)
        self.air_time = torch.zeros((env.num_envs, n_feet), dtype=torch.float32, device=env.device)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.air_time.zero_()
        elif len(env_ids) > 0:
            self.air_time[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        max_air_time: float = 0.45,
    ) -> torch.Tensor:
        del sensor_cfg
        cur_contact = self.contact_sensor.data.current_contact_time[:, self.body_ids] > 0
        self.air_time = torch.where(cur_contact, torch.zeros_like(self.air_time), self.air_time + float(env.step_dt))
        excess = torch.clamp(self.air_time - max_air_time, min=0.0)
        return torch.sum((self.air_time > max_air_time).float() + 4.0 * excess, dim=-1)


class HotJointRMSTorquePenalty(ManagerTermBase):
    """0.60s Gait-cycle EMA RMS thermal guardrail matching Gate-4 time-averaged I^2*R Joule heating.

    Allows brief 60ms stepping push-off torque pulses without freezing foot-lift, while strictly
    penalizing sustained single-joint RMS > 5.85 Nm or total mean(sum(tau^2)) > 178 Nm^2 on low speed.
    """

    def __init__(self, cfg: RewTerm, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset: Articulation = env.scene[cfg.params["asset_cfg"].name]
        j_ids = cfg.params["asset_cfg"].joint_ids
        n_j = asset.num_joints if j_ids is None or isinstance(j_ids, slice) else len(j_ids)
        self.ema_tau_sq = torch.zeros((env.num_envs, n_j), dtype=torch.float32, device=env.device)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.ema_tau_sq.zero_()
        elif len(env_ids) > 0:
            self.ema_tau_sq[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        command_name: str = "base_velocity",
        envelope_nm: float = 6.05,
        total_tau_sq_limit: float = 182.0,
        ema_tau: float = 0.60,
        max_cmd: float = 0.26,
        height_sensor_cfg: SceneEntityCfg | None = None,
    ) -> torch.Tensor:
        asset: Articulation = env.scene[asset_cfg.name]
        tau_sq = torch.square(asset.data.applied_torque[:, asset_cfg.joint_ids])
        alpha = float(env.step_dt) / (max(ema_tau, 1e-3) + float(env.step_dt))
        self.ema_tau_sq.lerp_(tau_sq, alpha)

        env_sq = float(envelope_nm) ** 2
        max_rms_sq = torch.max(self.ema_tau_sq, dim=1).values
        sum_rms_sq = torch.sum(self.ema_tau_sq, dim=1)

        cmd = env.command_manager.get_command(command_name)
        flat_mask = _is_low_roughness_terrain(env, height_sensor_cfg, max_height_std=0.020)
        low_gate = (torch.linalg.norm(cmd, dim=1) <= max_cmd).float() * flat_mask

        single_ex = torch.clamp(torch.relu(max_rms_sq - env_sq) / max(env_sq, 1.0), max=4.0)
        total_ex = torch.clamp(torch.relu(sum_rms_sq - total_tau_sq_limit) / max(total_tau_sq_limit, 1.0), max=3.0)
        return (single_ex + 0.8 * total_ex) * low_gate
