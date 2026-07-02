# envs/cof_boss_env.py

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import numpy as np

from configs.boss_config import BossConfig


class CoFBossEnv:
    """
    Chain of Fate 보스 DRQN 학습용 간이 POMDP 환경 v1_roles.

    v1_roles 핵심:
    - Player 0 = Terra   : 탱커 / 근접 압박
    - Player 1 = Gideon  : 원거리 / 광역 압박
    - Player 2 = Kallari : 암살자 / 고기동
    - 보스 action 11개는 유지
    - observation은 44 -> 59로 확장

    아직 실제 UE 스킬 전체를 재현하지 않는다.
    이 버전의 목적은 플레이어 3명이 서로 다른 위협을 만들 때
    DRQN 보스가 타겟팅과 거리 조절을 다르게 학습하는지 확인하는 것이다.
    """

    def __init__(self, cfg: BossConfig | None = None, seed: int | None = None):
        self.cfg = cfg if cfg is not None else BossConfig()
        self.obs_dim = int(self.cfg.obs_dim)
        self.action_dim = int(self.cfg.action_dim)
        self.action_names = list(self.cfg.action_names)

        if len(self.action_names) != self.action_dim:
            raise ValueError(
                f"action_names length mismatch: got {len(self.action_names)}, expected {self.action_dim}"
            )

        self.rng = np.random.default_rng(seed)
        self._seed = seed

        self.step_count = 0
        self.boss_pos = np.zeros(2, dtype=np.float32)
        self.boss_hp = float(self.cfg.boss_max_hp)
        self.players_pos = np.zeros((self.cfg.num_players, 2), dtype=np.float32)
        self.players_hp = np.zeros(self.cfg.num_players, dtype=np.float32)
        self.players_alive = np.ones(self.cfg.num_players, dtype=np.bool_)
        self.players_threat = np.zeros(self.cfg.num_players, dtype=np.float32)
        self.player_mobility_cds = np.zeros(self.cfg.num_players, dtype=np.int32)
        self.bell_pos = np.zeros((self.cfg.num_bells, 2), dtype=np.float32)

        self.cooldowns: Dict[str, int] = {}
        self.target_idx = 0
        self.last_action = "Reset"
        self.last_damage_to_player = 0.0
        self.last_damage_to_boss = 0.0
        self.last_invalid = False

        self.reset(seed=seed)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def reset(self, seed: int | None = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self._seed = seed

        c = self.cfg
        self.step_count = 0
        self.boss_hp = float(c.boss_max_hp)

        self.boss_pos = self._sample_point_in_circle(c.boss_spawn_radius)

        for i in range(c.num_players):
            radius = self.rng.uniform(c.player_spawn_min_radius, c.player_spawn_max_radius)
            angle = self.rng.uniform(0.0, math.tau)
            self.players_pos[i] = np.array(
                [math.cos(angle) * radius, math.sin(angle) * radius], dtype=np.float32
            )

        self.players_hp = np.asarray(c.player_max_hps, dtype=np.float32).copy()
        self.players_alive = np.ones(c.num_players, dtype=np.bool_)
        self.players_threat = self.rng.uniform(0.15, 0.45, size=c.num_players).astype(np.float32)
        self.player_mobility_cds = np.zeros(c.num_players, dtype=np.int32)

        self.bell_pos = np.zeros((c.num_bells, 2), dtype=np.float32)
        for i, deg in enumerate(c.bell_angles_deg):
            rad = math.radians(float(deg))
            self.bell_pos[i] = np.array(
                [math.cos(rad) * c.bell_radius, math.sin(rad) * c.bell_radius], dtype=np.float32
            )

        self.cooldowns = {
            "basic": 0,
            "piercing": 0,
            "area": 0,
            "bell": 0,
            "combo": 0,
            "backstep": 0,
        }

        self.target_idx = self._select_target()
        self.last_action = "Reset"
        self.last_damage_to_player = 0.0
        self.last_damage_to_boss = 0.0
        self.last_invalid = False

        obs = self._get_obs()
        return obs, self._info("Reset", 0.0, False)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        c = self.cfg
        self.step_count += 1

        self._tick_cooldowns()
        self.target_idx = self._select_target()

        prev_boss_hp = self.boss_hp
        prev_players_hp = self.players_hp.copy()

        damage_to_player, invalid, action_name, extra = self._apply_action(int(action))

        self._update_players()
        damage_to_boss = max(0.0, prev_boss_hp - self.boss_hp)

        killed_now = int(np.sum((prev_players_hp > 0.0) & (self.players_hp <= 0.0)))
        all_players_dead = not bool(np.any(self.players_alive))
        boss_dead = self.boss_hp <= 0.0

        terminated = bool(all_players_dead or boss_dead)
        truncated = bool(self.step_count >= c.max_steps and not terminated)

        reward = self._compute_reward(
            damage_to_player=damage_to_player,
            damage_to_boss=damage_to_boss,
            invalid=invalid,
            killed_now=killed_now,
            all_players_dead=all_players_dead,
            boss_dead=boss_dead,
            action_name=action_name,
            extra=extra,
        )

        self.target_idx = self._select_target()
        self.last_action = action_name
        self.last_damage_to_player = float(damage_to_player)
        self.last_damage_to_boss = float(damage_to_boss)
        self.last_invalid = bool(invalid)

        obs = self._get_obs()
        info = self._info(action_name, reward, invalid)
        info.update(extra)
        info["damage_to_player"] = float(damage_to_player)
        info["damage_to_boss"] = float(damage_to_boss)
        info["killed_now"] = killed_now
        info["all_players_dead"] = all_players_dead
        info["boss_dead"] = boss_dead

        return obs, float(reward), terminated, truncated, info

    def valid_action_mask(self) -> np.ndarray:
        """현재 상태에서 선택 가능한 행동 마스크. shape = (action_dim,)"""
        c = self.cfg
        mask = np.ones(self.action_dim, dtype=np.bool_)

        if not np.any(self.players_alive):
            mask[:] = False
            mask[0] = True
            return mask

        target = self._select_target()
        dist = self._distance_to_player(target)
        in_phase2 = self._is_phase2()

        # Cooldown checks
        if self.cooldowns.get("basic", 0) > 0:
            mask[5] = False
        if self.cooldowns.get("piercing", 0) > 0:
            mask[6] = False
        if self.cooldowns.get("area", 0) > 0:
            mask[7] = False
        if self.cooldowns.get("backstep", 0) > 0:
            mask[8] = False
        if self.cooldowns.get("bell", 0) > 0:
            mask[9] = False
        if self.cooldowns.get("combo", 0) > 0:
            mask[10] = False

        # Range / phase checks
        if dist > c.basic_range:
            mask[5] = False
        if dist > c.piercing_range:
            mask[6] = False
        if not self._any_player_in_range(c.area_range):
            mask[7] = False
        if not self._any_player_near_bell():
            mask[9] = False
        if (not in_phase2) or (not self._any_player_in_range(c.phase2_combo_range)):
            mask[10] = False

        # Always keep at least idle/movement valid.
        if not np.any(mask):
            mask[0] = True

        return mask

    # ------------------------------------------------------------------
    # Action logic
    # ------------------------------------------------------------------
    def _apply_action(self, action: int) -> Tuple[float, bool, str, Dict[str, Any]]:
        c = self.cfg
        extra: Dict[str, Any] = {}

        if action < 0 or action >= self.action_dim:
            return 0.0, True, "InvalidActionIndex", extra

        action_name = self.action_names[action]
        mask = self.valid_action_mask()
        invalid = not bool(mask[action])

        if invalid:
            # Invalid 행동은 환경을 망가뜨리지 않도록 Idle로 처리하되 보상에서 패널티를 준다.
            return 0.0, True, action_name, extra

        target = self._select_target()
        damage = 0.0

        if action == 0:  # Idle
            pass
        elif action == 1:  # MoveTowardTarget
            self._move_toward(self.players_pos[target], c.boss_move_speed)
        elif action == 2:  # MoveAwayFromTarget
            self._move_away(self.players_pos[target], c.boss_move_speed)
        elif action == 3:  # StrafeLeft
            self._strafe(target, direction=-1.0)
        elif action == 4:  # StrafeRight
            self._strafe(target, direction=1.0)
        elif action == 5:  # BasicArrow
            damage = self._projectile_attack(
                target_idx=target,
                damage=c.basic_damage,
                attack_range=c.basic_range,
                hit_bonus=0.0,
            )
            self.cooldowns["basic"] = c.basic_cooldown
        elif action == 6:  # PiercingShot
            damage = self._projectile_attack(
                target_idx=target,
                damage=c.piercing_damage,
                attack_range=c.piercing_range,
                hit_bonus=c.piercing_hit_bonus,
            )
            self.cooldowns["piercing"] = c.piercing_cooldown
        elif action == 7:  # Q_AreaAttack
            damage = self._area_attack(c.area_damage, c.area_range, c.area_hit_bonus)
            self.cooldowns["area"] = c.area_cooldown
        elif action == 8:  # BackStep
            self._move_away(self.players_pos[target], c.boss_backstep_distance)
            self.cooldowns["backstep"] = 4
        elif action == 9:  # BellRing
            damage, hit_count = self._bell_ring()
            extra["bell_hit_count"] = hit_count
            self.cooldowns["bell"] = c.bell_cooldown
        elif action == 10:  # Phase2Combo
            damage = self._area_attack(c.phase2_combo_damage, c.phase2_combo_range, 0.16)
            self.cooldowns["combo"] = c.phase2_combo_cooldown

        self._clamp_boss_to_map()
        return float(damage), False, action_name, extra

    def _projectile_attack(
        self,
        target_idx: int,
        damage: float,
        attack_range: float,
        hit_bonus: float = 0.0,
    ) -> float:
        c = self.cfg

        if not self.players_alive[target_idx]:
            return 0.0

        dist = self._distance_to_player(target_idx)
        if dist > attack_range:
            return 0.0

        # 멀수록 명중률 하락. 플레이어별 회피 확률 반영.
        range_factor = 1.0 - min(1.0, dist / max(1.0, attack_range))
        hit_prob = c.base_hit_prob + 0.25 * range_factor + hit_bonus
        hit_prob -= self._player_dodge_chance(target_idx)
        hit_prob = float(np.clip(hit_prob, c.min_hit_prob, c.max_hit_prob))

        if self.rng.random() <= hit_prob:
            return self._damage_player(target_idx, damage)

        # 빗나가도 약간의 위협도는 유지된다.
        self.players_threat[target_idx] += c.threat_target_bonus * 0.25
        self._clamp_threat()
        return 0.0

    def _area_attack(self, damage: float, attack_range: float, hit_bonus: float = 0.0) -> float:
        c = self.cfg
        total_damage = 0.0

        for i in range(c.num_players):
            if not self.players_alive[i]:
                continue

            dist = self._distance_to_player(i)
            if dist > attack_range:
                continue

            dist_factor = 1.0 - min(1.0, dist / max(1.0, attack_range))
            hit_prob = c.base_hit_prob + c.area_hit_bonus + hit_bonus + 0.18 * dist_factor
            hit_prob -= self._player_dodge_chance(i) * 0.50
            hit_prob = float(np.clip(hit_prob, c.min_hit_prob, c.max_hit_prob))

            if self.rng.random() <= hit_prob:
                total_damage += self._damage_player(i, damage)

        return float(total_damage)

    def _bell_ring(self) -> Tuple[float, int]:
        c = self.cfg
        total_damage = 0.0
        hit_count = 0

        for i in range(c.num_players):
            if not self.players_alive[i]:
                continue

            nearest_bell_dist = float(np.min(np.linalg.norm(self.bell_pos - self.players_pos[i], axis=1)))
            if nearest_bell_dist <= c.bell_range:
                dist_factor = 1.0 - nearest_bell_dist / max(1.0, c.bell_range)
                damage = c.bell_damage * (0.75 + 0.50 * dist_factor)
                total_damage += self._damage_player(i, damage)
                hit_count += 1

        return float(total_damage), hit_count

    # ------------------------------------------------------------------
    # Player simulation
    # ------------------------------------------------------------------
    def _update_players(self) -> None:
        c = self.cfg
        damage_to_boss = 0.0

        for i in range(c.num_players):
            if not self.players_alive[i]:
                continue

            if i == 0:
                self._update_terra(i)
            elif i == 1:
                self._update_gideon(i)
            elif i == 2:
                self._update_kallari(i)
            else:
                self._update_generic_player(i)

            self.players_pos[i] = self._clamp_point_to_circle(self.players_pos[i])
            damage_to_boss += self._try_player_attack(i)
            self._apply_role_pressure(i)

        self.boss_hp = max(0.0, self.boss_hp - damage_to_boss)

        self.players_threat *= c.threat_decay
        self._clamp_threat()

    def _update_terra(self, idx: int) -> None:
        """Terra: 탱커/근접 브루저. 가까이 붙어 압박한다."""
        c = self.cfg
        dist = self._distance_to_player(idx)
        pref_min = c.player_preferred_min_ranges[idx]
        pref_max = c.player_preferred_max_ranges[idx]

        if dist > pref_max:
            if self._mobility_ready(idx) and self.rng.random() <= c.player_mobility_chances[idx]:
                self._move_player_toward_boss(idx, c.player_mobility_distances[idx])
                self.player_mobility_cds[idx] = c.player_mobility_cooldowns[idx]
                self.players_threat[idx] += 0.18
            else:
                self._move_player_toward_boss(idx, c.player_move_speeds[idx])
        elif dist < pref_min:
            # Terra는 탱커라 크게 도망가지 않고 살짝만 거리 조절한다.
            self._move_player_away_from_boss(idx, c.player_move_speeds[idx] * 0.25)
        else:
            self._orbit_boss(idx, c.player_move_speeds[idx] * 0.28, side=-1.0)

    def _update_gideon(self, idx: int) -> None:
        """Gideon: 원거리 딜러. 900~1400 근처를 유지하려고 한다."""
        c = self.cfg
        dist = self._distance_to_player(idx)
        pref_min = c.player_preferred_min_ranges[idx]
        pref_max = c.player_preferred_max_ranges[idx]

        if dist < pref_min:
            if self._mobility_ready(idx) and self.rng.random() <= c.player_mobility_chances[idx]:
                # Gideon BackDash 추상화.
                self._move_player_away_from_boss(idx, c.player_mobility_distances[idx])
                self.player_mobility_cds[idx] = c.player_mobility_cooldowns[idx]
                self.players_threat[idx] += 0.15
            else:
                self._move_player_away_from_boss(idx, c.player_move_speeds[idx])
        elif dist > pref_max:
            self._move_player_toward_boss(idx, c.player_move_speeds[idx] * 0.75)
        else:
            self._orbit_boss(idx, c.player_move_speeds[idx] * 0.45, side=1.0)

    def _update_kallari(self, idx: int) -> None:
        """Kallari: 암살자/고기동 딜러. 중거리 유지와 순간 접근/이탈을 섞는다."""
        c = self.cfg
        dist = self._distance_to_player(idx)
        pref_min = c.player_preferred_min_ranges[idx]
        pref_max = c.player_preferred_max_ranges[idx]

        if dist > pref_max:
            if self._mobility_ready(idx) and self.rng.random() <= c.player_mobility_chances[idx]:
                # 장거리 Blink/접근을 단순화. v1에서는 피해 없는 접근기로만 처리한다.
                self._move_player_toward_boss(idx, c.player_mobility_distances[idx])
                self.player_mobility_cds[idx] = c.player_mobility_cooldowns[idx]
                self.players_threat[idx] += 0.18
            else:
                self._move_player_toward_boss(idx, c.player_move_speeds[idx] * 1.10)
        elif dist < pref_min:
            if self._mobility_ready(idx) and self.rng.random() <= c.player_mobility_chances[idx]:
                # Backflip 계열 추상화.
                self._move_player_away_from_boss(idx, c.player_mobility_distances[idx] * 0.55)
                self.player_mobility_cds[idx] = c.player_mobility_cooldowns[idx]
                self.players_threat[idx] += 0.12
            else:
                self._move_player_away_from_boss(idx, c.player_move_speeds[idx] * 0.90)
        else:
            side = -1.0 if (self.step_count + idx) % 2 == 0 else 1.0
            self._orbit_boss(idx, c.player_move_speeds[idx] * 0.70, side=side)

    def _update_generic_player(self, idx: int) -> None:
        c = self.cfg
        dist = self._distance_to_player(idx)
        if dist > c.player_attack_range * 0.82:
            self._move_player_toward_boss(idx, c.player_move_speed)
        elif dist < c.min_distance_to_player:
            self._move_player_away_from_boss(idx, c.player_dodge_speed * 0.35)
        else:
            self._orbit_boss(idx, c.player_move_speed * 0.35, side=1.0)

    def _try_player_attack(self, idx: int) -> float:
        c = self.cfg
        dist = self._distance_to_player(idx)
        attack_range = c.player_attack_ranges[idx]
        attack_chance = c.player_attack_chances[idx]
        base_damage = c.player_attack_damages[idx]

        if dist > attack_range:
            return 0.0

        if self.rng.random() > attack_chance:
            return 0.0

        # 역할별 피해 스케일.
        if idx == 0:  # Terra: 가까울수록 강함.
            pressure = 1.0 - min(1.0, dist / max(1.0, attack_range))
            dealt = base_damage * (0.85 + 0.80 * pressure)
        elif idx == 1:  # Gideon: 선호 거리 안이면 안정적인 원거리 압박.
            pref_min = c.player_preferred_min_ranges[idx]
            pref_max = c.player_preferred_max_ranges[idx]
            in_sweet_spot = pref_min <= dist <= pref_max
            dealt = base_damage * (1.15 if in_sweet_spot else 0.85)
        else:  # Kallari: 가까워졌을 때 폭발력이 있음.
            pressure = 1.0 - min(1.0, dist / max(1.0, attack_range))
            dealt = base_damage * (0.80 + 0.95 * pressure)

        self.players_threat[idx] += c.threat_damage_gain * dealt
        return float(dealt)

    def _apply_role_pressure(self, idx: int) -> None:
        c = self.cfg
        dist = self._distance_to_player(idx)
        if dist <= c.player_pressure_ranges[idx]:
            self.players_threat[idx] += c.threat_near_gain

        # Gideon은 긴 사거리 안에 있으면 지속 위협으로 본다.
        if idx == 1 and dist <= c.player_attack_ranges[idx]:
            self.players_threat[idx] += c.threat_near_gain * 0.55

        # Kallari는 이동기가 준비되어 있으면 돌발 위협이 된다.
        if idx == 2 and self._mobility_ready(idx):
            self.players_threat[idx] += c.threat_near_gain * 0.35

    # ------------------------------------------------------------------
    # Reward / observations
    # ------------------------------------------------------------------
    def _compute_reward(
        self,
        damage_to_player: float,
        damage_to_boss: float,
        invalid: bool,
        killed_now: int,
        all_players_dead: bool,
        boss_dead: bool,
        action_name: str,
        extra: Dict[str, Any],
    ) -> float:
        c = self.cfg
        reward = c.reward_step

        reward += damage_to_player * c.reward_damage_to_player
        reward += damage_to_boss * c.reward_damage_to_boss
        reward += killed_now * c.reward_player_kill

        if invalid:
            reward += c.reward_invalid_action

        if all_players_dead:
            reward += c.reward_all_players_dead

        if boss_dead:
            reward += c.reward_boss_dead

        target = self._select_target()
        dist = self._distance_to_player(target)
        if 420.0 <= dist <= 1150.0:
            reward += c.reward_good_distance

        if self._is_phase2() and action_name == "Phase2Combo":
            reward += c.reward_phase2_action

        reward += float(extra.get("bell_hit_count", 0)) * c.reward_bell_hit

        return float(reward)

    def _get_obs(self) -> np.ndarray:
        c = self.cfg
        target = self._select_target()
        target_vec = self.players_pos[target] - self.boss_pos
        target_dist = float(np.linalg.norm(target_vec))

        obs: list[float] = []

        # 1) Boss self features: 10
        obs.extend(
            [
                self._norm_pos(self.boss_pos[0]),
                self._norm_pos(self.boss_pos[1]),
                self.boss_hp / c.boss_max_hp,
                1.0 if self._is_phase2() else 0.0,
                self._norm_cd("basic", c.basic_cooldown),
                self._norm_cd("piercing", c.piercing_cooldown),
                self._norm_cd("area", c.area_cooldown),
                self._norm_cd("bell", c.bell_cooldown),
                self._norm_cd("combo", c.phase2_combo_cooldown),
                min(1.0, self.step_count / max(1, c.max_steps)),
            ]
        )

        # 2) Selected target summary: 10
        target_role = self._role_flags(target)
        obs.extend(
            [
                self._norm_delta(target_vec[0]),
                self._norm_delta(target_vec[1]),
                self._norm_dist(target_dist),
                self.players_hp[target] / self._player_max_hp(target),
                self.players_threat[target] / c.threat_max,
                1.0 if self.players_alive[target] else 0.0,
                target_role[0],
                target_role[1],
                target_role[2],
                1.0 if self._mobility_ready(target) else 0.0,
            ]
        )

        # 3) Three players: 3 * 11 = 33
        for i in range(c.num_players):
            vec = self.players_pos[i] - self.boss_pos
            dist = float(np.linalg.norm(vec))
            role = self._role_flags(i)
            obs.extend(
                [
                    self._norm_delta(vec[0]),
                    self._norm_delta(vec[1]),
                    self._norm_dist(dist),
                    self.players_hp[i] / self._player_max_hp(i),
                    self.players_threat[i] / c.threat_max,
                    1.0 if self.players_alive[i] else 0.0,
                    1.0 if i == target else 0.0,
                    role[0],
                    role[1],
                    role[2],
                    1.0 if self._mobility_ready(i) else 0.0,
                ]
            )

        # 4) Three bells: 3 * 2 = 6
        for i in range(c.num_bells):
            vec = self.bell_pos[i] - self.boss_pos
            obs.extend(
                [
                    self._norm_delta(vec[0]),
                    self._norm_delta(vec[1]),
                ]
            )

        arr = np.asarray(obs, dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
        arr = np.clip(arr, -1.0, 1.0).astype(np.float32)

        if arr.shape[0] != self.obs_dim:
            raise RuntimeError(f"obs_dim mismatch: got {arr.shape[0]}, expected {self.obs_dim}")

        return arr

    # ------------------------------------------------------------------
    # Info / target / utility
    # ------------------------------------------------------------------
    def _info(self, action_name: str, reward: float, invalid: bool) -> Dict[str, Any]:
        return {
            "step": self.step_count,
            "action": action_name,
            "reward": float(reward),
            "invalid": bool(invalid),
            "boss_hp": float(self.boss_hp),
            "boss_hp_norm": float(self.boss_hp / self.cfg.boss_max_hp),
            "players_hp": self.players_hp.astype(float).tolist(),
            "players_alive": self.players_alive.astype(bool).tolist(),
            "player_names": list(self.cfg.player_names),
            "player_roles": list(self.cfg.player_roles),
            "player_mobility_cds": self.player_mobility_cds.astype(int).tolist(),
            "target_idx": int(self.target_idx),
            "target_name": self.cfg.player_names[int(self.target_idx)],
            "phase2": bool(self._is_phase2()),
        }

    def _select_target(self) -> int:
        alive_indices = np.where(self.players_alive)[0]
        if len(alive_indices) == 0:
            return 0

        scores = []
        for i in alive_indices:
            idx = int(i)
            dist = self._distance_to_player(idx)
            dist_score = 1.0 - min(1.0, dist / max(1.0, self.cfg.map_radius * 2.0))
            hp_score = 1.0 - (self.players_hp[idx] / self._player_max_hp(idx))
            threat_score = self.players_threat[idx] / max(1e-6, self.cfg.threat_max)
            role_score = self._role_target_score(idx, dist)
            score = threat_score * 0.45 + dist_score * 0.20 + hp_score * 0.12 + role_score * 0.23
            scores.append(float(score))

        best_local = int(np.argmax(np.asarray(scores)))
        return int(alive_indices[best_local])

    def _role_target_score(self, idx: int, dist: float) -> float:
        c = self.cfg
        score = c.player_role_threat_biases[idx]

        if idx == 0 and dist <= c.player_pressure_ranges[idx]:  # Terra close pressure
            score += 0.18
        elif idx == 1 and dist <= c.player_attack_ranges[idx]:  # Gideon can shoot
            score += 0.20
        elif idx == 2:
            if self._mobility_ready(idx):
                score += 0.12
            if dist <= c.player_attack_ranges[idx]:
                score += 0.12

        return float(np.clip(score, 0.0, 1.0))

    def _damage_player(self, idx: int, damage: float) -> float:
        if not self.players_alive[idx]:
            return 0.0

        before = float(self.players_hp[idx])
        self.players_hp[idx] = max(0.0, self.players_hp[idx] - float(damage))
        dealt = before - float(self.players_hp[idx])

        self.players_threat[idx] += self.cfg.threat_target_bonus + dealt * self.cfg.threat_damage_gain
        if self.players_hp[idx] <= 0.0:
            self.players_alive[idx] = False
            self.players_threat[idx] = 0.0

        self._clamp_threat()
        return float(dealt)

    def _tick_cooldowns(self) -> None:
        for key in list(self.cooldowns.keys()):
            self.cooldowns[key] = max(0, int(self.cooldowns[key]) - 1)

        self.player_mobility_cds = np.maximum(0, self.player_mobility_cds - 1).astype(np.int32)

    def _is_phase2(self) -> bool:
        return self.boss_hp <= self.cfg.boss_max_hp * self.cfg.phase2_threshold

    def _any_player_near_bell(self) -> bool:
        for i in range(self.cfg.num_players):
            if not self.players_alive[i]:
                continue
            nearest = float(np.min(np.linalg.norm(self.bell_pos - self.players_pos[i], axis=1)))
            if nearest <= self.cfg.bell_range:
                return True
        return False

    def _any_player_in_range(self, attack_range: float) -> bool:
        for i in range(self.cfg.num_players):
            if self.players_alive[i] and self._distance_to_player(i) <= attack_range:
                return True
        return False

    def _distance_to_player(self, idx: int) -> float:
        return float(np.linalg.norm(self.players_pos[idx] - self.boss_pos))

    def _move_toward(self, target_pos: np.ndarray, distance: float) -> None:
        direction = self._safe_normalize(target_pos - self.boss_pos)
        self.boss_pos += direction * float(distance) * self.cfg.dt
        self._clamp_boss_to_map()

    def _move_away(self, target_pos: np.ndarray, distance: float) -> None:
        direction = self._safe_normalize(self.boss_pos - target_pos)
        self.boss_pos += direction * float(distance) * self.cfg.dt
        self._clamp_boss_to_map()

    def _strafe(self, target_idx: int, direction: float) -> None:
        to_target = self.players_pos[target_idx] - self.boss_pos
        base = self._safe_normalize(to_target)
        tangent = np.array([-base[1], base[0]], dtype=np.float32) * float(direction)
        self.boss_pos += tangent * self.cfg.boss_strafe_speed * self.cfg.dt
        self._clamp_boss_to_map()

    def _move_player_toward_boss(self, idx: int, distance: float) -> None:
        direction = self._safe_normalize(self.boss_pos - self.players_pos[idx])
        self.players_pos[idx] += direction * float(distance) * self.cfg.dt

    def _move_player_away_from_boss(self, idx: int, distance: float) -> None:
        direction = self._safe_normalize(self.players_pos[idx] - self.boss_pos)
        self.players_pos[idx] += direction * float(distance) * self.cfg.dt

    def _orbit_boss(self, idx: int, distance: float, side: float) -> None:
        to_boss = self.boss_pos - self.players_pos[idx]
        direction = self._safe_normalize(to_boss)
        tangent = np.array([-direction[1], direction[0]], dtype=np.float32) * float(side)
        self.players_pos[idx] += tangent * float(distance) * self.cfg.dt

    def _sample_point_in_circle(self, radius: float) -> np.ndarray:
        r = radius * math.sqrt(float(self.rng.random()))
        theta = float(self.rng.random()) * math.tau
        return np.array([math.cos(theta) * r, math.sin(theta) * r], dtype=np.float32)

    def _clamp_boss_to_map(self) -> None:
        self.boss_pos = self._clamp_point_to_circle(self.boss_pos)

    def _clamp_point_to_circle(self, point: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(point))
        if norm <= self.cfg.map_radius:
            return point.astype(np.float32)
        return (point / max(norm, 1e-6) * self.cfg.map_radius).astype(np.float32)

    def _clamp_threat(self) -> None:
        self.players_threat = np.clip(self.players_threat, 0.0, self.cfg.threat_max).astype(np.float32)

    def _player_max_hp(self, idx: int) -> float:
        return float(self.cfg.player_max_hps[idx])

    def _player_dodge_chance(self, idx: int) -> float:
        return float(self.cfg.player_dodge_chances[idx])

    def _mobility_ready(self, idx: int) -> bool:
        return int(self.player_mobility_cds[idx]) <= 0

    def _role_flags(self, idx: int) -> Tuple[float, float, float]:
        if idx == 0:  # Terra
            return 1.0, 0.0, 0.0
        if idx == 1:  # Gideon
            return 0.0, 1.0, 0.0
        if idx == 2:  # Kallari
            return 0.0, 0.0, 1.0
        return 0.0, 0.0, 0.0

    @staticmethod
    def _safe_normalize(vec: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(vec))
        if norm < 1e-6:
            return np.zeros(2, dtype=np.float32)
        return (vec / norm).astype(np.float32)

    def _norm_pos(self, value: float) -> float:
        return float(value) / max(1.0, self.cfg.map_radius)

    def _norm_delta(self, value: float) -> float:
        return float(value) / max(1.0, self.cfg.map_radius * 2.0)

    def _norm_dist(self, value: float) -> float:
        return float(value) / max(1.0, self.cfg.map_radius * 2.0)

    def _norm_cd(self, key: str, max_cd: int) -> float:
        return float(self.cooldowns.get(key, 0)) / max(1.0, float(max_cd))
