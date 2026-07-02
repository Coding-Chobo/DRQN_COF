# envs/cof_boss_env.py

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import numpy as np

from configs.boss_config import BossConfig


class CoFBossEnv:
    """
    Chain of Fate 보스 DRQN 학습용 간이 POMDP 환경.

    이 환경은 실제 UE 전투를 그대로 복제하는 목적이 아니라,
    보스 AI가 다음 구조를 먼저 학습할 수 있게 만든 시뮬레이터다.

    - 플레이어 3명
    - 원형 맵
    - 벨 3개
    - 위협도 기반 타겟 선택
    - 11개 행동
    - 44차원 관측

    Gymnasium 스타일에 맞춰 reset()은 (obs, info), step()은
    (next_obs, reward, terminated, truncated, info)를 반환한다.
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

        self.players_hp = np.full(c.num_players, c.player_max_hp, dtype=np.float32)
        self.players_alive = np.ones(c.num_players, dtype=np.bool_)
        self.players_threat = self.rng.uniform(0.15, 0.45, size=c.num_players).astype(np.float32)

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
        if dist > c.area_range:
            mask[7] = False
        if not self._any_player_near_bell():
            mask[9] = False
        if (not in_phase2) or dist > c.phase2_combo_range:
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

        # 멀수록 명중률 하락. 플레이어 회피 확률 반영.
        range_factor = 1.0 - min(1.0, dist / max(1.0, attack_range))
        hit_prob = c.base_hit_prob + 0.25 * range_factor + hit_bonus
        hit_prob -= c.player_dodge_chance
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
            hit_prob -= c.player_dodge_chance * 0.50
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

            to_boss = self.boss_pos - self.players_pos[i]
            dist = float(np.linalg.norm(to_boss))

            # 플레이어는 기본적으로 보스에게 접근하되, 너무 가까우면 살짝 벌어진다.
            if dist > c.player_attack_range * 0.82:
                direction = self._safe_normalize(to_boss)
                self.players_pos[i] += direction * c.player_move_speed * c.dt
            elif dist < c.min_distance_to_player:
                direction = -self._safe_normalize(to_boss)
                self.players_pos[i] += direction * c.player_dodge_speed * 0.35 * c.dt
            else:
                # 원형으로 압박하는 움직임.
                direction = self._safe_normalize(to_boss)
                tangent = np.array([-direction[1], direction[0]], dtype=np.float32)
                side = -1.0 if (i % 2 == 0) else 1.0
                self.players_pos[i] += tangent * side * c.player_move_speed * 0.35 * c.dt

            self.players_pos[i] = self._clamp_point_to_circle(self.players_pos[i])

            # 사거리 안에 있으면 확률적으로 보스 공격.
            dist_after = self._distance_to_player(i)
            if dist_after <= c.player_attack_range and self.rng.random() <= c.player_attack_chance:
                # 가까울수록 피해가 조금 증가.
                pressure = 1.0 - min(1.0, dist_after / max(1.0, c.player_attack_range))
                dealt = c.player_attack_damage * (0.75 + pressure)
                damage_to_boss += dealt
                self.players_threat[i] += c.threat_damage_gain * dealt

            if dist_after <= c.player_pressure_range:
                self.players_threat[i] += c.threat_near_gain

        self.boss_hp = max(0.0, self.boss_hp - damage_to_boss)

        self.players_threat *= c.threat_decay
        self._clamp_threat()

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

        # 2) Selected target summary: 7
        obs.extend(
            [
                self._norm_delta(target_vec[0]),
                self._norm_delta(target_vec[1]),
                self._norm_dist(target_dist),
                self.players_hp[target] / c.player_max_hp,
                self.players_threat[target] / c.threat_max,
                1.0 if self.players_alive[target] else 0.0,
                self._line_of_sight_score(target_dist),
            ]
        )

        # 3) Three players: 3 * 7 = 21
        for i in range(c.num_players):
            vec = self.players_pos[i] - self.boss_pos
            dist = float(np.linalg.norm(vec))
            obs.extend(
                [
                    self._norm_delta(vec[0]),
                    self._norm_delta(vec[1]),
                    self._norm_dist(dist),
                    self.players_hp[i] / c.player_max_hp,
                    self.players_threat[i] / c.threat_max,
                    1.0 if self.players_alive[i] else 0.0,
                    1.0 if i == target else 0.0,
                ]
            )

        # 4) Three bells: 3 * 2 = 6
        # 벨은 보스 기준 상대 위치만 준다. 벨 쿨타임은 Boss self features에 이미 포함됨.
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
            "target_idx": int(self.target_idx),
            "phase2": bool(self._is_phase2()),
        }

    def _select_target(self) -> int:
        alive_indices = np.where(self.players_alive)[0]
        if len(alive_indices) == 0:
            return 0

        scores = []
        for i in alive_indices:
            dist = self._distance_to_player(int(i))
            dist_score = 1.0 - min(1.0, dist / max(1.0, self.cfg.map_radius * 2.0))
            hp_score = 1.0 - (self.players_hp[i] / self.cfg.player_max_hp)
            threat_score = self.players_threat[i] / max(1e-6, self.cfg.threat_max)
            score = threat_score * 0.55 + dist_score * 0.30 + hp_score * 0.15
            scores.append(float(score))

        best_local = int(np.argmax(np.asarray(scores)))
        return int(alive_indices[best_local])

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

    def _line_of_sight_score(self, dist: float) -> float:
        # 아직 구조물/장애물 시뮬레이션은 없으므로 거리 기반 관측 신뢰도로 둔다.
        return 1.0 - min(1.0, float(dist) / max(1.0, self.cfg.map_radius * 2.0))
