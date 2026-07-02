# configs/boss_config.py

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class BossConfig:
    """
    CoF Boss DRQN v1_roles 설정.

    v0_simple_env에서 확인된 문제:
    - 플레이어 3명이 사실상 같은 더미 AI였다.
    - 보스가 너무 쉽게 승리했다.
    - Terra/Gideon/Kallari의 역할 차이가 관측/행동에 반영되지 않았다.

    v1_roles 목표:
    - 보스 action 11개는 유지한다.
    - 플레이어 3명을 Terra/Gideon/Kallari로 고정한다.
    - 각 플레이어의 역할, 선호 거리, 공격 사거리, 공격 성향, 이동기 준비 여부를 반영한다.
    - 스킬 전체 구현은 아직 하지 않는다. 대표 이동성/전투 성향만 추상화한다.
    """

    # ------------------------------------------------------------------
    # Environment shape
    # ------------------------------------------------------------------
    obs_dim: int = 59
    action_dim: int = 11
    num_players: int = 3
    num_bells: int = 3

    action_names: List[str] = field(
        default_factory=lambda: [
            "Idle",
            "MoveTowardTarget",
            "MoveAwayFromTarget",
            "StrafeLeft",
            "StrafeRight",
            "BasicArrow",
            "PiercingShot",
            "Q_AreaAttack",
            "BackStep",
            "BellRing",
            "Phase2Combo",
        ]
    )

    # ------------------------------------------------------------------
    # Player identity / role
    # Player index is fixed:
    # 0 = Terra   : tank / melee pressure / ally protection direction
    # 1 = Gideon  : ranged / AoE / debuff direction
    # 2 = Kallari : assassin / mobility / invincible direction
    # ------------------------------------------------------------------
    player_names: Tuple[str, str, str] = ("Terra", "Gideon", "Kallari")
    player_roles: Tuple[str, str, str] = ("tank_melee", "ranged_aoe", "assassin_mobility")

    # Simulation-scaled HP. 실제 UE 기본값 100과 1:1 매칭하지 않고,
    # Python 전투 길이/학습 안정성을 위해 상대 스케일로 둔다.
    player_max_hps: Tuple[float, float, float] = (420.0, 320.0, 300.0)

    # ------------------------------------------------------------------
    # Map
    # ------------------------------------------------------------------
    map_radius: float = 2200.0
    boss_spawn_radius: float = 150.0
    player_spawn_min_radius: float = 850.0
    player_spawn_max_radius: float = 1700.0
    bell_radius: float = 1050.0

    # ------------------------------------------------------------------
    # Episode
    # ------------------------------------------------------------------
    max_steps: int = 520
    dt: float = 1.0

    # ------------------------------------------------------------------
    # Boss health / movement
    # ------------------------------------------------------------------
    boss_max_hp: float = 1000.0
    boss_move_speed: float = 95.0
    boss_strafe_speed: float = 85.0
    boss_backstep_distance: float = 210.0

    # ------------------------------------------------------------------
    # Player role movement
    # ------------------------------------------------------------------
    player_move_speeds: Tuple[float, float, float] = (68.0, 58.0, 84.0)
    player_dodge_speed: float = 220.0

    # Role-specific dodge chance against boss attacks.
    # Terra는 단단하지만 둔함, Gideon은 백대쉬, Kallari는 고기동이라 회피 확률이 높다.
    player_dodge_chances: Tuple[float, float, float] = (0.08, 0.14, 0.24)

    # v0 compatibility / fallback.
    player_dodge_chance: float = 0.12

    # Preferred combat distance per role.
    # Terra: close, Gideon: long range, Kallari: mid range.
    player_preferred_min_ranges: Tuple[float, float, float] = (180.0, 900.0, 480.0)
    player_preferred_max_ranges: Tuple[float, float, float] = (430.0, 1400.0, 900.0)
    min_distance_to_player: float = 130.0

    # Role-specific attack values.
    player_attack_ranges: Tuple[float, float, float] = (380.0, 1400.0, 780.0)
    player_attack_damages: Tuple[float, float, float] = (8.8, 7.4, 9.6)
    player_attack_chances: Tuple[float, float, float] = (0.62, 0.72, 0.56)
    player_pressure_ranges: Tuple[float, float, float] = (520.0, 1450.0, 850.0)

    # v0 compatibility / fallback.
    player_attack_range: float = 760.0
    player_attack_damage: float = 6.5
    player_attack_chance: float = 0.58
    player_pressure_range: float = 950.0
    player_move_speed: float = 65.0

    # Role-specific mobility abstraction.
    # TerraDash: 800 / 0.25 / CD 5 from UE info, but distance is scaled down per sim step.
    # Gideon BackDash: backward 420 from UE info.
    # Kallari mobility: backflip/blink direction, UltA 1800 is not fully implemented in v1.
    player_mobility_cooldowns: Tuple[int, int, int] = (5, 7, 6)
    player_mobility_distances: Tuple[float, float, float] = (260.0, 420.0, 360.0)
    player_mobility_chances: Tuple[float, float, float] = (0.32, 0.55, 0.38)

    # Target selection role bias.
    player_role_threat_biases: Tuple[float, float, float] = (0.16, 0.22, 0.20)

    # ------------------------------------------------------------------
    # Boss attack values
    # ------------------------------------------------------------------
    basic_damage: float = 26.0
    basic_range: float = 1300.0
    basic_cooldown: int = 2

    piercing_damage: float = 44.0
    piercing_range: float = 1650.0
    piercing_cooldown: int = 5

    area_damage: float = 34.0
    area_range: float = 520.0
    area_cooldown: int = 7

    bell_damage: float = 38.0
    bell_range: float = 620.0
    bell_cooldown: int = 9

    phase2_combo_damage: float = 70.0
    phase2_combo_range: float = 780.0
    phase2_combo_cooldown: int = 11

    # ------------------------------------------------------------------
    # Hit probability
    # ------------------------------------------------------------------
    base_hit_prob: float = 0.76
    piercing_hit_bonus: float = 0.12
    area_hit_bonus: float = 0.08
    min_hit_prob: float = 0.08
    max_hit_prob: float = 0.95

    # ------------------------------------------------------------------
    # Phase / target / threat
    # ------------------------------------------------------------------
    phase2_threshold: float = 0.50
    threat_decay: float = 0.94
    threat_damage_gain: float = 0.020
    threat_near_gain: float = 0.035
    threat_target_bonus: float = 0.18
    threat_max: float = 5.0

    # ------------------------------------------------------------------
    # Reward
    # v1에서는 플레이어가 강해졌으므로 보스 피격 패널티를 조금 키운다.
    # ------------------------------------------------------------------
    reward_damage_to_player: float = 0.028
    reward_player_kill: float = 7.0
    reward_all_players_dead: float = 18.0
    reward_damage_to_boss: float = -0.055
    reward_boss_dead: float = -25.0
    reward_invalid_action: float = -1.0
    reward_step: float = -0.010
    reward_good_distance: float = 0.015
    reward_phase2_action: float = 0.10
    reward_bell_hit: float = 0.45

    # ------------------------------------------------------------------
    # Training defaults
    # ------------------------------------------------------------------
    gamma: float = 0.99
    lr: float = 1e-4
    batch_size: int = 8
    seq_len: int = 8
    replay_capacity: int = 5000
    min_replay_episodes: int = 20
    train_steps_per_env_step: int = 0
    train_updates_per_episode: int = 1
    target_update_interval: int = 250
    grad_clip_norm: float = 1.0

    epsilon_start: float = 1.0
    epsilon_end: float = 0.08
    epsilon_decay_episodes: int = 2200

    # v1부터는 관측 차원이 커졌으므로 128을 기본값으로 둔다.
    hidden_dim: int = 128
    rnn_layers: int = 1

    # Bell positions are normalized from bell_radius at reset.
    bell_angles_deg: Tuple[float, float, float] = (90.0, 210.0, 330.0)
