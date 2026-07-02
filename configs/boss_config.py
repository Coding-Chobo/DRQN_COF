# configs/boss_config.py

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class BossConfig:
    """
    CoF Boss DRQN 환경/학습 공통 설정.

    핵심 고정값:
    - 플레이어 3명
    - 원형 맵
    - 벨 3개
    - 행동 11개
    - 관측 차원 44개
    """

    # ------------------------------------------------------------------
    # Environment shape
    # ------------------------------------------------------------------
    obs_dim: int = 44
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
    max_steps: int = 450
    dt: float = 1.0

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------
    boss_max_hp: float = 1000.0
    player_max_hp: float = 300.0

    # ------------------------------------------------------------------
    # Movement
    # ------------------------------------------------------------------
    boss_move_speed: float = 95.0
    boss_strafe_speed: float = 85.0
    boss_backstep_distance: float = 210.0
    player_move_speed: float = 65.0
    player_dodge_speed: float = 220.0
    player_dodge_chance: float = 0.12
    min_distance_to_player: float = 130.0

    # ------------------------------------------------------------------
    # Boss attack values
    # ------------------------------------------------------------------
    basic_damage: float = 28.0
    basic_range: float = 1300.0
    basic_cooldown: int = 2

    piercing_damage: float = 48.0
    piercing_range: float = 1650.0
    piercing_cooldown: int = 5

    area_damage: float = 38.0
    area_range: float = 520.0
    area_cooldown: int = 7

    bell_damage: float = 42.0
    bell_range: float = 620.0
    bell_cooldown: int = 9

    phase2_combo_damage: float = 75.0
    phase2_combo_range: float = 780.0
    phase2_combo_cooldown: int = 11

    # ------------------------------------------------------------------
    # Player attack values
    # ------------------------------------------------------------------
    player_attack_range: float = 760.0
    player_attack_damage: float = 6.5
    player_attack_chance: float = 0.58
    player_pressure_range: float = 950.0

    # ------------------------------------------------------------------
    # Hit probability
    # ------------------------------------------------------------------
    base_hit_prob: float = 0.78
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
    # ------------------------------------------------------------------
    reward_damage_to_player: float = 0.030
    reward_player_kill: float = 7.0
    reward_all_players_dead: float = 18.0
    reward_damage_to_boss: float = -0.045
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

    hidden_dim: int = 64
    rnn_layers: int = 1

    # Bell positions are normalized from bell_radius at reset.
    bell_angles_deg: Tuple[float, float, float] = (90.0, 210.0, 330.0)
