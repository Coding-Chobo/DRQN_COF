# Observation Spec v1_roles

`obs_dim = 59`

## 0~9: Boss self features

| Index | Feature |
|---:|---|
| 0 | boss_x_norm |
| 1 | boss_y_norm |
| 2 | boss_hp_norm |
| 3 | phase2_flag |
| 4 | basic_cooldown_norm |
| 5 | piercing_cooldown_norm |
| 6 | area_cooldown_norm |
| 7 | bell_cooldown_norm |
| 8 | combo_cooldown_norm |
| 9 | step_progress_norm |

## 10~19: Selected target summary

| Index | Feature |
|---:|---|
| 10 | target_dx_norm |
| 11 | target_dy_norm |
| 12 | target_distance_norm |
| 13 | target_hp_norm |
| 14 | target_threat_norm |
| 15 | target_alive_flag |
| 16 | target_is_tank |
| 17 | target_is_ranged |
| 18 | target_is_assassin |
| 19 | target_mobility_ready |

## 20~52: Players, 11 features each

Player 0 = Terra, Player 1 = Gideon, Player 2 = Kallari.

Per-player feature order:

| Local Offset | Feature |
|---:|---|
| 0 | player_dx_norm |
| 1 | player_dy_norm |
| 2 | player_distance_norm |
| 3 | player_hp_norm |
| 4 | player_threat_norm |
| 5 | player_alive_flag |
| 6 | is_current_target |
| 7 | is_tank |
| 8 | is_ranged |
| 9 | is_assassin |
| 10 | mobility_ready |

Ranges:

- Player 0 Terra: indices 20~30
- Player 1 Gideon: indices 31~41
- Player 2 Kallari: indices 42~52

## 53~58: Bell relative positions

| Index | Feature |
|---:|---|
| 53 | bell_0_dx_norm |
| 54 | bell_0_dy_norm |
| 55 | bell_1_dx_norm |
| 56 | bell_1_dy_norm |
| 57 | bell_2_dx_norm |
| 58 | bell_2_dy_norm |
