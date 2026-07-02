# tools/smoke_test_env.py

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from configs.boss_config import BossConfig
from envs.cof_boss_env import CoFBossEnv


def select_action(env: CoFBossEnv) -> int:
    mask = np.asarray(env.valid_action_mask(), dtype=np.bool_)
    valid_actions = np.where(mask)[0]
    if len(valid_actions) == 0:
        raise RuntimeError("valid_action_mask() 결과 유효 행동이 0개임")
    return int(random.choice(valid_actions.tolist()))


def main() -> None:
    cfg = BossConfig()
    env = CoFBossEnv(cfg, seed=42)

    print("=" * 80)
    print("CoF Boss Env Smoke Test")
    print("=" * 80)

    obs, info = env.reset(seed=42)
    print(f"reset obs shape: {obs.shape}")
    print(f"env.obs_dim: {env.obs_dim}")
    print(f"action_dim: {env.action_dim}")
    print(f"valid mask shape: {env.valid_action_mask().shape}")

    if obs.shape[0] != env.obs_dim:
        raise RuntimeError(f"obs_dim mismatch: obs={obs.shape[0]}, env.obs_dim={env.obs_dim}")

    total_reward = 0.0

    for ep in range(3):
        obs, info = env.reset(seed=42 + ep)
        done = False
        print(f"\n[Episode {ep + 1}] start")

        for step in range(300):
            action = select_action(env)
            next_obs, reward, terminated, truncated, info = env.step(action)

            if next_obs.shape[0] != env.obs_dim:
                raise RuntimeError(
                    f"step obs_dim mismatch: step={step}, obs={next_obs.shape[0]}, env.obs_dim={env.obs_dim}"
                )

            total_reward += float(reward)
            done = bool(terminated or truncated)

            if step % 50 == 0:
                print(
                    f"  step={step:03d}, action={action}, reward={reward:.4f}, "
                    f"boss_hp={info['boss_hp']:.1f}, alive={sum(info['players_alive'])}"
                )

            if done:
                print(f"  episode ended at step={step}, info={info}")
                break

        if not done:
            print("  episode reached smoke-test step limit")

    print("\nSmoke test finished successfully")
    print(f"total_reward: {total_reward:.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
