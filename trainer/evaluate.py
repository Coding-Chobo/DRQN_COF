# trainer/evaluate.py

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from configs.boss_config import BossConfig
from envs.cof_boss_env import CoFBossEnv
from models.drqn import DRQN
from trainer.train import select_action, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate CoF Boss DRQN")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--out", type=str, default="")
    parser.add_argument("--torch-threads", type=int, default=1)
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        print("CUDA를 사용할 수 없어 CPU로 전환함")
        return torch.device("cpu")
    return torch.device(name)


def load_model(checkpoint_path: Path, cfg: BossConfig, device: torch.device) -> DRQN:
    model = DRQN(
        obs_dim=cfg.obs_dim,
        action_dim=cfg.action_dim,
        hidden_dim=cfg.hidden_dim,
        rnn_layers=cfg.rnn_layers,
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state)
    model.eval()
    return model


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)

    cfg = BossConfig()
    device = resolve_device(args.device)
    checkpoint_path = Path(args.checkpoint)

    model = load_model(checkpoint_path, cfg, device)

    episode_rows: List[Dict[str, float]] = []

    for ep in range(args.episodes):
        env = CoFBossEnv(cfg, seed=args.seed + ep)
        obs, _ = env.reset(seed=args.seed + ep)
        hidden = None
        done = False
        total_reward = 0.0
        last_info = {}

        while not done:
            valid_mask = env.valid_action_mask()
            action, hidden = select_action(
                model=model,
                obs=obs,
                hidden=hidden,
                valid_mask=valid_mask,
                epsilon=0.0,
                device=device,
            )
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
            last_info = info

        row = {
            "episode": ep + 1,
            "reward": float(total_reward),
            "steps": int(env.step_count),
            "boss_hp": float(env.boss_hp),
            "players_alive": int(np.sum(env.players_alive)),
            "win": bool(last_info.get("all_players_dead", False)),
            "boss_dead": bool(last_info.get("boss_dead", False)),
        }
        episode_rows.append(row)
        print(row)

    summary = {
        "episodes": args.episodes,
        "reward_mean": float(np.mean([r["reward"] for r in episode_rows])),
        "reward_std": float(np.std([r["reward"] for r in episode_rows])),
        "steps_mean": float(np.mean([r["steps"] for r in episode_rows])),
        "win_rate": float(np.mean([1.0 if r["win"] else 0.0 for r in episode_rows])),
        "boss_death_rate": float(np.mean([1.0 if r["boss_dead"] else 0.0 for r in episode_rows])),
    }

    print("\nSummary")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump({"summary": summary, "episodes": episode_rows}, f, ensure_ascii=False, indent=2)
        print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
