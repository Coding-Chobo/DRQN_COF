# tools/analyze_policy.py

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


from configs.boss_config import BossConfig
from envs.cof_boss_env import CoFBossEnv
from models.drqn import DRQN
from trainer.train import select_action, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze CoF Boss DRQN policy behavior")

    parser.add_argument("--checkpoint", type=str, default="", help="모델 checkpoint 경로")
    parser.add_argument("--episodes", type=int, default=100, help="평가 episode 수")
    parser.add_argument("--seed", type=int, default=1234, help="랜덤 seed")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--mode", type=str, default="both", choices=["model", "random", "both"])
    parser.add_argument("--out", type=str, default="", help="결과 JSON 저장 경로")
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
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"checkpoint 파일을 찾을 수 없음: {checkpoint_path}")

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


def select_random_valid_action(valid_mask: np.ndarray) -> int:
    valid_mask = np.asarray(valid_mask, dtype=np.bool_)
    valid_indices = np.where(valid_mask)[0]

    if len(valid_indices) == 0:
        raise RuntimeError("선택 가능한 valid action이 0개임")

    return int(random.choice(valid_indices.tolist()))


def run_policy(
    policy_name: str,
    cfg: BossConfig,
    episodes: int,
    seed: int,
    device: torch.device,
    model: Optional[DRQN] = None,
) -> Dict:
    action_counter: Counter[int] = Counter()
    target_counter: Counter[int] = Counter()
    invalid_selected_count = 0

    episode_rows: List[Dict] = []

    for ep in range(episodes):
        env = CoFBossEnv(cfg, seed=seed + ep)
        obs, _ = env.reset(seed=seed + ep)

        hidden = None
        done = False
        total_reward = 0.0
        last_info: Dict = {}

        while not done:
            valid_mask = np.asarray(env.valid_action_mask(), dtype=np.bool_)

            if policy_name == "model":
                if model is None:
                    raise RuntimeError("model policy를 실행하려면 model이 필요함")

                action, hidden = select_action(
                    model=model,
                    obs=obs,
                    hidden=hidden,
                    valid_mask=valid_mask,
                    epsilon=0.0,
                    device=device,
                )

            elif policy_name == "random":
                action = select_random_valid_action(valid_mask)

            else:
                raise ValueError(f"알 수 없는 policy_name: {policy_name}")

            if action < 0 or action >= cfg.action_dim or not valid_mask[action]:
                invalid_selected_count += 1

            action_counter[int(action)] += 1
            target_counter[int(env.target_idx)] += 1

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            done = bool(terminated or truncated)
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

    total_actions = sum(action_counter.values())
    total_targets = sum(target_counter.values())

    action_usage = []
    for action_id, action_name in enumerate(cfg.action_names):
        count = int(action_counter.get(action_id, 0))
        ratio = float(count / total_actions) if total_actions > 0 else 0.0
        action_usage.append({"action_id": action_id, "action_name": action_name, "count": count, "ratio": ratio})

    target_usage = []
    for player_id, player_name in enumerate(cfg.player_names):
        count = int(target_counter.get(player_id, 0))
        ratio = float(count / total_targets) if total_targets > 0 else 0.0
        target_usage.append({"player_id": player_id, "player_name": player_name, "count": count, "ratio": ratio})

    summary = {
        "policy": policy_name,
        "episodes": episodes,
        "reward_mean": float(np.mean([r["reward"] for r in episode_rows])),
        "reward_std": float(np.std([r["reward"] for r in episode_rows])),
        "steps_mean": float(np.mean([r["steps"] for r in episode_rows])),
        "boss_hp_mean": float(np.mean([r["boss_hp"] for r in episode_rows])),
        "win_rate": float(np.mean([1.0 if r["win"] else 0.0 for r in episode_rows])),
        "boss_death_rate": float(np.mean([1.0 if r["boss_dead"] else 0.0 for r in episode_rows])),
        "total_actions": int(total_actions),
        "invalid_selected_count": int(invalid_selected_count),
    }

    return {"summary": summary, "action_usage": action_usage, "target_usage": target_usage, "episodes": episode_rows}


def print_result(result: Dict) -> None:
    summary = result["summary"]
    action_usage = result["action_usage"]
    target_usage = result["target_usage"]

    print("\n" + "=" * 80)
    print(f"Policy: {summary['policy']}")
    print("=" * 80)

    print("\n[Summary]")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    print("\n[Action Usage]")
    print(f"{'ID':>3} | {'Action':<20} | {'Count':>8} | {'Ratio':>8}")
    print("-" * 52)
    for item in action_usage:
        ratio_percent = item["ratio"] * 100.0
        print(f"{item['action_id']:>3} | {item['action_name']:<20} | {item['count']:>8} | {ratio_percent:>7.2f}%")

    print("\n[Target Usage]")
    print(f"{'ID':>3} | {'Player':<10} | {'Count':>8} | {'Ratio':>8}")
    print("-" * 44)
    for item in target_usage:
        ratio_percent = item["ratio"] * 100.0
        print(f"{item['player_id']:>3} | {item['player_name']:<10} | {item['count']:>8} | {ratio_percent:>7.2f}%")

    print("=" * 80)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)

    cfg = BossConfig()
    device = resolve_device(args.device)

    results: Dict[str, Dict] = {}
    model: Optional[DRQN] = None

    if args.mode in ["model", "both"]:
        if not args.checkpoint:
            raise ValueError("--mode model 또는 both에서는 --checkpoint가 필요함")

        model = load_model(Path(args.checkpoint), cfg, device)
        model_result = run_policy("model", cfg, args.episodes, args.seed, device, model=model)
        results["model"] = model_result
        print_result(model_result)

    if args.mode in ["random", "both"]:
        random_result = run_policy("random", cfg, args.episodes, args.seed, device, model=None)
        results["random"] = random_result
        print_result(random_result)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\nsaved: {out_path}")


if __name__ == "__main__":
    main()
