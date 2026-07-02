# trainer/train.py

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None

from agents.replay_buffer import EpisodeReplayBuffer, Transition
from configs.boss_config import BossConfig
from envs.cof_boss_env import CoFBossEnv
from models.drqn import DRQN


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CoF Boss DRQN")
    parser.add_argument("--episodes", type=int, default=3000)
    parser.add_argument("--run-name", type=str, default="cof_boss_v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--save-dir", type=str, default="runs")
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--torch-threads", type=int, default=1)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        print("CUDA를 사용할 수 없어 CPU로 전환함")
        return torch.device("cpu")
    return torch.device(name)


def epsilon_by_episode(cfg: BossConfig, episode_idx: int) -> float:
    progress = min(1.0, episode_idx / max(1, cfg.epsilon_decay_episodes))
    return float(cfg.epsilon_start + progress * (cfg.epsilon_end - cfg.epsilon_start))


def select_action(
    model: DRQN,
    obs: np.ndarray,
    hidden: torch.Tensor | None,
    valid_mask: np.ndarray,
    epsilon: float,
    device: torch.device,
) -> Tuple[int, torch.Tensor | None]:
    valid_indices = np.where(valid_mask)[0]
    if len(valid_indices) == 0:
        return 0, hidden

    # DRQN에서는 랜덤 행동을 고르는 epsilon 단계에서도 observation을 GRU에 통과시켜
    # hidden state를 갱신하는 편이 더 자연스럽다.
    # v0 방식은 epsilon 행동일 때 hidden을 갱신하지 않아 rollout 기억이 끊길 수 있었다.
    model.eval()
    with torch.no_grad():
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).view(1, 1, -1)
        q, next_hidden = model(obs_t, hidden)
        q = q[0, 0]

        if random.random() < epsilon:
            action = int(random.choice(valid_indices.tolist()))
        else:
            mask_t = torch.as_tensor(valid_mask, dtype=torch.bool, device=device)
            q = q.masked_fill(~mask_t, -1.0e9)
            action = int(torch.argmax(q).item())

    return action, next_hidden.detach()


def train_one_batch(
    policy_net: DRQN,
    target_net: DRQN,
    optimizer: torch.optim.Optimizer,
    replay: EpisodeReplayBuffer,
    cfg: BossConfig,
    device: torch.device,
) -> float:
    batch = replay.sample(cfg.batch_size)

    obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=device)
    actions = torch.as_tensor(batch["actions"], dtype=torch.long, device=device)
    rewards = torch.as_tensor(batch["rewards"], dtype=torch.float32, device=device)
    next_obs = torch.as_tensor(batch["next_obs"], dtype=torch.float32, device=device)
    dones = torch.as_tensor(batch["dones"], dtype=torch.float32, device=device)
    next_valid_masks = torch.as_tensor(batch["next_valid_masks"], dtype=torch.bool, device=device)

    policy_net.train()

    q_values, _ = policy_net(obs)
    q_selected = q_values.gather(dim=-1, index=actions.unsqueeze(-1)).squeeze(-1)

    with torch.no_grad():
        next_q_values, _ = target_net(next_obs)
        next_q_values = next_q_values.masked_fill(~next_valid_masks, -1.0e9)
        next_q_max = next_q_values.max(dim=-1).values
        target = rewards + cfg.gamma * (1.0 - dones) * next_q_max

    loss = F.smooth_l1_loss(q_selected, target)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=cfg.grad_clip_norm)
    optimizer.step()

    return float(loss.item())


def evaluate_policy(
    model: DRQN,
    cfg: BossConfig,
    device: torch.device,
    seed: int,
    episodes: int = 5,
) -> Dict[str, float]:
    rewards: List[float] = []
    wins = 0
    boss_deaths = 0
    steps_list: List[int] = []

    model.eval()

    for ep in range(episodes):
        env = CoFBossEnv(cfg, seed=seed + ep)
        obs, _ = env.reset(seed=seed + ep)
        hidden = None
        total_reward = 0.0
        done = False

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

        rewards.append(total_reward)
        steps_list.append(env.step_count)
        if info.get("all_players_dead", False):
            wins += 1
        if info.get("boss_dead", False):
            boss_deaths += 1

    return {
        "eval_reward_mean": float(np.mean(rewards)),
        "eval_reward_std": float(np.std(rewards)),
        "eval_win_rate": float(wins / max(1, episodes)),
        "eval_boss_death_rate": float(boss_deaths / max(1, episodes)),
        "eval_steps_mean": float(np.mean(steps_list)),
    }


def save_checkpoint(
    path: Path,
    model: DRQN,
    optimizer: torch.optim.Optimizer,
    cfg: BossConfig,
    episode: int,
    extra: Dict[str, float] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "episode": int(episode),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": asdict(cfg),
            "extra": extra or {},
        },
        path,
    )


def write_csv_header(path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "episode",
                "epsilon",
                "episode_reward",
                "steps",
                "loss_mean",
                "boss_hp",
                "players_alive",
                "win",
                "boss_dead",
            ]
        )


def append_train_log(path: Path, row: List[object]) -> None:
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(row)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)

    cfg = BossConfig()
    device = resolve_device(args.device)

    run_dir = Path(args.save_dir) / args.run_name
    model_dir = run_dir / "models"
    log_dir = run_dir / "logs"
    run_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    with (run_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)

    env = CoFBossEnv(cfg, seed=args.seed)

    # 시작 단계에서 바로 검증한다. 여기서 터지면 학습하지 않는 게 맞다.
    obs, _ = env.reset(seed=args.seed)
    if obs.shape[0] != cfg.obs_dim:
        raise RuntimeError(f"Initial obs_dim mismatch: got {obs.shape[0]}, expected {cfg.obs_dim}")
    if len(env.valid_action_mask()) != cfg.action_dim:
        raise RuntimeError("valid_action_mask length mismatch")

    policy_net = DRQN(
        obs_dim=cfg.obs_dim,
        action_dim=cfg.action_dim,
        hidden_dim=cfg.hidden_dim,
        rnn_layers=cfg.rnn_layers,
    ).to(device)
    target_net = DRQN(
        obs_dim=cfg.obs_dim,
        action_dim=cfg.action_dim,
        hidden_dim=cfg.hidden_dim,
        rnn_layers=cfg.rnn_layers,
    ).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = torch.optim.Adam(policy_net.parameters(), lr=cfg.lr)
    replay = EpisodeReplayBuffer(capacity=cfg.replay_capacity, seq_len=cfg.seq_len)

    train_log_path = log_dir / "train_log.csv"
    write_csv_header(train_log_path)

    best_eval_reward = -math.inf
    global_train_steps = 0

    iterator = range(1, args.episodes + 1)
    if tqdm is not None:
        iterator = tqdm(iterator, desc="Training CoF Boss DRQN")

    recent_rewards: List[float] = []
    recent_losses: List[float] = []

    for episode in iterator:
        obs, info = env.reset(seed=args.seed + episode)
        hidden = None
        done = False
        episode_reward = 0.0
        episode_transitions: List[Transition] = []
        losses_this_episode: List[float] = []
        epsilon = epsilon_by_episode(cfg, episode)

        while not done:
            valid_mask = env.valid_action_mask()
            action, hidden = select_action(
                model=policy_net,
                obs=obs,
                hidden=hidden,
                valid_mask=valid_mask,
                epsilon=epsilon,
                device=device,
            )

            next_obs, reward, terminated, truncated, info = env.step(action)
            next_valid_mask = env.valid_action_mask()
            done = bool(terminated or truncated)

            episode_transitions.append(
                Transition(
                    obs=obs.copy(),
                    action=int(action),
                    reward=float(reward),
                    next_obs=next_obs.copy(),
                    done=done,
                    valid_mask=valid_mask.copy(),
                    next_valid_mask=next_valid_mask.copy(),
                )
            )

            obs = next_obs
            episode_reward += float(reward)

        replay.push_episode(episode_transitions)

        if len(replay) >= cfg.min_replay_episodes:
            for _ in range(cfg.train_updates_per_episode):
                loss = train_one_batch(policy_net, target_net, optimizer, replay, cfg, device)
                losses_this_episode.append(loss)
                recent_losses.append(loss)
                global_train_steps += 1

                if global_train_steps % cfg.target_update_interval == 0:
                    target_net.load_state_dict(policy_net.state_dict())

        recent_rewards.append(episode_reward)
        if len(recent_rewards) > 100:
            recent_rewards.pop(0)
        if len(recent_losses) > 500:
            recent_losses = recent_losses[-500:]

        loss_mean = float(np.mean(losses_this_episode)) if losses_this_episode else 0.0
        players_alive = int(np.sum(env.players_alive))
        win = bool(info.get("all_players_dead", False))
        boss_dead = bool(info.get("boss_dead", False))

        append_train_log(
            train_log_path,
            [
                episode,
                f"{epsilon:.6f}",
                f"{episode_reward:.6f}",
                env.step_count,
                f"{loss_mean:.6f}",
                f"{env.boss_hp:.3f}",
                players_alive,
                int(win),
                int(boss_dead),
            ],
        )

        if episode % args.log_interval == 0:
            reward_mean = float(np.mean(recent_rewards))
            loss_recent = float(np.mean(recent_losses)) if recent_losses else 0.0
            msg = (
                f"ep={episode} eps={epsilon:.3f} "
                f"reward={episode_reward:.2f} reward100={reward_mean:.2f} "
                f"loss={loss_recent:.4f} boss_hp={env.boss_hp:.1f} alive={players_alive}"
            )
            if tqdm is not None and hasattr(iterator, "set_postfix_str"):
                iterator.set_postfix_str(msg)
            else:
                print(msg)

        if episode % args.eval_interval == 0:
            metrics = evaluate_policy(policy_net, cfg, device, seed=args.seed + 100_000 + episode, episodes=5)
            metrics_path = log_dir / "eval_log.jsonl"
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"episode": episode, **metrics}, ensure_ascii=False) + "\n")

            save_checkpoint(model_dir / "latest.pt", policy_net, optimizer, cfg, episode, metrics)

            if metrics["eval_reward_mean"] > best_eval_reward:
                best_eval_reward = metrics["eval_reward_mean"]
                save_checkpoint(model_dir / "best.pt", policy_net, optimizer, cfg, episode, metrics)

    save_checkpoint(model_dir / "final.pt", policy_net, optimizer, cfg, args.episodes)
    print(f"\nTraining finished. Run directory: {run_dir}")


if __name__ == "__main__":
    main()
