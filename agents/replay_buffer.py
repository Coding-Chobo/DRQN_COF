# agents/replay_buffer.py

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List

import numpy as np


@dataclass
class Transition:
    obs: np.ndarray
    action: int
    reward: float
    next_obs: np.ndarray
    done: bool
    valid_mask: np.ndarray
    next_valid_mask: np.ndarray


class EpisodeReplayBuffer:
    """DRQN 학습용 episode 단위 replay buffer."""

    def __init__(self, capacity: int, seq_len: int) -> None:
        self.capacity = int(capacity)
        self.seq_len = int(seq_len)
        self.episodes: Deque[List[Transition]] = deque(maxlen=self.capacity)

    def __len__(self) -> int:
        return len(self.episodes)

    def push_episode(self, episode: List[Transition]) -> None:
        if len(episode) == 0:
            return
        self.episodes.append(episode)

    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        if len(self.episodes) == 0:
            raise RuntimeError("ReplayBuffer is empty")

        batch_size = int(batch_size)
        sampled = []

        for _ in range(batch_size):
            ep = random.choice(self.episodes)

            if len(ep) >= self.seq_len:
                start = random.randint(0, len(ep) - self.seq_len)
                seq = ep[start : start + self.seq_len]
                pad_len = 0
            else:
                seq = ep[:]
                pad_len = self.seq_len - len(seq)

            if pad_len > 0:
                last = seq[-1]
                pad_transition = Transition(
                    obs=last.next_obs,
                    action=0,
                    reward=0.0,
                    next_obs=last.next_obs,
                    done=True,
                    valid_mask=last.next_valid_mask,
                    next_valid_mask=last.next_valid_mask,
                )
                seq = seq + [pad_transition for _ in range(pad_len)]

            sampled.append(seq)

        obs = np.stack([[tr.obs for tr in seq] for seq in sampled]).astype(np.float32)
        actions = np.asarray([[tr.action for tr in seq] for seq in sampled], dtype=np.int64)
        rewards = np.asarray([[tr.reward for tr in seq] for seq in sampled], dtype=np.float32)
        next_obs = np.stack([[tr.next_obs for tr in seq] for seq in sampled]).astype(np.float32)
        dones = np.asarray([[tr.done for tr in seq] for seq in sampled], dtype=np.float32)
        valid_masks = np.stack([[tr.valid_mask for tr in seq] for seq in sampled]).astype(np.bool_)
        next_valid_masks = np.stack([[tr.next_valid_mask for tr in seq] for seq in sampled]).astype(np.bool_)

        return {
            "obs": obs,
            "actions": actions,
            "rewards": rewards,
            "next_obs": next_obs,
            "dones": dones,
            "valid_masks": valid_masks,
            "next_valid_masks": next_valid_masks,
        }
