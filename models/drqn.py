# models/drqn.py

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn


class DRQN(nn.Module):
    """
    GRU 기반 Deep Recurrent Q-Network.

    입력 shape:
    - obs: (batch, seq_len, obs_dim)

    출력 shape:
    - q_values: (batch, seq_len, action_dim)
    - hidden: (num_layers, batch, hidden_dim)
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
        rnn_layers: int = 1,
    ) -> None:
        super().__init__()

        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.rnn_layers = int(rnn_layers)

        self.feature = nn.Sequential(
            nn.Linear(self.obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )

        self.rnn = nn.GRU(
            input_size=128,
            hidden_size=self.hidden_dim,
            num_layers=self.rnn_layers,
            batch_first=True,
        )

        self.head = nn.Sequential(
            nn.Linear(self.hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, self.action_dim),
        )

    def forward(
        self,
        obs: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if obs.dim() != 3:
            raise ValueError(f"DRQN expects obs shape (B, T, D), got {tuple(obs.shape)}")
        if obs.size(-1) != self.obs_dim:
            raise ValueError(f"obs_dim mismatch: got {obs.size(-1)}, expected {self.obs_dim}")

        b, t, d = obs.shape
        x = self.feature(obs.reshape(b * t, d))
        x = x.reshape(b, t, -1)
        y, next_hidden = self.rnn(x, hidden)
        q = self.head(y)
        return q, next_hidden

    def initial_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(self.rnn_layers, batch_size, self.hidden_dim, device=device)
