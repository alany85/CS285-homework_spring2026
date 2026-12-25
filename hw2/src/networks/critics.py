import itertools

import numpy as np
import torch
from infrastructure import pytorch_util as ptu
from torch import distributions, nn, optim
from torch.nn import functional as F


class ValueCritic(nn.Module):
    """Value network, which takes an observation and outputs a value for that observation."""

    def __init__(
        self,
        ob_dim: int,
        n_layers: int,
        layer_size: int,
        learning_rate: float,
    ):
        super().__init__()

        self.network = ptu.build_mlp(
            input_size=ob_dim,
            output_size=1,
            n_layers=n_layers,
            size=layer_size,
        ).to(ptu.device)

        self.optimizer = optim.Adam(
            self.network.parameters(),
            learning_rate,
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # TODO: implement the forward pass of the critic network

        # 没想出来的是，这里输出的到底是不是直接就是我们想要的结果。
        # 我们想要一个相对于每个状态有一个数字=reward-to-go。那它可以是。
        avg_rtg: torch.Tensor = self.network(obs)
        # Yea the network outputs a (B, 1), we need to squeeze to (B,)
        return torch.squeeze(avg_rtg, dim=-1)

    def update(self, obs: np.ndarray, q_values: np.ndarray) -> dict:
        obs: torch.Tensor = ptu.from_numpy(obs)
        q_values: torch.Tensor = ptu.from_numpy(q_values)

        # TODO: compute the loss using the observations and q_values
        mse = nn.MSELoss()
        values = self.forward(obs)
        assert values.shape == q_values.shape
        loss = mse(q_values, values)

        # TODO: perform an optimizer step
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return {
            "Baseline Loss": loss.item(),
        }
