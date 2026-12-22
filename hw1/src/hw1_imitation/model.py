"""Model definitions for Push-T imitation policies."""

from __future__ import annotations

import abc
from typing import Literal, TypeAlias

import torch
from torch import nn, randn_like


class BasePolicy(nn.Module, metaclass=abc.ABCMeta):
    """Base class for action chunking policies."""

    def __init__(self, state_dim: int, action_dim: int, chunk_size: int) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size

    @abc.abstractmethod
    def compute_loss(
        self, state: torch.Tensor, action_chunk: torch.Tensor
    ) -> torch.Tensor:
        """Compute training loss for a batch."""

    @abc.abstractmethod
    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,  # only applicable for flow policy
    ) -> torch.Tensor:
        """Generate a chunk of actions with shape (batch, chunk_size, action_dim)."""


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: tuple, out_dim: int):
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dims[0]), nn.ReLU()]
        for i in range(0, len(hidden_dims) - 1):
            layers.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(hidden_dims[-1], out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class MSEPolicy(BasePolicy):
    """Predicts action chunks with an MSE loss."""

    ### TODO: IMPLEMENT MSEPolicy HERE ###
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        chunk_size: int,
        hidden_dims: tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__(state_dim, action_dim, chunk_size)
        self.model = MLP(state_dim, hidden_dims, action_dim * chunk_size)

    def compute_loss(
        self,
        state: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> torch.Tensor:
        loss = nn.MSELoss()
        pred_actions: torch.Tensor = self.model(state)
        pred_actions = pred_actions.reshape(
            state.shape[0], self.chunk_size, self.action_dim
        )
        data_actions: torch.Tensor = action_chunk
        assert pred_actions.shape == data_actions.shape
        return loss(pred_actions, data_actions) * self.chunk_size * self.action_dim

    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,  # This is for the flow matching.
    ) -> torch.Tensor:
        output_chunk: torch.Tensor = self.model(state)
        return output_chunk.reshape(state.shape[0], self.chunk_size, self.action_dim)


class FlowMatchingPolicy(BasePolicy):
    """Predicts action chunks with a flow matching loss."""

    ### TODO: IMPLEMENT FlowMatchingPolicy HERE ###
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        chunk_size: int,
        hidden_dims: tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__(state_dim, action_dim, chunk_size)
        self.model = MLP(
            state_dim + action_dim * chunk_size + 1,
            # (o_t, A_{t,tau}, tau)
            hidden_dims,
            action_dim * chunk_size,
        )

    def compute_loss(
        self,
        state: torch.Tensor,  # shape: (B, state_dim)
        action_chunk: torch.Tensor,  # shape: (B, chunk_size, action_dim)
    ) -> torch.Tensor:
        batch_size = state.shape[0]  # "B"
        device = state.device

        tau = torch.rand(batch_size, device=device)  # [0,1) by default. Shape: (B, )
        tau = tau.reshape(batch_size, 1, 1)  # reshape to (B, 1, 1)
        A_t_0 = torch.randn_like(action_chunk)  # shape: (B, chunk_size, action_dim)
        A_t_tau = tau * action_chunk + (1 - tau) * A_t_0

        pred_velocity = self.model(
            torch.cat(
                (
                    state,
                    A_t_tau.reshape(batch_size, A_t_tau.shape[1] * A_t_tau.shape[2]),
                    tau.reshape(batch_size, 1),
                ),
                dim=1,
            )
        )  # concatenate over the last dimension, so the shape is (B, total dim)
        pred_velocity = pred_velocity.reshape(
            state.shape[0], self.chunk_size, self.action_dim
        )
        data_velocity: torch.Tensor = action_chunk - A_t_0
        assert pred_velocity.shape == data_velocity.shape

        loss = nn.MSELoss()
        return loss(pred_velocity, data_velocity) * self.action_dim * self.chunk_size

    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,
    ) -> torch.Tensor:
        batch_size = state.shape[0]  # "B"
        device = state.device

        A_t_0 = torch.randn(
            batch_size, self.action_dim * self.chunk_size, device=device
        )
        A_t_tau = A_t_0
        for i in range(num_steps):
            tau = i / num_steps
            tau = torch.full((batch_size, 1), tau, device=device)
            A_t_tau = (
                A_t_tau
                + self.model(torch.cat((state, A_t_tau, tau), dim=1)) / num_steps
            )
        return A_t_tau.reshape(batch_size, self.chunk_size, self.action_dim)


PolicyType: TypeAlias = Literal["mse", "flow"]


def build_policy(
    policy_type: PolicyType,
    *,
    state_dim: int,
    action_dim: int,
    chunk_size: int,
    hidden_dims: tuple[int, ...] = (128, 128),
) -> BasePolicy:
    if policy_type == "mse":
        return MSEPolicy(
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
            hidden_dims=hidden_dims,
        )
    if policy_type == "flow":
        return FlowMatchingPolicy(
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
            hidden_dims=hidden_dims,
        )
    raise ValueError(f"Unknown policy type: {policy_type}")
