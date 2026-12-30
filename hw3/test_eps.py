from collections import Counter

import numpy as np
import torch
from agents.dqn_agent import DQNAgent
from infrastructure import pytorch_util as ptu
from torch import nn

NUM_ACTIONS = 4
N = 3000


class FixedQ(nn.Module):
    """不管输入什么，都让动作 best 的 Q 值最大。"""

    def __init__(self, best: int):
        super().__init__()
        q = torch.zeros(NUM_ACTIONS)
        q[best] = 1.0
        self.q = nn.Parameter(q)

    def forward(self, obs):
        return self.q.expand(obs.shape[0], -1)


def make_agent(best: int) -> DQNAgent:
    return DQNAgent(
        observation_shape=(3,),
        num_actions=NUM_ACTIONS,
        make_critic=lambda obs_shape, n: FixedQ(best).to(ptu.device),
        make_optimizer=lambda params: torch.optim.Adam(params, lr=1e-3),
        make_lr_schedule=lambda opt: torch.optim.lr_scheduler.ConstantLR(
            opt, factor=1.0
        ),
        discount=0.99,
        target_update_period=1,
    )


ptu.init_gpu(use_gpu=True, gpu_id=0)
torch.manual_seed(0)
obs = np.zeros(3, dtype=np.float32)
all_ok = True

for best in range(NUM_ACTIONS):
    agent = make_agent(best)
    for eps in (0.0, 0.1, 1.0):
        counts = Counter(agent.get_action(obs, eps) for _ in range(N))
        ok = all(0 <= a < NUM_ACTIONS for a in counts)  # 没有越界
        for a in range(NUM_ACTIONS):
            expected = 1 - eps if a == best else eps / (NUM_ACTIONS - 1)
            ok = ok and abs(counts[a] / N - expected) < 0.04
        all_ok = all_ok and ok
        print(
            f"best={best} eps={eps}: {dict(sorted(counts.items()))} {'OK' if ok else 'FAIL'}"
        )

print("全部通过" if all_ok else "有问题，看上面的 FAIL")
