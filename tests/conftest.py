from pathlib import Path
import sys
import torch
import pytest
from qvpo import QVPOConfig, QVPOAgent, ReplayBuffer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor/qvpo_official"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch.set_num_threads(1)


def config(**overrides):
    values = dict(actor_hidden_dim=16, critic_hidden_dim=16, time_dim=8, n_timesteps=3,
                  train_sample=4, behavior_sample=2, target_sample=2, eval_sample=4,
                  batch_size=4, n_nets=3, n_quantiles=7, top_quantiles_to_drop_per_net=2)
    return QVPOConfig(**dict(values, **overrides))


def buffer(seed=0):
    b = ReplayBuffer(4, 2, 32, seed=seed)
    for i in range(20):
        b.add([i/20]*4, [0.2, -0.3], -float(i), [(i+1)/20]*4,
              terminated=i%4 == 0, truncated=i%5 == 0)
    return b


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param
