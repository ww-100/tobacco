"""Public adapter around the pinned official tensor/update implementation."""
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import random
import numpy as np
import torch

from ._core import QVPO
from .config import QVPOConfig

OFFICIAL_COMMIT = "7f9d9b31274014f6c6d409371874e79733bee26e"


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class _MemoryAdapter:
    def __init__(self, buffer, agent):
        self.buffer, self.agent = buffer, agent

    def sample(self, batch_size):
        a = self.agent
        b = self.buffer.sample(batch_size, device=a.device)
        actions = (b["actions"] - a._bias) / a._scale
        if torch.any(actions.abs() > 1.00001):
            raise ValueError("replay action exceeds configured bounds")
        # Official masks already contain gamma. Time limits continue bootstrap.
        masks = a.config.gamma * (1 - b["terminated"])
        return b["states"], actions, b["rewards"], b["next_states"], masks


class QVPOAgent(QVPO):
    def __init__(self, state_dim, action_dim, max_action=1.0, config=None,
                 *, action_low=None, action_high=None):
        self.config = config or QVPOConfig()
        self.state_dim, self.action_dim = int(state_dim), int(action_dim)
        if min(self.state_dim, self.action_dim) < 1:
            raise ValueError("dimensions must be positive")
        if (action_low is None) != (action_high is None):
            raise ValueError("provide both action_low and action_high")
        low = -np.asarray(max_action) if action_low is None else action_low
        high = np.asarray(max_action) if action_high is None else action_high
        self.action_low = np.broadcast_to(np.asarray(low, np.float32), (action_dim,)).copy()
        self.action_high = np.broadcast_to(np.asarray(high, np.float32), (action_dim,)).copy()
        if not (np.isfinite(self.action_low).all() and np.isfinite(self.action_high).all()
                and np.all(self.action_low < self.action_high)):
            raise ValueError("action bounds must be finite and strictly ordered")
        seed_everything(self.config.seed)
        space = SimpleNamespace(shape=(action_dim,), low=self.action_low, high=self.action_high)
        super().__init__(self.config, state_dim, space, None, torch.device(self.config.device))
        self._scale = torch.as_tensor(self.action_scale, device=self.device)
        self._bias = torch.as_tensor(self.action_bias, device=self.device)
        self.env_steps = 0

    @torch.no_grad()
    def select_action(self, state, evaluate=False, seed=None):
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        single = state.ndim == 1
        if single:
            state = state.unsqueeze(0)
        if state.ndim != 2 or state.shape[1] != self.state_dim or state.shape[0] == 0:
            raise ValueError("state must have shape [state_dim] or [batch, state_dim]")
        if not torch.isfinite(state).all():
            raise ValueError("state must be finite")
        devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        # An explicit evaluation seed does not advance the caller's RNG stream.
        with torch.random.fork_rng(devices=devices, enabled=seed is not None):
            if seed is not None:
                torch.manual_seed(seed)
            count = self.actor.eval_sample if evaluate else self.actor.behavior_sample
            noise = torch.randn((len(state) * count, self.action_dim), device=self.device)
            ratio = 0.0 if evaluate and self.actor.deterministic else self.actor.max_noise_ratio
            action = self._interaction_action_graph(state, noise, tuple(self.actor.model.parameters()),
                                                    tuple(self.critic.parameters()), ratio)
            action = action.clamp(-1, 1) * self._scale + self._bias
        result = action.cpu().numpy()
        return result[0] if single else result

    def update(self, replay_buffer, *, env_steps=None):
        if (replay_buffer.state_dim, replay_buffer.action_dim) != (self.state_dim, self.action_dim):
            raise ValueError("buffer dimensions differ from agent")
        self.env_steps = self.env_steps + 1 if env_steps is None else int(env_steps)
        self.memory = _MemoryAdapter(replay_buffer, self)
        self.train(self.env_steps, 1, self.config.batch_size)
        # Official main.py schedules AFTER the update, using environment steps.
        initial = self.config.entropy_alpha
        self.entropy_alpha = min(initial, max(0.002, initial * (1 - self.env_steps / self.config.total_steps)))
        return dict(self.last_metrics)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(format_version=1, official_commit=OFFICIAL_COMMIT, config=asdict(self.config),
                       state_dim=self.state_dim, action_dim=self.action_dim,
                       action_low=self.action_low, action_high=self.action_high,
                       step=self.step, env_steps=self.env_steps, entropy_alpha=self.entropy_alpha,
                       running_q_mean=self.running_q_mean, running_q_std=self.running_q_std,
                       rng_python=random.getstate(), rng_numpy=np.random.get_state(),
                       rng_torch=torch.get_rng_state(),
                       rng_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
        for key in ("actor", "critic", "actor_target", "critic_target", "actor_optimizer", "critic_optimizer"):
            payload[key] = getattr(self, key).state_dict()
        torch.save(payload, path)

    def load(self, path, *, restore_rng=True):
        # Only load trusted local checkpoints (optimizer/RNG state uses pickle).
        data = torch.load(path, map_location=self.device, weights_only=False)
        if data["format_version"] != 1 or data["official_commit"] != OFFICIAL_COMMIT:
            raise ValueError("unsupported checkpoint provenance or format")
        if (data["state_dim"], data["action_dim"]) != (self.state_dim, self.action_dim):
            raise ValueError("checkpoint dimensions differ")
        if not (np.array_equal(data["action_low"], self.action_low) and
                np.array_equal(data["action_high"], self.action_high)):
            raise ValueError("checkpoint action bounds differ")
        expected, saved = asdict(self.config), data["config"]
        for key in ("device", "compile", "compile_backend", "compile_mode"):
            expected.pop(key, None)
            saved = {k: v for k, v in saved.items() if k != key}
        if expected != saved:
            raise ValueError("checkpoint configuration differs; use from_checkpoint")
        for key in ("actor", "critic", "actor_target", "critic_target", "actor_optimizer", "critic_optimizer"):
            getattr(self, key).load_state_dict(data[key])
        self.step, self.env_steps = data["step"], data["env_steps"]
        self.entropy_alpha = data["entropy_alpha"]
        self.running_q_mean, self.running_q_std = data["running_q_mean"], data["running_q_std"]
        if restore_rng:
            random.setstate(data["rng_python"])
            np.random.set_state(data["rng_numpy"])
            torch.set_rng_state(data["rng_torch"].cpu())
            if torch.cuda.is_available() and len(data["rng_cuda"]) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all([x.cpu() for x in data["rng_cuda"]])
        return self

    @classmethod
    def from_checkpoint(cls, path, device="cpu", restore_rng=True):
        data = torch.load(path, map_location="cpu", weights_only=False)
        cfg = dict(data["config"], device=device, compile=False)
        agent = cls(data["state_dim"], data["action_dim"], config=QVPOConfig(**cfg),
                    action_low=data["action_low"], action_high=data["action_high"])
        return agent.load(path, restore_rng=restore_rng)
