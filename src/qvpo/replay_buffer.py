"""Ring buffer in environment action units; independent of any simulator."""
import copy
import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, state_dim, action_dim, capacity=100_000, seed=0):
        self.state_dim, self.action_dim = int(state_dim), int(action_dim)
        self.capacity = int(capacity)
        if min(self.state_dim, self.action_dim, self.capacity) < 1:
            raise ValueError("dimensions and capacity must be positive")
        self.rng = np.random.default_rng(seed)
        self.position = self.size = 0
        self.data = {k: np.empty((self.capacity, d), dtype=np.float32) for k, d in
                     (("states", state_dim), ("actions", action_dim), ("rewards", 1),
                      ("next_states", state_dim), ("terminated", 1), ("truncated", 1))}

    def __len__(self):
        return self.size

    def add(self, state, action, reward, next_state, terminated=False, truncated=False):
        values = (state, action, [reward], next_state, [terminated], [truncated])
        checked = []
        for (key, array), value in zip(self.data.items(), values):
            value = np.asarray(value, dtype=np.float32)
            if value.shape != array.shape[1:] or not np.isfinite(value).all():
                raise ValueError(f"invalid {key} shape or nonfinite value")
            checked.append(value)
        for array, value in zip(self.data.values(), checked):
            array[self.position] = value
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, device="cpu"):
        if not self.size or batch_size < 1:
            raise ValueError("sampling requires nonempty buffer and positive batch size")
        indices = self.rng.integers(self.size, size=batch_size)
        return {k: torch.as_tensor(v[indices], device=device) for k, v in self.data.items()}

    def state_dict(self):
        return dict(state_dim=self.state_dim, action_dim=self.action_dim, capacity=self.capacity,
                    position=self.position, size=self.size, rng=copy.deepcopy(self.rng.bit_generator.state),
                    data={k: v[:self.size].copy() for k, v in self.data.items()})

    def load_state_dict(self, state):
        if (self.state_dim, self.action_dim, self.capacity) != tuple(state[k] for k in
                ("state_dim", "action_dim", "capacity")):
            raise ValueError("incompatible replay buffer")
        self.position, self.size = state["position"], state["size"]
        self.rng.bit_generator.state = state["rng"]
        for key in self.data:
            self.data[key][:self.size] = state["data"][key]
