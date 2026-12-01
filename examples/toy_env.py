import copy
import numpy as np

# 纯 NumPy 模拟环境，无需 MuJoCo；用于检查训练链路，不用于论文性能对比。

class ToyEnv:
    """Two-dimensional damped position control; 20-step time limit."""
    state_dim, action_dim, horizon = 4, 2, 20
    # 两个动作分量都限制在 [-1, 1]。
    action_low = -np.ones(2, dtype=np.float32)
    action_high = np.ones(2, dtype=np.float32)

    def __init__(self, seed=0):
        # 环境使用独立随机数生成器；目标是平面上的固定位置。
        self.rng = np.random.default_rng(seed)
        self.target = np.array([0.5, -0.5], np.float32)
        self.reset()

    def reset(self, seed=None):
        # 显式 seed 会重建随机序列；不传 seed 则沿用当前 RNG 状态。
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        # 状态排列为 [x, y, vx, vy]，位置和速度都在此随机初始化。
        self.state = self.rng.uniform(-0.5, 0.5, size=4).astype(np.float32)
        self.steps = 0
        # 返回副本，防止调用方修改观测时意外改写环境内部状态。
        return self.state.copy(), {}

    def step(self, action):
        # 先校验动作形状、有限性和范围；达到时间上限后必须先 reset。
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (2,) or not np.isfinite(action).all() or np.any(np.abs(action) > 1.00001):
            raise ValueError("invalid action")
        if self.steps >= self.horizon:
            raise RuntimeError("reset required after truncation")
        # 状态转移：速度保留 80% 惯性并加入控制量，再用新速度更新位置。
        velocity = 0.8 * self.state[2:] + 0.2 * action
        position = self.state[:2] + 0.1 * velocity
        self.state = np.concatenate([position, velocity]).astype(np.float32)
        # 奖励 = -(位置误差平方和 + 0.05 × 动作平方和)，越接近 0 越好。
        reward = -float(np.square(position - self.target).sum() + 0.05 * np.square(action).sum())
        self.steps += 1
        # terminated 始终 False；第 20 步 truncated=True，表示时间限制而非任务终止。
        # 区分这两个标记，能让智能体在时间截断时仍进行价值 bootstrap。
        return self.state.copy(), reward, False, self.steps == self.horizon, {}

    def state_dict(self):
        # 环境快照包含 RNG，恢复后才能延续相同的随机轨迹。
        return dict(state=self.state.copy(), steps=self.steps, rng=copy.deepcopy(self.rng.bit_generator.state))

    def load_state_dict(self, data):
        # 与训练器检查点配合恢复；copy 避免与检查点数组共享可变状态。
        self.state, self.steps = data["state"].copy(), data["steps"]
        self.rng.bit_generator.state = data["rng"]
