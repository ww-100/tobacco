"""Functional integration run, not a reproduction of paper performance."""
# 调试入口：可直接运行此文件，也可在项目根目录使用 python -m examples.train_toy。
# 数据主线：state → action → 环境转移 → replay → 网络更新 → 下一步 state。
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from qvpo import QVPOAgent, QVPOConfig, ReplayBuffer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "toy.json"
if not __package__:
    # 按文件启动时，Python 将 examples 目录放在导入路径中，需要补上它的父目录。
    sys.path.insert(0, str(PROJECT_ROOT))
from examples.toy_env import ToyEnv


def run(config_path=DEFAULT_CONFIG, device="cpu", output="outputs/toy", resume=None, stop_at=None):
    # 小型示例限制 CPU 线程数；配置文件提供网络/采样参数，device 由命令行覆盖。
    torch.set_num_threads(1)
    # 读取QVPO配置， 隐藏维度、batch_size等等
    cfg = QVPOConfig(**dict(json.loads(Path(config_path).read_text()), device=device))
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    # 状态为 [x, y, vx, vy]，形状 (4,)；动作为二维控制量，形状 (2,)。
    env = ToyEnv(cfg.seed)
    agent = QVPOAgent(4, 2, config=cfg)
    replay = ReplayBuffer(4, 2, capacity=10000, seed=cfg.seed)
    # reset 返回初始观测与附加信息；本例不使用附加信息。
    state, _ = env.reset(seed=cfg.seed)
    start, returns, episode_return = 0, [], 0.0
    if resume:
        # 恢复模型/优化器/RNG，以及经验池、环境和回报，继续同一条训练轨迹。
        agent.load(Path(resume) / "checkpoint.pt")
        saved = torch.load(Path(resume) / "trainer.pt", weights_only=False)
        replay.load_state_dict(saved["replay"])
        env.load_state_dict(saved["env"])
        state, start = env.state.copy(), agent.env_steps
        returns, episode_return = saved["returns"], saved["episode_return"]
    # 保存独立参数快照，仅用于结束后判断网络参数是否发生变化。
    before_actor = [p.detach().clone() for p in agent.actor.parameters()]
    before_critic = [p.detach().clone() for p in agent.critic.parameters()]
    losses = []
    # stop_at 是全局停止步数（不是额外训练步数），适合短程 Debug。
    end = cfg.total_steps if stop_at is None else min(stop_at, cfg.total_steps)
    for step in range(start + 1, end + 1):
        # ① 前 40 步随机探索，第 41 步起用扩散策略生成候选动作并由 Critic 选优。
        # 建议在下一行设置条件断点 step == 41，观察策略第一次参与环境交互。
        action = env.rng.uniform(-1, 1, 2).astype(np.float32) if step <= 40 else agent.select_action(state)
        # ② 环境接收 action，返回下一状态 (4,)、标量奖励及两种结束标记。
        next_state, reward, terminated, truncated, _ = env.step(action)
        # ③ 保存转移 (s, a, r, s_next, terminated, truncated)，再推进当前状态。
        replay.add(state, action, reward, next_state, terminated, truncated)
        episode_return += reward
        state = next_state
        agent.env_steps = step
        if step >= 40:
            # ④ 第 40 步即开始更新。经验池按 cfg.batch_size 抽样（toy.json 中为 16）。
            # 跟入 agent.py:update → _core.py:train，可观察 Critic/Actor 损失与参数更新。
            # 训练张量：states (B,4)、actions (B,2)、rewards (B,1)。
            metrics = agent.update(replay, env_steps=step)
            # 及时发现 NaN/Inf；某些更新步可能没有 Actor 指标，因此跳过 None。
            assert all(np.isfinite(x) for x in metrics.values() if x is not None)
            losses.append(dict(step=step, **metrics))
        if terminated or truncated:
            # ⑤ 本环境每 20 步因时间限制截断；记录完整回合回报并重置环境。
            returns.append(episode_return)
            episode_return = 0.0
            state, _ = env.reset()
    # 分开保存智能体和训练器状态：仅推理用 checkpoint，精确续训还需 trainer。
    checkpoint = out / "checkpoint.pt"
    agent.save(checkpoint)
    torch.save(dict(replay=replay.state_dict(), env=env.state_dict(), returns=returns,
                    episode_return=episode_return), out / "trainer.pt")
    # 用相同输入和固定采样种子验证：保存前与重载后的评估动作完全一致。
    # 零状态只是接口检查输入，不是完整环境评估，也不代表策略性能。
    expected = agent.select_action(np.zeros(4, np.float32), evaluate=True, seed=123)
    loaded = QVPOAgent.from_checkpoint(checkpoint, device=device)
    actual = loaded.select_action(np.zeros(4, np.float32), evaluate=True, seed=123)
    np.testing.assert_array_equal(actual, expected)
    # 汇总功能检查结果；episodes 仅统计已结束回合，不含最后尚未结束的回合。
    result = dict(device=device, steps=end, updates=agent.step, episodes=len(returns),
                  finite_losses=True, actor_changed=any(not torch.equal(x,p) for x,p in zip(before_actor,agent.actor.parameters())),
                  critic_changed=any(not torch.equal(x,p) for x,p in zip(before_critic,agent.critic.parameters())),
                  reload_action_exact=True, evaluation_action=actual.tolist(), returns=returns,
                  last_metrics=losses[-1] if losses else None)
    (out / "result.json").write_text(json.dumps(result, indent=2))
    # 每行记录一次更新指标；续训时追加，首次运行时覆盖该输出目录内的指标文件。
    with (out / "metrics.jsonl").open("a" if resume else "w") as file:
        for metrics in losses:
            file.write(json.dumps(metrics) + "\n")
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    # 命令行入口：解析参数后进入 run。
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", default="outputs/toy")
    # resume 指向含 checkpoint.pt 和 trainer.pt 的目录。
    p.add_argument("--resume")
    p.add_argument("--stop-at", type=int)
    a = p.parse_args()
    run(a.config, a.device, a.output, a.resume, a.stop_at)
