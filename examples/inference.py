import argparse
# 独立推理入口：python -m examples.inference <checkpoint.pt 路径> --device cpu
import json
import numpy as np
from qvpo import QVPOAgent


if __name__ == "__main__":
    # checkpoint 是必填位置参数；seed 固定本次评估动作的采样随机性。
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args()
    # 从检查点恢复网络结构、配置和权重；独立推理不恢复训练时的 RNG 状态。
    agent = QVPOAgent.from_checkpoint(args.checkpoint, device=args.device, restore_rng=False)
    # 以全零状态做接口验证：输入 (state_dim,)，输出 (action_dim,)。
    # evaluate=True 使用评估采样设置；此处没有环境交互，不是完整性能评估。
    action = agent.select_action(np.zeros(agent.state_dim, np.float32), evaluate=True, seed=args.seed)
    # NumPy 数组先转为列表，输出 JSON，便于和训练脚本的评估结果比较。
    print(json.dumps(dict(action=action.tolist(), device=args.device)))
