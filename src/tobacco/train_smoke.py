import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from qvpo import QVPOAgent, QVPOConfig, ReplayBuffer
from .config import SOURCE, OUTPUT, PROJECT, LABEL
from .proxy_model import QualityProxy
from .env import TobaccoEnv
from .smoke_test import run as env_smoke, write_json
from .recommend import run as recommend
from .data_loader import fingerprint


def run(source=SOURCE, output=OUTPUT, device='cpu', *, historical_diagnostic=False):
    if not historical_diagnostic:
        from .availability import require_decision_proxy
        require_decision_proxy(None)
    torch.set_num_threads(1)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    proxy = QualityProxy(source, device)
    env_result = env_smoke(proxy, output, historical_diagnostic=True)
    cfg = QVPOConfig(**(json.loads((PROJECT / 'configs/toy.json').read_text()) |
                       dict(seed=42, device=device, total_steps=100)))
    agent = QVPOAgent(197, 13, config=cfg)
    replay = ReplayBuffer(197, 13, capacity=1000, seed=42)
    env = TobaccoEnv(proxy, historical_diagnostic=True)
    before = {name: [p.detach().clone() for p in getattr(agent, name).parameters()]
              for name in ('actor', 'critic')}
    proxy_before = [[p.detach().clone() for p in m.parameters()] for m in (proxy.hgt, proxy.hmea)]
    logs, samples = [], []
    for episode in range(20):
        obs, meta = env.reset()
        samples.append(meta['sample_id'])
        for k in range(5):
            action = agent.select_action(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            replay.add(obs, action, reward, next_obs, terminated, truncated)
            step = len(replay)
            agent.env_steps = step
            metrics = agent.update(replay, env_steps=step) if step >= cfg.batch_size else {}
            assert all(v is None or np.isfinite(v) for v in metrics.values())
            logs.append(dict(label=LABEL, future_information_leakage=True, episode=episode,
                step=step, stage=k + 1, sample_id=meta['sample_id'], reward=reward,
                terminated=terminated, replay_size=len(replay), updated=bool(metrics), **metrics))
            obs = next_obs
        assert terminated and not truncated
    changed = {name: any(not torch.equal(a, b) for a, b in zip(before[name], getattr(agent, name).parameters()))
               for name in before}
    frozen = all(torch.equal(a, b) for saved, m in zip(proxy_before, (proxy.hgt, proxy.hmea))
                 for a, b in zip(saved, m.parameters()))
    assert all(changed.values()) and frozen
    assert all(torch.isfinite(p).all() for m in (agent.actor, agent.critic) for p in m.parameters())
    assert len(replay) == 100 and replay.data['terminated'][:100].sum() == 20
    checkpoint = output / 'checkpoint.pt'
    agent.save(checkpoint)
    torch.save(replay.state_dict(), output / 'replay.pt')
    loaded = QVPOAgent.from_checkpoint(checkpoint, device=device, restore_rng=False)
    np.testing.assert_array_equal(agent.select_action(obs, evaluate=True, seed=123),
                                  loaded.select_action(obs, evaluate=True, seed=123))
    restored = ReplayBuffer(197, 13, capacity=1000)
    restored.load_state_dict(torch.load(output / 'replay.pt', weights_only=False))
    for key in replay.data:
        np.testing.assert_array_equal(replay.data[key][:100], restored.data[key][:100])
    pd.DataFrame(logs).to_csv(output / 'train_smoke_log.csv', index=False, encoding='utf-8-sig')
    result = dict(label=LABEL, steps=100, episodes=20, updates=agent.step, actor_changed=changed['actor'],
        critic_changed=changed['critic'], proxy_unchanged=frozen, reload_action_exact=True,
        replay_reload_exact=True, finite_losses=True, samples=samples, future_information_leakage=True)
    write_json(output / 'training_result.json', result)
    source_files = ['hgt_model.py', 'hmea_model.py', 'hgt_graph.py', 'run_sample_context_hgt_hmea.py']
    write_json(output / 'run_config.json', dict(qvpo=asdict(cfg), source=str(proxy.root),
        proxy_checkpoint=str(proxy.path), proxy_sha256=proxy.sha256, data_sha256=proxy.data.sha256,
        source_hashes={f: fingerprint(proxy.root / f) for f in source_files},
        qvpo_hashes={f.name: fingerprint(f) for f in (PROJECT / 'src/qvpo').glob('*.py')},
        graph_training_count=len(proxy.data.graph_training), episode_pool_count=len(proxy.data.episodes),
        validation_count=proxy.data.validation_count, test_indices=proxy.data.test_indices,
        torch_version=torch.__version__, numpy_version=np.__version__, label=LABEL))
    rec = recommend(proxy, checkpoint, output, historical_diagnostic=True)
    report = f'''# 烟叶复烤离线回放 smoke test

{LABEL}。交互训练链路通过；无未来信息泄漏验收不通过。

## 来源和输入

- QVPO：{PROJECT / 'src/qvpo'}，未修改算法核心。
- HGT-HMEA：{proxy.path}；SHA256：{proxy.sha256}。
- 数据：{proxy.data.path}，134条；图训练集合107条、验证11条、环境训练池96条、测试27条。原分割由seed 42重建，标准化器与checkpoint核对通过。
- 批次没有业务编号，以原始零基行号及数据指纹追踪。环境验证及推荐：{rec['sample_id']}；训练使用样本见training_result.json。
- 状态197维：阶段5、原料8、参考输入40、已执行输入40、预测质量33、完成标记5、上下限66。连续值按checkpoint标准化，未完成项置零；完整列序与目标见schema.json。
- 有效动作维度2/4/5/13/11；统一13维。字段、中文名称和物理边界见schema.json。完整13维动作进入Critic及replay，环境仅执行有效维度。
- 5_23至5_27固定为当前历史批次实测值，明确属于未来信息使用；其他未来参数是reset时已明确固定的参考计划。参考动作超出Excel边界时裁剪并在env_smoke.json记录。

## 预测、转移和奖励

调用原HGT/HMEA模型和动态上下文函数，模型eval并冻结。predict_stage(stage_idx, raw, process_params, previous_quality)只接收原料、完整参考/执行输入及前序预测质量。每步重建上下文和前序编码，已完成质量不回写。物理质量以float64保存以避免阶段间缩放损失，网络仍使用FP32。

图的任务节点统计和相关边来自原训练集合质量标签，属于训练先验；运行时不向模型传入当前批次33项真实质量标签。原预测函数读取历史完整输入仅用于隔离的一致性验证。

奖励为当前阶段mean(max(L-y, y-U, 0)/(U-L))的负值，使用Excel的真实目标区间。不存在其他惩罚或成功奖励。

## 实际验证

- checkpoint严格加载、标准化器及图先验核验通过。
- 原项目预测一致性：{json.dumps(proxy.consistency, ensure_ascii=False)}。
- 参考动作与随机动作环境各执行恰好5步；五阶段输出3/2/2/11/15，第五步终止。
- QVPO执行100步、20个episode、{agent.step}次更新；Actor变化={changed['actor']}，Critic变化={changed['critic']}，代理参数不变={frozen}。
- 损失及模型参数有限；checkpoint固定种子动作重载一致，100条replay重载一致。
- 推荐输出五阶段方案和33项质量，累计奖励{rec['cumulative_reward']:.6f}。此奖励不证明优化改善。
- 自动化边界/回归测试另见pytest.log和pytest.xml，不在此预先声称测试通过。

## 局限

随机动作及测试策略输出存在负值和超过100%的质量预测，表明代理在这些动作条件下缺乏物理可信性。保留原始输出，不做隐藏裁剪；本次不加入OOD机制。

存在未来实测信息泄漏，原始无泄漏验收第8项不通过。动态上下文依赖五阶段输入；当前步改变参考方案后，前序质量保持历史预测，属于明确的顺序模拟约定。出口测量输入与动作改变后的真实出口状态不保证一致。不能作为在线控制、正式优化或论文效果证据。未进行预测模型重训、正式大规模实验或SC-SQVPO改进。
'''
    (output / 'smoke_test_report.md').write_text(report, encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--historical-diagnostic', action='store_true')
    args = parser.parse_args()
    run(args.source, args.output, args.device, historical_diagnostic=args.historical_diagnostic)
