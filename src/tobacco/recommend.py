import argparse
from pathlib import Path
import pandas as pd
import torch
from qvpo import QVPOAgent
from .config import SOURCE, OUTPUT, LABEL
from .proxy_model import QualityProxy
from .env import TobaccoEnv
from .smoke_test import write_json


def run(proxy, checkpoint, output=OUTPUT, position=0, *, historical_diagnostic=False):
    if not historical_diagnostic:
        from .availability import require_decision_proxy
        require_decision_proxy(proxy)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    agent = QVPOAgent.from_checkpoint(checkpoint, device=str(proxy.device), restore_rng=False)
    env = TobaccoEnv(proxy, historical_diagnostic=True)
    obs, meta = env.reset(position=position)
    for k in range(5):
        action = agent.select_action(obs, evaluate=True, seed=42 + k)
        obs, reward, terminal, truncated, info = env.step(action)
    assert terminal and not truncated and len(env.records) == 5
    result = dict(**meta, stages=env.records, cumulative_reward=sum(x['reward'] for x in env.records),
        predicted_quality={c: float(y) for cols, values in zip(proxy.schema.outputs, env.history) for c, y in zip(cols, values)},
        terminated=terminal, model_training='20-episode smoke test; no optimization claim',
        proxy_checkpoint=str(proxy.path), proxy_sha256=proxy.sha256)
    write_json(output / 'recommendation.json', result)
    rows = [dict(label=LABEL, sample_id=env.sample_id, stage=r['stage'], stage_name=r['name'],
                 field=c, name=proxy.schema.quality_names[c], prediction=y,
                 future_information_leakage=True) for r in env.records for c, y in r['quality'].items()]
    pd.DataFrame(rows).to_csv(output / 'stage_quality_predictions.csv', index=False, encoding='utf-8-sig')
    print(LABEL, env.sample_id)
    for r in env.records:
        print(r['name'], '推荐参数:', r['parameters'], '预测质量:', r['quality'])
    print('累计奖励:', result['cumulative_reward'])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--checkpoint', type=Path, default=OUTPUT / 'checkpoint.pt')
    parser.add_argument('--position', type=int, default=0)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--historical-diagnostic', action='store_true')
    args = parser.parse_args()
    if not args.historical_diagnostic:
        from .availability import require_decision_proxy
        require_decision_proxy(None)
    torch.set_num_threads(1)
    run(QualityProxy(args.source, args.device), args.checkpoint, args.output, args.position,
        historical_diagnostic=args.historical_diagnostic)
