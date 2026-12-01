import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .config import SOURCE, OUTPUT, LABEL, STATE_LAYOUT
from .proxy_model import QualityProxy
from .env import TobaccoEnv


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def run(proxy, output=OUTPUT, *, historical_diagnostic=False):
    if not historical_diagnostic:
        from .availability import require_decision_proxy
        require_decision_proxy(proxy)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    episodes = []
    for mode in ('reference', 'random'):
        env = TobaccoEnv(proxy, historical_diagnostic=True)
        obs, meta = env.reset(seed=42, position=0)
        rng = np.random.default_rng(42)
        clipped = []
        for k in range(5):
            if mode == 'reference':
                requested = env.reference[proxy.schema.action_indices[k]]
                action = env.adapter.encode(k, requested)
                clipped.append(bool(not np.allclose(env.adapter.decode(k, action), requested)))
            else:
                action = rng.uniform(-1, 1, 13).astype(np.float32)
            obs, reward, terminal, truncated, info = env.step(action)
            assert obs.shape == (197,) and terminal == (k == 4) and not truncated
            assert len(info['quality']) == [3, 2, 2, 11, 15][k]
        assert len(env.records) == 5
        episodes.append(dict(mode=mode, **meta, steps=env.records, reference_clipped=clipped,
            predicted_quality=dict(zip(proxy.schema.output_cols, np.concatenate(env.history).tolist())),
            cumulative_reward=sum(r['reward'] for r in env.records), terminated=True))
    result = dict(label=LABEL, proxy_consistency=proxy.consistency, episodes=episodes, passed=True)
    write_json(output / 'env_smoke.json', result)
    (output / 'env_smoke_log.txt').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    write_json(output / 'schema.json', dict(state_layout=STATE_LAYOUT, stages=proxy.schema.manifest(),
        field_names=proxy.schema.names, quality_names=proxy.schema.quality_names,
        targets=proxy.schema.targets.tolist(), raw_columns=proxy.schema.raw_cols,
        process_columns=proxy.schema.process_cols, quality_columns=proxy.schema.output_cols))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--historical-diagnostic', action='store_true')
    args = parser.parse_args()
    if not args.historical_diagnostic:
        from .availability import require_decision_proxy
        require_decision_proxy(None)
    torch.set_num_threads(1)
    run(QualityProxy(args.source, args.device), args.output, historical_diagnostic=args.historical_diagnostic)


if __name__ == '__main__':
    main()
