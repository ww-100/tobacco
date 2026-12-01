"""Historical-only leakage and empirical-support diagnostic."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .config import SOURCE, OUTPUT
from .proxy_model import QualityProxy
from .action_adapter import ActionAdapter
from .availability import field_audit
from .support_region import EmpiricalSupportRegion, UnsupportedPlan
from .smoke_test import write_json
from .quality_screen import screen_quality

AUDIT_OUTPUT = OUTPUT.parent / 'tobacco_audit'


def predict(proxy, raw, process):
    history = []
    for k in range(5):
        history.append(proxy.predict_stage(k, raw, process, history))
    return np.concatenate(history)


def run(source=SOURCE, output=AUDIT_OUTPUT):
    torch.set_num_threads(1)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    proxy = QualityProxy(source)
    s = proxy.schema
    region = EmpiricalSupportRegion(s, proxy.data.episodes)
    adapter = ActionAdapter(s)
    pd.DataFrame(field_audit(s)).to_csv(output / 'input_availability.csv', index=False, encoding='utf-8-sig')
    write_json(output / 'search_limits.json', dict(**region.manifest(), data_sha256=proxy.data.sha256,
        checkpoint_sha256=proxy.sha256, deployment_enabled=False))
    train = proxy.data.episodes
    ytrain = train[s.output_cols].to_numpy(float)
    yscale = ytrain.std(axis=0)
    yscale[yscale < 1e-12] = 1
    ylow, yhigh = ytrain.min(axis=0) - 3 * yscale, ytrain.max(axis=0) + 3 * yscale
    percent = np.array(['%' in s.quality_names[c] or '率' in s.quality_names[c] or '含水' in s.quality_names[c]
                        for c in s.output_cols])

    def severity(y):
        return dict(severe_count=int(((y < ylow) | (y > yhigh)).sum()),
                    physical_violation_count=int(((y < 0) | (percent & (y > 100))).sum()),
                    max_train_standardized_distance=float(np.max(np.abs((y - ytrain.mean(axis=0)) / yscale))))

    samples, predictions, plans = [], [], []

    def record(group, sample_id, raw, plan, y, truth=None):
        support = region.assess(raw, plan)
        screen = screen_quality(s, y)
        samples.append(dict(group=group, sample_id=sample_id, **severity(y),
            diagnostic_candidate_accepted=bool(support['accepted'] and screen['accepted'] and severity(y)['severe_count'] == 0),
            physical_rejected_fields=';'.join(screen['rejected_fields']),
            support_accepted=support['accepted'], support_distance=support['distance'],
            outside_field_count=len(support['outside_fields']),
            outside_fields=';'.join(support['outside_fields']), actual_future_measurements_used=True,
            normalized_mae=float(np.mean(np.abs(y - truth) / yscale)) if truth is not None else None))
        for j, c in enumerate(s.output_cols):
            predictions.append(dict(group=group, sample_id=sample_id, field=c, prediction=float(y[j]),
                truth=float(truth[j]) if truth is not None else None,
                severe=bool(y[j] < ylow[j] or y[j] > yhigh[j]),
                physical_violation=bool(y[j] < 0 or (percent[j] and y[j] > 100))))
        plans.append(dict(group=group, sample_id=sample_id, **dict(zip(s.process_cols, plan))))

    for group, frame in [('historical_train', train), ('historical_test', proxy.data.df.iloc[proxy.data.test_indices])]:
        for pos, (_, row) in enumerate(frame.iterrows()):
            raw, plan = row[s.raw_cols].to_numpy(float), row[s.process_cols].to_numpy(float)
            record(group, f'{group}_{pos}', raw, plan, predict(proxy, raw, plan), row[s.output_cols].to_numpy(float))
    print('Historical predictions complete', flush=True)
    replay = torch.load(OUTPUT / 'replay.pt', weights_only=False)
    old = json.loads((OUTPUT / 'training_result.json').read_text(encoding='utf-8'))
    actions = replay['data']['actions'][:100].reshape(20, 5, 13)
    rng = np.random.default_rng(42)
    diagnostic_pairs, rejected_baselines = [], []
    for episode, identifier in enumerate(old['samples']):
        original_index = int(identifier.split(':')[0].split('_')[1])
        if original_index not in proxy.data.original_indices:
            raise ValueError('Saved policy episode not in training subset')
        row = proxy.data.df.iloc[original_index]
        raw, reference = row[s.raw_cols].to_numpy(float), row[s.process_cols].to_numpy(float)
        for mode in ('qvpo', 'random', 'box', 'joint_support'):
            plan, history, blocked = reference.copy(), [], False
            for k in range(5):
                a = rng.uniform(-1, 1, 13) if mode == 'random' else actions[episode, k]
                proposal = plan.copy()
                proposal[s.action_indices[k]] = adapter.decode(k, a)
                if mode == 'box':
                    clipped = region.clip_box(proposal)
                    proposal[s.action_indices[k]] = clipped[s.action_indices[k]]
                elif mode == 'joint_support':
                    try:
                        proposal, _ = region.restrict_stage(raw, plan, proposal, k)
                    except UnsupportedPlan as exc:
                        rejected_baselines.append(dict(sample_id=identifier, reason=str(exc)))
                        blocked = True
                        break
                plan = proposal
                history.append(proxy.predict_stage(k, raw, plan, history))
            if blocked:
                continue
            y = np.concatenate(history)
            record(mode, identifier, raw, plan, y)
            if mode == 'qvpo':
                diagnostic_pairs.append((severity(y)['max_train_standardized_distance'], identifier, raw, reference, plan))
    print('Policy comparisons complete', flush=True)
    restoration = []
    for _, identifier, raw, reference, plan in sorted(diagnostic_pairs, key=lambda x: x[0], reverse=True)[:5]:
        original_severity = severity(predict(proxy, raw, plan))['max_train_standardized_distance']
        for c in region.columns:
            idx = s.process_cols.index(c)
            counterfactual = plan.copy()
            counterfactual[idx] = reference[idx]
            score = severity(predict(proxy, raw, counterfactual))['max_train_standardized_distance']
            restoration.append(dict(sample_id=identifier, restored_field=c, field_name=s.names[c],
                qvpo_value=float(plan[idx]), historical_value=float(reference[idx]),
                baseline_severity=original_severity, restored_severity=score,
                reduction=original_severity - score, interpretation='sensitivity_not_causal_attribution'))
    export(output, proxy, region, samples, predictions, plans, restoration, rejected_baselines, yscale)


def export(output, proxy, region, samples, predictions, plans, restoration, rejected_baselines, yscale):
    s, train = proxy.schema, proxy.data.episodes
    samples, pred_frame, plan_frame = pd.DataFrame(samples), pd.DataFrame(predictions), pd.DataFrame(plans)
    for name, frame in [('sample_diagnostics', samples), ('quality_diagnostics', pred_frame),
                        ('parameter_combinations', plan_frame), ('restoration_sensitivity', pd.DataFrame(restoration).sort_values('reduction', ascending=False))]:
        frame.to_csv(output / f'{name}.csv', index=False, encoding='utf-8-sig')
    write_json(output / 'rejected_baselines.json', rejected_baselines)
    summaries = []
    for group, frame in samples.groupby('group', sort=False):
        summaries.append(dict(group=group, count=len(frame), severe_sample_rate=float((frame.severe_count > 0).mean()),
            physical_violation_sample_rate=float((frame.physical_violation_count > 0).mean()),
            support_acceptance_rate=float(frame.support_accepted.mean()),
            diagnostic_candidate_acceptance_rate=float(frame.diagnostic_candidate_accepted.mean()),
            mean_severe_quality_count=float(frame.severe_count.mean()),
            median_support_distance=float(frame.support_distance.median()),
            normalized_mae=float(frame.normalized_mae.mean()) if frame.normalized_mae.notna().any() else None))
    write_json(output / 'summary.json', dict(groups=summaries, rejected_baseline_count=len(rejected_baselines),
        severe_definition='outside training quality min/max plus 3 training standard deviations',
        physical_definition='negative quality or percentage/water-content above 100; limited screening',
        deployment_enabled=False, interpretation='conditional diagnostics with future measurements; no safe-region certification',
        data_sha256=proxy.data.sha256, proxy_sha256=proxy.sha256))
    distributions = []
    for group in ('qvpo', 'random', 'box', 'joint_support'):
        frame = plan_frame[plan_frame.group == group]
        for c in region.columns:
            historical, generated = train[c].to_numpy(float), frame[c].to_numpy(float)
            if not len(generated):
                continue
            distributions.append(dict(group=group, field=c, name=s.names[c],
                train_min=float(historical.min()), train_max=float(historical.max()),
                train_std=float(historical.std()), train_p05=float(np.quantile(historical, .05)),
                train_p95=float(np.quantile(historical, .95)), generated_min=float(generated.min()),
                generated_max=float(generated.max()), generated_median=float(np.median(generated)),
                outside_train_range_rate=float(((generated < historical.min()) | (generated > historical.max())).mean())))
    pd.DataFrame(distributions).to_csv(output / 'parameter_distributions.csv', index=False, encoding='utf-8-sig')
    holdout, errors = pred_frame[pred_frame.group == 'historical_test'], []
    for j, c in enumerate(s.output_cols):
        frame = holdout[holdout.field == c]
        delta = frame.prediction.to_numpy() - frame.truth.to_numpy()
        errors.append(dict(field=c, name=s.quality_names[c], n=len(delta), mae=float(np.abs(delta).mean()),
            rmse=float(np.sqrt((delta ** 2).mean())), normalized_mae=float(np.abs(delta).mean()/yscale[j])))
    pd.DataFrame(errors).to_csv(output / 'holdout_errors.csv', index=False, encoding='utf-8-sig')
    from .audit_report import write_report
    write_report(output, proxy, region, summaries, rejected_baselines)
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=AUDIT_OUTPUT)
    args = parser.parse_args()
    run(args.source, args.output)
