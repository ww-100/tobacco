"""Acceptance tests against the real checkpoint, never a fake proxy."""
from pathlib import Path
import json
import numpy as np
import pytest
import torch
from tobacco.proxy_model import QualityProxy
from functools import partial
from tobacco.env import TobaccoEnv as DecisionEnv
# Legacy tests explicitly exercise the historical diagnostic path.
TobaccoEnv = partial(DecisionEnv, historical_diagnostic=True)
from tobacco.reward import quality_reward
from tobacco.config import OUTPUT


@pytest.fixture(scope='module')
def proxy():
    torch.set_num_threads(1)
    cwd = Path.cwd()
    p = QualityProxy()
    assert Path.cwd() == cwd
    return p


def test_checkpoint_parity_and_freezing(proxy):
    assert proxy.consistency['passed'] and len(proxy.data.episodes) == 96
    for model in (proxy.hgt, proxy.hmea):
        assert not model.training
        assert all(not p.requires_grad for p in model.parameters())


def test_actions_and_reward(proxy):
    env = TobaccoEnv(proxy)
    for k in range(5):
        for value, expected in [(-1, proxy.schema.low[k]), (1, proxy.schema.high[k])]:
            np.testing.assert_allclose(env.adapter.decode(k, np.full(13, value)), expected)
        mid = (proxy.schema.low[k] + proxy.schema.high[k]) / 2
        np.testing.assert_allclose(env.adapter.decode(k, env.adapter.encode(k, mid)), mid)
    bounds = np.array([[0., 2.], [1., 3.]])
    assert quality_reward(np.array([1., 3.]), bounds) == 0
    assert quality_reward(np.array([-1., 5.]), bounds) == -.75


def test_sequence_fixed_inputs_and_mask(proxy):
    a, b = TobaccoEnv(proxy), TobaccoEnv(proxy)
    a.reset(position=0)
    b.reset(position=0)
    raw, reference = a.raw.copy(), a.reference.copy()
    for k in range(5):
        action = np.zeros(13, np.float32)
        padded = action.copy()
        padded[~a.adapter.mask(k)] = 1
        oa, ra, ta, _, info = a.step(action)
        ob, rb, tb, _, _ = b.step(padded)
        np.testing.assert_array_equal(oa, ob)
        assert ra == rb and ta == tb == (k == 4)
        assert info['stage'] == k + 1 and len(info['quality']) == [3, 2, 2, 11, 15][k]
        assert oa.shape == (197,) and np.isfinite(oa).all()
        np.testing.assert_array_equal(a.raw, raw)
        np.testing.assert_array_equal(a.reference, reference)
        for c in proxy.schema.fixed_cols:
            idx = proxy.schema.process_cols.index(c)
            assert a.process[idx] == reference[idx]
    with pytest.raises(RuntimeError):
        a.step(action)
    assert not oa[:5].any()


def test_quality_labels_not_used(proxy):
    a, b = TobaccoEnv(proxy), TobaccoEnv(proxy)
    expected, _ = a.reset(position=0)
    original = proxy.data.episodes.copy(deep=True)
    try:
        proxy.data.episodes.loc[:, proxy.schema.output_cols] = np.nan
        actual, _ = b.reset(position=0)
        np.testing.assert_array_equal(expected, actual)
        for k in range(5):
            np.testing.assert_array_equal(a.step(np.zeros(13))[0], b.step(np.zeros(13))[0])
    finally:
        proxy.data.episodes = original


def test_no_hidden_reads_after_reset(proxy):
    a, b = TobaccoEnv(proxy), TobaccoEnv(proxy)
    a.reset(position=0)
    b.reset(position=0)
    expected = [a.step(np.zeros(13))[0] for _ in range(5)]
    original = proxy.data.episodes.copy(deep=True)
    try:
        proxy.data.episodes.loc[:, proxy.schema.process_cols] = -999999.
        for k in range(5):
            np.testing.assert_array_equal(expected[k], b.step(np.zeros(13))[0])
    finally:
        proxy.data.episodes = original


def test_actual_measurements_disclosed_and_used(proxy):
    env = TobaccoEnv(proxy)
    _, meta = env.reset(position=0)
    assert meta['future_information_leakage'] is True
    for c in proxy.schema.fixed_cols:
        assert np.isclose(env.reference[proxy.schema.process_cols.index(c)], proxy.data.episodes.iloc[0][c])
    normal = proxy.predict_stage(0, env.raw, env.process, [])
    changed = env.process.copy()
    changed[proxy.schema.process_cols.index('5_26')] += 5
    assert not np.allclose(normal, proxy.predict_stage(0, env.raw, changed, []))


def test_failure_atomicity(proxy, monkeypatch):
    env = TobaccoEnv(proxy)
    before, _ = env.reset(position=0)
    for invalid in (np.zeros(12), np.full(13, np.nan), np.full(13, 2)):
        with pytest.raises(ValueError):
            env.step(invalid)
    def fail(*args):
        raise RuntimeError('injected failure')
    with monkeypatch.context() as m:
        m.setattr(proxy, 'predict_stage', fail)
        with pytest.raises(RuntimeError):
            env.step(np.zeros(13))
    assert env.stage == 0 and env.history == [] and env.records == []
    np.testing.assert_array_equal(before, env._observation())


def test_training_artifacts():
    from qvpo import ReplayBuffer, QVPOAgent
    result = json.loads((OUTPUT / 'training_result.json').read_text(encoding='utf-8'))
    assert result['steps'] == 100 and result['updates'] == 85
    for key in ('actor_changed', 'critic_changed', 'proxy_unchanged', 'reload_action_exact', 'replay_reload_exact', 'finite_losses'):
        assert result[key]
    replay = ReplayBuffer(197, 13, capacity=1000)
    replay.load_state_dict(torch.load(OUTPUT / 'replay.pt', weights_only=False))
    assert len(replay) == 100
    np.testing.assert_array_equal(replay.data['terminated'][:100, 0], np.tile([0, 0, 0, 0, 1], 20))
    assert not replay.data['truncated'][:100].any()
    valid = np.arange(99) % 5 != 4
    np.testing.assert_array_equal(replay.data['next_states'][:99][valid], replay.data['states'][1:100][valid])
    agent = QVPOAgent.from_checkpoint(OUTPUT / 'checkpoint.pt', restore_rng=False)
    action = agent.select_action(replay.data['states'][0], evaluate=True, seed=9)
    assert action.shape == (13,) and np.isfinite(action).all() and (abs(action) <= 1).all()
    rec = json.loads((OUTPUT / 'recommendation.json').read_text(encoding='utf-8'))
    assert len(rec['stages']) == 5 and len(rec['predicted_quality']) == 33
    assert rec['future_information_leakage'] is True
