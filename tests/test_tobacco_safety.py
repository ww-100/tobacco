import numpy as np
import pytest
import torch
from tobacco.env import TobaccoEnv
from tobacco.proxy_model import QualityProxy
from tobacco.availability import InputAvailabilityError, field_audit
from tobacco.support_region import EmpiricalSupportRegion, UnsupportedPlan


@pytest.fixture(scope='module')
def proxy():
    torch.set_num_threads(1)
    return QualityProxy()


def test_default_reset_blocks_before_data_access(proxy, monkeypatch):
    def forbidden(*args):
        pytest.fail('Default reset read historical data before input audit')
    monkeypatch.setattr(proxy.data, 'episode', forbidden)
    with pytest.raises(InputAvailabilityError, match='historical-only'):
        TobaccoEnv(proxy).reset()


def test_public_runners_fail_closed(tmp_path):
    from tobacco.train_smoke import run as train
    from tobacco.recommend import run as recommend
    from tobacco.smoke_test import run as smoke
    for call in (lambda: train(output=tmp_path / 'train'),
                 lambda: recommend(None, 'missing.pt', tmp_path / 'recommend'),
                 lambda: smoke(None, tmp_path / 'smoke')):
        with pytest.raises(InputAvailabilityError):
            call()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('module', ['recommend', 'smoke_test', 'train_smoke'])
def test_cli_blocks_before_model_loading(module, tmp_path):
    import subprocess
    import sys
    result = subprocess.run([sys.executable, '-m', 'tobacco.' + module,
                             '--source', str(tmp_path / 'does_not_exist')], capture_output=True, text=True)
    assert result.returncode != 0
    assert 'InputAvailabilityError' in result.stderr
    assert 'FileNotFoundError' not in result.stderr


def test_complete_field_audit(proxy):
    audit = field_audit(proxy.schema)
    assert len(audit) == 81 and len({r['field'] for r in audit}) == 81
    fields = {r['field']: r for r in audit}
    assert all(not r['decision_allowed'] for r in audit)
    for c in ['5_25', '5_26', '5_27']:
        assert fields[c]['role'] == 'post_action_outcome_measurement'
        assert not fields[c]['action']
    assert fields['5_23']['availability'] == 'potentially_before_stage_5_only'


def test_support_ignores_labels_and_future_measurements(proxy):
    frame = proxy.data.episodes.copy()
    a = EmpiricalSupportRegion(proxy.schema, frame)
    frame.loc[:, proxy.schema.output_cols + proxy.schema.fixed_cols] = np.nan
    b = EmpiricalSupportRegion(proxy.schema, frame)
    assert a.manifest() == b.manifest()


def test_restriction_preserves_past_future_and_fixed_inputs(proxy):
    s = proxy.schema
    region = EmpiricalSupportRegion(s, proxy.data.episodes)
    item = next(proxy.data.episode(i, s) for i in range(len(proxy.data.episodes))
                if region.assess(proxy.data.episode(i, s).raw, proxy.data.episode(i, s).reference)['accepted'])
    current = item.reference.copy()
    for k in range(5):
        proposal = current.copy()
        proposal[s.action_indices[k]] = np.array(s.high[k]) + 10000
        accepted, details = region.restrict_stage(item.raw, current, proposal, k)
        assert region.assess(item.raw, accepted)['accepted']
        untouched = np.ones(40, dtype=bool)
        untouched[s.action_indices[k]] = False
        np.testing.assert_array_equal(current[untouched], accepted[untouched])
        assert 0 <= details['accepted_fraction'] <= 1
        current = accepted
    with pytest.raises(UnsupportedPlan):
        region.restrict_stage(item.raw + 1e9, current, current, 0)


def test_joint_metric_rejects_unsupported_box_combinations(proxy):
    s = proxy.schema
    region = EmpiricalSupportRegion(s, proxy.data.episodes)
    row = proxy.data.episode(0, s)
    rng = np.random.default_rng(42)
    found = False
    for _ in range(100):
        plan = row.reference.copy()
        plan[region.process_indices] = rng.uniform(region.low, region.high)
        assessment = region.assess(row.raw, plan)
        if not assessment['outside_fields'] and assessment['distance'] > region.radius:
            found = True
            assert not assessment['accepted']
            break
    assert found


def test_quality_screen_rejects_without_clipping(proxy):
    from tobacco.quality_screen import screen_quality
    q = np.ones(33)
    q[23] = -.001
    before = q.copy()
    assert not screen_quality(proxy.schema, q)['accepted']
    np.testing.assert_array_equal(q, before)
    assert not screen_quality(proxy.schema, np.full(33, np.nan))['accepted']
    assert screen_quality(proxy.schema, np.ones(33))['accepted']
