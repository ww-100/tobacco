import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from examples.toy_env import ToyEnv
from examples.train_toy import run


def test_environment_transition_and_restore():
    env=ToyEnv()
    state,_=env.reset(seed=4)
    saved=env.state_dict()
    next_state,reward,terminated,truncated,_=env.step(np.ones(2,np.float32))
    np.testing.assert_allclose(next_state[2:],.8*state[2:]+.2)
    env.load_state_dict(saved)
    np.testing.assert_array_equal(env.step(np.ones(2,np.float32))[0],next_state)
    for _ in range(19): result=env.step(np.zeros(2,np.float32))
    assert result[3] and not result[2]


def test_training_integration(tmp_path):
    result=run(output=tmp_path,stop_at=44)
    assert result['actor_changed'] and result['critic_changed']
    assert result['reload_action_exact'] and result['updates']==5


def test_train_toy_as_script(tmp_path):
    script = Path(__file__).resolve().parents[1] / "examples" / "train_toy.py"
    subprocess.run(
        [sys.executable, str(script), "--stop-at", "1", "--output", str(tmp_path)],
        cwd=script.parent,
        check=True,
    )
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["steps"] == 1
