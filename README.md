# QVPO core reproduction (no MuJoCo)

Independent PyTorch package derived from the official repository at
`7f9d9b31274014f6c6d409371874e79733bee26e`.
This is the **current official quantile-critic variant**, selected for this project,
not a claim to reproduce the 2024 paper's benchmark scores or original twin-Q implementation.
No industrial application or SC-SQVPO extensions are included.

## Environment

Clone the project with its pinned upstream reference for the parity tests:

```sh
git clone --recurse-submodules https://github.com/ww-100/tobacco.git
cd tobacco
```

For an existing clone, run `git submodule update --init --recursive` from the project root.

```powershell
conda env create -f environment.yml
conda env config vars set -n qvpo PYTHONNOUSERSITE=1
conda run -n qvpo python -m pip check
conda run -n qvpo python -m pytest -q
```

Existing installation: environment `qvpo`. On this machine Conda is
`D:\Anaconda\Scripts\conda.exe`. The CUDA 12.1 PyTorch wheel also supports CPU.
Compilation defaults off and sampling defaults FP32 for portability and numerical comparison.
The optional Inductor backend requires a supported compiler/toolchain; it is not needed to train.
The vendored reference is needed for parity tests, not for importing/running the installed package.

## Train and infer

Run from the project root:

```powershell
conda run -n qvpo python -m examples.train_toy --device cpu --output outputs/toy_cpu
conda run -n qvpo python -m examples.train_toy --device cuda --output outputs/toy_cuda
conda run -n qvpo python -m examples.inference outputs/toy_cpu/checkpoint.pt --device cpu --seed 123
```

Toy training uses smaller networks and sampling counts, retaining all algorithm mechanisms.
`configs/official.json` contains the full default configuration. Toy returns are functional diagnostics,
not evidence of paper-level performance.

Interrupted training can be reproduced with both agent and trainer snapshots:

```powershell
conda run -n qvpo python -m examples.train_toy --stop-at 200 --output outputs/resume
conda run -n qvpo python -m examples.train_toy --resume outputs/resume --output outputs/resume
```

## Public API

```python
from qvpo import QVPOAgent, QVPOConfig, ReplayBuffer

config = QVPOConfig(device="cpu", seed=0)
agent = QVPOAgent(state_dim=10, action_dim=4, max_action=1.0, config=config)
buffer = ReplayBuffer(10, 4, seed=0)
action = agent.select_action(state, evaluate=False)
buffer.add(state, action, reward, next_state, terminated, truncated)
metrics = agent.update(buffer, env_steps=environment_step)
agent.save("checkpoints/model.pt")
restored = QVPOAgent.from_checkpoint("checkpoints/model.pt", device="cpu")
action = restored.select_action(state, evaluate=True, seed=123)
```

State inputs can be `[state_dim]` or `[batch, state_dim]`; outputs are NumPy arrays
`[action_dim]` or `[batch, action_dim]`. Pass both `action_low` and `action_high`
for per-coordinate asymmetric bounds. These override `max_action`.
Replay stores **environment-scale** actions; the adapter normalizes them once.
Rewards/termination flags have shape `[batch,1]`. Genuine termination disables bootstrap;
time-limit truncation does not. Supply the final observation, not the autoreset observation.
An empty replay buffer raises a clear error; sampling uses replacement as upstream does.

`update` returns critic/actor losses, entropy coefficient used and update count.
Pass environment steps explicitly when performing more than one update per interaction.
An omitted step advances the local interaction counter by one. The entropy schedule is updated
after the training step, exactly as in the official runner.

Evaluation remains stochastic by default, including when the upstream `deterministic` option
removes reverse-step noise (initial Gaussian noise remains). Use the same explicit seed, state,
weights and device for repeatable evaluation. A seeded evaluation preserves the caller's torch RNG.
Exact cross-device numerical equality is not promised.

Checkpoints contain online/target weights, optimizers, running statistics, configuration,
counters and Python/NumPy/Torch/CUDA RNG states. `agent.load` checks configuration compatibility;
`from_checkpoint` constructs the matching model. Replay/environment state is saved separately
by the example trainer. Load only trusted checkpoints because full training state uses pickle.

## Sources and limits

See [implementation report](docs/qvpo_implementation_report.md) and
[provenance](docs/provenance.md). Source is MIT licensed; upstream attribution is preserved.
The installed algorithm imports only PyTorch, NumPy and Python's standard library.
The reference repository contains original robot experiment scripts solely as source evidence;
none are imported, installed, or run by this project.
