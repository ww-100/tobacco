# Source provenance and modifications

- Paper: https://arxiv.org/abs/2405.16173v3 (NeurIPS 2024).
- Official repository: https://github.com/wadx2019/qvpo
- Pinned commit: `7f9d9b31274014f6c6d409371874e79733bee26e` (2026-09-02).
- Reference checkout: `vendor/qvpo_official`, detached HEAD, source files unmodified.
- License: MIT, `Copyright (c) 2024 Irvine`; root LICENSE copied unchanged.
- Per-file SHA-256 manifest: `docs/official_source_manifest.json`.

| Official file | Local file | Adaptation |
|---|---|---|
| agent/qvpo.py | src/qvpo/_core.py | Relative imports; configurable network widths; metrics; degenerate std protection |
| agent/diffusion.py | src/qvpo/diffusion.py | Relative imports; expose hidden/time dimensions |
| agent/model.py | src/qvpo/networks.py | Relative imports only |
| agent/helpers.py | src/qvpo/helpers.py | Attribution header only |
| agent/q_transform.py | src/qvpo/q_transform.py | Attribution header only |
| agent/replay_memory.py | src/qvpo/replay_buffer.py | Rewritten ring-buffer interface with explicit termination/truncation and serializable local RNG |
| main.py | examples/train_toy.py; src/qvpo/agent.py | Simulator-free environment, action normalization adapter, same mask and entropy schedule semantics |
| tests/test_quantile_compile.py | tests/test_upstream_regressions.py | Imports/configuration adapted; original regression assertions retained |

## Algorithm and version choices

The 2024 commit `40a197473ecf68517b880cfc2c2ca4209f65c5ff` uses a twin-Q critic.
The user explicitly selected the current official commit, whose default is TQC-style quantile
regression with 5 networks, 25 quantiles each and 2 dropped upper quantiles per network
(10 removed from the pooled target distribution). The paper's QVPO weighting, diffusion entropy
regularization and candidate-selection ideas are retained. Do not attribute the later quantile
implementation or 2026 compiler changes to a specific equation in the 2024 paper.

The chosen version removes action-gradient optimization, its secondary diffusion replay and
the old augmentation toggle. These are not silently omitted by this reproduction: they are absent
from the selected reference. VAE and plain MLP policies are not QVPO's supported diffusion path.
Official alternative twin-Q, unweighted ablation and six weight transforms remain available.

## Intentional local changes

1. FP32 and eager execution are local defaults. Official main defaults to FP16 sampling on CUDA
   and fullgraph compilation. Both options remain available; numerical parity is tested in FP32.
2. One-candidate/one-state batches use zero sample standard deviation instead of upstream's NaN;
   the graph's qexpn denominator is clamped to 1e-8 only for degenerate standard deviations.
   This changes that edge case, not the ordinary qadv baseline. Standalone official transform
   classes are retained unchanged for source parity.
3. Network dimensions, external action bounds, batched API, checkpoints and metrics are engineering
   extensions. Target update and loss reduction order remain upstream's.
4. The upstream `init_weights` helper calls a truncation routine but does not assign its returned
   corrected tensor back to the parameter. Its effective initialization and RNG consumption are
   preserved for fidelity, not silently replaced by a corrected truncated-normal initializer.
5. Toy configuration shrinks actor/critic width and candidate/denoising counts only. Its five-network,
   25-quantile structure, truncation, weighted policy fitting and entropy samples remain enabled.

No import from a former project, industrial stage embeddings, masks, special graphs or SC-SQVPO
improvements is present. Runtime package does not depend on the vendor checkout.
