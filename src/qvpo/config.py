"""Official defaults except eager FP32 for portable, comparable execution."""
from dataclasses import dataclass


@dataclass
class QVPOConfig:
    device: str = "cpu"
    seed: int = 0
    policy_type: str = "Diffusion"
    actor_hidden_dim: int = 256
    critic_hidden_dim: int = 256
    time_dim: int = 32
    n_timesteps: int = 20
    beta_schedule: str = "cosine"
    noise_ratio: float = 1.0
    behavior_sample: int = 4
    target_sample: int = 4
    eval_sample: int = 32
    deterministic: bool = False
    train_sample: int = 64
    chosen: int = 1
    weighted: bool = True
    q_transform: str = "qadv"
    q_neg: float = 0.0
    cut: float = 1.0
    beta: float = 1.0
    alpha_mean: float = 0.001
    alpha_std: float = 0.001
    entropy_alpha: float = 0.02
    diffusion_lr: float = 1e-4
    critic_lr: float = 3e-4
    ac_grad_norm: float = 2.0
    gamma: float = 0.99
    tau: float = 0.005
    policy_freq: int = 1
    update_actor_target_every: int = 1
    critic_type: str = "quantile"
    n_quantiles: int = 25
    n_nets: int = 5
    top_quantiles_to_drop_per_net: int = 2
    compile: bool = False
    compile_mode: str = "reduce-overhead"
    compile_backend: str = "inductor"
    sampling_precision: str = "float32"
    batch_size: int = 256
    total_steps: int = 1_000_000

    def __post_init__(self):
        for name in ("actor_hidden_dim", "critic_hidden_dim", "n_timesteps", "behavior_sample",
                     "target_sample", "eval_sample", "train_sample", "chosen", "policy_freq",
                     "update_actor_target_every", "n_quantiles", "n_nets", "batch_size", "total_steps"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} 必须是正数")
        if self.time_dim < 4 or self.time_dim % 2:
            raise ValueError("time_dim必须是偶数且大于等于4")
        if self.chosen > self.train_sample:
            raise ValueError("所选样本超出了训练样本")
        if not 0 <= self.top_quantiles_to_drop_per_net < self.n_quantiles:
            raise ValueError("invalid quantile truncation")
        if self.beta_schedule not in ("cosine", "linear", "vp"):
            raise ValueError("invalid beta_schedule")
        if self.q_transform not in ("qadv", "qrelu", "qcut", "qexpn", "qcut0n", "qcut1n"):
            raise ValueError("invalid q_transform")
        if self.critic_type not in ("quantile", "double"):
            raise ValueError("invalid critic_type")
        if not 0 <= self.gamma <= 1 or not 0 <= self.tau <= 1:
            raise ValueError("gamma and tau must be in [0, 1]")
        if self.entropy_alpha < 0 or self.noise_ratio < 0:
            raise ValueError("negative entropy or noise scale")
        if self.sampling_precision not in ("float32", "float16"):
            raise ValueError("invalid sampling_precision")
