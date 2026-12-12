from dataclasses import dataclass


@dataclass
class TrainConfig:
    max_steps: int
    batch_size: int
    lr: float
    eval_interval: int
    eval_iters: int
    log_interval: int
    grad_accum_steps: int
    warmup_steps: int
    min_lr_ratio: float
    weight_decay: float
    grad_clip: float
    seed: int = 1337