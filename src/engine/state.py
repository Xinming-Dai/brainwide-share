import math


class TrainerState:
    """Persisted-across-checkpoints training state.  Running stats:
    ``region_loss_ema`` (per-region smoothed training loss used by the
    curriculum sampler) and ``best_mean_bps`` (best val mean BPS seen, so
    resumed runs don't forget their best score and overwrite ``best/``)."""

    def __init__(self):
        self.epoch: int = 0
        self.step: int = 0
        self.region_loss_ema: dict[str, float] = {}
        self.best_mean_bps: float = -math.inf
        self.train_loss_ema: float = math.nan

    def state_dict(self) -> dict:
        return {
            "epoch": self.epoch,
            "step": self.step,
            "region_loss_ema": self.region_loss_ema,
            "best_mean_bps": self.best_mean_bps,
            "train_loss_ema": self.train_loss_ema,
        }

    def load_state_dict(self, state_dict: dict) -> None:
        self.epoch = state_dict["epoch"]
        self.step = state_dict["step"]
        self.region_loss_ema = state_dict.get("region_loss_ema", {})
        self.best_mean_bps = state_dict.get("best_mean_bps", -math.inf)
        self.train_loss_ema = state_dict.get("train_loss_ema", math.nan)
