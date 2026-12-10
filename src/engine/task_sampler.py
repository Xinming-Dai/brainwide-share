from omegaconf import DictConfig

from src.constants import (
    CONTINUOUS_BEHAVIOR,
    DISCRETE_BEHAVIOR,
    KEYPOINT_MODS,
    LFP_MODS,
    LITPOSE_MODS,
    MM_MODS,
    PIXEL_MODS,
    STIM_MODS,
    VIDEO_LATENTS_MODS,
)


_EXTRA_MODS = DISCRETE_BEHAVIOR + CONTINUOUS_BEHAVIOR + VIDEO_LATENTS_MODS + KEYPOINT_MODS + LITPOSE_MODS + MM_MODS + LFP_MODS + STIM_MODS + PIXEL_MODS


class TaskSampler:
    """Per-step ``(input_mods, target_mods)`` provider.

    The model maps behavior/video → all-region spikes in a single forward, so
    there is no per-sample target sampling and no curriculum.  This sampler just
    reports the input side and the candidate scoring pool:

      * ``input_mods``: the behavior/video modalities fed to the encoder.  Uses
        ``cfg.input_mods`` (filtered to known non-spike modalities) when set,
        otherwise every available extra.  Random per-modality masking happens
        inside ``BrainWide.forward`` (``model.dynamic_mask_ratio_*``).
      * ``target_mods``: passed through verbatim — the regions to reconstruct /
        score.  Empty = every active region in the batch.
    """

    def __init__(
        self,
        config: DictConfig,
        available_modalities: list[str],
        state=None,
        region_list: list[str] | None = None,
    ) -> None:
        self.target_mods: list[str] = list(config.target_mods)
        self._extras: list[str] = sorted(
            m for m in available_modalities if m != "spikes" and m in _EXTRA_MODS
        )
        cfg_inp = [m for m in config.input_mods if m in _EXTRA_MODS]
        # Default to all available extras when no explicit input list is given.
        self.input_mods: list[str] = sorted(cfg_inp) if cfg_inp else list(self._extras)

    def sample_task(self) -> tuple[list[str], list[str]]:
        """Return ``(input_mods, target_mods)``."""
        return list(self.input_mods), list(self.target_mods)
