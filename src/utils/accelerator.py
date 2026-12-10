"""Huggingface framework patches.

This module used to override ``Accelerator.load_state`` with a hand-copied
version of accelerate's own implementation.  That copy was truncated: it stopped
right after ``load_accelerator_state`` (which restores model / optimizer /
scheduler / dataloader-sampler / RNG state) and dropped accelerate's trailing
block that reloads registered custom objects::

    for index, obj in enumerate(self._custom_objects):
        load_custom_state(obj, input_dir, index)

so our ``TrainerState`` (step, epoch, best_mean_bps, region_loss_ema,
train_loss_ema) was written at save time but silently reset to defaults on every
resume — clobbering ``best/``, reshuffling to the wrong epoch, and restarting the
step counter.  ``save_state`` was never overridden, so there is no reason to
override ``load_state`` either: accelerate's stock implementation restores the
custom objects too.  We now re-export it unchanged.
"""

from accelerate import Accelerator

__all__ = ["Accelerator"]
