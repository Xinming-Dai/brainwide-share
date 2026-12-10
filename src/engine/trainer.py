import logging
import math
import os
from datetime import timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
import wandb
from accelerate.utils import DistributedDataParallelKwargs, InitProcessGroupKwargs
from hydra.utils import get_class
from omegaconf import DictConfig, OmegaConf, open_dict
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from src.constants import LFP_MODS, PIXEL_MODS
from src.data.collate import custom_collate_fn, prepare_model_input, to_device
from src.data.dataset import BaseDataset, stratified_row_indices
from src.data.sampler import SessionBatchSampler
from src.engine.baseline import PoissonGLMBaseline, build_baseline_features
from src.engine.inference import InferenceFactory
from src.engine.state import TrainerState
from src.engine.task_sampler import TaskSampler
from src.models.brainwide import BrainWide
from src.utils.accelerator import Accelerator
from src.utils.build import save_run_config, save_vocab
from src.utils.logger import configure_logger
from src.utils.misc import set_seed

logger = logging.getLogger(__name__)


class Trainer:
    def __init__(self, model: BrainWide, config: DictConfig) -> None:
        self.config = config
        set_seed(config.trainer.seed, deterministic=config.trainer.deterministic)
        self._init_accelerator(model)
        configure_logger()
        if self.rank == 0:
            Path(config.log_path).mkdir(parents=True, exist_ok=True)
            Path(config.checkpoint_path).mkdir(parents=True, exist_ok=True)
            logger.info(f"Tracking at {config.log_path}, checkpoints at {config.checkpoint_path}")
            with open(Path(config.log_path) / "config.yaml", "w") as f:
                OmegaConf.save(config, f)
        if dist.is_available() and dist.is_initialized():
            dist.barrier()

        self.state = TrainerState()
        self.model = model.to(dtype=self.model_dtype, device=self.device)

        tc = config.trainer
        self.log_every = tc.log_every
        self.checkpoint_every = tc.checkpoint_every
        self.permanent_checkpoint_every = tc.permanent_checkpoint_every
        self.plot_every = tc.plot_every
        self.region_loss_ema_alpha: float = float(tc.region_loss_ema_alpha)
        self.train_loss_ema_alpha: float = float(getattr(tc, "train_loss_ema_alpha", 0.99))
        self._last_region_losses: dict[str, float] = {}
        self._last_aux_loss: float | None = None

        # Early stopping on val mean BPS (null = off).  Counts CONSECUTIVE
        # validations without a new best; `_update_best` drives it.
        patience = tc.get("early_stop_patience", None)
        self.early_stop_patience: int | None = int(patience) if patience else None
        self._stale_validations = 0
        self._should_stop = False

        # Poisson-GLM behavior→spikes reference baseline, fit lazily on first validation.
        self._baseline_fitted = False

        if self.rank == 0:
            n = sum(p.numel() for p in model.parameters())
            ntrain = sum(p.numel() for p in model.parameters() if p.requires_grad)
            logger.info(f"Params: {n:,} ({ntrain:,} trainable) | Rank {self.rank}/{self.world_size}")

        self._make_dataloader()
        self.max_steps = self._resolve_max_steps()
        self.optimizer = self._make_optimizer()
        self.lr_scheduler = self._make_lr_scheduler()
        if self.rank == 0:
            logger.info(
                f"Recipe | effective_batch={self.effective_batch} "
                f"(per_device={self.per_device_batch} x world={self.world_size} "
                f"x accum={self.grad_accum}) | max_steps={self.max_steps} optimizer steps "
                f"({self.max_steps * self.effective_batch:,} samples) | "
                f"lr={self.lr:g} (={self.base_lr:g} x world={self.world_size}) | "
                f"train micro-batches/epoch={len(self.train_dataloader)}"
            )

        self.accelerator.register_for_checkpointing(self.state)
        (self.model, self.optimizer, self.lr_scheduler,
         self.train_dataloader, self.val_dataloader) = self.accelerator.prepare(
            self.model, self.optimizer, self.lr_scheduler,
            self.train_dataloader, self.val_dataloader,
        )
        self._load_checkpoint()

        unwrapped = self.accelerator.unwrap_model(self.model)
        region_list = (
            unwrapped.region_embedding.region_list
            if getattr(unwrapped, "region_embedding", None) is not None else None
        )
        self.task_sampler = TaskSampler(
            config=config,
            available_modalities=list(config.trainer.data.streams),
            state=self.state,
            region_list=region_list,
        )
        self.inference_factory = InferenceFactory(
            model=self.model,
            dataloader=self.val_dataloader,
            dataset=None,
            device=self.device,
            verbose=self.rank == 0,
            plot=self.plot_every > 0,
            val_metric=OmegaConf.to_container(config.trainer.val_metric, resolve=True),
        )

    # ------------------------------------------------------------------
    # setup helpers
    # ------------------------------------------------------------------

    def _resolve_batching(self) -> tuple[int, int, int]:
        """``(world_size, per_device_batch, grad_accum)`` for a GPU-count-invariant
        effective batch.

        The recipe is defined by ``data.effective_batch_size`` (global samples per
        optimizer step).  ``data.train_batch_size`` is only a per-device memory
        knob, so accumulation absorbs the GPU count::

            grad_accum = effective_batch_size / (train_batch_size * world_size)

        1 GPU  -> 16 x 1 x 4 = 64
        4 GPUs -> 16 x 4 x 1 = 64

        An explicit ``trainer.grad_accum_step`` overrides the derivation (the
        effective batch then floats with the GPU count again — the old behavior).

        The world size is read from the environment because it is needed BEFORE
        ``Accelerator`` exists; ``_init_accelerator`` asserts the two agree.
        """
        tc = self.config.trainer
        world = max(1, int(os.environ.get("WORLD_SIZE", "1")))
        per_dev = int(tc.data.train_batch_size)
        explicit = tc.get("grad_accum_step", None)
        if explicit:
            return world, per_dev, int(explicit)
        eff = tc.data.get("effective_batch_size", None)
        if not eff:
            return world, per_dev, 1
        denom = per_dev * world
        accum = max(1, round(int(eff) / denom))
        if denom * accum != int(eff):
            logger.warning(
                f"effective_batch_size={eff} is not reachable with train_batch_size="
                f"{per_dev} x world_size={world}; using {denom * accum} "
                f"(grad_accum={accum}). Set train_batch_size so it divides evenly."
            )
        return world, per_dev, accum

    def _init_accelerator(self, model=None) -> None:
        os.environ["TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC"] = str(60 * 60)
        env_world, self.per_device_batch, self.grad_accum = self._resolve_batching()
        self.effective_batch = self.per_device_batch * env_world * self.grad_accum
        own_dtype = getattr(model, "param_dtype", None)
        use_bf16 = bool(self.config.trainer.use_bf16) and own_dtype is None
        self.accelerator = Accelerator(
            mixed_precision="bf16" if use_bf16 else "no",
            gradient_accumulation_steps=self.grad_accum,
            # find_unused_parameters=True: (a) extras can be omitted from
            # input_mods on a given step; (b) per-sample target sampling may
            # leave some regions' detokenizer untouched in a small batch.
            # ~10-20% DDP overhead; acceptable for the flexibility.
            kwargs_handlers=[
                DistributedDataParallelKwargs(find_unused_parameters=True),
                InitProcessGroupKwargs(timeout=timedelta(seconds=60 * 60)),
            ],
        )
        self.device = self.accelerator.device
        self.model_dtype = own_dtype or (torch.bfloat16 if use_bf16 else torch.float32)
        self.rank = self.accelerator.process_index
        self.world_size = self.accelerator.num_processes
        if self.world_size != env_world:
            # grad_accum was already baked into the Accelerator from env_world, so a
            # mismatch would silently change the effective batch.  Fail loudly.
            raise RuntimeError(
                f"WORLD_SIZE={env_world} in the environment but accelerate reports "
                f"{self.world_size} processes; the derived effective batch would be wrong. "
                f"Launch via `accelerate launch --num_processes N` (scripts/train.sh does), "
                f"or pin trainer.grad_accum_step explicitly."
            )
        with open_dict(self.config):
            self.config.trainer.grad_accum_step = self.grad_accum
            self.config.trainer.data.effective_batch_size = self.effective_batch
        self.wandb_logger = None
        if self.rank == 0:
            # WANDB_DIR env var lets SLURM scripts stage media on scratch
            # (auto-purged) instead of /work/nvme; falls back to log_path.
            wandb_dir = os.environ.get("WANDB_DIR") or str(Path(self.config.log_path))
            Path(wandb_dir).mkdir(parents=True, exist_ok=True)
            wandb.init(
                project=self.config.project_name,
                name=self.config.run_id,
                config=OmegaConf.to_container(self.config, resolve=True),
                dir=wandb_dir,
            )
            self.wandb_logger = wandb

    def _resolve_max_steps(self) -> int:
        """Budget in OPTIMIZER steps (post-accumulation), invariant to GPU count.

        ``max_steps`` is authoritative.  ``max_epochs`` is only a fallback (and,
        when both are set, an extra cap enforced in ``train``): deriving the budget
        from ``max_epochs * len(dataloader)`` makes it scale with how much data was
        loaded, so a 1-session and a 6-session run configured identically get very
        different optimization budgets.
        """
        tc = self.config.trainer
        if tc.get("max_steps", None):
            return int(tc.max_steps)
        if tc.get("max_epochs", None):
            # len(train_dataloader) is the UNSHARDED micro-batch count here (this
            # runs before accelerator.prepare), so divide by world x accum to get
            # optimizer steps per epoch.
            per_epoch = max(1, len(self.train_dataloader) // (self.world_size * self.grad_accum))
            steps = int(tc.max_epochs) * per_epoch
            if self.rank == 0:
                logger.warning(
                    f"max_steps is null — derived {steps} optimizer steps from "
                    f"max_epochs={tc.max_epochs} x {per_epoch} steps/epoch. This budget "
                    f"depends on the dataset size; set trainer.max_steps for comparable runs."
                )
            return steps
        raise ValueError("Either trainer.max_steps or trainer.max_epochs must be set.")

    def _make_optimizer(self):
        # LR scales with world_size, MATCHING the batch.  `data.train_batch_size` is
        # per DEVICE and accumulation is off by default, so the effective batch is
        # `train_batch_size x world_size`: N GPUs consume N x the samples per
        # optimizer step, and the LR grows with them (linear scaling rule).
        # The configured `lr` is therefore the SINGLE-GPU value — 1 GPU -> 5e-5,
        # 4 GPUs -> 2e-4 (which is what the good 4-GPU checkpoints trained at).
        # CONSEQUENCE: GPU count changes the recipe.  A 1-GPU and a 4-GPU run are
        # different experiments (different LR AND different effective batch), so
        # match the GPU count when comparing runs.
        cfg = OmegaConf.to_container(self.config.trainer.optimizer, resolve=True)
        cls = get_class(cfg.pop("_target_"))
        self.base_lr = float(cfg["lr"])
        self.lr = self.base_lr * self.world_size
        cfg["lr"] = self.lr
        # `log_sigma` (GSField's kernel bandwidth) is excluded from weight decay.
        # It is a log-parameter, so decay does not shrink it toward "small" — it
        # drags it toward exp(0) = 1, i.e. a bandwidth of one k-th-NN distance,
        # which is precisely the near-uniform kernel the normalized-distance
        # parameterization exists to avoid (and, in absolute-metre mode, 1 metre).
        # Kept narrow on purpose: a blanket no-decay rule for all ndim<=1 params
        # would also change the per-region arms and break the cmp6 comparison.
        decay, no_decay = [], []
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            (no_decay if name.endswith("log_sigma") else decay).append(p)
        cfg["params"] = [{"params": decay}]
        if no_decay:
            cfg["params"].append({"params": no_decay, "weight_decay": 0.0})
        return cls(**cfg)

    def _make_lr_scheduler(self):
        cfg = OmegaConf.to_container(self.config.trainer.scheduler, resolve=True)
        cls = get_class(cfg.pop("_target_"))
        # OneCycleLR drives the LR from its own ``max_lr`` at every step, overriding
        # the optimizer's ``lr`` — so a mismatch between the two silently wins here.
        if cfg.get("max_lr") is not None:
            lr = self.config.trainer.optimizer.get("lr", None)
            if lr is not None and float(cfg["max_lr"]) != float(lr):
                raise ValueError(
                    f"trainer.scheduler.max_lr ({cfg['max_lr']}) != trainer.optimizer.lr ({lr}). "
                    f"OneCycleLR overrides the optimizer's lr, so these must match."
                )
            # Both are configured as SINGLE-GPU values; scale by world_size exactly
            # as _make_optimizer does, or OneCycle would immediately overwrite the
            # optimizer's scaled lr with the unscaled one.
            cfg["max_lr"] = float(cfg["max_lr"]) * self.world_size
        # accelerate's AcceleratedScheduler steps the wrapped scheduler
        # `num_processes` times per OPTIMIZER step (and not at all on accumulation
        # micro-steps), so the cycle length must be expressed in those inner steps
        # for the anneal to finish exactly at max_steps on any GPU count.
        cfg["optimizer"] = self.optimizer
        cfg["total_steps"] = self.max_steps * self.world_size
        with open_dict(self.config):
            self.config.trainer.max_steps = self.max_steps
        return cls(**cfg)

    def _make_dataloader(self) -> None:
        dc = self.config.trainer.data
        selected_cols = [str(s) for s in dc.streams]
        collate = lambda b: custom_collate_fn(
            b, int(dc.max_time_len), int(dc.max_space_len), float(dc.pad_value),
        )

        def make_loader(partition, batch_size, shuffle, non_trial_ratio=None, batch_mix=None):
            ds = BaseDataset(
                dataset_dir=self.config.data_path,
                partition=list(partition),
                selected_cols=selected_cols,
                config=dc,
            )
            # Session-homogeneous batches: every batch comes from one session so the
            # model sees a single neuron ordering / calibration set per forward.  The
            # sampler is seeded by (seed + epoch) with no rank term, so all ranks
            # produce the same batch stream and accelerate's BatchSamplerShard
            # round-robins whole (homogeneous) batches across ranks.
            num_workers = int(dc.num_workers)
            sampler = SessionBatchSampler(
                session_ranges=ds.session_ranges,
                batch_size=int(batch_size),
                shuffle=bool(shuffle),
                seed=int(self.config.trainer.seed),
                row_is_trial=ds.row_is_trial,
                non_trial_ratio=non_trial_ratio,
                row_is_static=getattr(ds, "row_is_static", None),
                batch_mix=batch_mix,
            )
            loader = DataLoader(
                ds, batch_sampler=sampler,
                num_workers=num_workers,
                persistent_workers=bool(dc.persistent_workers) and num_workers > 0,
                pin_memory=torch.cuda.is_available(),
                prefetch_factor=int(getattr(dc, "prefetch_factor", 4)) if num_workers > 0 else None,
                collate_fn=collate,
            )
            return loader, sampler

        # Keep a direct reference to the train batch sampler: accelerate's wrapper
        # holds a reference to this same instance, so calling set_epoch here drives
        # the per-epoch reshuffle without depending on accelerate's set_epoch chain.
        # The trial/ITI mix applies to TRAINING only: validation must score every
        # held-out row it has, and the trial vs non-trial split of the val metric is
        # done at scoring time (InferenceFactory.run), not by resampling batches.
        bmix = dc.get("batch_mix", None)
        bmix = OmegaConf.to_container(bmix, resolve=True) if bmix is not None else None
        self.train_dataloader, self._train_batch_sampler = make_loader(
            dc.train_partition, dc.train_batch_size, dc.train_shuffle,
            non_trial_ratio=dc.get("non_trial_ratio", None), batch_mix=bmix)
        if bmix:
            n_st = int(np.asarray(self.train_dataloader.dataset.row_is_static).sum())
            n_all = len(self.train_dataloader.dataset.row_is_static)
            logger.info(
                f"Batch mix | {bmix} (batch_size={dc.train_batch_size}) | "
                f"pool: {n_st}/{n_all} train rows labelled ITI-static "
                f"(< p{dc.get('static_percentile', 25.0):g} of that session's trial-row movement)")
        self.val_dataloader, self._val_batch_sampler = make_loader(
            dc.val_partition, dc.val_batch_size, dc.val_shuffle)

    # ------------------------------------------------------------------
    # checkpoint helpers
    # ------------------------------------------------------------------

    def _broadcast_flag(self, flag: bool) -> bool:
        """Broadcast a rank-0 boolean decision to all ranks, so collective saves
        stay balanced under DDP.  No-op when not distributed."""
        if not (dist.is_available() and dist.is_initialized()):
            return flag
        obj = [flag]
        dist.broadcast_object_list(obj, src=0)
        return bool(obj[0])

    def _save_checkpoint(self, tag: str = "last") -> None:
        # accelerate.save_state is collective (calls wait_for_everyone) and only
        # writes on the main process, so EVERY rank must call it — gating to
        # rank 0 would deadlock the others at the barrier.
        ckpt = Path(self.config.checkpoint_path) / tag
        ckpt.mkdir(parents=True, exist_ok=True)
        self.accelerator.save_state(str(ckpt))
        if self.rank == 0:
            # Snapshot the subject/session vocab so eval rebuilds the same prefix
            # ids even after the global txt files grow (see build.save_vocab), and
            # the resolved run config so eval can tell whether it is about to score
            # this checkpoint the way it was trained (see build.save_run_config).
            save_vocab(ckpt, self.accelerator.unwrap_model(self.model))
            save_run_config(ckpt, self.config)
            logger.info(f"Saved checkpoint to {ckpt}")

    def _load_checkpoint(self) -> None:
        """Resume only when ``resume_state_dir`` is given (an accelerate state dir
        such as ``<run>/last``); otherwise start fresh."""
        rsd = self.config.get("resume_state_dir", None)
        if not rsd:
            if self.rank == 0:
                logger.info("No resume_state_dir given — starting fresh.")
            return
        ckpt = Path(rsd)
        if not (ckpt / "model.safetensors").exists():
            raise FileNotFoundError(f"resume_state_dir {ckpt} has no accelerate state.")
        # load_state is called by every rank (each loads identical weights).
        self.accelerator.load_state(str(ckpt))
        if self.rank == 0:
            logger.info(f"Resumed from {ckpt} (step={self.state.step}, epoch={self.state.epoch})")

    # ------------------------------------------------------------------
    # training
    # ------------------------------------------------------------------

    def run_one_step(self, batch) -> tuple[torch.Tensor, float | None, bool]:
        """One micro-batch.  Returns ``(loss, grad_norm, stepped)`` where ``stepped``
        is True only on an accumulation boundary, i.e. when an actual optimizer
        step happened — that is the unit ``state.step`` counts."""
        with self.accelerator.accumulate(self.model):
            batch = to_device(batch, self.device)
            input_mods, target_mods = self.task_sampler.sample_task()
            outputs = self.model(
                mod_dict=prepare_model_input(batch),
                input_mods=input_mods,
                target_mods=target_mods,
                region_masking=True,
            )

            # Per-region Poisson NLL, per-example normalized.  Every active
            # region is reconstructed each step, so per_region is non-empty.
            per_region_regions, per_region_losses = [], []
            for region, mod_loss in outputs.mod_loss.items():
                n = outputs.mod_n_examples[region]   # Python int (numel)
                if n <= 0:
                    continue
                per_region_regions.append(region)
                per_region_losses.append(mod_loss / n)

            loss = sum(per_region_losses) / len(per_region_losses)
            # Spatial-readout parcel-mean aux (already weighted in the model);
            # None on the non-spatial path or when aux_parcel_mean == 0.
            aux_loss = getattr(outputs, "aux_loss", None)
            if aux_loss is not None:
                self._last_aux_loss = float(aux_loss.detach().float().cpu())
                loss = loss + aux_loss
            else:
                self._last_aux_loss = None
            self.accelerator.backward(loss)

            # One host sync per step (not R+1): stack, detach, then .tolist().
            ema_vals = torch.stack(per_region_losses).detach().float().cpu().tolist()
            alpha = self.region_loss_ema_alpha
            finite_vals = []
            self._last_region_losses = {}
            for region, val in zip(per_region_regions, ema_vals):
                if math.isfinite(val):
                    prev = self.state.region_loss_ema.get(region, val)
                    self.state.region_loss_ema[region] = alpha * prev + (1 - alpha) * val
                    self._last_region_losses[region] = val
                    finite_vals.append(val)

            # Smoothed train loss for stable monitoring under per-sample
            # target-region sampling + modality-level extras dropout.  Reuses
            # the existing host sync — no extra .item() cost.
            if finite_vals:
                step_loss_val = sum(finite_vals) / len(finite_vals)
                tla = self.train_loss_ema_alpha
                prev_tl = self.state.train_loss_ema
                self.state.train_loss_ema = (
                    step_loss_val if not math.isfinite(prev_tl)
                    else tla * prev_tl + (1 - tla) * step_loss_val
                )

            # All three are no-ops during accumulation; only fire on sync boundary.
            tc = self.config.trainer
            grad_norm = None
            stepped = bool(self.accelerator.sync_gradients)
            if stepped and tc.max_grad_norm is not None:
                grad_norm = self.accelerator.clip_grad_norm_(self.model.parameters(), tc.max_grad_norm).item()
            self.optimizer.step()
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()
            self.optimizer.zero_grad()

        return loss.detach(), grad_norm, stepped

    def _log_step(self, loss: torch.Tensor, grad_norm: float | None) -> None:
        lr = self.lr_scheduler.get_last_lr()[0] if self.lr_scheduler else self.optimizer.param_groups[0]["lr"]
        metrics = {
            "train/loss": loss.item(),
            "learning_rate": lr,
            "epoch": self.state.epoch,
        }
        if grad_norm is not None:
            metrics["train/grad_norm"] = grad_norm
        if getattr(self, "_last_aux_loss", None) is not None:
            metrics["train/aux_loss"] = self._last_aux_loss
        # GSField bandwidth (spatial readout only).  Logged because the previous
        # parameterization silently could not learn: log_sigma came out of two full
        # runs bit-identical to its init, and nothing on the dashboard showed it.
        gs = getattr(getattr(self.accelerator.unwrap_model(self.model), "region_embedding", None), "gs", None)
        if gs is not None:
            metrics["train/gs_sigma"] = float(gs.log_sigma.detach().exp())
        if math.isfinite(self.state.train_loss_ema):
            metrics["train/loss_ema"] = self.state.train_loss_ema
        for r, v in self.state.region_loss_ema.items():
            metrics[f"train/region_loss_ema/{r}"] = v
        for r, v in self._last_region_losses.items():
            metrics[f"train/region_loss/{r}"] = v

        logger.info(f"metrics={metrics}")
        if self.wandb_logger:
            self.wandb_logger.log(metrics, step=self.state.step)

    def _update_best(self, metrics: dict) -> None:
        # Only rank 0 has the metrics, so it decides; the save itself is
        # collective, so broadcast the decision and let every rank call it.
        # The broadcast result also drives early stopping, so every rank agrees
        # on when to leave the training loop (a rank-local decision would hang
        # the others at the next collective).
        improved = False
        if self.rank == 0:
            # Per-REGION scores only.  Match on the last path segment, not the
            # whole key: the trial / non-trial split adds val/trial/mean_metric
            # and val/nontrial/mean_metric, which an exact-string exclusion would
            # let through and average into model selection alongside the regions.
            region_scores = [
                v for k, v in metrics.items()
                if k.startswith("val/") and k.endswith("_metric")
                and not k.startswith("val/baseline/")
                and k.rsplit("/", 1)[-1] not in ("spikes_metric", "mean_metric")
            ]
            if region_scores:
                mean_bps = float(np.mean(region_scores))
                if mean_bps > self.state.best_mean_bps:
                    self.state.best_mean_bps = mean_bps
                    logger.info(f"New best mean BPS: {mean_bps:.4f}")
                    improved = True
        # Reassign from the broadcast so EVERY rank shares rank 0's verdict —
        # otherwise the early-stop counter below would diverge across ranks and
        # some would leave the loop while others waited at a collective.
        improved = self._broadcast_flag(improved)
        if improved:
            self._save_checkpoint(tag="best")
        if self.early_stop_patience:
            self._stale_validations = 0 if improved else self._stale_validations + 1
            if self._stale_validations >= self.early_stop_patience:
                self._should_stop = True
                if self.rank == 0:
                    logger.info(
                        f"Early stop: no val improvement in {self._stale_validations} "
                        f"validations (best mean BPS {self.state.best_mean_bps:.4f})."
                    )

    def run_one_epoch(self) -> None:
        tc = self.config.trainer
        for batch in tqdm(self.train_dataloader, disable=self.rank != 0):
            loss, grad_norm, stepped = self.run_one_step(batch)
            if not stepped:
                continue                       # mid-accumulation micro-batch
            # state.step counts OPTIMIZER steps, each consuming exactly
            # effective_batch_size samples — so every cadence below means the same
            # amount of training regardless of GPU count or accumulation depth.
            self.state.step += 1
            step = self.state.step
            if step % self.log_every == 0 and self.rank == 0:
                self._log_step(loss, grad_norm)
            if step % self.checkpoint_every == 0:
                self._save_checkpoint(tag="last")
            if tc.validate_every > -1 and step % tc.validate_every == 0:
                self._update_best(self.validate())
            if self.permanent_checkpoint_every > -1 and (step == 1 or step % self.permanent_checkpoint_every == 0):
                self._save_checkpoint(tag=f"epoch_{self.state.epoch}_step_{step}")
            if step >= self.max_steps or self._should_stop:
                break
        self.state.epoch += 1

    def train(self) -> None:
        tc = self.config.trainer
        # `max_steps` (optimizer steps) is the authoritative bound and is GPU-count
        # invariant, since each step consumes effective_batch_size samples.
        # `max_epochs` is an optional extra cap for "at most N passes over the data".
        max_epochs = tc.get("max_epochs", None)
        while self.state.step < self.max_steps and not self._should_stop:
            if max_epochs is not None and self.state.epoch >= int(max_epochs):
                break
            if self.rank == 0:
                logger.info(f"Epoch {self.state.epoch} (step {self.state.step}/{self.max_steps}) ...")
            # Reshuffle batches for this epoch.  Same epoch on every rank -> same
            # stream -> accelerate's per-rank batch shard stays consistent.
            self._train_batch_sampler.set_epoch(self.state.epoch)
            self.run_one_epoch()
        self._save_checkpoint(tag="last")

    def validate(self) -> dict:
        self._maybe_fit_baseline()
        # Validation always feeds ALL behavior/video (input_mods=None -> all
        # extras); target_mods restricts which regions are scored (empty = all).
        target_mods = self.task_sampler.target_mods or None
        # Throttle figure generation + wandb image upload to plot_every cadence.
        should_plot = self.plot_every > 0 and self.state.step % self.plot_every == 0
        self.inference_factory.plot = should_plot

        metrics = self.inference_factory.run(input_mods=None, target_mods=target_mods)

        if self.rank == 0:
            metrics["val/epoch"] = self.state.epoch
            logger.info(f"Validation: {metrics=}")
            if self.wandb_logger:
                self.wandb_logger.log(metrics, step=self.state.step)
                if should_plot and hasattr(self.inference_factory, "plot_figures"):
                    self._log_plot_figures()

        self.model.train()
        return metrics

    def _maybe_fit_baseline(self) -> None:
        """Fit Poisson-GLM behavior→spikes baselines per session and per **regime**
        (trial / non-trial), on the train split.

        Each session has its own neuron columns, so multi-session needs separate
        GLMs per eid (keyed by the eid ``forward`` reads, so validation can look
        them up per batch).  Fit on **every** rank from the same (unsharded)
        per-session train split, so each rank holds identical baselines and can
        score its own val shard under DDP.  Reuses ``BaseDataset`` so behaviors +
        per-view video latents align exactly with what the model sees.  No-op if
        disabled or already attempted.

        **Why per regime.**  BPS scores each row set against ITS OWN mean-rate
        null, so a single GLM fit on a mixture carries per-neuron intercepts
        sitting between the two regimes' rates and is penalized on both — an
        artifact of the fit, not a failure to explain anything.  A per-regime fit
        starts at its own null, and the trial-only one is continuous with every
        pre-ITI baseline curve.  It is not an unfairly strong reference either:
        the model can already tell the regimes apart from its own inputs, since
        block/choice/reward are all-zero one-hots on non-trial rows and never on
        trial rows.  A split with only one regime (pre-ITI h5) simply fits one."""
        tc = self.config.trainer
        if self._baseline_fitted or not getattr(tc, "log_baseline", False):
            return
        self._baseline_fitted = True  # attempt once, regardless of outcome
        unwrapped = self.accelerator.unwrap_model(self.model)
        if getattr(unwrapped, "region_embedding", None) is None:
            return
        # Behavior/video only: the GLM is the fixed behavior->spikes reference every
        # run is read against, so it must not change meaning when --lfp adds inputs.
        extras = sorted(m for m in unwrapped.encoder_embeddings if m not in LFP_MODS and m not in PIXEL_MODS)
        if not extras:
            if self.rank == 0:
                logger.info("No behavior/video modalities — skipping GLM baseline.")
            return

        dc = tc.data
        collate = lambda b: custom_collate_fn(
            b, int(dc.max_time_len), int(dc.max_space_len), float(dc.pad_value),
        )
        cap = getattr(tc, "baseline_max_trials", None)
        ridge = float(getattr(tc, "baseline_ridge", 1e-2))
        seed = int(getattr(tc, "seed", 0))

        # eid -> {"trial": GLM, "non_trial": GLM} — whichever regimes have rows.
        baselines: dict[str, dict[str, PoissonGLMBaseline]] = {}
        # Each session may expose a different subset of behavior/video (e.g. a
        # session with no body camera lacks body_motion_energy / tail_speed), so
        # the GLM feature set is per-session.  Body-cam status is per-session, not
        # per-split, so the same extras hold across this session's train/val/test
        # — fit-time and predict-time feature dim/ordering stay consistent.
        extras_by_eid: dict[str, list[str]] = {}
        for partition in list(dc.train_partition):       # one session per partition
            ds = BaseDataset(
                dataset_dir=self.config.data_path,
                partition=[partition],
                selected_cols=["spikes"] + extras,
                config=dc,
            )
            # One fit per regime, each over ALL of that regime's rows (capped by
            # baseline_max_trials).  ratio=0.0 selects the trial rows, 1.0 the ITI
            # rows, so neither fit depends on trainer.data.non_trial_ratio.
            for kind, ratio in (("trial", 0.0), ("non_trial", 1.0)):
                rows = stratified_row_indices(ds.row_is_trial, cap, ratio, seed)
                if not len(rows):
                    continue        # this split has no rows of that regime
                # Modest worker count: every rank reads the split here (one pass).
                loader = DataLoader(
                    Subset(ds, rows.tolist()), batch_size=int(dc.train_batch_size),
                    shuffle=False, num_workers=min(int(dc.num_workers), 2), collate_fn=collate,
                )
                Xs, Ys, seen, n_real, eid, extras_eid = [], [], 0, None, None, None
                for batch in tqdm(loader, desc=f"fit glm baseline [{partition}/{kind}]",
                                  disable=self.rank != 0):
                    batch = to_device(batch, self.device)
                    mod_dict = prepare_model_input(batch)
                    if eid is None:
                        eid = unwrapped._batch_eid(mod_dict["spikes"])    # key matches forward
                        # Intersect the global embedder set with what this session
                        # actually loaded (sorted = deterministic feature ordering).
                        extras_eid = [m for m in extras if m in mod_dict]
                    feats = build_baseline_features(mod_dict, extras_eid)  # (B, T, F)
                    spk = mod_dict["spikes"]["spikes"]                     # (B, T, N)
                    if n_real is None:
                        r2i = unwrapped.region_embedding.get_region_to_indices(
                            mod_dict["spikes"]["cluster_regions"]
                        )
                        n_real = 1 + max((max(idx) for idx in r2i.values()), default=-1)
                    Xs.append(feats.reshape(-1, feats.shape[-1]))
                    Ys.append(spk[..., :n_real].reshape(-1, n_real))
                    seen += spk.shape[0]
                if not Xs:
                    continue
                X = torch.cat(Xs, dim=0)
                Y = torch.cat(Ys, dim=0)
                baselines.setdefault(eid, {})[kind] = PoissonGLMBaseline(
                    ridge=ridge, device=self.device).fit(X, Y)
                extras_by_eid[eid] = extras_eid
                if self.rank == 0:
                    missing = sorted(set(extras) - set(extras_eid))
                    logger.info(
                        f"Fitted {kind} GLM baseline for {eid} (ridge={ridge}) on {seen} "
                        f"train rows ({X.shape[0]} samples, F={X.shape[1]}, N={Y.shape[1]})."
                        + (f" Missing modalities for this session: {missing}." if missing else "")
                    )
        if baselines:
            self.inference_factory.set_baseline(baselines, extras_by_eid)

    def _log_plot_figures(self) -> None:
        names = {0: "population", 1: "single_neuron"}
        for mod, figs in self.inference_factory.plot_figures.items():
            for i, fig in enumerate(figs):
                self.wandb_logger.log(
                    {f"val/{mod}_{names[i]}": wandb.Image(fig)},
                    step=self.state.step,
                )
                plt.close(fig)
