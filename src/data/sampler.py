"""Session-homogeneous batch sampler for multi-session training.

``BrainWide.forward`` processes one neuron ordering / region map / calibration
set per batch, so every batch must come from a single session.  This sampler
groups the dataset's global indices by session (using ``BaseDataset.session_ranges``),
shuffles within each session and across the resulting batches every epoch, and
yields fixed-size index lists.

Every yielded batch holds exactly ``batch_size`` indices: each session's trailing
remainder (``< batch_size`` trials) is dropped so the stream is uniform.  That keeps
behavior identical on 1 vs N GPUs — accelerate wraps a custom ``batch_sampler`` in
``BatchSamplerShard`` only when ``num_processes > 1``, and that shard assumes full
batches (round-robining whole batches across ranks and padding the tail for
cross-rank evenness).  Feeding it uniform full batches makes the session grouping
invisible to it while preserving homogeneity.

``non_trial_ratio`` optionally fixes each batch's trial / non-trial (ITI) mix.
Without it the mix is whatever the split holds, which is 71-89% ITI since the
inter-trial windows landed — so the stimulus-locked rows the metric is reported on
would be a small minority of every batch.  With it, each batch takes exactly
``round(batch_size * ratio)`` ITI rows and the rest trial rows, drawn from that
session's two pools.  The batch COUNT is unchanged either way (still
``(end - start) // batch_size`` per session): each pool is cycled through its own
reshuffled order, so the minority pool is simply revisited more often within an
epoch rather than the epoch shrinking to fit it.

Set the epoch with ``set_epoch`` for reproducible per-epoch reshuffling; the trainer
holds a direct reference and calls it before each epoch (accelerate's wrapper keeps a
reference to this instance, so the change propagates).
"""

from collections.abc import Iterator

import numpy as np
import torch
from torch.utils.data import Sampler


def _draw_chunks(
    pool: list[int], n_chunks: int, size: int, g: torch.Generator, shuffle: bool,
) -> list[list[int]]:
    """``n_chunks`` chunks of ``size`` indices drawn from ``pool``.

    Sampling is without replacement within a pass, reshuffling when the pool runs
    out — so a pool far smaller than the total demand is revisited rather than
    starved or truncated (the point of the trial/ITI mix).  A pass's tail of
    ``< size`` leftovers is dropped instead of being carried into the next pass,
    which is what keeps a chunk from repeating a row against the reshuffled pool;
    the tail differs every pass, so nothing is systematically excluded.  The one
    case that cannot avoid repeats is a pool smaller than ``size`` itself."""
    if size <= 0 or n_chunks <= 0:
        return [[] for _ in range(n_chunks)]

    def _pass() -> list[int]:
        order = (torch.randperm(len(pool), generator=g).tolist() if shuffle
                 else list(range(len(pool))))
        return [pool[i] for i in order]

    if len(pool) < size:
        flat: list[int] = []
        while len(flat) < n_chunks * size:
            flat.extend(_pass())
        return [flat[i * size:(i + 1) * size] for i in range(n_chunks)]

    chunks: list[list[int]] = []
    while len(chunks) < n_chunks:
        buf = _pass()
        while len(buf) >= size and len(chunks) < n_chunks:
            chunks.append(buf[:size])
            buf = buf[size:]
    return chunks


class SessionBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        session_ranges: list[tuple[int, int]],
        batch_size: int,
        shuffle: bool = True,
        seed: int = 0,
        row_is_trial: "np.ndarray | None" = None,
        non_trial_ratio: float | None = None,
        row_is_static: "np.ndarray | None" = None,
        batch_mix: "dict | None" = None,
    ) -> None:
        self.session_ranges = [(int(a), int(b)) for a, b in session_ranges]
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0
        # accelerate's BatchSamplerShard reads ``drop_last``; keep it False so the
        # multi-GPU path pads the tail to give every rank an equal batch count.
        # (Per-session remainders are always dropped, independently of this flag.)
        self.drop_last = False
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}.")
        self._num_batches = sum((b - a) // self.batch_size for a, b in self.session_ranges)

        # Per-session (trial pool, ITI pool, ITI rows per batch).  Empty list =
        # no mixing, i.e. the natural composition of the split.
        # THREE-WAY mix (trial / ITI-active / ITI-static) takes precedence over the
        # two-way non_trial_ratio.  Stored as per-session (pools, counts) so a batch
        # is assembled by drawing the fixed count from each pool.
        self.batch_mix = dict(batch_mix) if batch_mix else None
        self._mix3: list[tuple[list[list[int]], list[int]]] = []
        if self.batch_mix is not None:
            if row_is_trial is None or row_is_static is None:
                raise ValueError(
                    "batch_mix needs row_is_trial AND row_is_static "
                    "(BaseDataset builds row_is_static when trainer.data.batch_mix is set)."
                )
            keys = ("trial", "non_trial_active", "non_trial_static")
            fr = np.array([float(self.batch_mix.get(k, 0.0)) for k in keys])
            if (fr < 0).any() or fr.sum() <= 0:
                raise ValueError(f"batch_mix fractions must be >= 0 and sum > 0, got {self.batch_mix}.")
            fr = fr / fr.sum()
            flags = np.asarray(row_is_trial, dtype=bool)
            stat = np.asarray(row_is_static, dtype=bool)
            total = self.session_ranges[-1][1] if self.session_ranges else 0
            if len(flags) != total or len(stat) != total:
                raise ValueError(
                    f"row_is_trial/{len(flags)} row_is_static/{len(stat)} do not span "
                    f"session_ranges ({total})."
                )
            for start, end in self.session_ranges:
                f, st = flags[start:end], stat[start:end]
                pools = [(np.flatnonzero(f) + start).tolist(),
                         (np.flatnonzero(~f & ~st) + start).tolist(),
                         (np.flatnonzero(~f & st) + start).tolist()]
                # Largest-remainder allocation so the counts sum to batch_size exactly,
                # then zero-out empty pools and give their share to the largest live one.
                raw = fr * self.batch_size
                cnt = np.floor(raw).astype(int)
                for j in np.argsort(-(raw - cnt))[: self.batch_size - cnt.sum()]:
                    cnt[j] += 1
                for j, pool in enumerate(pools):
                    if not pool:
                        cnt[j] = 0
                live = [j for j, pool in enumerate(pools) if pool]
                if not live:
                    raise ValueError("a session has no rows in any batch_mix population.")
                short = self.batch_size - int(cnt.sum())
                if short:
                    cnt[max(live, key=lambda j: len(pools[j]))] += short
                self._mix3.append((pools, cnt.tolist()))

        self.non_trial_ratio = None if non_trial_ratio is None else float(non_trial_ratio)
        self._mix: list[tuple[list[int], list[int], int]] = []
        if self.batch_mix is not None:
            pass
        elif self.non_trial_ratio is not None:
            if not 0.0 <= self.non_trial_ratio <= 1.0:
                raise ValueError(
                    f"non_trial_ratio must be in [0, 1], got {self.non_trial_ratio}."
                )
            if row_is_trial is None:
                raise ValueError("non_trial_ratio needs row_is_trial (BaseDataset.row_is_trial).")
            flags = np.asarray(row_is_trial, dtype=bool)
            total = self.session_ranges[-1][1] if self.session_ranges else 0
            if len(flags) != total:
                raise ValueError(
                    f"row_is_trial has {len(flags)} entries but session_ranges span {total}."
                )
            for start, end in self.session_ranges:
                f = flags[start:end]
                trial = (np.flatnonzero(f) + start).tolist()
                non_trial = (np.flatnonzero(~f) + start).tolist()
                k = int(round(self.batch_size * self.non_trial_ratio))
                # Clamp so a nonzero ratio always puts at least one ITI row in a
                # batch (and vice versa) instead of rounding the knob away — but
                # only the exact endpoints 0.0 / 1.0 give single-population batches.
                if 0.0 < self.non_trial_ratio:
                    k = max(k, 1)
                if self.non_trial_ratio < 1.0:
                    k = min(k, self.batch_size - 1)
                # A split with only one population can't be mixed; take what's there.
                if not non_trial:
                    k = 0
                elif not trial:
                    k = self.batch_size
                self._mix.append((trial, non_trial, k))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self._num_batches

    def __iter__(self) -> Iterator[list[int]]:
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)

        batches: list[list[int]] = []
        for s, (start, end) in enumerate(self.session_ranges):
            n = end - start
            n_full = n // self.batch_size
            if self._mix3:
                pools, cnt = self._mix3[s]
                chunks = [_draw_chunks(pool, n_full, k, g, self.shuffle) if k else None
                          for pool, k in zip(pools, cnt)]
                for b in range(n_full):
                    row: list[int] = []
                    for ch in chunks:
                        if ch is not None:
                            row += ch[b]
                    batches.append(row)
                continue
            if self._mix:
                trial, non_trial, k = self._mix[s]
                n_tr = self.batch_size - k
                tr = _draw_chunks(trial, n_full, n_tr, g, self.shuffle)
                nt = _draw_chunks(non_trial, n_full, k, g, self.shuffle)
                for b in range(n_full):
                    batches.append(tr[b] + nt[b])
                continue
            order = torch.randperm(n, generator=g) if self.shuffle else torch.arange(n)
            idx = (order + start)
            for b in range(n_full):
                batches.append(idx[b * self.batch_size:(b + 1) * self.batch_size].tolist())

        if self.shuffle and batches:
            perm = torch.randperm(len(batches), generator=g).tolist()
            batches = [batches[i] for i in perm]

        yield from batches
