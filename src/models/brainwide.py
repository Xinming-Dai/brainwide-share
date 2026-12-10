import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from src.config import ModelConfig, BrainWideOutput
from src.constants import MODALITY_INFO
from src.models.embedder import RegionSpikeEmbedding
from src.models.normalization import TargetNormalizer
from src.models.transformer import RotaryEmbedding, TransformerBlock, sinusoidal_time_pe


N_PREFIX = 2  # [ANIMAL, SESSION] tokens prepended to every sample's sequence


class BrainWide(nn.Module):
    """Two-tower MAE that reconstructs all-region spikes from behavior/video.

    Spikes are an output only — they are never fed to the model.  The model
    maps the visible behavior/video modalities to per-region spike rates:

    Encoder sequence (modality-major, no BOS):

        [ANIMAL  SESSION |
         e_0_t_0 … e_0_t_{T-1} | … | e_{E-1}_t_0 … e_{E-1}_t_{T-1}]

    Decoder sequence:

        [<encoded context> |
         q_0_t_0 … q_0_t_{T-1} | … | q_{R-1}_t_0 … q_{R-1}_t_{T-1}]

    * E = #behavior/video input modalities present, R = #active brain regions.
    * Encoder length = N_PREFIX + E * T; decoder length = (N_PREFIX + E*T) + R*T.
    * Attention is fully bidirectional (no causal mask) in both towers.
    * MAE masking is on the **input** side: at train time each sample randomly
      drops a subset of its behavior/video modalities (``extra_mask_token`` +
      ``dynamic_mask_ratio``).  Every region is a target — there is no
      region-to-region context and no per-sample target sampling.
    * Region query tokens are ``mask_token + region_pe(r) + time_pe`` for every
      active region; the decoder's outputs at those positions feed the
      per-region detokenizer.  Poisson NLL is averaged over all scored regions.
    """

    def __init__(
        self,
        encoder_embeddings: dict[str, nn.Module],
        config: ModelConfig,
        region_embedding: RegionSpikeEmbedding | None = None,
        subjects: list[str] | None = None,
        sessions: list[str] | None = None,
        lfp_tokenizer: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.model_dim = config.model_dim
        self.use_spatial_field = bool(getattr(config, "use_spatial_field", False))
        self.n_heads = config.num_heads
        self.head_dim = config.model_dim // config.num_heads
        self.use_gradient_checkpointing = config.use_gradient_checkpointing
        self.encoder_embeddings = nn.ModuleDict(encoder_embeddings)
        self.region_embedding = region_embedding
        # Per-(probe, region) LFP tokens (model.lfp_tokens="region"); None when LFP
        # is absent or tokenized per probe through encoder_embeddings instead.
        self.lfp_tokenizer = lfp_tokenizer
        self.lfp_exclude_target = bool(getattr(config, "lfp_exclude_target", False))
        self.spike_context = bool(getattr(config, "spike_context", True))
        if self.lfp_tokenizer is not None and self.use_spatial_field:
            raise ValueError("model.lfp_tokens='region' is not supported with use_spatial_field.")

        # Rotary positional embedding — applied to Q/K inside every attention
        # block.  No per-position params, so we can run at T larger than any
        # T seen during training.
        self.rope = RotaryEmbedding(self.head_dim, base=config.rope_base)

        def _stack(depth: int) -> nn.ModuleList:
            return nn.ModuleList([
                TransformerBlock(
                    hidden_size=config.model_dim,
                    inter_size=config.inter_size,
                    n_layers=depth,
                    dropout=config.dropout,
                    act=config.act,
                    mlp_bias=config.mlp_bias,
                    attention_bias=config.attention_bias,
                    n_heads=config.num_heads,
                    fixup_init=config.fixup_init,
                )
                for _ in range(depth)
            ])

        # Encoder contextualizes the visible behavior/video tokens; the decoder
        # maps [encoded context | region query tokens] back to region tokens.
        self.encoder = _stack(config.encoder_depth)
        self.decoder = _stack(config.decoder_depth)
        self.encoder_norm = nn.LayerNorm(config.model_dim)
        self.decoder_norm = nn.LayerNorm(config.model_dim)

        # Single global mask token used to form region query tokens — per-region
        # identity is carried by ``region_embedding.pe(region)``.
        self.mask_token = nn.Parameter(torch.zeros(1, 1, config.model_dim))

        # Separate learnable mask token used by the *extras input dropout* path:
        # at training time each sample independently draws a ratio
        # ``r_b ~ Uniform(dynamic_mask_ratio_min, dynamic_mask_ratio_max)`` and
        # drops ``k_b = round(r_b * E)`` of its E extra-input modalities (chosen
        # uniformly without replacement); every T token of each dropped modality
        # is replaced by this vector.  Per-modality identity is preserved
        # because the per-instance ``mod_emb`` is added *after* the
        # replacement.  No reconstruction loss is computed on these positions.
        self.extra_mask_token = nn.Parameter(torch.zeros(1, 1, config.model_dim))
        self.dynamic_mask_ratio_min = config.dynamic_mask_ratio_min
        self.dynamic_mask_ratio_max = config.dynamic_mask_ratio_max
        if not (0.0 <= self.dynamic_mask_ratio_min <= self.dynamic_mask_ratio_max <= 1.0):
            raise ValueError(
                "Require 0 <= dynamic_mask_ratio_min <= dynamic_mask_ratio_max <= 1, "
                f"got ({self.dynamic_mask_ratio_min}, {self.dynamic_mask_ratio_max})."
            )

        # Cross-region (region-side MAE): every training step samples
        # n ~ randint(region_target_min, region_target_max) target regions (few;
        # dropped from the encoder, decoded as targets) and feeds the rest as
        # spike context through RegionSpikeEncoder.  ``region_target_max == 0``
        # disables it (pure encoding).  See forward().
        self.region_target_min = int(config.region_target_min)
        self.region_target_max = int(config.region_target_max)
        # Weight on the spatial-readout parcel-mean aux loss (0 = off).  Anchors
        # the location-shared mu_loc to the per-region PSTH so the per-neuron
        # delta head carries only the residual.  Only used on the spatial path.
        self.aux_parcel_mean = float(getattr(config, "aux_parcel_mean", 0.0))
        if self.region_target_max > 0 and not (1 <= self.region_target_min <= self.region_target_max):
            raise ValueError(
                "Require 1 <= region_target_min <= region_target_max when region masking is on, "
                f"got ({self.region_target_min}, {self.region_target_max})."
            )

        # [ANIMAL, SESSION] prefix embeddings + string -> id lookup tables.  The id
        # is the *position* in these dicts (insertion order), so the ordered keys
        # are the vocab that must be persisted with a checkpoint and reloaded at
        # eval to survive any later growth/reordering of the global txt files.
        subjects = subjects or []
        sessions = sessions or []
        self.subject_to_id: dict[str, int] = {s: i for i, s in enumerate(subjects)}
        self.session_to_id: dict[str, int] = {e: i for i, e in enumerate(sessions)}
        # Use max(N, 1) so the Embedding exists even when txt files are empty.
        self.subject_emb = nn.Embedding(max(len(subjects), 1), config.model_dim)
        self.session_emb = nn.Embedding(max(len(sessions), 1), config.model_dim)

        # ------------------------------------------------------------------
        # Training objective.  "poisson" fits raw counts with a Poisson NLL (the
        # historical path).  "mse" regresses the Gaussian-smoothed, per-neuron
        # z-scored target and de-standardizes back to a rate for the metric — the
        # same objective the TCN baseline runs under (src/models/normalization.py),
        # so the two trunks stay method-comparable.
        #
        # Supported on BOTH readouts.  The spatial path keeps regions as eval
        # buckets (`region_list` / `get_region_to_indices`), which is all
        # register_target_stats needs, so the same per-(session, region) stats are
        # registered there; _forward_spatial then concatenates them over the target
        # blocks into one (Nt,) vector.  See _target_stats_for_regions.
        # ------------------------------------------------------------------
        self.objective = str(getattr(config, "objective", "poisson"))
        if self.objective not in ("poisson", "mse"):
            raise ValueError(f"model.objective must be 'poisson' or 'mse', got {self.objective!r}")
        self.target_norm = (
            TargetNormalizer(float(getattr(config, "smooth_sigma", 2.0)))
            if self.objective == "mse" else None
        )

        # ------------------------------------------------------------------
        # Per-session input standardization (upstream's `norm_X`; opt-in).  Stats
        # are registered from the train split by build.register_input_stats_from_train,
        # which writes ONE flat (n_feat,) vector per session in a fixed feature
        # layout — so this mirrors BrainWideTCN's `feature_slices` / `n_feat`
        # contract even though the transformer embeds each modality separately.
        # Buffers are non-persistent, like the calibration buffers.
        # ------------------------------------------------------------------
        self.use_input_norm = bool(getattr(config, "input_norm", False))
        # Region-tokenized LFP streams are z-scored through the same per-session
        # layout, so they join the feature layout although they have no embedder.
        lfp_mods = list(self.lfp_tokenizer.mods) if self.lfp_tokenizer is not None else []
        self.feature_mods = sorted(set(self.encoder_embeddings) | set(lfp_mods))
        self.feature_slices: dict[str, tuple[int, int]] = {}
        off = 0
        for m in self.feature_mods:
            dim = int(MODALITY_INFO[m]["dim"])
            self.feature_slices[m] = (off, off + dim)
            off += dim
        self.n_feat = off
        self._input_stats_eids: set[str] = set()

    # ------------------------------------------------------------------
    # Train-split statistics (registered before the optimizer / checkpoint load)
    # ------------------------------------------------------------------

    def register_target_stats(self, eid: str, spikes: Tensor, cluster_regions) -> None:
        """Register per-``(session, region)`` train-split target stats (``mse`` only).

        Called by ``build.register_calibration_from_train`` with the same fixed
        calibration trials the neuron-ID signature uses, at both train and eval
        time.  No-op under ``objective='poisson'``.

        Args:
            eid: Session id, keyed exactly as ``forward`` reads it.
            spikes: ``(M, T, N)`` train-split spike counts for that session.
            cluster_regions: Per-neuron region names, in the session's neuron order.
        """
        if self.target_norm is None or self.region_embedding is None:
            return
        r2i = self.region_embedding.get_region_to_indices(cluster_regions)
        known = set(self.region_embedding.region_list)
        for region, idx in r2i.items():
            if region in known:
                self.target_norm.register(str(eid), region, spikes[:, :, idx])

    def _target_stats_for_regions(self, eid: str, regions) -> tuple[Tensor, Tensor]:
        """Per-neuron ``(mu, sd)`` concatenated over ``regions`` — ``(sum N_r,)`` each.

        The stats are registered per ``(session, region)``, but both the spatial
        readout's target block and the multi-region spike context are ONE tensor whose
        neuron columns were built by iterating regions in order and extending with
        ``r2i[region]``.  ``TargetNormalizer`` registered each region's ``(N_r,)``
        vectors against that same ``r2i``, so concatenating in the SAME region order
        puts each neuron's stats at exactly its own column.  Callers must therefore
        pass ``regions`` in the order they built the neuron index with.
        """
        mus, sds = [], []
        for region in regions:
            mu, sd = self.target_norm.stats(eid, region)
            mus.append(mu)
            sds.append(sd)
        return torch.cat(mus), torch.cat(sds)

    def _normalize_context_spikes(self, eid: str, regions, spikes_c: Tensor) -> Tensor:
        """Put cross-region CONTEXT spikes on the same scale as the ``mse`` target.

        Under ``objective='mse'`` the target is Gaussian-smoothed (``smooth_sigma``)
        and per-neuron z-scored, and every behavior/video input is z-scored
        (``input_norm``) — but the spike-context path used to feed raw counts, the
        only unnormalized input in the model.  That matters here more than it looks:
        raw counts are ~81% zeros at ~0.2 spikes/bin, ``RegionSpikeEncoder`` reads each
        time bin INDEPENDENTLY, and the only part of another region's activity that
        actually transfers is a slow, low-rank shared-gain component — which a single
        unsmoothed bin barely carries.  Smoothing with the SAME kernel and
        standardizing with the SAME train stats as the target hands the encoder the
        signal it can use instead of making the trunk denoise it.

        A side benefit for the neuron dropout inside ``RegionSpikeEncoder``: zeroing a
        neuron in z-space means "this neuron at its mean rate" (a neutral value)
        rather than "this neuron went silent" (a strong, wrong observation).

        No-op under ``objective='poisson'``, where no stats exist and the raw-count
        path is the historical behavior.

        Args:
            eid: Session id, keyed exactly as ``forward`` reads it.
            regions: Context region names, in the order ``spikes_c``'s neuron columns
                were concatenated (a single name is fine for the per-region path).
            spikes_c: ``(B, T, N_c)`` raw context spike counts.

        Returns:
            ``(B, T, N_c)`` smoothed + z-scored context, or ``spikes_c`` unchanged.
        """
        if self.target_norm is None:
            return spikes_c
        mu, sd = self._target_stats_for_regions(eid, regions)
        x = (self.target_norm.smooth(spikes_c.float()) - mu) / sd
        return x.to(spikes_c.dtype)

    @staticmethod
    def _in_stat_name(eid: str, what: str) -> str:
        safe = str(eid).replace(".", "_").replace("-", "_").replace("/", "_")
        return f"_in{what}_{safe}"

    def register_input_stats(self, eid: str, mean: Tensor, std: Tensor) -> None:
        """Register this session's per-feature train-split mean/std (upstream ``norm_X``).

        ``mean`` / ``std`` are ``(n_feat,)`` in this model's fixed feature layout —
        the same contract ``BrainWideTCN`` exposes, so
        ``build.register_input_stats_from_train`` serves both trunks unchanged.
        Idempotent; no-op unless ``model.input_norm`` is on.

        Args:
            eid: Session id, keyed exactly as ``forward`` reads it.
            mean: ``(n_feat,)`` per-feature train-split mean.
            std: ``(n_feat,)`` per-feature train-split standard deviation.

        Raises:
            ValueError: If the stats do not match this model's feature layout.
        """
        if not self.use_input_norm:
            return
        key = self._in_stat_name(eid, "mu")
        if key in self._input_stats_eids:
            return
        if mean.numel() != self.n_feat or std.numel() != self.n_feat:
            raise ValueError(
                f"input stats for {eid} have {mean.numel()} features, expected {self.n_feat}."
            )
        # PERSISTENT: these travel in the checkpoint so eval LOADS what training
        # used instead of re-deriving it from whatever config eval was given (the
        # draw depends on trainer.data.non_trial_ratio).  register_input_stats_from_train
        # still runs first at eval — it creates the buffers so load_state_dict can
        # fill them, and remains the fallback for checkpoints written before this.
        self.register_buffer(key, mean.detach().float().contiguous(), persistent=True)
        self.register_buffer(self._in_stat_name(eid, "sd"),
                             std.detach().float().clamp_min(1e-8).contiguous(), persistent=True)
        self._input_stats_eids.add(key)

    def _normalize_extra(self, mod: str, mod_batch: dict[str, Tensor], eid: str) -> dict[str, Tensor]:
        """Z-score one modality's ``(B, T, D_in)`` tensor with session ``eid``'s train stats.

        Returns ``mod_batch`` untouched when input normalization is off.  Done in
        fp32 and cast back: the batch is bf16 under accelerate's mixed precision,
        where normalization statistics are inaccurate.

        Raises:
            RuntimeError: If ``model.input_norm`` is on but no stats were registered
                for this session.
        """
        if not self.use_input_norm:
            return mod_batch
        mu_name = self._in_stat_name(eid, "mu")
        if not hasattr(self, mu_name):
            raise RuntimeError(
                f"model.input_norm is on but no train-split feature stats for session {eid!r}. "
                "Ensure build.register_input_stats_from_train() ran before training/eval."
            )
        lo, hi = self.feature_slices[mod]
        mu = getattr(self, mu_name)[lo:hi]
        sd = getattr(self, self._in_stat_name(eid, "sd"))[lo:hi]
        x = mod_batch[mod]
        return {**mod_batch, mod: ((x.float() - mu) / sd).to(x.dtype)}

    def input_modalities(self) -> list[str]:
        """Every non-spike input this model can be fed: the behavior/video (and
        per-probe LFP) embedders plus the region-tokenized LFP streams, which have
        no embedder of their own.  What "feed all inputs" means at val and eval."""
        lfp = list(self.lfp_tokenizer.mods) if self.lfp_tokenizer is not None else []
        return sorted(set(self.encoder_embeddings) | set(lfp))

    def is_region_mode(self, input_mods: list[str], target_mods: list[str]) -> bool:
        """``target_mods`` (if non-empty) restricts which regions are scored; it
        must be a subset of the known region list.  Empty = all active regions."""
        if self.region_embedding is None:
            return False
        if not target_mods:
            return True
        return set(target_mods).issubset(set(self.region_embedding.region_list))

    def _run_blocks(self, blocks: nn.ModuleList, norm: nn.Module, x, rope=None) -> Tensor:
        use_ckpt = self.use_gradient_checkpointing and self.training and torch.is_grad_enabled()
        for blk in blocks:
            if use_ckpt:
                x = checkpoint(blk, x, None, rope, use_reentrant=False)
            else:
                x = blk(x, mask=None, rope=rope)
        return norm(x)

    @staticmethod
    def _batch_eid(spk: dict[str, Tensor]) -> str:
        """The single session id for a batch.  Batches must be session-homogeneous
        (one neuron ordering / region map / calibration set per forward), so this
        raises if the batch mixes sessions — a guard against a misconfigured sampler."""
        eids = spk.get("eid")
        if eids is None:
            raise ValueError(
                "BrainWide expects per-sample 'eid' in mod_dict['spikes']. "
                "Ensure trainer.data.load_meta=true and the dataset emits metadata."
            )
        uniq = set(eids) if isinstance(eids, (list, tuple)) else {eids}
        if len(uniq) != 1:
            raise ValueError(
                f"Batch mixes sessions {sorted(uniq)!r}; batches must be "
                f"session-homogeneous (use SessionBatchSampler)."
            )
        return next(iter(uniq))

    def _prefix(self, mod_dict: dict[str, dict[str, Tensor]], B: int, device) -> Tensor:
        """Build the per-sample ``(B, N_PREFIX, D)`` [animal, session] prefix."""
        spk = mod_dict["spikes"]
        subjects = spk.get("subject")
        eids = spk.get("eid")
        if subjects is None or eids is None:
            raise ValueError(
                "BrainWide expects per-sample 'subject' and 'eid' in mod_dict['spikes']. "
                "Ensure trainer.data.load_meta=true and the dataset emits metadata."
            )

        def _ids(values, table: dict[str, int], kind: str) -> list[int]:
            missing = [v for v in values if v not in table]
            if missing:
                raise KeyError(
                    f"{kind} IDs {sorted(set(missing))!r} not found in datasets/neural/{kind}s.txt. "
                    f"Add them and restart."
                )
            return [table[v] for v in values]

        subj = torch.tensor(_ids(subjects, self.subject_to_id, "subject"), device=device)
        sess = torch.tensor(_ids(eids, self.session_to_id, "session"), device=device)
        return torch.stack([self.subject_emb(subj), self.session_emb(sess)], dim=1)  # (B, 2, D)

    def forward(
        self,
        mod_dict: dict[str, dict[str, Tensor]],
        input_mods: list[str] | None = None,
        target_mods: list[str] | None = None,
        context_mods: list[str] | None = None,
        region_masking: bool = False,
    ) -> BrainWideOutput:
        """Behavior/video (+ optional other-region spikes) → per-region spike rates.

        ``context_mods`` (eval): regions whose GT spikes are fed to the encoder as
        cross-region context (never overlapping the scored targets).  ``region_masking``
        (train): let forward sample a few masked target regions (the rest become
        spike context) per ``region_target_min/max`` — overrides ``target_mods`` /
        ``context_mods`` for that step.  Both off → original pure-encoding behavior.
        """
        if input_mods is None:
            input_mods = []
        if target_mods is None:
            target_mods = []
        if not self.is_region_mode(input_mods, target_mods):
            raise ValueError(
                f"BrainWide only supports region-name targets; got target_mods={target_mods}."
            )

        if self.use_spatial_field:
            return self._forward_spatial(
                mod_dict, input_mods, target_mods,
                context_mods=context_mods, region_masking=region_masking,
            )

        spikes = mod_dict["spikes"]["spikes"]                          # (B, T, N) — GT targets only
        cluster_regions = mod_dict["spikes"]["cluster_regions"]
        eid = self._batch_eid(mod_dict["spikes"])                      # single session id for this batch
        B, T, _ = spikes.shape
        D = self.model_dim
        device_ref = spikes.device

        known = set(self.region_embedding.region_list)
        r2i = self.region_embedding.get_region_to_indices(cluster_regions)
        active_regions = sorted(set(r2i).intersection(known))

        # Partition active regions into scored targets (decoded) and spike context
        # (encoded).  Three cases:
        #   1. region_masking (train): EVERY step samples a few target regions
        #      (randint[min, max], clamped to leave ≥1 context) and feeds the rest
        #      as spike context (no mode switch; off only when region_target_max == 0).
        #   2. explicit context_mods (eval cross-region): score target_mods, feed the
        #      given context regions.
        #   3. neither: pure encoding — score target_mods (or all active).
        supports_ctx = self.region_embedding.supports_region_context()
        context_regions: list[str] = []
        if (region_masking and self.training and self.region_target_max > 0
                and supports_ctx and len(active_regions) >= 2):
            R_act = len(active_regions)
            lo = min(self.region_target_min, R_act - 1)                # ≥1 context region
            hi = min(self.region_target_max, R_act - 1)
            n_target = int(torch.randint(lo, hi + 1, (1,), device=device_ref).item())
            perm = torch.randperm(R_act, device=device_ref).tolist()
            scored_regions = sorted(active_regions[i] for i in perm[:n_target])
            context_regions = sorted(active_regions[i] for i in perm[n_target:])
        else:
            # target_mods (if non-empty) restricts which regions are scored; fall
            # back to all active regions when the intersection is empty.
            scored_regions = [r for r in active_regions if not target_mods or r in target_mods] or active_regions
            if context_mods and supports_ctx:
                scored_set = set(scored_regions)
                context_regions = [r for r in active_regions
                                   if r in set(context_mods) and r not in scored_set]
        if not self.spike_context:
            # Keep the target sampling / leave-one-region-out scoring, feed no spikes.
            context_regions = []
        R = len(scored_regions)
        if R == 0:
            raise ValueError("No active known regions in batch — nothing to predict.")

        ref_dtype = self.mask_token.dtype
        time_pe = sinusoidal_time_pe(
            torch.arange(T, device=device_ref), D,
        ).to(dtype=ref_dtype).unsqueeze(0)                             # (1, T, D)

        # ------------------------------------------------------------------
        # Visible behavior/video tokens (the MAE encoder input).  At train time
        # each sample independently drops k_b = round(r_b * E) of its E extras
        # (r_b ~ Uniform(min, max), uniform without replacement): every T token
        # of a dropped modality is replaced by ``extra_mask_token`` (the
        # modality's ``mod_emb`` is still added after, preserving identity).
        # ------------------------------------------------------------------
        extra_mods = sorted(
            m for m in input_mods
            if m not in known and m in self.encoder_embeddings and m in mod_dict
        )
        E = len(extra_mods)

        mod_drop_mask: Tensor | None = None
        if self.training and self.dynamic_mask_ratio_max > 0.0 and E > 0:
            lo, hi = self.dynamic_mask_ratio_min, self.dynamic_mask_ratio_max
            ratios = lo + (hi - lo) * torch.rand(B, device=device_ref)     # (B,)
            ks = (ratios * E).round().long().clamp(min=0, max=E)            # (B,)
            if (ks > 0).any():
                # Per-row random permutation; mod_drop_mask[b, perm[b, j]] = (j < k_b).
                perm = torch.argsort(torch.rand(B, E, device=device_ref), dim=1)
                col_idx = torch.arange(E, device=device_ref).unsqueeze(0)   # (1, E)
                below_k = col_idx < ks.view(B, 1)                           # (B, E)
                mod_drop_mask = torch.zeros(B, E, dtype=torch.bool, device=device_ref)
                mod_drop_mask.scatter_(1, perm, below_k)

        extra_latents: dict[str, Tensor] = {}
        for mi, mod in enumerate(extra_mods):
            # Standardize BEFORE masking, so a dropped modality's replacement token
            # stands in for "no information" rather than for a large offset value.
            d = self.encoder_embeddings[mod](self._normalize_extra(mod, mod_dict[mod], eid))
            x = d["x"]                                                 # (B, T, D)
            if mod_drop_mask is not None:
                drop_b = mod_drop_mask[:, mi].view(B, 1, 1)            # (B, 1, 1)
                x = torch.where(drop_b, self.extra_mask_token.to(dtype=x.dtype).expand_as(x), x)
            extra_latents[mod] = x + d["emb"] + time_pe                # (B, T, D)

        # ------------------------------------------------------------------
        # Cross-region context tokens: each context region's GT spikes are
        # compressed by RegionSpikeEncoder into one (B, T, D) token group, tagged
        # with that region's PE + time PE (mirroring how behavior/video tokens get
        # mod_emb + time_pe and how region query tokens get region_pe + time_pe).
        # The target regions' spikes are NEVER encoded, so there is no leakage.
        # ------------------------------------------------------------------
        # The context is smoothed + z-scored with the SAME kernel/train stats as the
        # mse target (see _normalize_context_spikes); a no-op under poisson.
        context_latents = [
            self.region_embedding.encode(
                self._normalize_context_spikes(eid, [r], spikes[:, :, r2i[r]]), r, eid,
            )
            + self.region_embedding.pe(r) + time_pe
            for r in context_regions
        ]
        n_ctx = len(context_latents)

        # ------------------------------------------------------------------
        # Per-(probe, region) LFP tokens (model.lfp_tokens="region").  With
        # lfp_exclude_target the scored targets' exclusion zones are withheld —
        # masked out of the pooling attention, so they reach no token at all.
        # ------------------------------------------------------------------
        lfp_latents: list[Tensor] = []
        if self.lfp_tokenizer is not None:
            lfp_in = {m: self._normalize_extra(m, mod_dict[m], eid)[m]
                      for m in self.lfp_tokenizer.mods if m in input_mods and m in mod_dict}
            if lfp_in:
                tok, _ = self.lfp_tokenizer(
                    lfp_in, eid, exclude=scored_regions if self.lfp_exclude_target else None,
                )
                if tok is not None:
                    tok = tok.to(dtype=time_pe.dtype)
                    lfp_latents = [tok[:, :, g] + time_pe for g in range(tok.shape[2])]
        n_lfp = len(lfp_latents)

        # [ANIMAL, SESSION] prefix (B, 2, D).
        prefix = self._prefix(mod_dict, B, device_ref)

        # ------------------------------------------------------------------
        # Encoder over [prefix | E behavior/video groups | n_ctx region-spike
        # groups].  RoPE: prefix at 0; each modality/region group spans 1..T.
        # ------------------------------------------------------------------
        enc_groups = [extra_latents[m] for m in extra_mods] + lfp_latents + context_latents
        enc_in = torch.cat([prefix, *enc_groups], dim=1) if enc_groups else prefix
        time_pos = torch.arange(1, T + 1, device=device_ref)
        enc_positions = torch.cat([
            torch.zeros(N_PREFIX, device=device_ref, dtype=time_pos.dtype),
            time_pos.repeat(E + n_lfp + n_ctx),
        ])
        context = self._run_blocks(self.encoder, self.encoder_norm, enc_in, self.rope(enc_positions))
        enc_len = context.shape[1]                                     # N_PREFIX + (E+n_lfp+n_ctx)*T

        # ------------------------------------------------------------------
        # Region query tokens for every scored region: mask_token + region_pe +
        # time_pe.  No spike GT is ever input, so there is no leakage from the
        # queries attending to one another in the decoder.
        # ------------------------------------------------------------------
        mask_expand = self.mask_token.expand(B, T, D)
        region_queries = [
            mask_expand + self.region_embedding.pe(region) + time_pe
            for region in scored_regions
        ]

        # ------------------------------------------------------------------
        # Decoder over [encoded context | R region-query groups].
        # ------------------------------------------------------------------
        dec_in = torch.cat([context, *region_queries], dim=1)          # (B, enc_len + R*T, D)
        dec_positions = torch.cat([enc_positions, time_pos.repeat(R)])
        z = self._run_blocks(self.decoder, self.decoder_norm, dec_in, self.rope(dec_positions))

        region_outputs: dict[str, Tensor] = {
            region: z[:, enc_len + i * T : enc_len + (i + 1) * T, :]
            for i, region in enumerate(scored_regions)
        }                                                              # each (B, T, D)

        # Per-region decode + loss over ALL scored regions.
        poisson = nn.PoissonNLLLoss(reduction="sum", log_input=True)
        mod_preds, mod_targets, mod_loss_dict, mod_n_examples, mod_shape_info = {}, {}, {}, {}, {}
        batch_idx = torch.arange(B, device=device_ref)
        for region in scored_regions:
            # Pass the [subject, session] prefix into the detokenizer so it can
            # read session/subject identity directly (not only via calibration).
            head_out = self.region_embedding.decode(
                region_outputs[region], region, eid, id_tokens=prefix,
            )  # (B, T, N_r)
            gt_spikes = spikes[:, :, r2i[region]]                      # (B, T, N_r)

            if self.objective == "poisson":
                log_rates = head_out
                mod_loss_dict[region] = poisson(log_rates, gt_spikes)
            else:
                # Regress the smoothed, per-neuron z-scored target (see
                # src/models/normalization.py), then de-standardize back to a rate
                # so mod_preds stays log rates for every downstream consumer.
                mu, sd = self.target_norm.stats(eid, region)
                tgt_z = (self.target_norm.smooth(gt_spikes) - mu) / sd
                mod_loss_dict[region] = ((head_out - tgt_z) ** 2).sum()
                log_rates = (head_out * sd + mu).clamp_min(1e-3).log()

            mod_preds[region] = log_rates
            mod_targets[region] = gt_spikes
            mod_n_examples[region] = log_rates.numel()
            mod_shape_info[region] = {
                "r2i": r2i[region],
                "B": B,
                "T": T,
                "N": gt_spikes.shape[-1],
                "batch_idx": batch_idx,
            }

        n = max(len(mod_loss_dict), 1)
        total_loss = (
            sum(mod_loss_dict.values()) / n if mod_loss_dict
            else torch.zeros(1, device=device_ref).squeeze()
        )

        return BrainWideOutput(
            loss=total_loss,
            n_examples=torch.tensor(float(sum(mod_n_examples.values()) / n), device=device_ref),
            aux_loss=None,
            mod_loss=mod_loss_dict,
            mod_n_examples=mod_n_examples,
            mod_preds=mod_preds,
            mod_targets=mod_targets,
            mod_shape_info=mod_shape_info,
        )

    def _forward_spatial(
        self,
        mod_dict: dict[str, dict[str, Tensor]],
        input_mods: list[str],
        target_mods: list[str],
        context_mods: list[str] | None = None,
        region_masking: bool = False,
    ) -> BrainWideOutput:
        """Global locate→identify path (``use_spatial_field``).

        The encoder ingests visible behavior/video AND (Phase 5) a compressed
        spike-context of the non-target neurons (``GlobalSpikeTokenizer``); the
        decoder queries ``M`` coarse brain-field anchor tokens; one shared
        ``GlobalSpikeReadout`` maps the field to per-neuron log rates over the
        TARGET neurons.  Target/context split mirrors the per-region forward:
        ``region_masking`` (train) samples a few target regions; ``context_mods``
        (eval) is explicit leave-one-region-out; else pure encoding (all targets,
        no context).  Loss = single population Poisson NLL over target neurons;
        per-region buckets are reporting only."""
        spikes = mod_dict["spikes"]["spikes"]                          # (B, T, N)
        cluster_regions = mod_dict["spikes"]["cluster_regions"]
        eid = self._batch_eid(mod_dict["spikes"])
        B, T, _ = spikes.shape
        D = self.model_dim
        device_ref = spikes.device
        ref_dtype = self.mask_token.dtype

        known = set(self.region_embedding.region_list)
        r2i = self.region_embedding.get_region_to_indices(cluster_regions)
        active_regions = sorted(set(r2i).intersection(known))

        # --- target / context region split (same rules as the per-region path) ---
        supports_ctx = self.region_embedding.supports_region_context()
        context_regions: list[str] = []
        if (region_masking and self.training and self.region_target_max > 0
                and supports_ctx and len(active_regions) >= 2):
            R_act = len(active_regions)
            lo = min(self.region_target_min, R_act - 1)
            hi = min(self.region_target_max, R_act - 1)
            n_target = int(torch.randint(lo, hi + 1, (1,), device=device_ref).item())
            perm = torch.randperm(R_act, device=device_ref).tolist()
            scored_regions = sorted(active_regions[i] for i in perm[:n_target])
            context_regions = sorted(active_regions[i] for i in perm[n_target:])
        else:
            scored_regions = [r for r in active_regions if not target_mods or r in target_mods] or active_regions
            if context_mods and supports_ctx:
                scored_set = set(scored_regions)
                context_regions = [r for r in active_regions
                                   if r in set(context_mods) and r not in scored_set]
        if not scored_regions:
            raise ValueError("No active known regions in batch — nothing to predict.")

        time_pe = sinusoidal_time_pe(
            torch.arange(T, device=device_ref), D,
        ).to(dtype=ref_dtype).unsqueeze(0)                             # (1, T, D)

        # --- visible behavior/video tokens (same MAE input-dropout as encoding) ---
        extra_mods = sorted(
            m for m in input_mods
            if m not in known and m in self.encoder_embeddings and m in mod_dict
        )
        E = len(extra_mods)
        mod_drop_mask: Tensor | None = None
        if self.training and self.dynamic_mask_ratio_max > 0.0 and E > 0:
            lo, hi = self.dynamic_mask_ratio_min, self.dynamic_mask_ratio_max
            ratios = lo + (hi - lo) * torch.rand(B, device=device_ref)
            ks = (ratios * E).round().long().clamp(min=0, max=E)
            if (ks > 0).any():
                perm = torch.argsort(torch.rand(B, E, device=device_ref), dim=1)
                col_idx = torch.arange(E, device=device_ref).unsqueeze(0)
                below_k = col_idx < ks.view(B, 1)
                mod_drop_mask = torch.zeros(B, E, dtype=torch.bool, device=device_ref)
                mod_drop_mask.scatter_(1, perm, below_k)

        extra_latents: dict[str, Tensor] = {}
        for mi, mod in enumerate(extra_mods):
            d = self.encoder_embeddings[mod](self._normalize_extra(mod, mod_dict[mod], eid))
            x = d["x"]
            if mod_drop_mask is not None:
                drop_b = mod_drop_mask[:, mi].view(B, 1, 1)
                x = torch.where(drop_b, self.extra_mask_token.to(dtype=x.dtype).expand_as(x), x)
            extra_latents[mod] = x + d["emb"] + time_pe

        # --- shared per-neuron queries + spike-context tokens (Phase 5) ---
        q_id, gs = self.region_embedding.neuron_queries(eid)           # each (N, H)
        ctx_groups: list[Tensor] = []
        if context_regions:
            ctx_idx = torch.tensor(
                [i for r in context_regions for i in r2i[r]], device=device_ref,
            )
            # Same scale as the mse target — ctx_idx is built by iterating
            # context_regions in order, so the stats concat in that same order.
            ctx_spikes = self._normalize_context_spikes(
                eid, context_regions, spikes[:, :, ctx_idx],
            )
            ctx_tokens = self.region_embedding.tokenize_context(
                ctx_spikes, gs[ctx_idx], q_id[ctx_idx],
            )                                                          # (B, T, C, D)
            ctx_emb = self.region_embedding.ctx_emb.to(dtype=ref_dtype)
            ctx_groups = [ctx_tokens[:, :, c, :] + ctx_emb + time_pe
                          for c in range(ctx_tokens.shape[2])]
        n_ctx = len(ctx_groups)

        prefix = self._prefix(mod_dict, B, device_ref)
        enc_groups = [extra_latents[m] for m in extra_mods] + ctx_groups
        enc_in = torch.cat([prefix, *enc_groups], dim=1) if enc_groups else prefix
        time_pos = torch.arange(1, T + 1, device=device_ref)
        enc_positions = torch.cat([
            torch.zeros(N_PREFIX, device=device_ref, dtype=time_pos.dtype),
            time_pos.repeat(E + n_ctx),
        ])
        context = self._run_blocks(self.encoder, self.encoder_norm, enc_in, self.rope(enc_positions))
        enc_len = context.shape[1]                                     # N_PREFIX + (E+n_ctx)*T

        # --- M coarse brain-field anchor query tokens (mask + anchor_code + time) ---
        # anchor_code is FIXED and orthogonal across m (see
        # spatial_field.orthogonal_anchor_code): these groups are otherwise
        # permutation-identical and are read by one SHARED readout, so a learnable
        # zero-init code never separated them and the field collapsed to rank ~1.
        M = self.region_embedding.num_anchors
        anchor_code = self.region_embedding.anchor_code.to(dtype=ref_dtype)  # (M, D)
        mask_expand = self.mask_token.expand(B, T, D)
        anchor_queries = [
            mask_expand + anchor_code[m].view(1, 1, D) + time_pe for m in range(M)
        ]
        dec_in = torch.cat([context, *anchor_queries], dim=1)          # (B, enc_len + M*T, D)
        dec_positions = torch.cat([enc_positions, time_pos.repeat(M)])
        z = self._run_blocks(self.decoder, self.decoder_norm, dec_in, self.rope(dec_positions))
        z_field = torch.stack([
            z[:, enc_len + m * T : enc_len + (m + 1) * T, :] for m in range(M)
        ], dim=1)                                                      # (B, M, T, D)

        # --- decode TARGET neurons only (target spikes never entered the encoder) ---
        target_idx: list[int] = []
        blocks: dict[str, tuple[int, int, list[int]]] = {}
        for region in scored_regions:
            start = len(target_idx)
            idxs = r2i[region]
            target_idx.extend(idxs)
            blocks[region] = (start, start + len(idxs), idxs)
        tgt = torch.tensor(target_idx, device=device_ref)
        head_out, mu_loc_t = self.region_embedding.detokenize(
            z_field, q_id[tgt], gs[tgt], id_tokens=prefix,
        )                                                              # (B, T, Nt)
        gt_t = spikes[:, :, tgt]

        # Single population loss over targets (backward) + per-region buckets.
        # Under "poisson" the readout's output IS the log rate.  Under "mse" it is a
        # z-score: standardize the smoothed target with the per-neuron train stats,
        # regress that, then de-standardize back to a log rate so mod_preds stays log
        # rates for every downstream consumer (BPS, plots) — exactly as the per-region
        # path does, just over one concatenated multi-region block.
        tgt_mu = tgt_sd = tgt_z = None
        if self.objective == "poisson":
            log_rate_t = head_out
            total_loss = nn.PoissonNLLLoss(reduction="mean", log_input=True)(log_rate_t, gt_t)
        else:
            tgt_mu, tgt_sd = self._target_stats_for_regions(eid, blocks)
            tgt_z = (self.target_norm.smooth(gt_t) - tgt_mu) / tgt_sd
            total_loss = ((head_out - tgt_z) ** 2).mean()
            log_rate_t = (head_out * tgt_sd + tgt_mu).clamp_min(1e-3).log()

        # --- aux: pin the location-shared mu_loc to the per-region (parcel) mean
        # so it captures the coarse, denoised location response and the per-neuron
        # delta head is left with only the residual.  Target = each region's
        # timestep-wise PSTH (mean spike count over the region's neurons).  This is
        # a training-only regularizer on mu_loc (never used at inference), so it
        # leaks no more than the main Poisson objective already does.
        # The aux target MUST be region-shared: mu_loc is location-shared (gs is
        # pooled by CCF position, so co-located site-mates get a byte-identical
        # mu_loc), so anything per-neuron in the target is unreachable by
        # construction and only adds gradient pressure the delta head must cancel.
        aux_loss = None
        if self.aux_parcel_mean > 0.0 and self.training:
            if self.objective == "poisson":
                # Raw region PSTH, identical for every neuron in the region.
                parcel_targets = []
                for _region, (s, e, idxs) in blocks.items():
                    gt_r = spikes[:, :, torch.tensor(idxs, device=device_ref)]  # (B,T,N_r)
                    parcel_targets.append(
                        gt_r.mean(dim=-1, keepdim=True).expand(-1, -1, e - s))
                aux_term = nn.PoissonNLLLoss(reduction="mean", log_input=True)(
                    mu_loc_t, torch.cat(parcel_targets, dim=-1))
            else:
                # Under "mse" mu_loc is a z-score, so the target has to be one too —
                # but standardizing the region PSTH with PER-NEURON (mu, sd), which
                # this used to do, is NOT the same thing: it folds each neuron's own
                # mean-rate offset into a quantity mu_loc cannot represent.  Measured
                # on 0841d188 (969 neurons at 287 unique xyz): that target had
                # E[z^2] = 1.72 with an irreducible floor of 0.94 for ANY
                # location-shared mu_loc, while the region-shared signal it is meant
                # to teach is only 0.10 — i.e. ~94% of the aux's energy was an offset
                # that z-scoring already removed and that the de-standardization
                # rate = z*sd + mu already supplies for free.  With weight 1.0 that
                # was ~60% of the total training loss (aux 1.35 vs main 0.84).
                # So take the region mean of the ALREADY z-scored target: one time
                # series per region, shared by every neuron in it, floor exactly 0.
                parcel_targets = [
                    tgt_z[:, :, s:e].mean(dim=-1, keepdim=True).expand(-1, -1, e - s)
                    for _region, (s, e, _idxs) in blocks.items()
                ]
                aux_term = ((mu_loc_t - torch.cat(parcel_targets, dim=-1)) ** 2).mean()
            aux_loss = self.aux_parcel_mean * aux_term
        poisson_sum = nn.PoissonNLLLoss(reduction="sum", log_input=True)
        mod_preds, mod_targets, mod_loss_dict, mod_n_examples, mod_shape_info = {}, {}, {}, {}, {}
        batch_idx = torch.arange(B, device=device_ref)
        for region, (s, e, idxs) in blocks.items():
            lr = log_rate_t[:, :, s:e]                                 # (B, T, N_r)
            gt = spikes[:, :, torch.tensor(idxs, device=device_ref)]
            # Reported per-region bucket, in the same units as the per-region path's
            # mod_loss (summed NLL under poisson, summed squared error under mse).
            mod_loss_dict[region] = (
                poisson_sum(lr, gt) if self.objective == "poisson"
                else ((head_out[:, :, s:e] - tgt_z[:, :, s:e]) ** 2).sum()
            )
            mod_preds[region] = lr
            mod_targets[region] = gt
            mod_n_examples[region] = lr.numel()
            mod_shape_info[region] = {
                "r2i": idxs, "B": B, "T": T, "N": gt.shape[-1], "batch_idx": batch_idx,
            }

        n = max(len(mod_loss_dict), 1)
        return BrainWideOutput(
            loss=total_loss,
            aux_loss=aux_loss,
            n_examples=torch.tensor(float(sum(mod_n_examples.values()) / n), device=device_ref),
            mod_loss=mod_loss_dict,
            mod_n_examples=mod_n_examples,
            mod_preds=mod_preds,
            mod_targets=mod_targets,
            mod_shape_info=mod_shape_info,
        )

    @torch.no_grad()
    def generate(
        self,
        mod_dict,
        input_mods=None,
        target_mods=None,
        context_mods=None,
    ) -> BrainWideOutput:
        """Eval shares the training code path: one forward predicts every scored
        region from the given behavior/video inputs (and optional cross-region
        spike context via ``context_mods``)."""
        return self.forward(
            mod_dict, input_mods=input_mods, target_mods=target_mods,
            context_mods=context_mods,
        )
