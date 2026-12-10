from dataclasses import dataclass

from torch import Tensor


@dataclass(kw_only=True)
class ModelConfig:
    # Which trunk to build: "transformer" = the two-tower BrainWide MAE (default);
    # "tcn" = the ported facemap-style TCN encoder (src/models/tcn.py), an
    # encoding-only reference architecture run through the SAME dataloader /
    # trainer / calibration / BPS metric for an apples-to-apples comparison.
    # The "tcn" arch reads the `tcn:` sub-section below and IGNORES the transformer
    # fields (depths, heads, rope, ...) apart from model_dim (= readout width) and
    # dynamic_mask_ratio_* (input-modality dropout).
    # "rrr" = pose2visual's reduced-rank regression (src/models/rrr.py), likewise
    # encoding-only; it reads the `rrr:` sub-section and ignores the same fields.
    arch: str = "transformer"
    model_dim: int = 384
    inter_size: int = 768
    # Two-tower MAE: the encoder contextualizes the visible behavior/video
    # tokens; the (typically shallower) decoder maps [encoded context |
    # per-region query tokens] back to region tokens for detokenization.
    encoder_depth: int = 7
    decoder_depth: int = 4
    num_heads: int = 6
    dropout: float = 0.1
    act: str = "softsign"
    mlp_bias: bool = True
    attention_bias: bool = True
    fixup_init: bool = True
    # RoPE base frequency.  10k is the standard choice and is fine for any
    # sequence length the decoder will plausibly see.
    rope_base: float = 10000.0
    # Wrap each TransformerBlock in torch.utils.checkpoint to trade ~30-40%
    # recompute for big activation-memory savings.  Bypassed at eval.
    use_gradient_checkpointing: bool = False
    # Per-sample modality-level input dropout with a *dynamic* ratio.  At
    # training time each sample independently draws a ratio
    # ``r_b ~ Uniform(dynamic_mask_ratio_min, dynamic_mask_ratio_max)`` and
    # drops exactly ``k_b = round(r_b * E)`` of its E extra-input modalities
    # (behaviors + video_latents_*), chosen uniformly without replacement.
    # Every T token of a dropped modality is replaced by a shared learnable
    # ``extra_mask_token``; the per-modality ``mod_emb`` is still added
    # afterwards so the position retains its modality identity.  No
    # reconstruction loss is computed on these positions — this is input-side
    # dropout to prevent over-reliance on any single extra.  Eval always
    # passes all extras through unchanged.  ``max = 0.0`` disables dropout
    # entirely (default).  Set ``min == max`` for a fixed-ratio schedule.
    dynamic_mask_ratio_min: float = 0.0
    dynamic_mask_ratio_max: float = 0.0
    # --- Cross-region prediction (region-side MAE) --------------------------
    # In addition to behavior/video, the encoder ingests OTHER regions' spikes
    # (compressed by RegionSpikeEncoder) to predict held-out regions.  EVERY
    # training step samples a small integer number of target regions
    # ``n ~ randint(region_target_min, region_target_max)`` (inclusive); those n
    # regions are dropped from the encoder and become decoder targets, the rest
    # are fed as spike context.  Targets are kept few (1–3) so context ≫ targets;
    # n is clamped to leave ≥1 context region.  No per-step mode switch — region
    # and behavior masking happen every step.  Behavior/video modalities are
    # dropped independently via ``dynamic_mask_ratio_*``.  ``region_target_max = 0``
    # disables region masking (pure encoding: behavior/video → all regions; default).
    region_target_min: int = 1
    region_target_max: int = 0
    # --- Global spatial readout (opt-in) ------------------------------------
    # Replace the per-region tokenizer/detokenizer with the global
    # locate→identify spatial readout (``GlobalSpikeReadout``): one shared pair
    # over all of a session's neurons, keyed by a continuous per-neuron query
    # (location tokens → q_loc; identity tokens → q_id) + a fine Gaussian-splat
    # term.  Regions survive only as eval-time BPS bucketing.  See
    # ``DESIGN_global_readout.md``.  Encoding-only for now (cross-region tokenizer
    # deferred).  ``False`` = the historical per-region path, byte-identical.
    use_spatial_field: bool = False
    # Weight on the spatial-readout parcel-mean aux loss (0 = off).  Supervises
    # the location-shared mu_loc toward each region's PSTH so the per-neuron
    # delta head carries only the residual.  Model-level (the aux is computed in
    # BrainWide.forward); inert on the non-spatial path.
    aux_parcel_mean: float = 0.0
    # --- Training objective (transformer trunk) -----------------------------
    # Which loss the per-region readout is trained under.  ``model.tcn.objective``
    # is the TCN baseline's own copy of this switch; this one applies to
    # ``arch = "transformer"`` and means exactly the same thing, so a transformer
    # and a TCN run under the same value are method-comparable.
    #   "poisson" — head emits log rates, Poisson NLL on raw counts.  The historical
    #               default (byte-identical to every pre-2026-08-08 run); still the
    #               only option on the spatial-readout path.
    #   "mse"     — THE DEFAULT since 2026-08-08.  Regress the Gaussian-smoothed, per-neuron z-scored target under
    #               MSE, then de-standardize to a rate for the BPS metric (see
    #               src/models/normalization.py).  Two effects: the per-neuron train
    #               mean rate becomes an additive offset (so an untrained head sits
    #               at BPS ~ 0 instead of several bits below it), and the target is
    #               low-passed, so the readout is not asked to chase single-bin
    #               Poisson noise.  Needs the per-(session, region) stats that
    #               register_calibration_from_train() registers.
    # Per-region only: not supported with use_spatial_field (forward raises), so
    # scripts/train.sh pins "poisson" when --spatial_field is passed.
    #
    # THESE THREE FLIP AS A SET: objective="mse" is only coherent together with
    # input_norm=True and region_tokenizer.zero_init_readout=True.  "mse" without
    # zero_init_readout forfeits the start-at-the-null-model benefit (the head emits
    # O(1) noise that the per-neuron sd rescales into a wrong rate); conversely
    # zero_init_readout under "poisson" is actively wrong (head_out = 0 means rate =
    # 1 spike/bin, far above the true ~0.05).  scripts/train.sh's --objective flips
    # all three together in both directions; if you set model.objective by hand, set
    # the other two to match.
    objective: str = "mse"
    # Gaussian smoothing sigma (time bins) applied to the target under "mse"
    # (upstream smooth_sigma = 2.0).  Unused by "poisson", which fits raw counts.
    smooth_sigma: float = 2.0
    # Per-session, per-feature z-scoring of the behavior/video inputs with fixed
    # TRAIN statistics (upstream's ``norm_X``; the TCN's model.tcn.input_norm).
    # The transformer is partly insulated by its per-modality embedders + LayerNorms,
    # but BehaviorEmbedder's first op is an unnormalized Conv1d(k=1), so raw stream
    # scale (per-feature std ~0.18 for video latents vs ~2.0 for whisker, with
    # non-zero means) still reaches it.  Must be PER SESSION: batches are
    # session-homogeneous, so a single global normalizer would train on each
    # session's own statistics and evaluate with an average matching no session.
    # False = historical behavior (raw streams).  Defaults True since 2026-08-08,
    # paired with objective="mse" (see the note there).
    input_norm: bool = True
    # --- LFP (opt-in input; see constants.LFP_MODS) ---------------------------
    # How the per-probe LFP voltage streams are tokenized:
    #   "probe"  — one token per probe per time bin (ProbeEmbedder over all 96
    #              channels).  The original port.
    #   "region" — one token per (probe, Beryl region) channel group per time bin
    #              (RegionLFPTokenizer), so a region's LFP can be withheld as whole
    #              tokens.  Required by lfp_exclude_target.
    lfp_tokens: str = "probe"
    # Withhold every scored target region's own LFP from the encoder: channels
    # labelled with a target region, plus any channel within lfp_exclude_buffer_um
    # (3-D distance) of that region's channels or neurons, since LFP spreads beyond
    # anatomical borders.  Excluded channels never reach any token.  Requires
    # lfp_tokens="region"; only meaningful when targets are a subset of the active
    # regions (region_target_max > 0, scored leave-one-region-out).
    lfp_exclude_target: bool = False
    lfp_exclude_buffer_um: float = 200.0
    # Width of the per-channel embedding inside RegionLFPTokenizer.
    lfp_hidden_dim: int = 64
    # Feed the non-target regions' SPIKES as encoder context when region masking
    # samples targets.  False keeps the per-step target sampling and leave-one-
    # region-out scoring but feeds no spikes — e.g. an LFP-only arm.
    spike_context: bool = True


@dataclass(kw_only=True)
class TCNConfig:
    """Hyperparameters for the ported TCN trunk (``model.arch = "tcn"``).

    Names and defaults follow Tianshu Tan's ``run_tcn_global_chronic.py`` and the
    facemap ``Core`` it wraps, so a value set here means the same thing it means
    upstream.  Only used when ``arch == "tcn"``; inert otherwise.
    """
    # facemap Core geometry.  n_kp = channels the input features are mixed into
    # (null = n_feat, i.e. one channel per input feature, as upstream's identity
    # default does); n_filt = temporal filters per channel (rounded DOWN to even);
    # kernel_size = width of the Gabor-initialized temporal filter bank, clamped to
    # the trial length T at build time (upstream: min(kernel_size, n_bins)).
    n_kp: int | None = None
    n_filt: int = 10
    kernel_size: int = 201
    n_layers: int = 1
    n_med: int = 50
    n_latents: int = 256
    relu_wavelets: bool = True
    relu_latents: bool = True
    # Training objective:
    #   "poisson" — head emits log rates, same Poisson NLL as BrainWide.  This is
    #               the apples-to-apples default: architecture is the only change.
    #   "mse"     — upstream's objective: regress the Gaussian-smoothed, per-neuron
    #               z-scored target under MSE, then de-standardize to a rate for the
    #               BPS metric.  Reproduces her METHOD, not just her architecture.
    objective: str = "poisson"
    # Per-feature standardization of the concatenated (B, T, F) design matrix.
    # Upstream's preprocess_session z-scores every input feature with TRAIN stats
    # before the core ever sees it (``norm_X``), and the facemap Core has NO
    # normalization of its own (Linear -> conv -> ReLU -> Linear -> ReLU) — so
    # without this the raw streams (per-feature std ~0.18 for video latents vs ~2.0
    # for whisker, with non-zero means) hit an unnormalized conv+ReLU stack.  The
    # transformer is insulated from this by its per-modality embedders + LayerNorms,
    # so omitting it would handicap the TCN for a PREPROCESSING reason and confound
    # the architecture comparison.  Implemented as BatchNorm1d over the feature axis:
    # its running stats are accumulated from train batches only and used at eval,
    # which is the same quantity upstream computes once from the train split, and it
    # rides along in the checkpoint.  Set false to ablate.
    input_norm: bool = True
    # Gaussian smoothing sigma (in time bins) applied to the target under "mse"
    # (upstream smooth_sigma=2.0).  Unused by "poisson", which fits raw counts.
    smooth_sigma: float = 2.0
    # Weight on upstream's temporal-smoothness penalty over the conv bank
    # (sum(diff(W)^2), upstream SMOOTHING_PENALTY=0.5).  0 disables it.
    smoothing_penalty: float = 0.5
    # Robustness to keypoint-tracker glitches (both OFF by default = behaviour unchanged).  A keypoint the tracker cannot see (likelihood ~0)
    input_clip: float | None = None
    likelihood_gate: bool = False


@dataclass(kw_only=True)
class RRRConfig:
    """Hyperparameters for the reduced-rank-regression encoder (``model.arch = "rrr"``).

    Names and defaults follow pose2visual's ``RRRGD`` / ``train_rrr_encoder``
    (``n_comp=3``, ``l2=100``).  Only used when ``arch == "rrr"``; inert otherwise.
    The objective is always the upstream one — MSE on the Gaussian-smoothed,
    per-neuron z-scored target — because RRR is linear in that space.
    """
    # Rank of the shared temporal basis: beta(n, :, t) = U_n @ V[:, t].
    n_comp: int = 3
    # Ridge weight on beta (incl. the bias), upstream's ``l2``.  Upstream applies it
    # to a SUMMED squared error over a session's training trials; this repo's loss is
    # a per-element mean, so the penalty is divided by ``l2_ref_trials * T * N`` to
    # land on the same relative scale (100 at ~300 trials is the upstream setting).
    l2: float = 100.0
    l2_ref_trials: float = 300.0
    # Gaussian smoothing of the target in time bins (upstream ``smooth_w = 2``).
    smooth_sigma: float = 2.0
    # z-score the design matrix per session with fixed train stats (upstream ``norm_X``).
    input_norm: bool = True
    dtype: str = "float64"


@dataclass(kw_only=True)
class CNNConfig:
    """Hyperparameters for the direct pixels-to-spikes CNN (``model.arch = "cnn"``).

    The trunk is Wang et al. 2026's end-to-end ``Frame2FrEncoder`` (druckmann-lab/MapVideoAnalysis,
    ``VideoAnalysisUtils/end_to_end.py``): per grayscale 120 x 112 frame three residual blocks (1x1 conv + three 3x3 convs,
    each conv followed by BatchNorm and ReLU, plus a skip), channels 16 / 32 / 32, MaxPool(4) after each block -> a
    1 x 1 x 32 = 32-d feature per frame.  One trunk per camera (late fusion).  Only used when ``arch == "cnn"``.
    """
    # Residual-block channels (one block each) and the max-pool factor after every block.
    channels: tuple[int, ...] = (16, 32, 32)
    pool: int = 4
    use_batch_norm: bool = True
    # Frames of the temporal window around each bin: the paper concatenates the features of 5 consecutive frames and
    # applies ONE linear layer.  Must be odd.
    neighbor_frames: int = 5
    # How the per-frame features (and the behaviors, if any) become the region heads' input:
    #   "window" - the paper: concat of the ``neighbor_frames`` window -> Linear -> model_dim (a pure linear head).
    #   "tcn"    - the SAME temporal core as the TCN arms (model.tcn.*) over the per-bin features, so the arm differs
    #              from the keypoint / ResNet arms only in the visual front end.
    head: str = "window"
    # Recompute each camera's trunk in the backward pass instead of storing its activations (memory, not numerics).
    # Off by default: measured 1.35x faster (A40, batch 8) and only 4.5 GB peak, so there is no memory reason to recompute.
    checkpoint_trunk: bool = False
    # Objective / target smoothing: same meaning as TCNConfig (the mse bundle is the repo default).
    objective: str = "mse"
    smooth_sigma: float = 2.0
    input_norm: bool = True
    # Per-pixel z-score of each camera's frames with fixed per-session train stats (the paper's ``center_frames``).
    pixel_norm: bool = True
    # Zero-init the region heads' input projection is NOT done: the heads themselves are zero-init via
    # region_tokenizer.zero_init_readout (BPS 0 at step 0), as for the TCN.
    dropout: float = 0.0


@dataclass(kw_only=True)
class RegionTokenizerConfig:
    hidden_dim: int = 256
    num_layers: int = 2
    num_heads: int = 4
    tf_drop_rate: float = 0.1
    window_len: int = 60
    # Number of learnable query tokens in RegionSpikeEncoder — the cross-attention
    # spike *encoder* that compresses a region's (B, T, N_r) activity into per-time
    # region tokens for the cross-region task.  Unused when region_target_max = 0.
    num_queries: int = 64
    # Optional dynamic neuron dropout inside RegionSpikeEncoder (per-sample dropout
    # ratio ~ Uniform(low, high)) for population/permutation robustness.  low == high
    # == 0 disables it (default).
    dynamic_dropout_low: float = 0.0
    dynamic_dropout_high: float = 0.0
    # Number of train-split trials used as the fixed neuron-ID calibration set.
    calib_batch_size: int = 64
    # --- Neuron-signature source (ablation) ---------------------------------
    # Where the per-neuron (N_r, hidden_dim) signature that the cross-attn spike
    # encoder/detokenizer use comes from.  Parsed as an ``_``-joined SET of tokens
    # from {calibration, merfish, ephys, waveform}; any combination composes
    # (order-independent), and multiple tokens FUSE via one 2-layer MLP over the
    # concatenated branches.  The tokens:
    #   "calibration" — window-pooled MLP over fixed train-split calibration
    #                   spikes (the default; byte-identical legacy behaviour).
    #   "merfish"     — local Allen MERFISH cell-type branch (Linear+SiLU).
    #   "ephys"       — local IBL ephys-atlas CHANNEL-feature branch (Linear+SiLU).
    #   "waveform"    — per-NEURON spike-waveform branch (Linear+SiLU).
    # Examples: "calibration" (default) | "merfish" | "ephys" | "waveform" |
    #   "calibration_merfish_ephys" | "calibration_waveform" |
    #   "calibration_merfish_ephys_waveform".  When calibration is fused with
    #   feature tokens, its raw (N, hidden_dim) embedding is an extra branch:
    #   concat[ calib, merfish_in(m), ephys_in(e), waveform_in(w) ] -> MLP.
    # KEY distinction: merfish/ephys are per-LOCATION (pooled by CCF position →
    # identical for co-located site-mates, so alone they cannot tell them apart),
    # whereas calibration and WAVEFORM are per-NEURON and DO break co-location ties.
    # NO coordinate (xyz) enters the model under ANY source — xyz is used OFFLINE
    # only, to look up each neuron's atlas features (precompute_*.py).  All feature
    # tokens are STATIC per-neuron atlas features (no spike content, leakage-free);
    # calibration additionally pools fixed train-split spikes (same leakage-free
    # regime).  Each token requires only the h5 metadata it reads — "merfish" needs
    # cluster_merfish, "ephys" needs cluster_ephys, "waveform" needs cluster_waveform
    # (see datasets/ephys/precompute_{merfish,ephys,waveform}.py).  Everything else
    # (per-region cross-attn encoder/decoder, learned region_pe, identity tokens) is
    # unchanged.
    signature_source: str = "calibration"
    # --- "stats" token: COMPUTED calibration fingerprint --------------------
    # A closed-form per-neuron descriptor over the same fixed train-split trials the
    # learned NeuronIDEmbedder reads, replacing "learn what identifies a neuron from
    # the reconstruction loss" with an explicit one: rate statistics (5) +
    # autocorrelation at lags 1..stats_acf_lags + spectral magnitude pooled to
    # stats_fft_bands + (stats_use_corr) population coupling to the leave-one-out
    # population aggregate at lags 0..stats_corr_dims-1.  Width =
    # 5 + acf_lags + fft_bands + (corr_dims if use_corr) = 57 by default.  Frozen as
    # a buffer; only the read-in into the signature space trains.  Inert unless
    # "stats" is in signature_source.
    stats_acf_lags: int = 20
    stats_fft_bands: int = 16
    stats_use_corr: bool = True
    stats_corr_dims: int = 16
    # Feed the [subject, session] prefix embeddings into each region
    # detokenizer as extra cross-attention K/V tokens, so it can distinguish
    # session identity explicitly (not only via the calibration signature).
    use_identity_tokens: bool = True
    # --- Readout ablation (removable) ---------------------------------------
    # Which region readout maps a decoder region token (B, T, D) -> (B, T, N_r)
    # log spike rates:
    #   "cross_attn" — the default population-agnostic cross-attention detokenizer
    #   "linear"     — a per-(session, region) nn.Linear(D, N_r)
    #   "mlp"        — a per-(session, region) Linear(D, h) -> SiLU -> Linear(h, N_r)
    # "linear"/"mlp" heads are built lazily at calibration time (when N_r is known)
    # and are NOT cross-session shareable; they exist only to ablate the cross-attn
    # readout.  For these, use_identity_tokens / num_layers / num_heads are inert.
    readout_type: str = "cross_attn"
    # MLP hidden width as a multiple of that (session, region)'s neuron count N_r
    # (h = max(1, round(readout_mlp_hidden_scale * N_r))).  Only used by "mlp".
    readout_mlp_hidden_scale: float = 2.0
    # Zero the readout's FINAL projection at init, so every head starts at exactly 0.
    # Meaningful under model.objective="mse", where the prediction is
    # ``rate = head_out * sd + mu``: head_out = 0 makes the untrained model exactly
    # the per-neuron mean-rate null model (BPS = 0 at step 0) instead of starting
    # below it and spending epochs climbing back.  With the default init the head
    # emits O(1) noise, which `sd` then scales into a badly wrong rate.  Gradients
    # still flow — the layer's INPUTS differ per neuron, so there is no symmetry to
    # break.  Under "poisson" this is NOT enough on its own (head_out = 0 means
    # rate = 1 spike/bin, far above the true ~0.05) and would need a per-neuron bias
    # initialized to log(mean rate); left off there.  Defaults True since 2026-08-08
    # to match the "mse" default; scripts/train.sh flips it back off with
    # --objective poisson and --spatial_field.
    zero_init_readout: bool = True
    # --- Global spatial readout (model.use_spatial_field) -------------------
    # Two anchor tiers: M coarse brain-field latents (deep, kept small for the
    # 6-session regime) and K_gs fine Gaussian-splat anchors (cheap k-NN).
    num_anchors: int = 32            # M — deep field latents (O((M·T)²)); small on purpose
    num_ctx_tokens: int = 8          # #encoder groups from GlobalSpikeTokenizer (cross-region)
    # Scale of the FIXED orthogonal anchor identity code, in units of the
    # sinusoidal time-PE norm sqrt(model_dim/2).  The M anchor query groups are
    # permutation-identical apart from this code (same mask_token, same time PE,
    # same RoPE positions) and the readout that consumes them is SHARED, so there
    # is no per-anchor weight to break the tie the way per-region detokenizers do
    # for region_pe.  The old learnable zero-init anchor_pe never broke that
    # symmetry: measured on cmp6_tf_spatialall_6sess after 8000 steps the 32 codes
    # were still 98.6% collinear and their distinguishing component was 0.010
    # against a time PE of norm ~13.9 (0.07% of the token), i.e. the field ran at
    # rank ~1.  A fixed orthogonal code is separated by construction at step 0,
    # cannot collapse, and is immune to weight decay.  1.0 puts anchor identity on
    # the same footing as absolute time; 0 disables it (reproduces the collapse).
    anchor_code_scale: float = 1.0
    gs_k: int = 16                   # GS k-NN neighbours per query
    gs_hidden: int = 64              # GS payload MLP hidden width
    locate_layers: int = 1           # locate (gs-query) cross-attn depth
    # Identify (calib-query) cross-attn depth; null = same as locate_layers.  Split
    # out because the two arms carry different loads: mu_loc only has to represent a
    # location-shared baseline, while delta carries every per-neuron deviation, so
    # deepening identify alone is a cheaper capacity knob than deepening both.
    identify_layers: int | None = None
    gs_k: int = 16                   # GS k-NN neighbours per query
    gs_hidden: int = 64              # GS payload MLP hidden width
    gs_sigma_init_um: float = 300.0  # GS Gaussian bandwidth init, ABSOLUTE metres
                                     # (used only when gs_normalize_knn_dist=False)
    # --- GS kernel: normalize k-NN distances by the k-th neighbour -----------
    # The absolute-metre kernel cannot learn its own bandwidth.  exp(-d²/2σ²) is
    # flat wherever σ is large against the neighbourhood radius, and that is
    # exactly where it sat: measured against the real 33,652-anchor atlas, σ=296µm
    # over the 16 nearest anchors gives 15.57 EFFECTIVE anchors of 16 (top weight
    # 0.095 vs 0.0625 for uniform) — a plateau, so ∂w/∂σ ≈ 0 and log_sigma came out
    # of two full runs bit-identical to its init.  Dividing by the k-th neighbour
    # distance makes σ dimensionless and density-adaptive: the normalized distances
    # always span ~[0.14, 1] whatever the local anchor spacing, so the kernel is
    # never in the tail and σ always has gradient.  Measured at gs_sigma_rel_init:
    # 11.27 effective anchors, top weight 0.218, and 8x the sensitivity of the
    # absolute kernel (d(eff)/d(log σ) = +13.4 vs +1.6).
    gs_normalize_knn_dist: bool = True
    gs_sigma_rel_init: float = 0.4   # bandwidth as a FRACTION of the k-th NN distance
    # --- Learned per-anchor codebook ----------------------------------------
    # Width of a learned embedding carried by each of the K atlas anchors, added
    # to the payload before the Gaussian interpolation (0 = off, atlas features
    # only).  Rationale: gs is the readout's ONLY location channel, and every
    # deterministic function of the 82 atlas features is rank-limited — measured
    # participation ratio 6.47 for the raw anchor features, and only 1.52 for the
    # pooled gs the model actually sees.  A learned code per anchor lifts that
    # ceiling to the number of distinct neighbourhoods the recordings touch (1,708
    # on the 6 sessions) while staying spatially smooth, since it is interpolated
    # by the same kernel — so a neuron near known anchors still gets a sensible
    # code and the transfer story survives.  Sized at registration (K is the
    # atlas's, not a config), zero-cost off the spatial path.
    gs_code_dim: int = 32
    drop_location: float = 0.1       # per-neuron location-token dropout (train)
    drop_identity: float = 0.5       # per-neuron identity-token dropout (aggressive)


@dataclass
class BrainWideOutput:
    loss: Tensor | None = None
    n_examples: Tensor | None = None
    # Optional weighted auxiliary loss (spatial readout only): supervises the
    # location-shared mu_loc toward the parcel (region) mean.  None when off.
    aux_loss: Tensor | None = None
    mod_loss: dict[str, Tensor] | None = None
    mod_n_examples: dict[str, Tensor] | None = None
    mod_preds: dict[str, Tensor] | None = None
    mod_targets: dict[str, Tensor] | None = None
    mod_shape_info: dict[str, dict] | None = None
