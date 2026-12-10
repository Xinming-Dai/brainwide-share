"""Direct pixels-to-spikes CNN (Wang et al. 2026) as a drop-in alternative to the BrainWide transformer.

Ported from the end-to-end model of "Brain-wide analysis reveals movement encoding structured across and within brain areas"
(Nat Neurosci 2026; code ``druckmann-lab/MapVideoAnalysis``, ``VideoAnalysisUtils/end_to_end.py::Frame2FrEncoder``):

* per grayscale 120 x 112 frame a trunk of THREE residual blocks (a 1x1 conv, then three 3x3 convs, each conv followed by
  BatchNorm and ReLU, with a skip connection), channels 16 / 32 / 32, ``MaxPool2d(4)`` after every block: 120 x 112 -> 1 x 1,
  i.e. a 32-d feature per frame;
* the features of 5 consecutive frames are concatenated (160-d) and ONE linear layer maps them to the firing rates.

Differences from the paper, all deliberate (see skills/mighty_mouse_data_preparation/train/SKILL.md "Pixel CNN"):

* the targets, the objective (``mse`` on the Gaussian-smoothed, per-neuron z-scored rate, de-standardized for BPS), the
  optimizer and the BPS metric are THIS repo's, so the arm is comparable with the TCN / RRR keypoint and ResNet-latent arms
  (``BrainWideTCN`` is the parent class and supplies the heads, the loss and the target normalization);
* ONE trunk per CAMERA (late fusion: left and right features are concatenated), shared by every region of the session, with
  the per-(session, region) linear heads of the TCN; the paper trains one network per session x region;
* optional behavior inputs (``--mm_keypoints pixels``) are concatenated with the pixel features before the head;
* the exact placement of the ReLU / skip inside a block follows the paper's text, not verified against its training code.

Encoding only, like the TCN (``region_target_max`` is pinned to 0).  The model reads the raw uint8 frame clips written by
``keypoints/align_frames.py`` (``pixels_left`` / ``pixels_right``: ``(B, PIXEL_CLIP_LEN, H, W)``) and the integer
``pixels_index`` (``(B, T)``, the clip position of every bin's nearest frame); bin ``k``'s window is the clip positions
``pixels_index[k] - 2 .. + 2``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from src.config import CNNConfig, ModelConfig, TCNConfig
from src.constants import MODALITY_INFO, PIXEL_H, PIXEL_INDEX_MOD, PIXEL_W
from src.models.normalization import TargetNormalizer
from src.models.tcn import BrainWideTCN, TCNCore


class ResidualBlock2D(nn.Module):
    """1x1 conv -> (3x3 conv) x 3 with BatchNorm + ReLU after every conv and a skip over the three 3x3 convs."""

    def __init__(self, c_in: int, c_out: int, use_bn: bool = True) -> None:
        super().__init__()
        norm = (lambda c: nn.BatchNorm2d(c, eps=1e-5, momentum=0.1)) if use_bn else (lambda c: nn.Identity())
        self.proj = nn.Conv2d(c_in, c_out, kernel_size=1, stride=1, bias=not use_bn)
        self.bn0 = norm(c_out)
        self.convs = nn.ModuleList(nn.Conv2d(c_out, c_out, kernel_size=3, stride=1, padding=1, bias=not use_bn)
                                   for _ in range(3))
        self.bns = nn.ModuleList(norm(c_out) for _ in range(3))

    def forward(self, x: Tensor) -> Tensor:
        y = F.relu(self.bn0(self.proj(x)))
        h = y
        for i, (conv, bn) in enumerate(zip(self.convs, self.bns)):
            h = bn(conv(h))
            if i < 2:
                h = F.relu(h)
        return F.relu(h + y)


class CNNTrunk(nn.Module):
    """``(N, 1, H, W) -> (N, channels[-1])``: residual blocks, each followed by ``MaxPool2d(pool)`` (floor)."""

    def __init__(self, channels: tuple[int, ...] = (16, 32, 32), pool: int = 4, use_bn: bool = True) -> None:
        super().__init__()
        chans = [1, *channels]
        self.blocks = nn.ModuleList(ResidualBlock2D(chans[i], chans[i + 1], use_bn) for i in range(len(channels)))
        self.pool = nn.MaxPool2d(kernel_size=pool, stride=pool)
        self.out_dim = int(channels[-1])

    def forward(self, x: Tensor) -> Tensor:
        for block in self.blocks:
            x = F.relu(self.pool(block(x)))
        if x.shape[-2:] != (1, 1):          # (120, 112) with pool 4 x 3 ends at 1 x 1; anything else is averaged down
            x = x.mean(dim=(-2, -1), keepdim=True)
        return x.flatten(1)


class BrainWideCNN(BrainWideTCN):
    """Per-camera CNN trunks -> 5-frame window (+ behaviors) -> per-(session, region) linear heads.

    Reuses ``BrainWideTCN``'s forward (per-region loss / BPS plumbing, target normalization, behavior input z-score) and
    only replaces what produces the latents ``z`` (``_latents``).  Like ``BrainWideRRR`` it does not call
    ``BrainWideTCN.__init__`` (that builds a ``TCNCore`` unconditionally).
    """

    def __init__(
        self,
        feature_mods: list[str],
        pixel_mods: list[str],
        config: ModelConfig,
        cnn_config: CNNConfig,
        tcn_config: TCNConfig,
        region_embedding=None,
        subjects: list[str] | None = None,
        sessions: list[str] | None = None,
    ) -> None:
        nn.Module.__init__(self)
        self.model_dim = config.model_dim
        self.region_embedding = region_embedding
        self.cnn_config = cnn_config
        self.objective = str(cnn_config.objective)
        if self.objective not in ("poisson", "mse"):
            raise ValueError(f"model.cnn.objective must be 'poisson' or 'mse', got {self.objective!r}")
        if cnn_config.head not in ("window", "tcn"):
            raise ValueError(f"model.cnn.head must be 'window' or 'tcn', got {cnn_config.head!r}")
        if cnn_config.neighbor_frames % 2 != 1:
            raise ValueError("model.cnn.neighbor_frames must be odd")
        if not pixel_mods:
            raise ValueError("BrainWideCNN needs at least one pixels_<view> stream in data_streams "
                             "(train.sh --mm_keypoints pixels | pixelsonly).")

        # Encoding only, same contract as BrainWideTCN.
        self.region_target_max = 0
        self.region_target_min = 1
        self.use_spatial_field = False
        self.aux_parcel_mean = 0.0
        self.use_gradient_checkpointing = False

        # Behavior columns: the same fixed concat layout as the TCN (pixel streams are NOT part of it).
        self.feature_mods = sorted(feature_mods)
        self.feature_slices: dict[str, tuple[int, int]] = {}
        off = 0
        for m in self.feature_mods:
            dim = int(MODALITY_INFO[m]["dim"])
            self.feature_slices[m] = (off, off + dim)
            off += dim
        self.n_feat = off                                   # may be 0 (pixels-only arm)
        self.pixel_mods = sorted(pixel_mods)
        self.pixel_views = [m.removeprefix("pixels_") for m in self.pixel_mods]
        # Repo-wide "which behavior/video can this checkpoint be fed" registry (0 params), pixel streams included.
        self.encoder_embeddings = nn.ModuleDict({m: nn.Identity() for m in self.feature_mods + self.pixel_mods})

        self.trunks = nn.ModuleDict({
            v: CNNTrunk(tuple(cnn_config.channels), int(cnn_config.pool), bool(cnn_config.use_batch_norm))
            for v in self.pixel_views
        })
        for t in self.trunks.values():
            t.to(memory_format=torch.channels_last)                          # matches the channels_last frames in _frame_features
        self.margin = cnn_config.neighbor_frames // 2
        c_pix = len(self.pixel_views) * int(cnn_config.channels[-1])         # pixel feature width per frame
        self.dropout = nn.Dropout(float(cnn_config.dropout))

        if cnn_config.head == "window":
            self.tcn_config = TCNConfig(**{**tcn_config.__dict__, "smoothing_penalty": 0.0})   # no conv bank to penalize
            self.window_proj = nn.Linear(cnn_config.neighbor_frames * (c_pix + self.n_feat), config.model_dim)
            self.latent_proj = nn.Identity()
        else:
            self.tcn_config = tcn_config
            self.core = TCNCore(
                n_in=c_pix + self.n_feat, n_kp=tcn_config.n_kp, n_filt=tcn_config.n_filt,
                kernel_size=tcn_config.kernel_size, n_layers=tcn_config.n_layers, n_med=tcn_config.n_med,
                n_latents=tcn_config.n_latents, relu_wavelets=tcn_config.relu_wavelets,
                relu_latents=tcn_config.relu_latents,
            )
            self.latent_proj = (nn.Identity() if tcn_config.n_latents == config.model_dim
                                else nn.Linear(tcn_config.n_latents, config.model_dim))

        self.use_input_norm = bool(cnn_config.input_norm)
        self._input_stats_eids: set[str] = set()
        self.pixel_norm = bool(cnn_config.pixel_norm)
        self._pixel_stats_keys: set[str] = set()
        self.target_norm = TargetNormalizer(cnn_config.smooth_sigma) if self.objective == "mse" else None
        self.dynamic_mask_ratio_min = config.dynamic_mask_ratio_min
        self.dynamic_mask_ratio_max = config.dynamic_mask_ratio_max

        subjects = subjects or []
        sessions = sessions or []
        self.subject_to_id = {s: i for i, s in enumerate(subjects)}
        self.session_to_id = {e: i for i, e in enumerate(sessions)}

    # -- per-pixel stats ---------------------------------------------------
    @staticmethod
    def _px_stat_name(eid: str, view: str, what: str) -> str:
        safe = str(eid).replace(".", "_").replace("-", "_").replace("/", "_")
        return f"_inpx{what}_{view}_{safe}"

    def register_pixel_stats(self, eid: str, view: str, mean: Tensor, std: Tensor) -> None:
        """Per-session, per-pixel mean / std of one camera's frames on the [0, 1] scale (train split).  Persistent, like the
        behavior stats, so eval loads training's values.  Idempotent; no-op with ``pixel_norm: false``."""
        if not self.pixel_norm:
            return
        key = self._px_stat_name(eid, view, "mu")
        if key in self._pixel_stats_keys:
            return
        if tuple(mean.shape) != (PIXEL_H, PIXEL_W) or tuple(std.shape) != (PIXEL_H, PIXEL_W):
            raise ValueError(f"pixel stats for {eid}/{view} have shape {tuple(mean.shape)}, expected {(PIXEL_H, PIXEL_W)}")
        self.register_buffer(key, mean.detach().float().contiguous(), persistent=True)
        self.register_buffer(self._px_stat_name(eid, view, "sd"), std.detach().float().clamp_min(1e-2).contiguous(),
                             persistent=True)
        self._pixel_stats_keys.add(key)

    def _pixel_stats(self, eid: str, view: str) -> tuple[Tensor, Tensor]:
        name = self._px_stat_name(eid, view, "mu")
        if not hasattr(self, name):
            raise RuntimeError(f"model.cnn.pixel_norm is on but no train-split pixel stats for session {eid!r} / {view}. "
                               "Ensure build.register_input_stats_from_train() ran before training/eval.")
        return getattr(self, name), getattr(self, self._px_stat_name(eid, view, "sd"))

    # -- features ----------------------------------------------------------
    def _frame_features(self, view: str, frames: Tensor, eid: str) -> Tensor:
        """``(B, L, H, W)`` uint8 clip -> ``(B, L, C)`` per-frame trunk features."""
        B, L, H, W = frames.shape
        if (H, W) != (PIXEL_H, PIXEL_W):
            raise ValueError(f"pixels_{view} frames are {H}x{W}, expected {PIXEL_H}x{PIXEL_W}")
        x = frames.reshape(B * L, 1, H, W).float() / 255.0
        if self.pixel_norm:
            mu, sd = self._pixel_stats(eid, view)
            x = (x - mu) / sd
        trunk = self.trunks[view]
        x = x.contiguous(memory_format=torch.channels_last)     # ~1.8x faster convs on A40 (measured), numerics unchanged
        if self.training and self.cnn_config.checkpoint_trunk and torch.is_grad_enabled():
            f = checkpoint(trunk, x, use_reentrant=False)
        else:
            f = trunk(x)
        return f.reshape(B, L, -1)

    def _latents(self, mod_dict, input_mods: list[str], X: Tensor, eid: str) -> Tensor:
        """``(B, T, n_feat)`` behaviors + the raw frames in ``mod_dict`` -> ``(B, T, model_dim)``."""
        B, T, _ = X.shape
        device = X.device
        if PIXEL_INDEX_MOD not in mod_dict:
            raise ValueError(f"BrainWideCNN needs the {PIXEL_INDEX_MOD!r} stream (BaseDataset emits it with pixels_*).")
        pos = mod_dict[PIXEL_INDEX_MOD][PIXEL_INDEX_MOD][:, :T].to(device=device, dtype=torch.long)       # (B, T)
        offs = torch.arange(-self.margin, self.margin + 1, device=device)                                 # (W,)
        c_each = int(self.cnn_config.channels[-1])
        n_win = len(offs)
        batch_ix = torch.arange(B, device=device)[:, None, None]

        wins, centers = [], []
        for view, mod in zip(self.pixel_views, self.pixel_mods):
            if mod in input_mods and mod in mod_dict:
                feats = self._frame_features(view, mod_dict[mod][mod].to(device), eid)                   # (B, L, C)
            else:                                                       # absent / not requested: contributes zeros
                feats = torch.zeros(B, int(pos.max()) + self.margin + 1, c_each, device=device, dtype=X.dtype)
            L = feats.shape[1]
            idx = (pos[:, :, None] + offs).clamp_(0, L - 1)                                               # (B, T, W)
            wins.append(feats[batch_ix, idx])                                                              # (B, T, W, C)
            centers.append(feats[batch_ix[:, :, 0], pos.clamp(0, L - 1)])                                  # (B, T, C)

        if self.cnn_config.head == "tcn":
            h = torch.cat([*centers, X.to(centers[0].dtype)], dim=-1)                                      # (B, T, C_pix + n_feat)
            return self.latent_proj(self.core(h))

        pix = torch.cat(wins, dim=-1).reshape(B, T, n_win * len(wins) * c_each)                            # (B, T, W*C_pix)
        if self.n_feat:
            Xp = F.pad(X.transpose(1, 2), (self.margin, self.margin), mode="replicate")                    # (B, n_feat, T+2m)
            beh = Xp.unfold(2, n_win, 1).permute(0, 2, 3, 1).reshape(B, T, n_win * self.n_feat)            # (B, T, W*n_feat)
            h = torch.cat([pix, beh.to(pix.dtype)], dim=-1)
        else:
            h = pix
        return self.window_proj(self.dropout(h))
