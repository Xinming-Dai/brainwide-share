"""CPU checks of the pixels-to-spikes CNN (``src/models/cnn.py``) and its raw-frame plumbing.  Run: ``python tests/test_cnn.py``.

Small and CPU-only (a few frames, ~2 s): the trunk shape, the 5-frame window gather, that a bin depends on exactly its own
window, zero frames for an absent camera, and the collate dtype rule.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CNNConfig, ModelConfig, TCNConfig  # noqa: E402
from src.constants import PIXEL_CLIP_LEN, PIXEL_H, PIXEL_W  # noqa: E402
from src.data.collate import custom_collate_fn  # noqa: E402
from src.models.cnn import BrainWideCNN, CNNTrunk  # noqa: E402

B, T, EID = 2, 6, "e0"


def _model(head: str = "window", behaviors: tuple[str, ...] = ("wheel",), views=("left", "right")) -> BrainWideCNN:
    torch.manual_seed(0)
    cfg = ModelConfig(model_dim=16, dynamic_mask_ratio_min=0.0, dynamic_mask_ratio_max=0.0)
    tcn = TCNConfig(kernel_size=T, n_latents=16, n_filt=2)
    m = BrainWideCNN(list(behaviors), [f"pixels_{v}" for v in views], cfg, CNNConfig(head=head), tcn)
    for v in views:
        m.register_pixel_stats(EID, v, torch.full((PIXEL_H, PIXEL_W), 0.5), torch.full((PIXEL_H, PIXEL_W), 0.25))
    return m.eval()


def _batch(views=("left", "right"), seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    mod = {}
    pos = torch.arange(T)[None].expand(B, T) + 2 + (torch.arange(B)[:, None] * 0)
    pos = pos.clone()
    pos[1, 3:] += 1                                   # row 1 drifts by one frame half-way, like a real clip
    for v in views:
        mod[f"pixels_{v}"] = {f"pixels_{v}": torch.randint(0, 256, (B, PIXEL_CLIP_LEN, PIXEL_H, PIXEL_W), generator=g, dtype=torch.uint8)}
    mod["pixels_index"] = {"pixels_index": pos}
    mod["wheel"] = {"wheel": torch.randn(B, T, 1, generator=g)}
    return mod, pos


def test_trunk_shape_and_size() -> None:
    trunk = CNNTrunk()
    out = trunk(torch.randn(3, 1, PIXEL_H, PIXEL_W))
    assert out.shape == (3, 32), out.shape                       # 120 x 112 -> 1 x 1 x 32, the paper's 32-d per frame
    n = sum(p.numel() for p in trunk.parameters())
    assert 40_000 < n < 120_000, n


def test_window_depends_on_exactly_its_frames() -> None:
    m = _model()
    mod, pos = _batch()
    X = torch.randn(B, T, 1)
    inp = ["wheel", "pixels_left", "pixels_right"]
    with torch.no_grad():
        z0 = m._latents(mod, inp, X, EID)
        assert z0.shape == (B, T, 16)
        k, b = 2, 0
        inside = int(pos[b, k]) + 1                              # a frame in bin k's 5-frame window
        outside = int(pos[b, k]) + 3                             # just beyond it
        mod2 = {kk: dict(v) for kk, v in mod.items()}
        mod2["pixels_left"]["pixels_left"] = mod["pixels_left"]["pixels_left"].clone()
        mod2["pixels_left"]["pixels_left"][b, outside] = 255 - mod2["pixels_left"]["pixels_left"][b, outside]
        z1 = m._latents(mod2, inp, X, EID)
        assert torch.allclose(z0[b, k], z1[b, k], atol=1e-6), "a frame outside the window changed the bin"
        mod2["pixels_left"]["pixels_left"][b, inside] = 255 - mod2["pixels_left"]["pixels_left"][b, inside]
        z2 = m._latents(mod2, inp, X, EID)
        assert not torch.allclose(z0[b, k], z2[b, k], atol=1e-6), "a frame inside the window did not change the bin"
        assert torch.allclose(z0[1], z2[1], atol=1e-6), "a frame of row 0 changed row 1"


def test_absent_camera_is_zeros_and_tcn_head_runs() -> None:
    mod, _ = _batch()
    X = torch.randn(B, T, 1)
    for head in ("window", "tcn"):
        m = _model(head)
        with torch.no_grad():
            both = m._latents(mod, ["wheel", "pixels_left", "pixels_right"], X, EID)
            only_left = m._latents(mod, ["wheel", "pixels_left"], X, EID)
        assert both.shape == only_left.shape == (B, T, 16)
        assert not torch.allclose(both, only_left)


def test_pixels_only_has_no_behavior_columns() -> None:
    m = _model(behaviors=())
    assert m.n_feat == 0
    mod, _ = _batch()
    with torch.no_grad():
        z = m._latents(mod, ["pixels_left", "pixels_right"], torch.zeros(B, T, 0), EID)
    assert z.shape == (B, T, 16)
    assert sorted(m.encoder_embeddings.keys()) == ["pixels_left", "pixels_right"]


def test_collate_keeps_integer_dtypes() -> None:
    def sample():
        return {"spikes": np.zeros((T, 3), np.float32), "timestamps": np.arange(T), "time_attn_mask": np.ones(T, np.int64),
                "pixels_left": np.zeros((PIXEL_CLIP_LEN, PIXEL_H, PIXEL_W), np.uint8),
                "pixels_index": np.arange(T, dtype=np.int64), "is_trial": 1}
    out = custom_collate_fn([sample(), sample()], T, 8, -100.0)
    assert out["pixels_left"].dtype == torch.uint8 and out["pixels_left"].shape == (2, PIXEL_CLIP_LEN, PIXEL_H, PIXEL_W)
    assert out["pixels_index"].dtype == torch.int64


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
