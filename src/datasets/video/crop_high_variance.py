"""Crop the high-temporal-variance region out of a camera view's frames.

The body ("back") camera is dominated by a static apparatus; only a small
left-center region actually changes when the mouse moves.  Training a ResNet-AE
on the full frame wastes latent capacity on constant background.  This stage
finds the moving region from the *temporal variance* across the sparse training
frames and crops every frame to it, so a follow-up AE (with a much smaller
``model.model_params.num_latents``) only has to encode the part that carries information.

Pipeline (one view, one session):

  1. Load ``<processed_dir>/<eid>/<view>/img*.png`` (already 224x224, written by
     ``extract_frames.py``), stack as grayscale, and compute the per-pixel
     temporal std over frames; smooth it (Gaussian) to suppress pixel noise.
  2. Pick the crop box = bounding box of the largest connected component of
     ``std >= var_frac * std.max()`` (robust to scattered edge-jitter pixels
     that would otherwise balloon a raw-percentile box), padded by ``pad`` and
     optionally squared so the AE's resize-to-square does not distort it.  A
     manual ``--box`` overrides the auto box.
  3. Crop every frame to that box, resize to ``--size`` (the AE image_size), and
     write to ``<processed_dir>/<eid>/<out_view>/img*.png`` (same filenames).
  4. Save ``crop_box.json`` (pixel + fractional box, reference grid, source view,
     params) next to the cropped frames — read back by ``extract_latents.py`` to
     crop the native mp4 identically at latent-extraction time — and a review
     figure to ``<review_dir>/<eid>_<view>_to_<out_view>_review.png`` for the
     per-session visual sanity check.

Train the cropped AE with the existing tooling (frames are filtered by parent
dir name)::

    sbatch scripts/data/train_video_autoencoder.sh <eid> back-cropp model.model_params.num_latents=16
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

# Derived (cropped) views and the source camera view they are cropped from.
# Single source of truth, imported by extract_latents.py / align_latents.py so
# a back-cropp view resolves its mp4 + frame-times from the body ("back") camera.
DERIVED_VIEW_SOURCE = {"back-cropp": "back", "back_crop": "back"}


def source_view(view: str) -> str:
    """Camera view a (possibly derived) view draws its raw video/times from."""
    return DERIVED_VIEW_SOURCE.get(view, view)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Crop the high-variance region of a camera view's frames.")
    p.add_argument("--eid", type=str, required=True, help="IBL session id")
    p.add_argument("--processed_dir", type=Path, required=True,
                   help="root holding per-session PNGs: <eid>/<view>/img*.png")
    p.add_argument("--view", type=str, default="back", help="source view to read frames from")
    p.add_argument("--out_view", type=str, default="back-cropp",
                   help="output view subdir for cropped frames (must be a DERIVED_VIEW_SOURCE key "
                        "for the latent stages to resolve its source camera)")
    p.add_argument("--var_frac", type=float, default=0.35,
                   help="keep pixels with smoothed std >= var_frac * max; higher => tighter box")
    p.add_argument("--pad", type=float, default=0.75,
                   help="fractional padding around the high-variance blob (0.75 grows the box "
                        "to cover the mouse body/tail, not just the high-motion forepaw blob)")
    p.add_argument("--square", dest="square", action="store_true", default=True,
                   help="square the box so the AE resize keeps aspect (default)")
    p.add_argument("--no-square", dest="square", action="store_false", help="keep the tight (non-square) box")
    p.add_argument("--smooth_sigma", type=float, default=5.0, help="Gaussian sigma for smoothing the std map")
    p.add_argument("--size", type=int, default=224, help="output frame size (must match the AE image_size)")
    p.add_argument("--box", type=str, default=None,
                   help="manual box override 'x0,y0,x1,y1' in source-frame pixels (skips auto-detection)")
    p.add_argument("--review_dir", type=Path,
                   default=Path("/work/hdd/bfsx/yzhang39/brainwide/video/_recon_check"),
                   help="where to write the per-session crop review figure")
    p.add_argument("--n_examples", type=int, default=5, help="number of example frames in the review figure")
    p.add_argument("--seed", type=int, default=0, help="seed for the review example frames")
    p.add_argument("--overwrite", action="store_true", help="recrop even if the out_view already has frames")
    return p.parse_args()


def load_gray_stack(frame_paths: list[Path]) -> np.ndarray:
    """Stack frames as grayscale float32 (N, H, W) for variance computation."""
    return np.stack(
        [cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2GRAY) for f in frame_paths]
    ).astype(np.float32)


def variance_map(gray: np.ndarray, smooth_sigma: float) -> np.ndarray:
    """Smoothed per-pixel temporal std (H, W) over the frame stack (N, H, W)."""
    std = gray.std(axis=0)
    if smooth_sigma > 0:
        std = cv2.GaussianBlur(std, (0, 0), sigmaX=smooth_sigma)
    return std


def select_box(std_map: np.ndarray, var_frac: float, pad: float, square: bool) -> tuple[int, int, int, int]:
    """Bounding box (x0, y0, x1, y1) of the largest high-variance connected blob.

    Thresholding at ``var_frac * max`` then taking the *largest connected
    component* is deliberately more robust than the bounding box of all
    above-threshold pixels: a raw-percentile box gets stretched to the whole
    frame by a few scattered edge-jitter pixels in the corners.
    """
    H, W = std_map.shape
    thr = float(std_map.max()) * var_frac
    mask = (std_map >= thr).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:  # nothing above threshold — fall back to the full frame
        return 0, 0, W, H
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = (int(stats[largest, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP,
                                                   cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
    x0, y0, x1, y1 = x - pad * w, y - pad * h, x + w + pad * w, y + h + pad * h
    if square:
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        half = max(x1 - x0, y1 - y0) / 2
        x0, y0, x1, y1 = cx - half, cy - half, cx + half, cy + half
    x0, y0 = max(0, int(round(x0))), max(0, int(round(y0)))
    x1, y1 = min(W, int(round(x1))), min(H, int(round(y1)))
    return x0, y0, x1, y1


def crop_resize(img: np.ndarray, box: tuple[int, int, int, int], size: int) -> np.ndarray:
    """Crop ``img`` (H, W[, C]) to ``box`` and resize to ``(size, size)``."""
    x0, y0, x1, y1 = box
    return cv2.resize(img[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)


def save_review_figure(
    review_path: Path,
    mean_frame: np.ndarray,
    std_map: np.ndarray,
    box: tuple[int, int, int, int],
    gray: np.ndarray,
    size: int,
    n_examples: int,
    seed: int,
    title: str,
) -> None:
    """Mean / variance-heatmap / box-overlay panels + a row of example crops."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    x0, y0, x1, y1 = box
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(gray), size=min(n_examples, len(gray)), replace=False))

    fig, ax = plt.subplots(2, max(3, len(idx)), figsize=(3 * max(3, len(idx)), 6.4))
    top = ax[0]
    top[0].imshow(mean_frame, cmap="gray"); top[0].set_title("mean frame")
    top[1].imshow(std_map, cmap="magma"); top[1].set_title("temporal std (smoothed)")
    top[2].imshow(mean_frame, cmap="gray"); top[2].set_title(f"crop box {box}")
    for a in (top[1], top[2]):
        a.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, lw=2.5, edgecolor="lime", facecolor="none"))
    for j in range(len(idx), len(top)):
        top[j].axis("off")
    for a in top:
        a.axis("off")
    for j, k in enumerate(idx):
        ax[1][j].imshow(crop_resize(gray[k], box, size), cmap="gray")
        ax[1][j].set_title(f"crop (frame {k})")
    for j in range(len(ax[1])):
        ax[1][j].axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    review_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(review_path, dpi=90)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    src_dir = args.processed_dir / args.eid / args.view
    out_dir = args.processed_dir / args.eid / args.out_view
    if not src_dir.is_dir():
        raise FileNotFoundError(f"--view frames not found at {src_dir}")
    if args.out_view not in DERIVED_VIEW_SOURCE:
        print(f"[warn] out_view '{args.out_view}' is not in DERIVED_VIEW_SOURCE "
              f"{sorted(DERIVED_VIEW_SOURCE)}; the latent stages won't resolve its source camera.")

    box_json = out_dir / "crop_box.json"
    existing = sorted(out_dir.glob("*.png"))
    if box_json.exists() and existing and not args.overwrite:
        print(f"[{args.eid}] {out_dir} already has {len(existing)} cropped frames + crop_box.json — "
              f"skipping (pass --overwrite to redo).")
        return

    frame_paths = sorted(src_dir.glob("*.png"))
    if not frame_paths:
        raise FileNotFoundError(f"no PNGs under {src_dir}")
    print(f"[{args.eid}] loading {len(frame_paths)} frames from {src_dir}")
    gray = load_gray_stack(frame_paths)
    H, W = gray.shape[1:]
    std_map = variance_map(gray, args.smooth_sigma)

    if args.box is not None:
        box = tuple(int(v) for v in args.box.split(","))
        if len(box) != 4:
            raise ValueError("--box must be 'x0,y0,x1,y1'")
        print(f"[{args.eid}] using manual box {box}")
    else:
        box = select_box(std_map, args.var_frac, args.pad, args.square)
        print(f"[{args.eid}] auto box {box} "
              f"(var_frac={args.var_frac}, pad={args.pad}, square={args.square})")
    x0, y0, x1, y1 = box
    print(f"[{args.eid}] box size {x1 - x0}x{y1 - y0} "
          f"({100 * (x1 - x0) * (y1 - y0) / (H * W):.1f}% of frame area)")

    out_dir.mkdir(parents=True, exist_ok=True)
    for f in frame_paths:
        cropped = crop_resize(cv2.imread(str(f)), box, args.size)
        cv2.imwrite(str(out_dir / f.name), cropped)
    print(f"[{args.eid}] wrote {len(frame_paths)} cropped frames -> {out_dir}")

    # Persisted box: pixel coords live on the source-PNG grid (frame_size); the
    # latent stage resizes the native mp4 to frame_size, crops this box, then
    # resizes to out_size before the AE — matching how these PNGs were made.
    meta = {
        "view": args.out_view,
        "source_view": source_view(args.out_view),
        "box_xyxy": [x0, y0, x1, y1],
        "frame_size": [int(W), int(H)],
        "box_frac": [x0 / W, y0 / H, x1 / W, y1 / H],
        "out_size": args.size,
        "var_frac": args.var_frac,
        "pad": args.pad,
        "square": args.square,
        "smooth_sigma": args.smooth_sigma,
        "manual_box": args.box is not None,
    }
    box_json.write_text(json.dumps(meta, indent=2))
    print(f"[{args.eid}] wrote {box_json}")

    review_path = args.review_dir / f"{args.eid}_{args.view}_to_{args.out_view}_review.png"
    save_review_figure(
        review_path, gray.mean(0), std_map, box, gray, args.size, args.n_examples, args.seed,
        title=f"{args.eid}  {args.view} -> {args.out_view}  box={box} ({x1 - x0}x{y1 - y0})",
    )
    print(f"[{args.eid}] wrote review figure -> {review_path}")


if __name__ == "__main__":
    main()
