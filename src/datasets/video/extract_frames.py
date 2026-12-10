"""Extract sparse PNG frames from IBL camera mp4s for ResNet-AE training.

For each requested view, downloads the IBL camera mp4 *and* its frame-times
npy via ONE (into the alyx hierarchy under ``--raw_dir``, e.g.
``<raw_dir>/<lab>/Subjects/<subject>/<date>/<number>/raw_video_data/_iblrig_<view>Camera.raw.mp4``
and ``.../alf/_ibl_<view>Camera.times.npy``) if not already cached, uniformly
samples ``--n_frames`` frames from the mp4, and writes them as PNGs to
``<output_dir>/<view>/img*.png``. This is the layout
``src.beast.data.datasets.BaseDataset`` recurses over via ``rglob('*.png')``
when ``train_autoencoder.py`` is pointed at ``<output_dir>/<view>``.

The times.npy is not used here but is grabbed in the same pass because
``align_latents.py`` needs it downstream and it lives in the same ONE cache.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from one.api import ONE
from tqdm import tqdm


# IBL ONE dataset names for each brainwide view name (constants.VIDEO_VIEWS).
# Each view has an mp4 (raw_video_data/) and a frame-times npy (alf/) — both
# are downloaded; only the mp4 is consumed by this script, but align_latents.py
# needs the times.npy and they share a cache root.
_DATASETS_FOR_VIEW = {
    "left":  ("raw_video_data/_iblrig_leftCamera.raw.mp4",  "alf/_ibl_leftCamera.times.npy"),
    "right": ("raw_video_data/_iblrig_rightCamera.raw.mp4", "alf/_ibl_rightCamera.times.npy"),
    "back":  ("raw_video_data/_iblrig_bodyCamera.raw.mp4",  "alf/_ibl_bodyCamera.times.npy"),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sparse-sample PNG frames from IBL camera mp4s for AE training.")
    p.add_argument("--eid", type=str, required=True, help="IBL session id")
    p.add_argument("--raw_dir", type=Path, required=True,
                   help="ONE alyx cache root for the raw mp4s + times (e.g. <data_path>/video/raw)")
    p.add_argument("--output_dir", type=Path, required=True,
                   help="root for per-view PNG output (one subdir per view)")
    p.add_argument("--n_frames", type=int, default=2000,
                   help="number of frames to sample per view")
    p.add_argument("--width", type=int, default=224)
    p.add_argument("--height", type=int, default=224)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--views", nargs="+", default=["left", "right"], choices=["left", "right", "back"],
                   help="views to download + sample (default: left right)")
    return p.parse_args()


def download_video_assets(eid: str, cache_dir: Path, views: list[str]) -> dict[str, Path]:
    """Download IBL camera mp4 + frame-times npy for ``eid`` via ONE into
    ``cache_dir`` (the alyx cache root).  Returns {view -> mp4 path}; views
    with no available mp4 are skipped with a warning.  Cached files are not
    re-downloaded.  The times.npy is fetched alongside the mp4 (consumed by
    ``align_latents.py``)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    one = ONE(
        base_url="https://openalyx.internationalbrainlab.org",
        username="intbrainlab",
        password="international",
        silent=True,
        cache_dir=str(cache_dir),
    )
    found: dict[str, Path] = {}
    for view in views:
        mp4_ds, times_ds = _DATASETS_FOR_VIEW[view]
        try:
            mp4_path = Path(one.load_dataset(eid, mp4_ds, download_only=True))
        except Exception as e:
            print(f"  [{view}] {mp4_ds} unavailable for {eid}: {e}")
            continue
        try:
            times_path = Path(one.load_dataset(eid, times_ds, download_only=True))
        except Exception as e:
            # mp4 without times is still useful for AE training; align_latents
            # will skip the view later with a clear message.
            print(f"  [{view}] {times_ds} unavailable for {eid}: {e}")
            times_path = None
        found[view] = mp4_path
        print(f"  [{view}] mp4={mp4_path}" + (f"  times={times_path}" if times_path else ""))
    if not found:
        raise FileNotFoundError(
            f"no IBL camera mp4s downloadable for {eid} (views={views})"
        )
    return found


def sample_frames(video: Path, out_dir: Path, n_frames: int, size: tuple[int, int], seed: int) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    try:
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        n_pick = min(n_frames, n_total)
        rng = np.random.default_rng(seed)
        indices = np.sort(rng.choice(n_total, size=n_pick, replace=False))

        for idx in tqdm(indices, desc=f"extract {video.name}"):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                print(f"skip unreadable frame {idx}")
                continue
            # cv2 returns BGR; convert to RGB then resize.  IBL videos are
            # grayscale stored as 3-channel, so the colour-space conversion is
            # effectively a no-op but kept for safety.
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            out = out_dir / f"img{int(idx):08d}.png"
            cv2.imwrite(str(out), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        cap.release()
    return int(n_pick)


def main() -> None:
    args = parse_args()

    # Skip views already extracted: a view whose <output_dir>/<view>/ already
    # holds PNGs is done — don't re-download the mp4 or re-sample frames.
    todo, already = [], []
    for view in args.views:
        out_dir = args.output_dir / view
        if out_dir.is_dir() and any(out_dir.glob("*.png")):
            already.append(view)
        else:
            todo.append(view)
    for view in already:
        print(f"  [{view}] frames already exist at {args.output_dir / view} — skipping")
    if not todo:
        print(f"[{args.eid}] all requested views already extracted: {already}")
        return

    print(f"[{args.eid}] downloading {todo} mp4 + times.npy via ONE -> {args.raw_dir}")
    # Views with no downloadable mp4 (missing for this session) are dropped
    # inside download_video_assets with a warning; if none of the remaining
    # views are downloadable, skip the session cleanly instead of crashing.
    try:
        videos = download_video_assets(args.eid, args.raw_dir, todo)
    except FileNotFoundError as e:
        print(f"[{args.eid}] no mp4s available for requested views {todo} — skipping ({e})")
        return
    print(f"[{args.eid}] sampling frames from {len(videos)} view(s): {sorted(videos)}")

    for view, mp4 in videos.items():
        out_dir = args.output_dir / view
        n_written = sample_frames(
            video=mp4,
            out_dir=out_dir,
            n_frames=args.n_frames,
            size=(args.width, args.height),
            seed=args.seed,
        )
        print(f"  {view}: wrote {n_written} frames to {out_dir}")


if __name__ == "__main__":
    main()
