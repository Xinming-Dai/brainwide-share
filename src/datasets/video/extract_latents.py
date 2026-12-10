"""Run trained ResNet-AEs over a session's videos and save per-frame latents.

For each requested view, resolves the IBL camera mp4 path for ``--eid`` via
ONE (the alyx cache lives under ``--raw_dir``; populated by
``extract_frames.py``), loads the matching AE run from ``<model_dir>/<view>/``
and writes per-frame latents to ``<output_dir>/<view>/<eid>.npy``.
``align_latents.py`` then bin-aligns these to the neural time grid.

AE resolution is per view: a dedicated ``<model_dir>/<view>/`` run is used when
present, otherwise the view falls back to a shared ``<model_dir>/combined/`` AE.
So a separate body-camera AE at ``<model_dir>/back/`` handles ``back`` while
``left``/``right`` keep using ``<model_dir>/combined/`` (trained via
``train_video_autoencoder.sh <eid> combined``).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from one.api import ONE
from torchvision import transforms

from src.beast.api.model import Model
from src.beast.data.video import VideoFrameIterator, _IMAGENET_MEAN, _IMAGENET_STD
from src.datasets.video.crop_high_variance import source_view


# IBL ONE mp4 dataset name per brainwide view (kept in sync with extract_frames.py).
_MP4_DATASET_FOR_VIEW = {
    "left":  "raw_video_data/_iblrig_leftCamera.raw.mp4",
    "right": "raw_video_data/_iblrig_rightCamera.raw.mp4",
    "back":  "raw_video_data/_iblrig_bodyCamera.raw.mp4",
}


class _CroppedVideoFrameIterator(VideoFrameIterator):
    """Frame iterator that applies a saved high-variance crop before the AE.

    Mirrors ``crop_high_variance.crop_resize`` at inference time: each native
    frame is resized to the crop reference grid, the saved box is cropped out,
    then it is resized to the AE input size — so the cropped AE sees exactly the
    region it was trained on.  Frame indexing/count are inherited unchanged from
    the base iterator, so per-frame latents stay aligned to the camera
    frame-times (``align_latents.py`` indexes latents by frame).
    """

    def __init__(self, video_file, batch_size, frame_hw, box, out_size):
        super().__init__(video_file, batch_size)
        fh, fw = frame_hw
        x0, y0, x1, y1 = box
        self.pytorch_transform = transforms.Compose([
            transforms.Resize((fh, fw)),
            transforms.Lambda(lambda t: t[..., y0:y1, x0:x1]),
            transforms.Resize((out_size, out_size)),
            transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ])


def _predict_latents_cropped(model: Model, video: Path, output_dir: Path, batch_size: int, box_meta: dict) -> None:
    """Run ``model`` over ``video`` with ``box_meta``'s crop and save latents.

    Replicates ``beast.inference.predict_video`` but swaps in the cropped frame
    iterator; writes ``<video.stem>.npy`` into ``output_dir`` exactly like the
    uncropped path so the caller's relocation logic is unchanged.
    """
    import lightning.pytorch as pl

    from src.beast.inference import VideoPredictionHandler

    fw, fh = box_meta["frame_size"]
    handler = VideoPredictionHandler(output_dir, video)
    iterator = _CroppedVideoFrameIterator(
        video, batch_size, frame_hw=(fh, fw),
        box=tuple(box_meta["box_xyxy"]), out_size=box_meta["out_size"],
    )
    trainer = pl.Trainer(accelerator="gpu", devices=1, logger=False)
    predictions = trainer.predict(model.model, dataloaders=iterator, return_predictions=True)
    handler.process_predictions(predictions, save_reconstructions=False, save_latents=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run trained ResNet-AEs over a session's videos.")
    p.add_argument("--eid", type=str, required=True, help="IBL session id (used as output filename)")
    p.add_argument("--raw_dir", type=Path, required=True,
                   help="ONE alyx cache root for the raw mp4s (e.g. <data_path>/video/raw)")
    p.add_argument("--model_dir", type=Path, required=True,
                   help="this session's AE root; per-view subdirs <view>/ (e.g. back/)")
    p.add_argument("--shared_model_dir", type=Path, default=None,
                   help="root of shared (all-session) AEs; a view falls back here when "
                        "<model_dir>/<view>/ is absent. Matches a pooled run whose name "
                        "contains the view as a '-'-token (e.g. left-right feeds left & right).")
    p.add_argument("--output_dir", type=Path, required=True,
                   help="root for per-view npy output; writes <view>/<eid>.npy")
    p.add_argument("--views", nargs="+", default=["left", "right"],
                   help="views to run (default: left right); derived views like 'back-cropp' "
                        "draw their mp4 from the source camera and are cropped via --processed_dir")
    p.add_argument("--processed_dir", type=Path, default=None,
                   help="root holding <eid>/<view>/crop_box.json (from crop_high_variance.py); "
                        "when a view has one, its native mp4 is cropped to that box before the AE")
    p.add_argument("--batch_size", type=int, default=64)
    return p.parse_args()


def resolve_videos(eid: str, cache_dir: Path, views: list[str]) -> dict[str, Path]:
    """Return {view -> mp4 path} via ONE.  Uses ``download_only=True`` so
    already-cached mp4s (placed there by ``extract_frames.py``) are returned
    without re-download; missing views are skipped with a warning."""
    one = ONE(
        base_url="https://openalyx.internationalbrainlab.org",
        username="intbrainlab",
        password="international",
        silent=True,
        cache_dir=str(cache_dir),
    )
    found: dict[str, Path] = {}
    for view in views:
        # Derived views (e.g. back-cropp) share the source camera's mp4.
        dataset = _MP4_DATASET_FOR_VIEW[source_view(view)]
        try:
            path = one.load_dataset(eid, dataset, download_only=True)
        except Exception as e:
            print(f"  [{view}] {dataset} unavailable for {eid}: {e}")
            continue
        found[view] = Path(path)
    return found


def resolve_view_model(view: str, model_dir: Path, shared_model_dir: Path | None) -> Path | None:
    """Locate the trained AE run for ``view``.

    Search order lets a per-session AE win for some views (e.g. a body-camera AE
    at ``<model_dir>/back``) while others fall back to a single shared all-session
    AE (e.g. a pooled left+right AE at ``<shared_model_dir>/left-right``):

      1. ``<model_dir>/<view>/``               per-session view AE
      2. ``<shared_model_dir>/<view>/``        shared per-view AE
      3. ``<shared_model_dir>/<pooled>/``      pooled AE whose name contains ``view``
                                               as a ``-``-separated token (left-right)
      4. ``<model_dir>/combined/`` , ``<shared_model_dir>/combined/``   fallbacks
    """
    candidates = [model_dir / view]
    if shared_model_dir is not None:
        candidates.append(shared_model_dir / view)
        if shared_model_dir.is_dir():
            candidates += [d for d in sorted(shared_model_dir.iterdir())
                           if d.is_dir() and view in d.name.split("-")]
    candidates.append(model_dir / "combined")
    if shared_model_dir is not None:
        candidates.append(shared_model_dir / "combined")
    return next((c for c in candidates if c.is_dir()), None)


def run_view(model_dir: Path, video: Path, eid: str, output_dir: Path, batch_size: int,
             box_meta: dict | None = None) -> Path:
    """Run the AE at ``model_dir`` over ``video`` and write ``<output_dir>/<eid>.npy``.

    The big sequential ``np.save`` goes to node-local ``/tmp`` to dodge Lustre
    OST write failures on a hot project filesystem; only the final relocation
    touches Lustre.  When ``box_meta`` is given, frames are cropped to that
    high-variance box before the AE (for cropped views like ``back-cropp``).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(os.environ.get("TMPDIR", "/tmp")) / os.environ.get("USER", "u") / "extract_latents"
    tmp_dir = tmp_root / eid / output_dir.name
    tmp_dir.mkdir(parents=True, exist_ok=True)

    model = Model.from_dir(model_dir)
    model.model_dir = tmp_dir
    try:
        if box_meta is None:
            model.predict_video(
                video_file=video,
                output_dir=tmp_dir,
                batch_size=batch_size,
                save_latents=True,
                save_reconstructions=False,
            )
        else:
            _predict_latents_cropped(model, video, tmp_dir, batch_size, box_meta)
        produced = tmp_dir / f"{video.stem}.npy"
        target = output_dir / f"{eid}.npy"
        if target.exists():
            target.unlink()
        shutil.move(str(produced), str(target))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return target


def main() -> None:
    args = parse_args()
    videos = resolve_videos(args.eid, args.raw_dir, args.views)
    if not videos:
        raise FileNotFoundError(
            f"no IBL camera mp4s downloadable for {args.eid} (views={args.views})"
        )
    print(f"[{args.eid}] resolved {len(videos)} camera view(s): {sorted(videos)}")

    # AE resolution is per view (see resolve_view_model): a per-session AE at
    # <model_dir>/<view>/ wins (e.g. body cam at <model_dir>/back/), otherwise the
    # view falls back to a shared all-session AE under <shared_model_dir>/ — a
    # pooled left-right/ run there feeds both the `left` and `right` views.
    if args.shared_model_dir is not None:
        print(f"[{args.eid}] shared AE root: {args.shared_model_dir} "
              f"(fallback for views without a per-session run)")

    processed: list[str] = []
    skipped: list[str] = []
    for view, mp4 in videos.items():
        existing = args.output_dir / view / f"{args.eid}.npy"
        if existing.exists():
            print(f"  [{view}] SKIP: per-frame latents already exist at {existing}", flush=True)
            skipped.append(view)
            continue
        view_model_dir = resolve_view_model(view, args.model_dir, args.shared_model_dir)
        if view_model_dir is None:
            print(f"  [{view}] SKIP: no trained AE under {args.model_dir}/{view} "
                  f"or shared {args.shared_model_dir}", flush=True)
            skipped.append(view)
            continue
        # Crop the native mp4 to the saved high-variance box for views that have
        # one (written by crop_high_variance.py under <processed_dir>/<eid>/<view>).
        box_meta = None
        if args.processed_dir is not None:
            box_json = args.processed_dir / args.eid / view / "crop_box.json"
            if box_json.exists():
                box_meta = json.loads(box_json.read_text())
                print(f"  [{view}] cropping mp4 to box {box_meta['box_xyxy']} "
                      f"(source camera {box_meta['source_view']}) before AE", flush=True)
        print(f"  [{view}] extracting latents (AE={view_model_dir}) ...", flush=True)
        out = run_view(
            model_dir=view_model_dir,
            video=mp4,
            eid=args.eid,
            output_dir=args.output_dir / view,
            batch_size=args.batch_size,
            box_meta=box_meta,
        )
        print(f"  [{view}] wrote {out}", flush=True)
        processed.append(view)

    print(
        f"[{args.eid}] extract summary: processed={processed or '[]'}  "
        f"skipped={skipped or '[]'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
