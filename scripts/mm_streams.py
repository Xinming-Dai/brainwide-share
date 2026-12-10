"""Print the Mighty Mouse paper keypoint streams for train.sh and eval.sh, one per line.

``--source sparse``  IBL Lightning Pose (``lp``, 11 keypoints);  ``--source dense``  Mighty Mouse (``mm``, 42);  ``--source newkps``  the
new keypoints H1..H8 (``nk``, MM-supervised) and ``--source newkps_lp`` the same H1..H8 from the LP-supervised model (``nklp``), both left camera only
(skills/new_keypoints_paper/train).  Sources can be joined with ``+`` (``dense+newkps``): the
streams of every source are printed, source by source.
``--feat``  which features to feed per camera: ``speed`` (px/s), ``pos`` (x, y px), ``conf`` (raw likelihood),
``tongue`` (ONE visible / invisible flag: any tongue keypoint likelihood > 0.7).  Default ``speed pos tongue``.  Names are ``<lp|mm|nk>-<left|right>-<feat>`` (constants.MM_MOD_SOURCE); which keypoints
each camera keeps comes from src/datasets/video/mm_keypoints.json (skills/mighty_mouse_data_preparation/train).
``--views left``  keep only that camera's streams (default: both).  A feature a source does not have (``nk`` has no tongue, no right camera) is
skipped silently, but a source that yields NO stream at all is an error.

Exits 1 with a message on stderr if that json is missing, so a run never silently trains without keypoints.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.constants import MM_FEATURES, MM_MOD_SOURCE, MM_VIEWS, mm_mod_name  # noqa: E402

SOURCE = {"sparse": "lp", "dense": "mm", "newkps": "nk", "newkps_lp": "nklp"}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, help="|".join(SOURCE) + ", or several joined with + (e.g. dense+newkps)")
    p.add_argument("--feat", nargs="+", default=["speed", "pos", "tongue"], choices=list(MM_FEATURES))
    p.add_argument("--views", nargs="+", default=list(MM_VIEWS), choices=list(MM_VIEWS))
    p.add_argument("--tag", default="scripts", help="prefix for error messages")
    a = p.parse_args()

    names = a.source.split("+")
    bad = [n for n in names if n not in SOURCE]
    if bad or len(set(names)) != len(names):
        p.error(f"--source must be {'|'.join(SOURCE)} (or several joined with +, no repeats), got {a.source!r}")

    out: list[str] = []
    for n in names:
        mods = [mm_mod_name(SOURCE[n], v, f) for f in a.feat for v in a.views]
        mods = [m for m in mods if m in MM_MOD_SOURCE]
        if not mods:
            print(f"[{a.tag}] no keypoint streams for --mm_keypoints {n} (views {' '.join(a.views)}): "
                  f"run skills/mighty_mouse_data_preparation/train/resolve_mm_keypoints.py"
                  f"{' --sources ' + SOURCE[n] if SOURCE[n] in ('nk', 'nklp') else ''} first "
                  f"(src/datasets/video/mm_keypoints.json is missing or has no such source), or this source has no file for these views",
                  file=sys.stderr)
            return 1
        out += mods
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
