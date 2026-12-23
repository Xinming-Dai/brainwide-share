"""Write the Allen keypoint layout json (the Allen twin of src/datasets/video/mm_keypoints.json).

``src/constants.py`` reads this file at import time to turn the h5 K axes into model streams.  Point it there with
``export BRAINWIDE_MM_KEYPOINTS_JSON=<out>`` BEFORE ``train.sh`` / ``eval.sh`` / ``mm_streams.py`` (same file at train and eval).

It reads the K-axis names from the ``keypoints`` attr of ONE aligned session (``align_allen_keypoints.py`` writes it), then
applies ``allen_layout.kept`` per camera.  Format: ``order[source]`` = h5 K axis, ``kept[source][view]`` = names fed per camera,
``tongue[source]`` = names whose likelihoods build the tongue flag.  Sources: ``mm`` (arm C, dense) and ``lp`` (arm D, sparse slot).

    python -I make_allen_keypoints_json.py --data_root <root with video/{mm,lp}_keypoints> --eid 1062755779 --out <root>/mm_keypoints.allen.json
    python -I make_allen_keypoints_json.py --self_test
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import h5py

sys.path.insert(0, str(Path(__file__).resolve().parent))
import allen_layout as L  # noqa: E402


def build(order: dict[str, list[str]]) -> dict:
    out = {"order": order, "kept": {}, "tongue": {}}
    for src, names in order.items():
        out["kept"][src] = {v: L.kept(src, v, names) for v in ("left", "right")}
        out["tongue"][src] = L.tongue_names(names)
        for v, kp in out["kept"][src].items():
            if not kp:
                raise ValueError(f"source {src} view {v}: no keypoint is kept, check the layout")
        if not out["tongue"][src]:
            raise ValueError(f"source {src}: no tongue keypoint in the K axis")
    return out


def read_order(data_root: Path, eid: str) -> dict[str, list[str]]:
    order = {}
    for src in ("mm", "lp"):
        got = {}
        if src == "lp" and not (data_root / "video" / "lp_keypoints").exists():
            continue                                    # the sparse subset (arm D) was not aligned: only mm is written
        for view in ("left", "right"):
            p = data_root / "video" / f"{src}_keypoints" / "processed" / view / f"train_{eid}.h5"
            with h5py.File(p, "r") as f:
                got[view] = json.loads(f.attrs["keypoints"])
        if got["left"] != got["right"]:
            raise ValueError(f"{src}: the two cameras have different K axes; the loader needs one list per source")
        order[src] = got["left"]
    return order


def self_test() -> None:
    order = {"mm": ["d1_tip_left", "d1_tip_right", "lowerlip", "nose_tip", "pupil_center_left", "pupil_center_right",
                    "tongue_end_left", "tongue_end_right", "tongue_tip", "upperlip_left", "wrist_left", "wrist_right"],
             "lp": list(L.SPARSE_ORDER)}
    j = build(order)
    assert j["kept"]["mm"]["left"] == ["d1_tip_left", "lowerlip", "nose_tip", "pupil_center_left", "upperlip_left", "wrist_left"]
    assert j["kept"]["mm"]["right"] == ["d1_tip_left", "d1_tip_right", "lowerlip", "nose_tip", "pupil_center_left",
                                        "pupil_center_right", "wrist_left", "wrist_right"]
    assert j["kept"]["lp"]["left"] == ["nose_tip", "pupil_center_left", "wrist_left"]
    assert j["tongue"]["mm"] == ["tongue_end_left", "tongue_end_right", "tongue_tip"]
    with tempfile.TemporaryDirectory() as d:                    # round trip through h5 attrs
        root = Path(d)
        for src in order:
            for view in ("left", "right"):
                p = root / "video" / f"{src}_keypoints" / "processed" / view
                p.mkdir(parents=True)
                with h5py.File(p / "train_7.h5", "w") as f:
                    f.attrs["keypoints"] = json.dumps(order[src])
        assert read_order(root, "7") == order
    print("self test ok")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", type=Path)
    ap.add_argument("--eid")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--self_test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return
    if not (a.data_root and a.eid and a.out):
        ap.error("--data_root, --eid and --out are required")
    j = build(read_order(a.data_root, a.eid))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(j, indent=1))
    tmp.replace(a.out)
    for src in j["kept"]:
        print(f"[{src}] K axis {len(j['order'][src])}, kept left {len(j['kept'][src]['left'])} / right "
              f"{len(j['kept'][src]['right'])}, tongue {j['tongue'][src]}")
    print(f"wrote {a.out}\nnext: export BRAINWIDE_MM_KEYPOINTS_JSON={a.out}")


if __name__ == "__main__":
    main()
