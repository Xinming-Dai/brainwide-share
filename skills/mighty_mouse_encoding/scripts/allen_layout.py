"""Allen VBN camera and keypoint layout, shared by align_allen_keypoints.py and make_allen_keypoints_json.py.

Slots.  The loader knows two cameras, ``left`` and ``right``.  For Allen they are only labels:
``left`` = the body camera (``side.mp4``, whole-body side view, Mighty Mouse run on the corpus crop, folder ``side-crop``),
``right`` = the face camera (``face.mp4``, front view, full frames, folder ``face``).

Sources.  ``mm`` = ALL kept Mighty Mouse keypoints (arm C, ``--mm_keypoints dense``).  ``lp`` = the IBL-like SUBSET of the
same Mighty Mouse predictions (arm D, ``--mm_keypoints sparse``).  The name ``lp`` is only the loader's slot for "sparse":
no Lightning Pose data is used for Allen.

Side rule, checked on 10 sessions (median likelihood, skills/mighty_mouse_encoding/Allen/SKILL.md, Allen VBN section):
  * body camera sees the mouse's LEFT side: every ``_left`` keypoint is ~1.0, every ``_right`` one is ~0.0 (digits d2/d3 leak).
    Same rule as the IBL left camera (``constants.mm_side_ok``): keep ``*_left``, drop ``*_right``, keep unsided points.
  * face camera sees both sides: keep both sides, except ``upperlip_*`` (0.00 on both sides) and ``ear_*_right`` (0.00).
  * tongue keypoints never enter as x / y / speed, only as the visible / invisible flag (``tongue`` json list).
"""
from __future__ import annotations

VIEW_CAMERA = {"left": "side-crop", "right": "face"}          # slot -> folder under <allen_root>/body10/merged/<cam>/draw<d>/
VIEW_TIMES = {"left": "side_timestamps.npy", "right": "face_timestamps.npy"}   # under <allen_root>/sessions/<id>/

SIDED_PREFIXES = ("eye", "pupil", "upperlip", "pad", "ear", "wrist", "d1", "d2", "d3", "d4")
TONGUE_PREFIX = "tongue"
FACE_DROP_PREFIXES = ("upperlip",)                             # face camera: likelihood 0.00 on both sides in all 10 sessions
FACE_DROP_EXACT_SIDE = (("ear", "right"),)                     # face camera: right ear not visible (0.00)

# arm D: the IBL-like subset (pupil, nose, paws, tongue); K axis of the ``lp`` h5 in THIS order
SPARSE_ORDER = ["nose_tip", "pupil_center_left", "pupil_center_right", "wrist_left", "wrist_right",
                "tongue_end_left", "tongue_end_right", "tongue_tip"]


def _split(kp: str) -> tuple[str, str | None]:
    """``('eye_back', 'left')`` for ``eye_back_left``; ``(kp, None)`` for an unsided point."""
    for side in ("left", "right"):
        if kp.endswith("_" + side):
            return kp[: -len(side) - 1], side
    return kp, None


def _prefix_of(stem: str) -> str:
    return stem.split("_")[0]


def is_tongue(kp: str) -> bool:
    return kp.startswith(TONGUE_PREFIX)


def dense_ok(view: str, kp: str) -> bool:
    """Does ``view``'s camera feed Mighty Mouse keypoint ``kp`` as speed / x, y?  (tongue never does)"""
    if is_tongue(kp):
        return False
    stem, side = _split(kp)
    pre = _prefix_of(stem)
    sided = pre in SIDED_PREFIXES and side is not None
    if view == "left":                                         # body camera: mouse's left side
        return not sided or side == "left"
    if pre in FACE_DROP_PREFIXES:                              # face camera
        return False
    return (pre, side) not in FACE_DROP_EXACT_SIDE


def sparse_ok(view: str, kp: str) -> bool:
    """Arm D keypoints per camera: the body camera keeps the near (left) side only, the face camera both."""
    if kp not in SPARSE_ORDER or is_tongue(kp):
        return False
    _, side = _split(kp)
    return not (view == "left" and side == "right")


def kept(source: str, view: str, order: list[str]) -> list[str]:
    ok = dense_ok if source == "mm" else sparse_ok
    return [k for k in order if ok(view, k)]


def tongue_names(order: list[str]) -> list[str]:
    return [k for k in order if is_tongue(k)]
