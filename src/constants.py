from __future__ import annotations

import json
import os
from pathlib import Path

SEED = 42

# Width of the left/right video latents.  50 for every ResNet-AE run so far; the 75-latent AE arms
# (`--mm_keypoints resnet75 | resnetpre75`) export BRAINWIDE_LATENT_DIM=75 from train.sh / eval.sh, and it must
# be the same at train and eval (a mismatch changes the read-in width).
VIDEO_LATENT_DIM = int(os.environ.get("BRAINWIDE_LATENT_DIM") or 50)

PAD_VALUE = -100

# Allen VBN eye-tracking streams -> input width.  Read from the neural h5 as continuous behaviors.
ALLEN_EYE_DIMS = {"pupil-pos": 3, "pupil-speed": 2, "eye-pos": 4, "eye-speed": 3, "pupil-flag": 1}
ALLEN_EYE_MODS = list(ALLEN_EYE_DIMS)
ALLEN_EYE_FLAG_MODS = ["pupil-flag"]       # a 0/1 flag: bypasses input_norm (z-scoring it would turn 0 into -mean/std)

# Per-modality metadata.  ``dim`` is the input feature width read by BehaviorEmbedder
# / the one-hot encoders; the target ``spikes`` is never embedded, so it carries no
# ``dim``.  Membership (``mod in MODALITY_INFO``) gates which streams are loaded.
MODALITY_INFO = {
    "spikes": {},
    "choice": {"dim": 2},
    "block": {"dim": 3},
    "reward": {"dim": 2},
    "wheel": {"dim": 1},
    "licks": {"dim": 1},
    "left-whisker": {"dim": 1},
    "right-whisker": {"dim": 1},
    "left-paw": {"dim": 2},
    "right-paw": {"dim": 2},
    "left-nose": {"dim": 1},
    "right-nose": {"dim": 1},
    "body_motion_energy": {"dim": 1},
    "tail_speed": {"dim": 1},
    # Allen VBN eye tracking (skills/mighty_mouse_encoding/scripts/align_allen_pupil.py), written into the neural h5 like wheel / licks.
    # Tracker failures (Allen's likely_blink + NaN) are interpolated at 60 Hz; ``pupil-flag`` = 1 on the filled frames.
    #   pupil-pos   = centre x, centre y, log area              pupil-speed = centre speed (px/s), |d log area / dt|
    #   eye-pos     = eye-ellipse centre x, y, width, height    eye-speed   = centre speed, |d width/dt|, |d height/dt|
    **{m: {"dim": d} for m, d in ALLEN_EYE_DIMS.items()},
    # Per-camera video latents — each view contributes its own per-timestep token.
    "video_latents_left":  {"dim": VIDEO_LATENT_DIM},
    "video_latents_right": {"dim": VIDEO_LATENT_DIM},
    "video_latents_back":  {"dim": 50},
    # High-variance crop of the body camera (see datasets/video/crop_high_variance.py),
    # encoded by a smaller-latent AE. `dim` MUST equal that AE's model.model_params.num_latents.
    "video_latents_back-cropp": {"dim": 10},
    # Cheese3D facial-keypoint modalities (cheese3d_<keypoint>, each dim 2 = x, y)
    # are appended to MODALITY_INFO programmatically just below — one stream per
    # kept keypoint, so they behave like the other per-part behaviors (left-paw, …).
}

VIDEO_VIEWS = ["left", "right", "back", "back-cropp"]
VIDEO_LATENTS_MODS = [f"video_latents_{v}" for v in VIDEO_VIEWS]

# --- Cheese3D facial keypoints --------------------------------------------------
# Each kept keypoint is its OWN behavior stream named in the side-part-subpart
# convention (e.g. ``center-lowerlip``, ``left-eye-back``, ``left-ear-bottom``),
# matching the existing left-paw / right-whisker streams; each is dim 2 (x, y).
# The per-view bin-aligned h5 (video/cheese3d_keypoints/processed/<view>/
# {split}_<eid>.h5, dataset "keypoints", shape (n_trials, n_bins, 2*K)) packs the
# kept keypoints' (x, y) in THIS order; the dataset loader slices each stream's 2
# columns out.  Only the LEFT camera is active (right-camera tracking lives on the
# left 60 Hz grid and is unverified — see align_keypoints.py).
CHEESE3D_KEYPOINTS: dict[str, list[str]] = {
    "left": [
        # center (visible on both cameras) — sourced from the LEFT camera only, so
        # the `center-*` stream names are unique (the right camera's view of these
        # same midline points is NOT added, to avoid name collisions).
        "lowerlip", "nose(bottom)", "nose(top)", "pad(center)",
        # left-only
        "upperlip(left)", "eye(front)(left)", "eye(top)(left)", "eye(back)(left)",
        "eye(bottom)(left)", "ear(base)(left)", "ear(bottom)(left)",
        "pad(top)(left)", "pad(side)(left)",
    ],
    "right": [
        # right-only — the right camera's analogue of left's left-only set.  No
        # center keypoints here (those stay left-sourced), so every `right-*` stream
        # is distinct from the left view's.  Right keypoints live in the RIGHT
        # image's pixel space but on the LEFT camera's 60 Hz time grid (same frame
        # count as left), so align_keypoints aligns them with leftCamera.times.
        "upperlip(right)", "eye(front)(right)", "eye(top)(right)", "eye(back)(right)",
        "eye(bottom)(right)", "ear(base)(right)", "ear(bottom)(right)",
        "pad(top)(right)", "pad(side)(right)",
    ],
}
KEYPOINT_VIEWS = list(CHEESE3D_KEYPOINTS)


def _kp_name(raw: str) -> str:
    """Cheese3D raw keypoint -> stream name in the ``side-part-subpart`` convention.

    The ``(left)`` / ``(right)`` qualifier becomes the side prefix (``center``
    when neither is present); the remaining qualifiers trail the base part:
    ``eye(back)(left)`` -> ``left-eye-back``; ``ear(bottom)(left)`` ->
    ``left-ear-bottom``; ``nose(bottom)`` -> ``center-nose-bottom``;
    ``lowerlip`` -> ``center-lowerlip``.
    """
    base, _, rest = raw.partition("(")
    quals = [q for q in rest.replace(")", "").split("(") if q]
    side, other = "center", []
    for q in quals:
        if q in ("left", "right"):
            side = q
        else:
            other.append(q)
    return "-".join([side, base] + other)


# Modality name -> (view, column offset into that view's (.,.,2*K) keypoints array).
KEYPOINT_MOD_SOURCE: dict[str, tuple[str, int]] = {
    _kp_name(kp): (v, 2 * i)
    for v in KEYPOINT_VIEWS
    for i, kp in enumerate(CHEESE3D_KEYPOINTS[v])
}
KEYPOINT_MODS = list(KEYPOINT_MOD_SOURCE)

# Append one dim-2 (x, y) entry per keypoint stream.
for _mod in KEYPOINT_MODS:
    MODALITY_INFO[_mod] = {"dim": 2}

# --- Lightning Pose keypoint SPEEDS (pose2visual brainwide pipeline) ------------------
# Replace the IBL-lightningPose paw / nose speeds (``left-paw``, ``left-nose``, ...) with
# speeds from pose2visual's pipeline. older checkpoints can still be evaluated (``--legacy_behaviors``).
LITPOSE_VIEWS = ["left", "right"]
LITPOSE_LIKELIHOOD_THRESHOLD = 0.7   # = pose2visual filter.likelihood_threshold (and tongue visibility)
LITPOSE_MAX_MASKED_FRAC = 0.3        # = pose2visual filter.max_masked_frac
LITPOSE_GROUPS: dict[str, list[str]] = {
    "eye_related":   ["eye", "pupil"],
    "mouth_related": ["mouth", "upperlip", "lowerlip"],
    "nose_pad":      ["nose", "pad"],
    "ear":           ["ear"],
    "digits":        ["d1", "d2", "d3", "d4"],
    "forelimb":      ["wrist"],
}
LITPOSE_TONGUE = "tongue"            # the visibility group: key of the tongue stream
LITPOSE_TONGUE_KEYPOINTS = ["tongue_end_right", "tongue_end_left", "tongue_tip", "tongue_center"]
LITPOSE_PART_NAME = {
    "eye_related": "eye", "mouth_related": "mouth", "nose_pad": "nose-pad", "ear": "ear",
    "digits": "digits", "forelimb": "wrist", LITPOSE_TONGUE: "tongue",
}
LITPOSE_DEFAULT_GROUPS = ("forelimb", "nose_pad")   # replace paw / nose
# Groups whose keypoints exist per side: a camera keeps only its own side's.
LITPOSE_SIDED_GROUPS = ("digits", "forelimb")
# Keypoint names of the LP models' config.yaml `keypoint_names`, minus the tongue ones.
LITPOSE_KEYPOINTS: list[str] = [
    "eye_back_left", "eye_back_right", "eye_bottom_left", "eye_bottom_right",
    "eye_front_left", "eye_front_right", "eye_top_left", "eye_top_right",
    "pupil_center_left", "pupil_center_right",
    "upperlip_right", "upperlip_left",
    "nose_tip", "nose_top", "nose_bottom", "pad_center", "mouth", "lowerlip",
    "pad_top_left", "pad_top_right", "pad_side_left", "pad_side_right",
    "ear_top_left", "ear_top_right", "ear_tip_left", "ear_tip_right",
    "ear_bottom_left", "ear_bottom_right", "ear_base_left", "ear_base_right",
    "wrist_left", "wrist_right",
    "d1_tip_left", "d1_tip_right", "d2_tip_left", "d2_tip_right",
    "d3_tip_left", "d3_tip_right", "d4_tip_left", "d4_tip_right",
]

LITPOSE_KEYPOINTS_JSON = Path(__file__).parent / "datasets" / "video" / "litpose_keypoints.json"


def litpose_group_of(keypoint: str) -> str | None:
    """Group of a (non-tongue) keypoint by its first ``_`` token; None if it has none."""
    token = keypoint.split("_")[0]
    for group, tokens in LITPOSE_GROUPS.items():
        if token in tokens:
            return group
    return None


def litpose_side_ok(view: str, keypoint: str) -> bool:
    """Side rule: wrist / digits keep only the camera's own side; all else passes."""
    if litpose_group_of(keypoint) in LITPOSE_SIDED_GROUPS:
        return keypoint.endswith(f"_{view}")
    return True


def litpose_mod_name(view: str, group: str) -> str:
    """Stream name of a (camera, group): ``left-wrist``, ``right-nose-pad``, ..."""
    return f"{view}-{LITPOSE_PART_NAME[group]}"


def _load_litpose_layout() -> dict[str, dict[str, list[str]]]:
    if not LITPOSE_KEYPOINTS_JSON.exists():
        return {}
    with open(LITPOSE_KEYPOINTS_JSON) as f:
        raw = json.load(f)
    return {v: {g: list(raw[v][g]) for g in LITPOSE_GROUPS if raw.get(v, {}).get(g)}
            for v in LITPOSE_VIEWS if v in raw}


LITPOSE_LAYOUT = _load_litpose_layout()
LITPOSE_MOD_SOURCE: dict[str, tuple[str, int, int]] = {}
# Modality name -> its group (LITPOSE_TONGUE for the tongue stream).
LITPOSE_MOD_GROUP: dict[str, str] = {}
# view -> kept keypoint names in h5 column order (tongue column is last, not listed).
LITPOSE_KEYPOINT_ORDER: dict[str, list[str]] = {}
for _v, _groups in LITPOSE_LAYOUT.items():
    _col = 0
    LITPOSE_KEYPOINT_ORDER[_v] = []
    for _g, _kps in _groups.items():
        _mod = litpose_mod_name(_v, _g)
        assert _mod not in MODALITY_INFO and _mod not in LITPOSE_MOD_SOURCE, f"stream name clash: {_mod}"
        LITPOSE_MOD_SOURCE[_mod] = (_v, _col, len(_kps))
        LITPOSE_MOD_GROUP[_mod] = _g
        LITPOSE_KEYPOINT_ORDER[_v] += _kps
        _col += len(_kps)
    _mod = litpose_mod_name(_v, LITPOSE_TONGUE)
    assert _mod not in MODALITY_INFO and _mod not in LITPOSE_MOD_SOURCE, f"stream name clash: {_mod}"
    LITPOSE_MOD_SOURCE[_mod] = (_v, _col, 1)
    LITPOSE_MOD_GROUP[_mod] = LITPOSE_TONGUE
LITPOSE_SPEED_MODS = list(LITPOSE_MOD_SOURCE)
LITPOSE_DEFAULT_MODS = [m for m in LITPOSE_SPEED_MODS if LITPOSE_MOD_GROUP[m] in LITPOSE_DEFAULT_GROUPS]
LITPOSE_EXTRA_MODS = [m for m in LITPOSE_SPEED_MODS if m not in LITPOSE_DEFAULT_MODS]
LITPOSE_VIEWS_ACTIVE = list(LITPOSE_LAYOUT)
LITPOSE_POS_SUFFIX = "-pos"
LITPOSE_CONF_SUFFIX = "-conf"
LITPOSE_GATE_SUFFIX = "-gate"
LITPOSE_MOD_DATASET: dict[str, str] = {m: "keypoints" for m in LITPOSE_SPEED_MODS}
LITPOSE_POS_MODS: list[str] = []
LITPOSE_CONF_MODS: list[str] = []
LITPOSE_GATE_MODS: list[str] = []
# Speed stream -> its position / likelihood stream (litpose_streams.py follows the selected speeds).
LITPOSE_POS_OF: dict[str, str] = {}
LITPOSE_CONF_OF: dict[str, str] = {}
LITPOSE_GATE_OF: dict[str, str] = {}
for _mod in LITPOSE_SPEED_MODS:
    if LITPOSE_MOD_GROUP[_mod] == LITPOSE_TONGUE:
        continue
    _v, _col, _w = LITPOSE_MOD_SOURCE[_mod]
    _pos, _conf, _gate = (_mod + LITPOSE_POS_SUFFIX, _mod + LITPOSE_CONF_SUFFIX,
                          _mod + LITPOSE_GATE_SUFFIX)
    for _name in (_pos, _conf, _gate):
        assert _name not in MODALITY_INFO and _name not in LITPOSE_MOD_SOURCE, f"stream name clash: {_name}"
    LITPOSE_MOD_SOURCE[_pos] = (_v, 2 * _col, 2 * _w)
    LITPOSE_MOD_SOURCE[_conf] = (_v, _col, _w)
    LITPOSE_MOD_SOURCE[_gate] = (_v, _col, _w)          # kept-keypoint axis; 3 values per keypoint
    LITPOSE_MOD_DATASET[_pos], LITPOSE_MOD_DATASET[_conf] = "positions", "likelihood"
    LITPOSE_POS_MODS.append(_pos)
    LITPOSE_CONF_MODS.append(_conf)
    LITPOSE_GATE_MODS.append(_gate)
    LITPOSE_POS_OF[_mod], LITPOSE_CONF_OF[_mod], LITPOSE_GATE_OF[_mod] = _pos, _conf, _gate
LITPOSE_MODS = list(LITPOSE_MOD_SOURCE)
for _mod, (_, _, _w) in LITPOSE_MOD_SOURCE.items():
    MODALITY_INFO[_mod] = {"dim": 3 * _w if _mod in LITPOSE_GATE_MODS else _w}

# --- Mighty Mouse paper keypoints (sparse ``lp`` vs dense ``mm``) -----------------------
# Two sources, both written by skills/mighty_mouse_data_preparation/keypoints/align_mm_keypoints.py
# to ``video/{lp,mm}_keypoints/processed/<view>/{split}_<eid>.h5`` on the neural h5's rows and
# 60-bin grid: ``speeds`` (rows,60,K) px/s, ``positions`` (rows,60,2K) x/y interleaved px,
# ``likelihood`` (rows,60,K), all RAW (z-scoring is left to ``input_norm``).  ``lp`` = IBL's
# 11-keypoint Lightning Pose (sparse), ``mm`` = Mighty Mouse's 42 keypoints (dense).
# One stream per (source, view, feature): ``mm-left-speed`` (K), ``mm-left-pos`` (2K),
# ``mm-left-conf`` (K, raw likelihood), ``mm-left-tongue`` (1, see below).
# TONGUE keypoints (``tongue_*``) never enter as x / y / speed.  Like the old pose2visual path
# (``<view>-tongue``), each camera gets ONE visible / invisible flag: 1 when ANY of the source's tongue
# keypoints has likelihood > ``LITPOSE_LIKELIHOOD_THRESHOLD`` (0.7) in that bin, else 0 (NaN never counts as
# visible).  All the source's tongue keypoints (both sides) are used, on both cameras, so no left/right
# convention for the tongue is assumed.
# Which keypoints a camera keeps is a fixed rule (no confidence filter, no data-driven
# intersection, so it is identical for every session):
#   mm: points that exist per side (eye, pupil, ear, pad, upperlip, wrist, digits) are
#       kept only on the camera of their own side (``*_left`` on the left camera, ``*_right`` on the
#       right); unsided points (nose, mouth, lowerlip, ...) stay on both cameras.
#   lp: the ``_l`` / ``_r`` suffix is NOT the mouse's side.  Each camera has its own pupil
#       (``pupil_*_r`` = the left pupil on the left camera, the right pupil on the right camera),
#       and ``paw_l`` / ``paw_r`` are image-side names that swap with the camera: left camera
#       paw_l = the mouse's RIGHT paw, paw_r = its LEFT paw; right camera paw_r = RIGHT, paw_l = LEFT.
#       So the camera's near paw is ``paw_r`` on both cameras.  ``tube_top`` / ``tube_bottom`` (the
#       tube / lick spout, a rig feature, not the animal) are dropped.  Everything else stays on both.
# The result is committed in datasets/video/mm_keypoints.json (resolve_mm_keypoints.py);
# conventions and their sources: skills/mighty_mouse_data_preparation/keypoints/SKILL.md.
# nk = the "new keypoints" H1..H8 (skills/new_keypoints_paper/train/SKILL.md)
MM_SOURCES = ["lp", "mm", "nk", "nklp"]
MM_SIDES = ("left", "right")                           # the mouse's body sides (the trailing ``_left`` / ``_right`` of a keypoint name)
MM_SIDED_PREFIXES = ("eye", "pupil", "upperlip", "pad", "ear", "wrist", "d1", "d2", "d3", "d4")   # mm only
MM_LP_DROP = ("paw_l", "tube_top", "tube_bottom")      # lp: the far-side paw and the rig's tube points, on both cameras
MM_TONGUE_PREFIX = "tongue"                            # keypoints starting with this feed ONLY the -tongue flag
MM_TONGUE_THRESHOLD = LITPOSE_LIKELIHOOD_THRESHOLD     # 0.7, the pose2visual visibility threshold
MM_FEATURES = {"speed": "speeds", "pos": "positions", "conf": "likelihood", "tongue": "likelihood"}   # feature -> h5 dataset
# BRAINWIDE_MM_KEYPOINTS_JSON points at another layout file (Allen VBN: skills/mighty_mouse_encoding/scripts/make_allen_keypoints_json.py), so a
# second dataset never overwrites the IBL one.  Train and eval must see the same file.
MM_KEYPOINTS_JSON = Path(os.environ.get("BRAINWIDE_MM_KEYPOINTS_JSON")
                         or Path(__file__).parent / "datasets" / "video" / "mm_keypoints.json")


def mm_side_ok(source: str, view: str, keypoint: str) -> bool:
    """Whether ``view``'s camera feeds ``keypoint`` of ``source`` (``lp``, ``mm`` or ``nk``) as speed / x,y; see the rule
    above.  Tongue keypoints never do (they only feed the visibility flag)."""
    if keypoint.startswith(MM_TONGUE_PREFIX):
        return False
    if source == "lp":
        return keypoint not in MM_LP_DROP
    side = keypoint.rsplit("_", 1)[-1]                          # mm: trailing _left / _right
    sided = any(keypoint == p or keypoint.startswith(p + "_") for p in MM_SIDED_PREFIXES)
    return not (sided and side in MM_SIDES) or side == view or view not in MM_SIDES   # a camera that is not left / right has no side rule


def mm_mod_name(source: str, view: str, feature: str) -> str:
    return f"{source}-{view}-{feature}"


def _load_mm_layout():
    if not MM_KEYPOINTS_JSON.exists():
        return {}, {}, {}
    with open(MM_KEYPOINTS_JSON) as f:
        raw = json.load(f)
    return raw["order"], raw["kept"], raw.get("tongue", {})     # json from before the tongue flag has no "tongue"


# source -> h5 K-axis names; source -> view -> kept names; source -> tongue keypoint names (the flag's inputs)
MM_KEYPOINT_ORDER, MM_KEPT, MM_TONGUE = _load_mm_layout()
# CAMERA SLOTS.  A camera is just a slot name; every (source, camera, feature) is its own stream and the models concatenate all streams
# along the feature axis, so a third camera needs no modelling change, only an entry in the layout json (``kept[source][<name>]``) and the
# h5 files ``video/<src>_keypoints/processed/<name>/``.  The slot list is therefore READ FROM THE LAYOUT JSON (``left``, ``right`` first, then
# any other name in the order the json gives it); with no json it is ``left``, ``right`` (the IBL default), so nothing existing changes.
# Names are free text but must be identical at train and eval, like every other flag.
MM_VIEWS = [v for v in MM_SIDES if any(v in _vs for _vs in MM_KEPT.values())] + \
    [v for v in dict.fromkeys(v for _vs in MM_KEPT.values() for v in _vs) if v not in MM_SIDES] or list(MM_SIDES)
MM_SOURCE_VIEWS = {_src: [v for v in MM_VIEWS if v in _vs] for _src, _vs in MM_KEPT.items()}   # cameras each source has files for
# Modality name -> (source, view, h5 dataset, column indices into that dataset's last axis).
MM_MOD_SOURCE: dict[str, tuple[str, str, str, tuple[int, ...]]] = {}
for _src, _views in MM_KEPT.items():
    for _v, _kps in _views.items():
        _idx = [MM_KEYPOINT_ORDER[_src].index(k) for k in _kps]
        for _feat, _ds in MM_FEATURES.items():
            _mod = mm_mod_name(_src, _v, _feat)
            assert _mod not in MODALITY_INFO and _mod not in MM_MOD_SOURCE, f"stream name clash: {_mod}"
            if _feat == "tongue" and _src not in MM_TONGUE:
                continue                                 # stale json (no tongue list): rerun resolve_mm_keypoints.py
            if _feat == "tongue":     # columns = the tongue keypoints' likelihoods; the stream itself is 1 wide
                _cols = tuple(MM_KEYPOINT_ORDER[_src].index(k) for k in MM_TONGUE[_src])
                MODALITY_INFO[_mod] = {"dim": 1}
            else:
                _cols = tuple(c for i in _idx for c in (2 * i, 2 * i + 1)) if _feat == "pos" else tuple(_idx)
                MODALITY_INFO[_mod] = {"dim": len(_cols)}
            MM_MOD_SOURCE[_mod] = (_src, _v, _ds, _cols)
MM_MODS = list(MM_MOD_SOURCE)
MM_CONF_MODS = [m for m in MM_MODS if m.endswith("-conf")]

# --- LFP --------------------------------------------------------------------------
# Per-probe mean LFP voltage per time bin, one stream per probe: 96 binned channels
# (4 neighbouring Neuropixels channels each) from the IBL BWM lfpack store (250 Hz),
# written by datasets/lfp/extract_lfp.py to lfp/processed/{split}_<eid>.h5 on the
# SAME rows and 60-bin grid as the neural h5.  probe<k> = the session's k-th
# insertion sorted by name (probe00, probe01), so the index carries no anatomy —
# both probes share ONE encoder and differ only by a learned probe identity
# (``build.build_model``).  Opt-in: only loaded when listed in data_streams.
LFP_PROBES = ["probe0", "probe1"]
LFP_N_CHANNELS = 96
LFP_MODS = [f"lfp_voltage_{p}" for p in LFP_PROBES]
for _mod in LFP_MODS:
    MODALITY_INFO[_mod] = {"dim": LFP_N_CHANNELS}

# --- On-screen stimulus (reconstructed from the wheel + trial events) --------------------
# The IBL task moves the Gabor patch with the wheel in closed loop, but the position is not
# in the ALF trials table.  Following Schartner, "Decoding the on-screen stimulus position
# from wheel position and trial timing" (2026-11-18, github.com/int-brain-lab/stim_pos_from_wheel),
#     x(t) = x0 + clip_{+-35}( G * [ w(min(t - tau, t_resp)) - w(t_on - tau) ] ),   G = -124 deg/rad
# with w the SIGNED wheel position (rad), t_on the photodiode stimOn, t_resp the response time,
# tau the display lag (65 ms default; the report's per-session fit ranges 55-110 ms) and x0 the
# starting side (-35 if contrastLeft is defined, else +35).  ~0.9 deg MAE between stimOn and
# response on 8 iblrig-6 sessions.  The stimulus is on screen from stimOn to stimOff, which
# also covers some inter-trial windows.  Written by datasets/stim/align_stim.py to
# stim/processed/{split}_<eid>.h5 on the SAME rows and 60-bin grid as the neural h5, in the
# units below (azimuth in units of STIM_START_DEG so a stream is O(1) even without input_norm):
#   stim-pos       (2)  [azimuth / 35 deg, on-screen flag]   0 / 0 while no stimulus is shown
#   stim-contrast  (2)  [contrastLeft, contrastRight]        0 while no stimulus is shown
# Opt-in (train.sh --stim / --stim_pos / --stim_contrast): neither is in the default input set.
STIM_GAIN_DEG_PER_RAD = -124.0   # -4 deg/mm x 31 mm wheel radius; positive (CCW) wheel -> negative azimuth
STIM_START_DEG = 35.0            # |x0| and the displacement clip (the response threshold)
STIM_DISPLAY_LAG_S = 0.065       # tau
STIM_MODS = ["stim-pos", "stim-contrast"]
STIM_MOD_DATASET = {"stim-pos": "stim_pos", "stim-contrast": "stim_contrast"}
for _mod in STIM_MODS:
    MODALITY_INFO[_mod] = {"dim": 2}

# Per-sample metadata keys that flow through the dataset and collate untouched
# (string lists, not stacked into tensors).
METADATA_KEYS = ["eid", "cluster_regions", "uuids", "lab", "subject"]

# Static per-neuron atlas feature widths for the feature-based neuron signature
# (model.region_tokenizer.signature_source tokens in {merfish, ephys, waveform}).
# These are the column counts written into the h5 metadata group by
# datasets/ephys/precompute_merfish.py / precompute_ephys.py / precompute_waveform.py.
MERFISH_N_FEATURES = 34   # Allen ABC MERFISH cell-type composition (class level)
EPHYS_N_FEATURES = 48     # IBL ephys-atlas numeric CHANNEL features (z-scored, pooled by location)

# Allen ABC MERFISH taxonomy level used to build the per-neuron composition
# vector, and the class count at each level.  "class" (34) == MERFISH_N_FEATURES;
# "subclass" (338) is finer but sparser.  Integer label ids are 1..N_classes
# (0 reserved for the empty/"" class row), so the vector has N_classes columns.
# Read by datasets/ephys/precompute_merfish.py.  (These were dropped from this
# file at some point while precompute_merfish.py kept importing them, which broke
# that script outright; precompute_gs_anchors.py worked around it by inlining
# both values.  Restored here so the import resolves again.)
MERFISH_LEVEL = "class"
MERFISH_N_CLASSES = {"class": 34, "subclass": 338}

# Per-neuron spike-WAVEFORM features from the IBL ephys-atlas per-cluster table
# (aggregates/atlas/projects/ibl_neuropixel_brainwide_01/cells_aggregates/clusters.table.pqt),
# joined to our neurons BY UUID (100% coverage on the current sessions).  Unlike the
# channel-pooled EPHYS features above, these are per-NEURON, so they differ between
# co-located site-mates (~38% of waveform-PC variance remains within a shared site)
# — the leakage-free atlas signal that actually helps break co-location ties.
# ``peak_channel`` (a location index) and the QC/quality columns are deliberately
# excluded; ``coupling_*`` are dropped because they exist only in the good-units
# subset (~20% coverage).  Ordered so the model's ``waveform_in`` read-in and
# precompute_waveform.py agree on the column layout.
WAVEFORM_FEATURE_COLS = [
    # shape / duration / ratio
    "peak_to_trough_duration", "peak_to_trough_ratio", "peak_to_trough_ratio_log",
    "half_peak_duration",
    # slopes
    "depolarisation_slope", "repolarisation_slope", "recovery_slope",
    # landmark amplitudes
    "peak_val", "trough_val", "tip_val", "half_peak_pre_val", "half_peak_post_val",
    "recovery_val",
    # landmark timings (waveform-sample indices)
    "peak_time_idx", "trough_time_idx", "tip_time_idx", "recovery_time_idx",
    "half_peak_pre_time_idx", "half_peak_post_time_idx",
    # firing dynamics
    "burstiness", "memory",
    # polarity
    "invert_sign_peak",
]
WAVEFORM_N_FEATURES = len(WAVEFORM_FEATURE_COLS)   # 22

# --- Raw video pixels (direct pixels-to-spikes CNN, `--arch cnn`, 2026-12-09) ---------
# One grayscale PIXEL_H x PIXEL_W frame per camera and video frame (the input of Wang et al.'s end-to-end CNN,
# `Frame2FrEncoder`).  Written by skills/mighty_mouse_data_preparation/keypoints/align_frames.py to
# video/frames/processed/<view>/{split}_<eid>.h5 as, per stored row, a CONTIGUOUS clip of PIXEL_CLIP_LEN video
# frames (dataset ``frames``, uint8 (n_stored, PIXEL_CLIP_LEN, H, W)) + ``frame_pos`` (n_stored, T) = the clip position
# of each bin's nearest frame + ``row_index`` (n_stored,) = which neural row each stored row is (trial rows only by
# default).  The 5-frame window of bin k is the clip positions frame_pos[k] - 2 .. frame_pos[k] + 2 (PIXEL_MARGIN each side).
# The streams are NOT (T, D) arrays: BaseDataset returns them untouched (uint8 clip) plus ONE ``pixels_index`` stream
# (the integer ``frame_pos``, left and right share the left-camera clock), and only BrainWideCNN reads them.
PIXEL_VIEWS = ["left", "right"]
PIXEL_MODS = [f"pixels_{v}" for v in PIXEL_VIEWS]
PIXEL_INDEX_MOD = "pixels_index"
PIXEL_H, PIXEL_W = 120, 112          # = Wang et al. autoencoder / CNN input size
PIXEL_MARGIN = 2                     # frames each side of a bin's frame in the 5-frame window
PIXEL_CLIP_LEN = 66                  # 60 bins + 2 margin + 1 for nearest-frame drift + 2 margin + 1 spare
PIXEL_FRAMES_DIR = "frames"          # video/<this>/processed/<view>/
for _mod in PIXEL_MODS:
    MODALITY_INFO[_mod] = {"dim": PIXEL_H * PIXEL_W}      # bookkeeping only (never a Conv1d width)
MODALITY_INFO[PIXEL_INDEX_MOD] = {"dim": 1}

DISCRETE_BEHAVIOR = ["block", "choice", "reward"]

# Canonical, session-independent integer codes for discrete behaviors.  Preprocessing
# encodes raw values through these (see data_utils.encode_discrete) instead of
# per-session ``np.unique`` indices, so code k means the same raw value in every
# session and the one-hot width always matches MODALITY_INFO[key]["dim"].  Without
# this, a session that never observes a value (e.g. only block 0.2/0.8) would shift
# every code and a session with an extra value would overflow the fixed one-hot.
#   block  = probabilityLeft; choice = right(-1)/left(+1) (no-go trials masked out
#   upstream); reward = binary (rewardVolume > 1).
DISCRETE_CODES: dict[str, dict[float, int]] = {
    "block":  {0.2: 0, 0.5: 1, 0.8: 2},
    "choice": {-1: 0, 1: 1},
    "reward": {0: 0, 1: 1},
}

CONTINUOUS_BEHAVIOR = [
    "wheel", 
    "licks",
    "left-whisker", 
    "right-whisker", 
    "left-paw", 
    "right-paw",  
    "left-nose",
    "right-nose",
    "body_motion_energy",
    "tail_speed",
    *ALLEN_EYE_MODS,
]