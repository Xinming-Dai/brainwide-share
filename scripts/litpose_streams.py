"""Print the paw / nose-replacement streams for train.sh and eval.sh, one per line.

Default: the Lightning Pose wrist / nose-pad speeds (constants.LITPOSE_DEFAULT_MODS).
``--legacy``  the old IBL left/right-paw + left/right-nose instead.
``--dense_keypoints`` (alias ``--litpose``) ALSO the extra Lightning Pose streams
(digits, eye, ear, mouth, tongue).
``--kp_pos`` / ``--kp_conf``  ALSO the position (``<group>-pos``) / likelihood
(``<group>-conf``) stream of every selected speed group (tongue has none).  They need the
``positions`` / ``likelihood`` datasets: ``align_litpose.sh extras=1``.
``--kp_gate``  REPLACE each selected speed group's stream with its confidence-gated stream
(``<group>-gate`` = per keypoint [c*x, c*y, min(c_prev, c)*speed], ``data/kp_gating.py``), which
already contains the positions (so not with ``--kp_pos``).  Tongue keeps its plain visibility
flag.  ``--kp_conf`` still adds the raw-likelihood ``-conf`` stream next to it.

Exits 1 with a message on stderr when a requested set is empty (the keypoint layout
``src/datasets/video/litpose_keypoints.json`` is unresolved), so a run never silently
proceeds without paw / nose input.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.constants import (
    LITPOSE_CONF_OF,
    LITPOSE_DEFAULT_MODS,
    LITPOSE_EXTRA_MODS,
    LITPOSE_GATE_OF,
    LITPOSE_POS_OF,
)

LEGACY_PAW_NOSE = ["left-paw", "right-paw", "left-nose", "right-nose"]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--legacy", action="store_true")
    p.add_argument("--dense_keypoints", "--litpose", dest="litpose", action="store_true")
    p.add_argument("--kp_pos", action="store_true", help="also the -pos stream of each selected group")
    p.add_argument("--kp_conf", action="store_true", help="also the -conf stream of each selected group")
    p.add_argument("--kp_gate", action="store_true",
                   help="replace each selected group's speed stream with its confidence-gated -gate stream")
    p.add_argument("--tag", default="scripts", help="prefix for error messages")
    a = p.parse_args()

    out = list(LEGACY_PAW_NOSE)
    if not a.legacy:
        out = list(LITPOSE_DEFAULT_MODS)
        if not out:
            print(f"[{a.tag}] no Lightning Pose wrist/nose-pad streams: run "
                  f"src/datasets/video/align_litpose.py --resolve first "
                  f"(or pass --legacy_behaviors for the old paw/nose inputs)", file=sys.stderr)
            return 1
    if a.litpose:
        if not LITPOSE_EXTRA_MODS:
            print(f"[{a.tag}] --dense_keypoints: no extra Lightning Pose streams resolved "
                  f"(run align_litpose.py --resolve)", file=sys.stderr)
            return 1
        out += LITPOSE_EXTRA_MODS
    if a.kp_gate and a.kp_pos:
        print(f"[{a.tag}] --kp_gate already contains the keypoint positions; drop --kp_pos", file=sys.stderr)
        return 1
    speeds = list(out)      # selected speed streams: what --kp_pos / --kp_conf / --kp_gate attach to
    for flag, of, what in ((a.kp_pos, LITPOSE_POS_OF, "--kp_pos"), (a.kp_conf, LITPOSE_CONF_OF, "--kp_conf"),
                           (a.kp_gate, LITPOSE_GATE_OF, "--kp_gate")):
        if not flag:
            continue
        extra = [of[m] for m in speeds if m in of]
        if not extra:
            print(f"[{a.tag}] {what}: no Lightning Pose speed streams selected to attach it to "
                  f"(not with --legacy_behaviors alone; run align_litpose.py --resolve)", file=sys.stderr)
            return 1
        if what == "--kp_gate":
            out = [m for m in out if m not in of]      # gate replaces the plain speeds; tongue stays
        out += extra
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
