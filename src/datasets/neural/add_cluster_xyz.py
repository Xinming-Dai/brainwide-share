"""Surgically add per-neuron ``cluster_xyz`` to EXISTING processed neural h5s.

Loads only the cluster metadata (uuids + CCF x/y/z) for each session from ONE,
matches it to the neurons already in each ``{split}_<eid>.h5`` BY UUID (so the
existing neuron order / trial alignment is untouched), and writes a
``metadata/cluster_xyz`` (N, 3) dataset in place.  Unlike re-running
``preprocess.py`` this does NOT re-bin spikes or regenerate the h5, so video
latent / keypoint trial alignment is preserved.

Credentials come from env (``ONE_BASE_URL`` / ``ONE_USERNAME`` / ``ONE_PASSWORD``)
or the cached ``~/.one`` params; nothing is hard-coded.

    ONE_BASE_URL=https://alyx.internationalbrainlab.org ONE_USERNAME=... ONE_PASSWORD=... \
        python -m src.datasets.neural.add_cluster_xyz --data_dir <root> --all
"""

import argparse
import logging
import os
from pathlib import Path

import h5py
import numpy as np
from one.api import ONE

from src.datasets.neural.data_utils import load_spiking_data, merge_probes

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Public read-only openalyx credentials, the same pair neural/preprocess.py hard-codes.
# Used only as a LAST resort: without them ONE falls back to the cached ~/.one params,
# which may name a user whose token/password isn't available in a batch job -- that
# fails the whole run with "Alyx authentication failed ... password = None".
_PUBLIC_ONE = ("intbrainlab", "international")


def _connect_one(cache_dir: Path) -> ONE:
    base = os.environ.get("ONE_BASE_URL", "https://openalyx.internationalbrainlab.org")
    user = os.environ.get("ONE_USERNAME")
    pwd = os.environ.get("ONE_PASSWORD")
    kw = dict(base_url=base, silent=True, cache_dir=str(cache_dir))
    if user and pwd:
        return ONE(username=user, password=pwd, **kw)
    try:
        one = ONE(**kw)
        # ONE authenticates LAZILY, so a cached-params user with no usable token
        # constructs fine and only blows up deep inside the first dataset load --
        # where main()'s per-eid except swallows it as "skipping this session".
        # Force the handshake here so an unusable identity is caught while there is
        # still something to fall back to.
        one.alyx.authenticate()
        return one
    except Exception as e:
        if "openalyx" not in base:
            raise
        logger.warning(f"ONE auth from cached params failed ({e}); retrying as the "
                       f"public {_PUBLIC_ONE[0]!r} user.")
        return ONE(username=_PUBLIC_ONE[0], password=_PUBLIC_ONE[1], **kw)


def _norm_uuid(u) -> str:
    return str(u).strip()


def load_uuid_to_xyz(one: ONE, eid: str) -> dict[str, np.ndarray]:
    """Merged-probe ``uuid -> (3,) CCF xyz`` (meters) for one session."""
    pids, probe_names = one.eid2pid(eid)
    spikes_list, clusters_list = [], []
    for pid, pname in zip(pids, probe_names):
        sp, cl = load_spiking_data(one, str(pid), eid=eid, pname=pname)
        if sp is None or cl is None:
            raise RuntimeError(f"{eid}: failed to load spike sorting for {pid} ({pname}).")
        clusters_list.append(cl)
        spikes_list.append(sp)
    _, clusters = merge_probes(spikes_list, clusters_list)
    missing = [c for c in ("x", "y", "z", "uuids") if c not in clusters.columns]
    if missing:
        raise RuntimeError(f"{eid}: clusters table missing columns {missing} (no histology?).")
    xyz = clusters[["x", "y", "z"]].to_numpy(dtype=np.float32)
    uuids = [_norm_uuid(u) for u in clusters["uuids"]]
    return {u: xyz[i] for i, u in enumerate(uuids)}


def _h5_uuids(grp) -> list[str]:
    raw = grp.attrs["uuids"]
    return [_norm_uuid(u.decode() if isinstance(u, bytes) else u) for u in list(raw)]


def add_to_split(h5_path: Path, uuid2xyz: dict[str, np.ndarray]) -> tuple[int, int]:
    """Write ``metadata/cluster_xyz`` to one split h5; returns (N, n_missing)."""
    with h5py.File(h5_path, "r+") as f:
        grp = f["metadata"]
        uuids = _h5_uuids(grp)
        xyz = np.full((len(uuids), 3), np.nan, dtype=np.float32)
        n_missing = 0
        for i, u in enumerate(uuids):
            v = uuid2xyz.get(u)
            if v is None:
                n_missing += 1
            else:
                xyz[i] = v
        if "cluster_xyz" in grp:
            del grp["cluster_xyz"]
        grp.create_dataset("cluster_xyz", data=xyz)
    return len(uuids), n_missing


def _eids_in(processed_dir: Path) -> list[str]:
    import re
    eids = set()
    for p in processed_dir.glob("*_*.h5"):
        m = re.match(r"(?:train|val|test)_(.+)\.h5$", p.name)
        if m:
            eids.add(m.group(1))
    return sorted(eids)


def parse_args():
    ap = argparse.ArgumentParser(description="Add cluster_xyz to existing processed neural h5s.")
    ap.add_argument("--data_dir", type=Path, required=True)
    ap.add_argument("--eid", type=str, default=None)
    ap.add_argument("--all", action="store_true", help="Every eid with a processed h5")
    ap.add_argument("--cache_dir", type=Path, default=None, help="ONE cache (default <data_dir>/neural/raw)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if not (args.all or args.eid):
        raise SystemExit("Pass --eid <EID> or --all.")
    processed_dir = args.data_dir / "neural" / "processed"
    cache_dir = args.cache_dir or (args.data_dir / "neural" / "raw")
    one = _connect_one(cache_dir)
    logger.info(f"ONE: {one.alyx.base_url}")

    eids = _eids_in(processed_dir) if args.all else [args.eid]
    logger.info(f"Adding cluster_xyz to {len(eids)} session(s).")
    for eid in eids:
        splits = sorted(processed_dir.glob(f"*_{eid}.h5"))
        if not splits:
            logger.warning(f"{eid}: no processed h5; skipping.")
            continue
        try:
            uuid2xyz = load_uuid_to_xyz(one, eid)
        except Exception as e:
            logger.error(f"{eid}: {e}")
            continue
        for p in splits:
            n, n_missing = add_to_split(p, uuid2xyz)
            flag = f"  ← {n_missing} uuids unmatched!" if n_missing else ""
            logger.info(f"{p.name}: wrote cluster_xyz for {n} neurons ({n_missing} missing){flag}")
    logger.info("Done.")


if __name__ == "__main__":
    main()
