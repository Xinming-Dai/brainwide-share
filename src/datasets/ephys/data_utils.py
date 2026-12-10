"""Ephys-atlas + MERFISH feature extraction helpers.

Two pieces, kept deliberately decoupled (see notes below):

* ``load_merfish_celltypes`` — loads the Allen/MERFISH per-voxel cell-type volume
  at a given annotation ``LEVEL`` (e.g. ``subclass``).
* ``LoadInsertionData`` — downloads the project-wide ephys-atlas feature tables
  and returns, per probe, the table features plus actual/planned channel xyz,
  with the known-misaligned probes filtered out.

NOTE on dependencies: ``download_tables``, ``read_features_from_disk``,
``FEATURE_LIST`` and ``fixtures.misaligned_pids`` come from the IBL **ephys-atlas**
package (https://github.com/int-brain-lab/ephys-atlas, importable as
``ephys_atlas``).  That package is NOT currently listed in ``pyproject.toml`` —
install it into the ``brainwide`` env before running.  The exact submodule paths
below are best-effort for a recent ephys_atlas layout; if your installed version
differs, adjust these three imports only (the logic does not change).
"""

import os
from pathlib import Path

import numpy as np
from one.api import ONE
from iblatlas.atlas import AllenAtlas
from iblatlas.genomics import merfish

# --- ephys-atlas package (see module docstring) --------------------------------
from ephys_atlas.data import download_tables, read_features_from_disk
from ephys_atlas.features import FEATURE_LIST
from ephys_atlas import fixtures as ephysatlas_fixtures


# Annotation granularity of the MERFISH cell-type volume.
LEVEL = "subclass"


def _connect_one(base_url: str = "https://alyx.internationalbrainlab.org") -> ONE:
    """Open an ONE connection for the private MERFISH/ephys datasets.

    Credentials are NEVER hard-coded.  If ``ONE_USERNAME`` / ``ONE_PASSWORD`` are
    set in the environment they are used for explicit auth (e.g. on a fresh node);
    otherwise ONE falls back to the cached ``~/.one`` params — the same mechanism
    the neural pipeline relies on.  To cache credentials once, interactively run:
        python -c "from one.api import ONE; ONE(base_url='%s', username='<user>')"
    """ % base_url
    username = os.environ.get("ONE_USERNAME")
    password = os.environ.get("ONE_PASSWORD")
    if username and password:
        return ONE(base_url=base_url, username=username, password=password)
    return ONE(base_url=base_url)


def load_merfish_celltypes(level: str = LEVEL) -> np.ndarray:
    """Load the per-voxel MERFISH cell-type volume at ``level``.

    Wrapped in a function (rather than run at import time) so importing this
    module does not trigger the MERFISH download / disk read.  ``merfish.load()``
    fetches the cached atlas; the volume itself is read from the Allen atlas
    cache dir as ``merfish_<level>.npy``.
    """
    merfish.load()
    path = AllenAtlas._get_cache_dir().joinpath("merfish")
    return np.load(path.joinpath(f"merfish_{level}.npy"))


def LoadInsertionData(
    project: str = "ea_active",
    agg: str = "agg_full",
    VINTAGE: str = "",
    path_data: Path = Path("."),
):
    """
    Loads table-based ephys features and concatenates per-channel averaged waveform latents
    assigned by nearest channel in xyz for each probe.

    Returns:
      unique_pids, context [N,C,(cell_pc+gene_pc)], allen_ix [N,C],
      ephys_concat [N,C,F+L], probe_positions [N,C,3], probe_planned_positions [N,C,3], filter_indices
    """

    print("Loading ephys features")
    one = _connect_one()
    # path_data = Path('../ephys-atlas-decoding/features')
    path_data = download_tables(path_data, label=VINTAGE, project=project, one=one, agg_level=agg)
    df_features = read_features_from_disk(path_data, strict=False)

    # Pre-allocate containers
    probe_positions = []
    probe_planned_positions = []
    ephys_per_probe = []

    # Iterate probes
    for pid, df_pid in df_features.groupby(level="pid"):
        C = df_pid["x"].shape[0]
        # --- Prepare channel xyz (actual + planned), preserving your up->down reversal ---
        xyz = np.zeros((C, 3), dtype=np.float32)
        xyz_planned = np.zeros((C, 3), dtype=np.float32)

        channel_indices = df_pid.index.get_level_values("channel").to_numpy()
        xyz_values = df_pid[["x", "y", "z"]].values
        xyz_planned_values = df_pid[["x_target", "y_target", "z_target"]].values

        # Reverse order to be up -> down (same as your existing code)
        xyz[channel_indices] = xyz_values[::-1, :].copy()
        xyz_planned[channel_indices] = xyz_planned_values[::-1, :].copy()

        probe_positions.append(xyz)
        probe_planned_positions.append(xyz_planned)

        # --- Table features per probe ---
        ephys_probe = np.zeros((C, len(FEATURE_LIST)), dtype=np.float32)
        channel_idx = df_pid.index.get_level_values("channel").to_numpy()
        values = np.stack([df_pid[feat].values for feat in FEATURE_LIST], axis=-1)
        ephys_probe[channel_idx] = values

        # Keep your final reversal (up->down)
        ephys_per_probe.append(ephys_probe[::-1, :].copy())

    # Stack all probes
    ephys = np.stack(ephys_per_probe)  # [N, C, F(+L)]
    ephys[np.where(np.isinf(ephys))] = 0.0
    probe_positions = np.stack(probe_positions)          # [N, C, 3]
    probe_planned_positions = np.stack(probe_planned_positions)

    # PIDs in the df order
    unique_pids = df_features.index.get_level_values("pid").unique()

    # Filter bad/misaligned
    MISALIGNED_PIDS = ephysatlas_fixtures.misaligned_pids
    block_set = set(MISALIGNED_PIDS)

    filter_indices = [i for i, item in enumerate(unique_pids) if item not in block_set]

    filter_pids = unique_pids[filter_indices]
    filter_ephys = ephys[filter_indices]
    filter_probe_positions = probe_positions[filter_indices]
    filter_probe_planned_positions = probe_planned_positions[filter_indices]

    return filter_pids, filter_ephys, filter_probe_positions, filter_probe_planned_positions
