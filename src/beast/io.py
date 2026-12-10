from pathlib import Path

import yaml
from typeguard import typechecked


@typechecked
def load_config(path: str | Path) -> dict:
    """Load yaml configuration file to a nested dictionary structure.

    Parameters
    ----------
    path: absolute path to config yaml file

    Returns
    -------
    nested configuration dictionary

    """

    path = Path(path)
    assert path.is_file(), f'{path} does not exist'

    with open(path, 'r') as file:
        config = yaml.safe_load(file)

    return config


@typechecked
def apply_config_overrides(config: dict, overrides: dict | list) -> dict:
    """Apply configuration overrides to a nested dictionary structure.

    Parameters
    ----------
    config: base configuration dictionary to modify
    overrides:
        dictionary with dot-notation keys and values to override
        list with KEY=VALUE entries, keys use dot-notation

    Returns
    -------
    The modified configuration dictionary

    """

    if isinstance(overrides, list):
        # CLI overrides arrive as "key=value" strings, but configs expect typed
        # values (e.g. num_latents:int, lr:float). Coerce each value through the
        # YAML scalar parser so "10"->10, "0.5"->0.5, "true"->True, "null"->None,
        # while bare strings (paths, backbone names) pass through unchanged.
        # partition('=') keeps values that themselves contain '='.
        parsed = {}
        for item in overrides:
            key, _, raw = item.partition('=')
            try:
                parsed[key] = yaml.safe_load(raw)
            except yaml.YAMLError:
                parsed[key] = raw
        overrides = parsed

    for field, value in overrides.items():
        keys = field.split('.')
        current = config

        # Navigate to the parent of the target key
        for key in keys[:-1]:
            if key not in current:
                current[key] = {}
            current = current[key]

        # Set the final value
        current[keys[-1]] = value

    return config
