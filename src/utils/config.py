"""Load YAML configs. A config can start from another one with `base: path.yaml`
and only list what it changes (nested sections are merged, not replaced)."""
import copy
from pathlib import Path

import yaml


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively copy `override` on top of `base`."""
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path) -> dict:
    """Read a YAML config, following `base:` links."""
    cfg = yaml.safe_load(open(path)) or {}
    if "base" in cfg:
        base = load_config(Path(cfg.pop("base")))
        cfg = deep_merge(base, cfg)
    return cfg
