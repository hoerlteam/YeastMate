"""
Read YeastMate's YAML configs without detectron2.

Follows `_BASE_` like detectron2's CfgNode.merge_from_file: the base file (path relative to the including
file) is loaded first, then overridden by the values in the including file.

Values are returned as parsed by YAML. detectron2 additionally evaluates Python literals in strings,
e.g. `TRAIN: ("yeastmate",)` becomes a tuple there but stays a string here; none of the keys used for
inference are written that way.
"""
import os

import yaml


class Config(dict):
    """dict that also allows attribute access to its keys (cfg.MODEL.WEIGHTS), like detectron2's CfgNode."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def get_path(self, dotted_key, default=None):
        """Nested lookup with a default: cfg.get_path('MODEL.RPN.NMS_THRESH', 0.7)."""
        value = self
        for key in dotted_key.split('.'):
            if not isinstance(value, dict) or key not in value:
                return default
            value = value[key]
        return value


def _to_config(value):
    if isinstance(value, dict):
        return Config({k: _to_config(v) for k, v in value.items()})
    return value


def _merge(base, override):
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def _load(path):
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop('_BASE_', None)
    if base is None:
        return cfg
    base = os.path.expanduser(base)
    if not os.path.isabs(base):
        base = os.path.join(os.path.dirname(path), base)
    return _merge(_load(base), cfg)


def load_config(path):
    """Load a YeastMate config file (following _BASE_) as a Config."""
    return _to_config(_load(path))
