"""
Training with detectron2, which is only needed here (inference uses the torchvision model in
yeastmatedetector.model). Install it with: pip install --no-build-isolation -r requirements-train.txt

Importing this package registers YeastMate's model parts with detectron2 (see modeling.py).
"""
from . import modeling  # noqa: F401
from .utils import get_cfg  # noqa: F401
