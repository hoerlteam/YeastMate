import numpy as np
import torch

from .config import load_config
from .model import build_model, load_weights
from .postprocessing import postprocess_detections, unscale_results
from .preprocessing import rescale_and_normalize


def _resolve_device(device):
    """torch.device for a device name, falling back to CPU if that device is not available here."""
    device = torch.device(device)
    if device.type == 'cuda' and not (torch.cuda.is_available() and torch.cuda.device_count() > (device.index or 0)):
        return torch.device('cpu')
    if device.type == 'mps' and not (getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available()):
        return torch.device('cpu')
    return device


class YeastMatePredictor():
    """
    YeastMate detection (network + postprocessing) with the torchvision model, no detectron2 needed.

    Args:
        cfg: path to a YeastMate config file (e.g. yeastmatedetector/configs/yeastmate.yaml)
        weights: path or URL of the model weights (a detectron2 checkpoint); default: MODEL.WEIGHTS of the config
        device: torch device to run on; default: MODEL.DEVICE of the config. Falls back to CPU if not available.
    """

    def __init__(self, cfg, weights=None, device=None):
        self.cfg = load_config(cfg)

        if weights is None:
            weights = self.cfg.MODEL.WEIGHTS
        if device is None:
            device = self.cfg.get_path('MODEL.DEVICE', 'cpu')

        self.model = build_model(self.cfg)
        load_weights(self.model, weights)
        self.model.to(_resolve_device(device))
        self.model.eval()

    @property
    def device(self):
        return next(self.model.parameters()).device

    rescale_and_normalize = staticmethod(rescale_and_normalize)
    postprocess_instances = staticmethod(postprocess_detections)
    unscale_results = staticmethod(unscale_results)

    def predict(self, image, score_thresholds={0:0.9, 1:0.75, 2:0.75}):
        """
        Network + postprocessing (settings from the config) on an image that is already normalized
        and rescaled (see rescale_and_normalize). Returns the detections and the label mask.
        """
        x = torch.as_tensor(np.asarray(image, dtype=np.float32), device=self.device).expand(3, -1, -1)

        with torch.no_grad():
            result = self.model([x])[0]

        return self.postprocess_instances(result, self.cfg.POSTPROCESSING.POSSIBLE_COMPS, \
            optional_object_score_threshold=self.cfg.POSTPROCESSING.OPTIONAL_OBJECT_SCORE_THRESHOLD, \
                parent_override_threshold=self.cfg.POSTPROCESSING.PARENT_OVERRIDE_THRESHOLD, \
                    score_thresholds=score_thresholds)

    def inference(self, image, score_thresholds = {0:0.9, 1:0.75, 2:0.75}, pixel_size=110, reference_pixel_size=110, lower_quantile=1.5, upper_quantile=98.5):

        original_shape = image.shape
        image = self.rescale_and_normalize(image, pixel_size, reference_pixel_size, lower_quantile, upper_quantile)

        things, mask = self.predict(image, score_thresholds=score_thresholds)

        things, mask = self.unscale_results(things, mask, original_shape)

        return things, mask
