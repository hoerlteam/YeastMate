from typing import Dict, List, Optional

import torch

from detectron2.modeling import GeneralizedRCNN, META_ARCH_REGISTRY
from detectron2.structures import Instances


@META_ARCH_REGISTRY.register()
class MultiMaskMRCNN(GeneralizedRCNN):
    """
    GeneralizedRCNN for YeastMate's multi-channel masks.

    Unlike the default, inference does not paste the masks into full image-sized arrays (that would be
    (N, C, H, W) per image, several GB for typical images). Instead, `pred_masks` holds the raw mask
    probabilities of shape (N, 1, C, M, M), relative to each box; postproc_multimask pastes them only
    in the region around each box.
    """

    def inference(
        self,
        batched_inputs: List[Dict[str, torch.Tensor]],
        detected_instances: Optional[List[Instances]] = None,
        do_postprocess: bool = True,
    ):
        results = super().inference(batched_inputs, detected_instances, do_postprocess=False)
        if not do_postprocess:
            return results
        return [
            {"instances": self._rescale_boxes(r, x.get("height", r.image_size[0]), x.get("width", r.image_size[1]))}
            for r, x in zip(results, batched_inputs)
        ]

    @staticmethod
    def _rescale_boxes(results: Instances, height: int, width: int) -> Instances:
        """
        Rescale boxes to the requested output size (as detectron2's detector_postprocess, minus the mask pasting).
        Masks are relative to their boxes and stay valid. YeastMate itself never resizes, so this is a no-op there.
        """
        if (height, width) == tuple(results.image_size):
            return results
        scale_x, scale_y = width / results.image_size[1], height / results.image_size[0]
        results = Instances((height, width), **results.get_fields())
        results.pred_boxes.scale(scale_x, scale_y)
        results.pred_boxes.clip(results.image_size)
        return results[results.pred_boxes.nonempty()]
