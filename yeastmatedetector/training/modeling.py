"""
YeastMate's model parts for detectron2, registered by name so the configs can refer to them
(META_ARCHITECTURE: MultiMaskMRCNN, ROI_MASK_HEAD.NAME: MultiMaskRCNNConvUpsampleHead).

The mask head predicts, for every detected object, one of NUM_MASK_CLASSES mutually exclusive labels per
pixel (0 background, 1 object, 2/3 mating cells, 4/5 budding mother/bud): softmax and cross-entropy over
all channels, instead of detectron2's one binary mask per object class.
"""
from typing import Dict, List, Optional

import torch
from torch.nn import functional as F

from detectron2.layers import cat
from detectron2.modeling import META_ARCH_REGISTRY, ROI_MASK_HEAD_REGISTRY, GeneralizedRCNN
from detectron2.modeling.roi_heads.mask_head import MaskRCNNConvUpsampleHead
from detectron2.structures import Instances
from detectron2.utils.events import get_event_storage


def multimask_loss(pred_mask_logits: torch.Tensor, instances: List[Instances]):
    """
    Cross-entropy between the (B, NUM_MASK_CLASSES, M, M) mask logits and the label masks of the matched
    ground truth objects, cropped to the proposal boxes (gt_masks: BitMasksMulticlass).
    Also logs the pixel accuracy of the predicted labels as mask_rcnn/accuracy.
    """
    mask_side_len = pred_mask_logits.size(2)
    assert pred_mask_logits.size(2) == pred_mask_logits.size(3), "Mask prediction must be square!"

    gt_masks = [
        i.gt_masks.crop_and_resize(i.proposal_boxes.tensor, mask_side_len).to(device=pred_mask_logits.device)
        for i in instances if len(i) > 0
    ]
    if len(gt_masks) == 0:
        return pred_mask_logits.sum() * 0

    # TODO: crop_and_resize interpolates the label values bilinearly and this truncates them, so targets
    # contain wrong labels at label borders (e.g. 2/3 between 1 and 4); see BitMasksMulticlass.crop_and_resize
    gt_masks = cat(gt_masks, dim=0).to(dtype=torch.int64)

    accuracy = (pred_mask_logits.argmax(dim=1) == gt_masks).float().mean().item()
    get_event_storage().put_scalar("mask_rcnn/accuracy", accuracy)

    return F.cross_entropy(pred_mask_logits, gt_masks)


def multimask_inference(pred_mask_logits: torch.Tensor, pred_instances: List[Instances]):
    """Stores the label probabilities of each detection as pred_masks, shape (N, 1, NUM_MASK_CLASSES, M, M)."""
    mask_probs = pred_mask_logits.softmax(dim=1)[:, None]
    # .shape[0], not len(): stays dynamic when traced for ONNX export
    num_boxes_per_image = [i.pred_classes.shape[0] for i in pred_instances]
    for prob, instances in zip(mask_probs.split(num_boxes_per_image, dim=0), pred_instances):
        instances.pred_masks = prob


@ROI_MASK_HEAD_REGISTRY.register()
class MultiMaskRCNNConvUpsampleHead(MaskRCNNConvUpsampleHead):
    """detectron2's mask head (same layers and weights), predicting NUM_MASK_CLASSES labels per pixel."""

    @classmethod
    def from_config(cls, cfg, input_shape):
        ret = super().from_config(cfg, input_shape)
        assert not cfg.MODEL.ROI_MASK_HEAD.CLS_AGNOSTIC_MASK, "YeastMate's mask head is not class-agnostic"
        ret["num_classes"] = cfg.MODEL.ROI_HEADS.NUM_MASK_CLASSES
        return ret

    def forward(self, x, instances: List[Instances]):
        x = self.layers(x)
        if self.training:
            return {"loss_mask": multimask_loss(x, instances) * self.loss_weight}
        multimask_inference(x, instances)
        return instances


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
