"""
YeastMate's Multi-Mask R-CNN for inference, built from torchvision parts (no detectron2 needed).

Gives the same results as the detectron2 model YeastMate is trained with (yeastmatedetector.training) and
loads its checkpoints directly. torchvision's Mask R-CNN differs from detectron2's in a few places, which
are patched here:
- ResNet: stride on the first 1x1 conv of a stage, not the 3x3 (detectron2 RESNETS.STRIDE_IN_1X1, MSRA style)
- the input image is not resized (YeastMate rescales by pixel size itself)
- anchors: not rounded to integers, and fixed strides per FPN level
- RoIAlign with aligned=True and sampling_ratio=0 (detectron2 POOLER_TYPE ROIAlignV2)
- mask head: mutually exclusive labels per box (softmax over all mask classes) instead of one binary mask
  for the predicted class
- background class first in torchvision, last in detectron2 (see convert_detectron2_weights)

Some parts are written so that the model can be exported with torch.export / ONNX (see onnx_model.py):
no Python computations on image sizes or on the number of detections.

    model = build_model(load_config('yeastmatedetector/configs/yeastmate.yaml'))
    load_weights(model, 'models/yeastmate_weights.pth')
    result = model([image_tensor])[0]   # (3, H, W) float32, normalized to [0, 1]
"""
import math
import os
import re
from urllib.parse import urlparse

import torch
import torch.nn.functional as F
from torchvision.models import resnet50
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
from torchvision.models.detection.faster_rcnn import FastRCNNConvFCHead, FastRCNNPredictor
from torchvision.models.detection.generalized_rcnn import GeneralizedRCNN
from torchvision.models.detection.mask_rcnn import MaskRCNNHeads, MaskRCNNPredictor
from torchvision.models.detection.roi_heads import RoIHeads
from torchvision.models.detection import _utils as det_utils
from torchvision.models.detection.rpn import RegionProposalNetwork, RPNHead
from torchvision.models.detection.transform import GeneralizedRCNNTransform
from torchvision.ops import FrozenBatchNorm2d, MultiScaleRoIAlign, roi_align
from torchvision.ops.poolers import _convert_to_roi_format, _filter_input, initLevelMapper


# ---------------------------------------------------------------- patched torchvision components

class NoResizeTransform(GeneralizedRCNNTransform):
    """Only normalize and pad to a multiple of 32, like YeastMate's detectron2 model.
    torchvision would resize to min_size and paste the masks into the full image afterwards."""

    def resize(self, image, target=None):
        return image, target

    def batch_images(self, images, size_divisible=32):
        if len(images) > 1:
            return super().batch_images(images, size_divisible)
        # same zero padding as torchvision for a single image, but without computing the size in Python
        image = images[0]
        pad_h, pad_w = (-image.shape[-2]) % size_divisible, (-image.shape[-1]) % size_divisible
        return F.pad(image, (0, pad_w, 0, pad_h))[None]

    def postprocess(self, result, image_shapes, original_image_sizes):
        return result  # nothing to undo; keep the 28x28 multi-label masks (pasted in postprocessing)


class Detectron2AnchorGenerator(AnchorGenerator):
    """Anchors as detectron2's DefaultAnchorGenerator:
    - cell anchors are not rounded (torchvision rounds e.g. 11.31 -> 11 for size 16, aspect ratio 0.5)
    - fixed stride per FPN level; torchvision infers padded_size // feature_size, which is wrong for
      p6 whenever the padded image is not a multiple of 64 (1632 // 26 = 62 instead of 64)
    """

    def __init__(self, sizes, aspect_ratios, strides):
        super().__init__(sizes, aspect_ratios)
        self.strides = strides

    def generate_anchors(self, scales, aspect_ratios, dtype=torch.float32, device=torch.device("cpu")):
        scales = torch.as_tensor(scales, dtype=dtype, device=device)
        aspect_ratios = torch.as_tensor(aspect_ratios, dtype=dtype, device=device)
        h_ratios = torch.sqrt(aspect_ratios)
        w_ratios = 1 / h_ratios
        ws = (w_ratios[:, None] * scales[None, :]).view(-1)
        hs = (h_ratios[:, None] * scales[None, :]).view(-1)
        return torch.stack([-ws, -hs, ws, hs], dim=1) / 2

    def forward(self, image_list, feature_maps):
        grid_sizes = [f.shape[-2:] for f in feature_maps]
        device = feature_maps[0].device
        strides = [[torch.tensor(s, device=device), torch.tensor(s, device=device)] for s in self.strides]
        self.set_cell_anchors(feature_maps[0].dtype, device)
        anchors = torch.cat(self.grid_anchors(grid_sizes, strides))
        return [anchors for _ in image_list.image_sizes]


class MultiScaleRoIAlignV2(MultiScaleRoIAlign):
    """
    detectron2 POOLER_TYPE 'ROIAlignV2': roi_align(aligned=True), which torchvision does not expose.

    Differences to torchvision's MultiScaleRoIAlign that allow export (same results):
    - the scales of the feature maps are given by their strides, instead of being inferred from the
      feature map and image sizes on the first call
    - when exporting, every RoI is pooled from every level and the right level selected with torch.where,
      instead of writing the RoIs of each level into the rows selected for it (data-dependent sizes, which
      torch.export cannot handle). This is ~30-50% slower for the whole model, so only used for export.
    """

    def __init__(self, featmap_names, output_size, sampling_ratio, strides=(4, 8, 16, 32)):
        super().__init__(featmap_names, output_size, sampling_ratio)
        self.scales = [1.0 / s for s in strides]
        self.map_levels = initLevelMapper(int(math.log2(strides[0])), int(math.log2(strides[-1])),
                                          canonical_scale=self.canonical_scale, canonical_level=self.canonical_level)

    def forward(self, x, boxes, image_shapes):
        x_filtered = _filter_input(x, self.featmap_names)
        rois = _convert_to_roi_format(boxes)
        levels = self.map_levels(boxes)

        if torch.compiler.is_exporting():
            result = None
            for level, (feat, scale) in enumerate(zip(x_filtered, self.scales)):
                pooled = roi_align(feat, rois, self.output_size, spatial_scale=scale,
                                   sampling_ratio=self.sampling_ratio, aligned=True)
                result = pooled if result is None else torch.where((levels == level)[:, None, None, None], pooled, result)
            return result

        result = x_filtered[0].new_zeros((len(rois), x_filtered[0].shape[1], *self.output_size))
        for level, (feat, scale) in enumerate(zip(x_filtered, self.scales)):
            idx = torch.where(levels == level)[0]
            result[idx] = roi_align(feat, rois[idx], self.output_size, spatial_scale=scale,
                                    sampling_ratio=self.sampling_ratio, aligned=True).to(result.dtype)
        return result


class SlicingRegionProposalNetwork(RegionProposalNetwork):
    """torchvision's RPN, but taking the anchors of each FPN level by slicing instead of split(), which
    torch.export cannot handle with dynamic image sizes (same results)."""

    def _get_top_n_idx(self, objectness, num_anchors_per_level):
        r = []
        offset = 0
        for num_anchors in num_anchors_per_level:
            ob = objectness[:, offset:offset + num_anchors]
            pre_nms_top_n = det_utils._topk_min(ob, self.pre_nms_top_n(), 1)
            _, top_n_idx = ob.topk(pre_nms_top_n, dim=1)
            r.append(top_n_idx + offset)
            offset += num_anchors
        return torch.cat(r, dim=1)


class MultiMaskRoIHeads(RoIHeads):
    """Inference only: softmax over all mask labels (0 background, 1 object, 2-5 sub-cells) of every
    detection, instead of a sigmoid mask for the predicted class."""

    def forward(self, features, proposals, image_shapes, targets=None):
        if self.training:
            raise NotImplementedError("training uses detectron2, see yeastmatedetector.training")
        box_features = self.box_head(self.box_roi_pool(features, proposals, image_shapes))
        class_logits, box_regression = self.box_predictor(box_features)
        boxes, scores, labels = self.postprocess_detections(class_logits, box_regression, proposals, image_shapes)

        mask_logits = self.mask_predictor(self.mask_head(self.mask_roi_pool(features, boxes, image_shapes)))
        mask_probs = mask_logits.softmax(dim=1)
        # split per image (not for a single image: the number of detections is not known when exporting)
        mask_probs = [mask_probs] if len(boxes) == 1 else mask_probs.split([len(b) for b in boxes])

        result = [{"boxes": b, "scores": s, "labels": l, "masks": m, "image_size": tuple(size)}
                  for b, s, l, m, size in zip(boxes, scores, labels, mask_probs, image_shapes)]
        return result, {}


# ---------------------------------------------------------------- model from config

# detectron2's defaults for the config keys used here (YeastMate's configs only set some of them)
D2_DEFAULTS = {
    "MODEL.PIXEL_MEAN": [103.53, 116.28, 123.675],
    "MODEL.PIXEL_STD": [1.0, 1.0, 1.0],
    "MODEL.ANCHOR_GENERATOR.SIZES": [[32, 64, 128, 256, 512]],
    "MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS": [[0.5, 1.0, 2.0]],
    "MODEL.RPN.NMS_THRESH": 0.7,
    "MODEL.RPN.PRE_NMS_TOPK_TEST": 6000,
    "MODEL.RPN.POST_NMS_TOPK_TEST": 1000,
    "MODEL.ROI_HEADS.NUM_CLASSES": 80,
    "MODEL.ROI_HEADS.SCORE_THRESH_TEST": 0.05,
    "MODEL.ROI_HEADS.NMS_THRESH_TEST": 0.5,
    "MODEL.ROI_BOX_HEAD.NUM_FC": 0,
    "MODEL.ROI_BOX_HEAD.FC_DIM": 1024,
    "MODEL.ROI_BOX_HEAD.POOLER_RESOLUTION": 14,
    "MODEL.ROI_BOX_HEAD.BBOX_REG_WEIGHTS": [10.0, 10.0, 5.0, 5.0],
    "MODEL.ROI_MASK_HEAD.NUM_CONV": 0,
    "MODEL.ROI_MASK_HEAD.CONV_DIM": 256,
    "MODEL.ROI_MASK_HEAD.POOLER_RESOLUTION": 14,
    "TEST.DETECTIONS_PER_IMAGE": 100,
}

# settings this model implements (value detectron2 uses when the key is not in the config)
SUPPORTED = {
    "MODEL.META_ARCHITECTURE": ("MultiMaskMRCNN", "GeneralizedRCNN"),
    "MODEL.BACKBONE.NAME": ("build_resnet_fpn_backbone", "build_resnet_backbone"),
    "MODEL.RESNETS.DEPTH": (50, 50),
    "MODEL.RESNETS.STRIDE_IN_1X1": (True, True),
    "MODEL.RESNETS.NUM_GROUPS": (1, 1),
    "MODEL.RESNETS.NORM": ("FrozenBN", "FrozenBN"),
    "MODEL.RESNETS.RES5_DILATION": (1, 1),
    "MODEL.RESNETS.OUT_FEATURES": (["res2", "res3", "res4", "res5"], ["res4"]),
    "MODEL.FPN.OUT_CHANNELS": (256, 256),
    "MODEL.FPN.NORM": ("", ""),
    "MODEL.ANCHOR_GENERATOR.OFFSET": (0.0, 0.0),
    "MODEL.RPN.IN_FEATURES": (["p2", "p3", "p4", "p5", "p6"], ["res4"]),
    "MODEL.RPN.BBOX_REG_WEIGHTS": ([1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]),
    "MODEL.ROI_HEADS.NAME": ("StandardROIHeads", "Res5ROIHeads"),
    "MODEL.ROI_HEADS.IN_FEATURES": (["p2", "p3", "p4", "p5"], ["res4"]),
    "MODEL.ROI_BOX_HEAD.NAME": ("FastRCNNConvFCHead", ""),
    "MODEL.ROI_BOX_HEAD.NUM_CONV": (0, 0),
    "MODEL.ROI_BOX_HEAD.POOLER_TYPE": ("ROIAlignV2", "ROIAlignV2"),
    "MODEL.ROI_BOX_HEAD.POOLER_SAMPLING_RATIO": (0, 0),
    "MODEL.ROI_BOX_HEAD.CLS_AGNOSTIC_BBOX_REG": (False, False),
    "MODEL.ROI_MASK_HEAD.NAME": ("MultiMaskRCNNConvUpsampleHead", "MaskRCNNConvUpsampleHead"),
    "MODEL.ROI_MASK_HEAD.POOLER_TYPE": ("ROIAlignV2", "ROIAlignV2"),
    "MODEL.ROI_MASK_HEAD.POOLER_SAMPLING_RATIO": (0, 0),
    "MODEL.ROI_MASK_HEAD.CLS_AGNOSTIC_MASK": (False, False),
}


def _check_supported(cfg):
    for key, (supported, d2_default) in SUPPORTED.items():
        value = cfg.get_path(key, d2_default)
        if isinstance(supported, list):
            value = list(value)
        if value != supported:
            raise NotImplementedError(f"{key}: {value!r} is not supported by the torchvision model "
                                      f"(only {supported!r}); use detectron2 (yeastmatedetector.training)")


def build_model(cfg):
    """Multi-Mask R-CNN (ResNet-50 FPN) for a YeastMate config (yeastmatedetector.config.Config), in eval mode."""
    _check_supported(cfg)

    def get(key):
        return cfg.get_path(key, D2_DEFAULTS[key])

    num_classes = get("MODEL.ROI_HEADS.NUM_CLASSES")
    num_mask_classes = cfg.get_path("MODEL.ROI_HEADS.NUM_MASK_CLASSES")

    # backbone: ResNet-50 + FPN (p2-p5, p6 by max pooling), frozen BatchNorm
    body = resnet50(weights=None, norm_layer=FrozenBatchNorm2d)
    for layer in (body.layer2, body.layer3, body.layer4):  # STRIDE_IN_1X1
        layer[0].conv1.stride, layer[0].conv2.stride = (2, 2), (1, 1)
    backbone = _resnet_fpn_extractor(body, trainable_layers=5)

    sizes = [tuple(s) for s in get("MODEL.ANCHOR_GENERATOR.SIZES")]
    ratios = [tuple(r) for r in get("MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS")]
    if len(sizes) == 1:  # detectron2 broadcasts a single entry to all levels
        sizes = sizes * 5
    if len(ratios) == 1:
        ratios = ratios * len(sizes)
    anchor_gen = Detectron2AnchorGenerator(sizes, ratios, strides=(4, 8, 16, 32, 64))  # p2-p6
    rpn = SlicingRegionProposalNetwork(
        anchor_gen, RPNHead(256, len(ratios[0]) * len(sizes[0]), conv_depth=1),
        # training settings, unused here
        fg_iou_thresh=0.7, bg_iou_thresh=0.3, batch_size_per_image=256, positive_fraction=0.5,
        pre_nms_top_n=dict(training=0, testing=get("MODEL.RPN.PRE_NMS_TOPK_TEST")),
        post_nms_top_n=dict(training=0, testing=get("MODEL.RPN.POST_NMS_TOPK_TEST")),
        nms_thresh=get("MODEL.RPN.NMS_THRESH"),
    )

    features = ["0", "1", "2", "3"]  # p2-p5
    box_res = get("MODEL.ROI_BOX_HEAD.POOLER_RESOLUTION")
    fc_dim = get("MODEL.ROI_BOX_HEAD.FC_DIM")
    mask_dim = get("MODEL.ROI_MASK_HEAD.CONV_DIM")
    roi_heads = MultiMaskRoIHeads(
        box_roi_pool=MultiScaleRoIAlignV2(features, output_size=box_res, sampling_ratio=0),
        box_head=FastRCNNConvFCHead((256, box_res, box_res), [], [fc_dim] * get("MODEL.ROI_BOX_HEAD.NUM_FC")),
        box_predictor=FastRCNNPredictor(fc_dim, num_classes + 1),
        # training settings, unused here
        fg_iou_thresh=0.5, bg_iou_thresh=0.5, batch_size_per_image=512, positive_fraction=0.25,
        bbox_reg_weights=tuple(get("MODEL.ROI_BOX_HEAD.BBOX_REG_WEIGHTS")),
        score_thresh=get("MODEL.ROI_HEADS.SCORE_THRESH_TEST"),
        nms_thresh=get("MODEL.ROI_HEADS.NMS_THRESH_TEST"),
        detections_per_img=get("TEST.DETECTIONS_PER_IMAGE"),
        mask_roi_pool=MultiScaleRoIAlignV2(features, output_size=get("MODEL.ROI_MASK_HEAD.POOLER_RESOLUTION"),
                                           sampling_ratio=0),
        mask_head=MaskRCNNHeads(256, [mask_dim] * get("MODEL.ROI_MASK_HEAD.NUM_CONV"), dilation=1),
        mask_predictor=MaskRCNNPredictor(mask_dim, mask_dim, num_mask_classes),
    )

    transform = NoResizeTransform(min_size=0, max_size=0,  # unused, no resizing
                                  image_mean=list(get("MODEL.PIXEL_MEAN")), image_std=list(get("MODEL.PIXEL_STD")))
    return GeneralizedRCNN(backbone, rpn, roi_heads, transform).eval()


# ---------------------------------------------------------------- weights

def convert_detectron2_weights(d2_state):
    """detectron2 model state dict (checkpoint['model']) -> state dict for build_model()."""
    out = {}
    for k, v in d2_state.items():
        if k in ("pixel_mean", "pixel_std"):
            continue
        n = k
        n = re.sub(r"^backbone\.bottom_up\.stem\.conv1\.norm\.", "backbone.body.bn1.", n)
        n = re.sub(r"^backbone\.bottom_up\.stem\.conv1\.", "backbone.body.conv1.", n)
        n = re.sub(r"^backbone\.bottom_up\.res(\d)\.(\d+)\.shortcut\.norm\.",
                   lambda m: f"backbone.body.layer{int(m[1]) - 1}.{m[2]}.downsample.1.", n)
        n = re.sub(r"^backbone\.bottom_up\.res(\d)\.(\d+)\.shortcut\.",
                   lambda m: f"backbone.body.layer{int(m[1]) - 1}.{m[2]}.downsample.0.", n)
        n = re.sub(r"^backbone\.bottom_up\.res(\d)\.(\d+)\.conv(\d)\.norm\.",
                   lambda m: f"backbone.body.layer{int(m[1]) - 1}.{m[2]}.bn{m[3]}.", n)
        n = re.sub(r"^backbone\.bottom_up\.res(\d)\.(\d+)\.conv(\d)\.",
                   lambda m: f"backbone.body.layer{int(m[1]) - 1}.{m[2]}.conv{m[3]}.", n)
        n = re.sub(r"^backbone\.fpn_lateral(\d)\.", lambda m: f"backbone.fpn.inner_blocks.{int(m[1]) - 2}.0.", n)
        n = re.sub(r"^backbone\.fpn_output(\d)\.", lambda m: f"backbone.fpn.layer_blocks.{int(m[1]) - 2}.0.", n)
        n = n.replace("proposal_generator.rpn_head.conv.", "rpn.head.conv.0.0.")
        n = n.replace("proposal_generator.rpn_head.objectness_logits.", "rpn.head.cls_logits.")
        n = n.replace("proposal_generator.rpn_head.anchor_deltas.", "rpn.head.bbox_pred.")
        n = re.sub(r"^roi_heads\.box_head\.fc(\d)\.", lambda m: f"roi_heads.box_head.{2 * int(m[1]) - 1}.", n)
        n = re.sub(r"^roi_heads\.mask_head\.mask_fcn(\d)\.", lambda m: f"roi_heads.mask_head.{int(m[1]) - 1}.0.", n)
        n = n.replace("roi_heads.mask_head.deconv.", "roi_heads.mask_predictor.conv5_mask.")
        n = n.replace("roi_heads.mask_head.predictor.", "roi_heads.mask_predictor.mask_fcn_logits.")
        out[n] = v

    # box classifier: detectron2 puts background last (index K), torchvision first (index 0)
    for p in ("weight", "bias"):
        out[f"roi_heads.box_predictor.cls_score.{p}"] = out[f"roi_heads.box_predictor.cls_score.{p}"].roll(1, dims=0)
    # box regression: detectron2 has K class-specific deltas, torchvision K+1 (incl. unused background)
    out["roi_heads.box_predictor.bbox_pred.weight"] = F.pad(out["roi_heads.box_predictor.bbox_pred.weight"], (0, 0, 4, 0))
    out["roi_heads.box_predictor.bbox_pred.bias"] = F.pad(out["roi_heads.box_predictor.bbox_pred.bias"], (4, 0))
    return out


def download_weights(url):
    """Download weights once into torch's cache folder (~/.cache/torch/hub/checkpoints/yeastmate) and return the path."""
    parsed = urlparse(url)
    name = (parsed.netloc + parsed.path).strip("/").replace("/", "_")
    path = os.path.join(torch.hub.get_dir(), "checkpoints", "yeastmate", name)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"Downloading YeastMate weights from {url} to {path}")
        torch.hub.download_url_to_file(url, path)
    return path


def load_weights(model, weights):
    """Load a detectron2 YeastMate checkpoint (file path or http(s) URL) into a model from build_model()."""
    if urlparse(weights).scheme in ("http", "https"):
        weights = download_weights(weights)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    state = state.get("model", state)  # detectron2 checkpoints keep the weights under 'model'
    model.load_state_dict(convert_detectron2_weights(state))
    return model
