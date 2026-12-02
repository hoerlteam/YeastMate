"""
YeastMate as an ONNX model: export (needs torch, onnx, onnxscript) and inference with onnxruntime
(needs only numpy / scipy / scikit-image, not torch).

    export_onnx('yeastmatedetector/configs/yeastmate.yaml', 'yeastmate.onnx', weights='models/yeastmate_weights.pth')

    predictor = OnnxPredictor('yeastmate.onnx', 'yeastmatedetector/configs/yeastmate.yaml')
    things, mask = predictor.inference(image)   # same as YeastMatePredictor.inference

The ONNX model takes the normalized image as 'image' (3, H, W) float32, with H and W from 128 to 8192, and
returns the raw detections: 'boxes' (N, 4), 'labels' (N,) with 0 = background, 'scores' (N,) and
'masks' (N, mask classes, 28, 28) label probabilities relative to each box. Postprocessing (pasting the
masks, building compound objects) runs in numpy, as for the torch model.
"""
import contextlib
import warnings

import numpy as np

from .config import load_config
from .postprocessing import postprocess_detections, unscale_results
from .preprocessing import rescale_and_normalize

OUTPUT_NAMES = ['boxes', 'labels', 'scores', 'masks']


@contextlib.contextmanager
def _exportable_batched_nms():
    """
    Temporarily replace torchvision's batched_nms (used inside its RPN and RoI heads) with an exportable version.

    torchvision chooses between two equivalent algorithms by the number of boxes, and returns early for
    no boxes; both depend on data, which torch.export cannot trace. This always uses the "coordinate trick"
    (as torchvision does on GPUs): one NMS over all boxes, shifted apart per class so that boxes of
    different classes never overlap.
    """
    import torch
    import torchvision.ops.boxes as box_ops

    def batched_nms(boxes, scores, idxs, iou_threshold):
        # boxes are clipped to the image (>= 0); the extra 0 keeps max() defined without boxes
        max_coordinate = torch.cat([boxes.reshape(-1), boxes.new_zeros(1)]).max()
        offsets = idxs.to(boxes) * (max_coordinate + torch.tensor(1).to(boxes))
        return box_ops.nms(boxes + offsets[:, None], scores, iou_threshold)

    original = box_ops.batched_nms
    box_ops.batched_nms = batched_nms
    try:
        yield
    finally:
        box_ops.batched_nms = original


def export_onnx(cfg, path, weights=None, min_size=128, max_size=8192):
    """
    Export the YeastMate model (config file + weights, as for YeastMatePredictor; default weights: MODEL.WEIGHTS
    of the config) to an ONNX file, with
    torch.export (torch.onnx.export(dynamo=True)). Image height and width are dynamic in [min_size, max_size];
    min_size must be at least 65 (the smallest feature map, at stride 64, needs 2 pixels).
    """
    import torch
    from .inference import YeastMatePredictor

    class SingleImageModel(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, image):
            result = self.model([image])[0]
            return tuple(result[name] for name in OUTPUT_NAMES)

    model = SingleImageModel(YeastMatePredictor(cfg, weights, device='cpu').model).eval()
    example = torch.rand(3, 256, 320)
    height = torch.export.Dim('height', min=min_size, max=max_size)
    width = torch.export.Dim('width', min=min_size, max=max_size)

    with _exportable_batched_nms(), torch.no_grad(), warnings.catch_warnings():
        # raised inside torchvision's own export support, nothing to do about it here
        warnings.filterwarnings('ignore', message='.*create_unbacked_symint.*', category=FutureWarning)
        program = torch.onnx.export(model, (example,), dynamo=True, input_names=['image'], output_names=OUTPUT_NAMES,
                                    dynamic_shapes=({1: height, 2: width},), optimize=True, verbose=False)
    program.save(path)
    return path


class OnnxPredictor:
    """
    YeastMate detection with an exported ONNX model in onnxruntime; same methods as YeastMatePredictor.

    Args:
        onnx_path: ONNX file from export_onnx
        cfg: path to the YeastMate config file (for the postprocessing settings)
        providers: onnxruntime execution providers
    """

    def __init__(self, onnx_path, cfg, providers=('CPUExecutionProvider',)):
        import onnxruntime

        self.cfg = load_config(cfg)
        self.session = onnxruntime.InferenceSession(onnx_path, providers=list(providers))

    rescale_and_normalize = staticmethod(rescale_and_normalize)
    postprocess_instances = staticmethod(postprocess_detections)
    unscale_results = staticmethod(unscale_results)

    def predict(self, image, score_thresholds={0:0.9, 1:0.75, 2:0.75}):
        """Network + postprocessing on an image that is already normalized and rescaled (see rescale_and_normalize)."""
        image = np.asarray(image, dtype=np.float32)
        outputs = self.session.run(OUTPUT_NAMES, {'image': np.repeat(image[None], 3, axis=0)})
        result = dict(zip(OUTPUT_NAMES, outputs), image_size=image.shape)

        return self.postprocess_instances(result, self.cfg.POSTPROCESSING.POSSIBLE_COMPS,
                                          optional_object_score_threshold=self.cfg.POSTPROCESSING.OPTIONAL_OBJECT_SCORE_THRESHOLD,
                                          parent_override_threshold=self.cfg.POSTPROCESSING.PARENT_OVERRIDE_THRESHOLD,
                                          score_thresholds=score_thresholds)

    def inference(self, image, score_thresholds={0:0.9, 1:0.75, 2:0.75}, pixel_size=110, reference_pixel_size=110, lower_quantile=1.5, upper_quantile=98.5):
        original_shape = image.shape
        image = self.rescale_and_normalize(image, pixel_size, reference_pixel_size, lower_quantile, upper_quantile)
        things, mask = self.predict(image, score_thresholds=score_thresholds)
        return self.unscale_results(things, mask, original_shape)
