from typing import Union

import numpy as np
import torch

from detectron2.layers.roi_align import ROIAlign
from detectron2.structures import BitMasks


class BitMasksMulticlass(BitMasks):
    """
    detectron2's BitMasks, but keeping an integer label per pixel instead of converting to bool:
    0 background, 1 object, 2/3 mating cells, 4/5 budding mother/bud.

    Attributes:
        tensor: integer Tensor of N,H,W, representing N instances in the image.
    """

    def __init__(self, tensor: Union[torch.Tensor, np.ndarray]):
        tensor = torch.as_tensor(tensor)  # keeps dtype (and device of tensors)
        assert tensor.dim() == 3, tensor.size()
        self.image_size = tensor.shape[1:]
        self.tensor = tensor

    @torch.jit.unused
    def to(self, *args, **kwargs) -> "BitMasksMulticlass":
        return BitMasksMulticlass(self.tensor.to(*args, **kwargs))

    @torch.jit.unused
    def __getitem__(self, item) -> "BitMasksMulticlass":
        if isinstance(item, int):
            return BitMasksMulticlass(self.tensor[item].unsqueeze(0))
        m = self.tensor[item]
        assert m.dim() == 3, "Indexing on BitMasksMulticlass with {} returns a tensor with shape {}!".format(
            item, m.shape
        )
        return BitMasksMulticlass(m)

    def crop_and_resize(self, boxes: torch.Tensor, mask_size: int) -> torch.Tensor:
        """
        Crop each mask by the given box and resize to (mask_size, mask_size), to prepare training targets.

        Returns:
            float Tensor of shape (N, mask_size, mask_size) with the interpolated label values
            (BitMasks.crop_and_resize instead thresholds them at 0.5).

        TODO: bilinear interpolation of label values is wrong at label borders: between 1 and 4 it gives
        2 or 3, and after truncation to int (multimask_loss) objects lose about half a target pixel at
        their border. Resampling one channel per label and taking the argmax would fix this.
        """
        assert len(boxes) == len(self), "{} != {}".format(len(boxes), len(self))
        device = self.tensor.device

        batch_inds = torch.arange(len(boxes), device=device).to(dtype=boxes.dtype)[:, None]
        rois = torch.cat([batch_inds, boxes], dim=1)  # Nx5

        masks = self.tensor.to(dtype=torch.float32)
        rois = rois.to(device=device)
        return (
            ROIAlign((mask_size, mask_size), 1.0, 0, aligned=True)
            .forward(masks[:, None, :, :], rois)
            .squeeze(1)
        )
