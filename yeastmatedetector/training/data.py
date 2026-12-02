import copy
import json
import os
from glob import glob

import numpy as np
import torch
from skimage.exposure import rescale_intensity
from skimage.io import imread
from skimage.measure import regionprops

from detectron2.data import detection_utils as utils
from detectron2.structures import Boxes, BoxMode, Instances

from .masks import BitMasksMulticlass

# Training labels of an image are 7 label maps (H, W, 7), all derived from its instance mask:
#   0: single cells (the instance mask itself)
#   1, 2: the two cells of mating events     5: mating events (both cells)
#   3, 4: mother and bud of budding events   6: budding events (both cells)
# Channels 1-6 hold the event number at the pixels of its cells. Since they only relabel cells,
# a record stores one lookup table per channel (cell label -> event number), applied after augmentation.
OBJECT_CHANNELS = {0: 0, 1: 5, 2: 6}  # object class -> label map channel
SUBCELL_CHANNELS = {1: (1, 2), 2: (3, 4)}  # compound class -> channels of its two cell types


class DictGetter:
    def __init__(self, dataset, train_path=None):
        self.dataset = dataset
        self.train_path = train_path

    def get_train_dicts(self):
        if self.train_path:
            return get_multi_masks(self.train_path)

        else:
            raise ValueError("Training data path is not set!")


def random_crop_flip_rot90(arrays, crop_size, rng=np.random):
    """
    Apply the same random geometric augmentation to all arrays (each (H, W) or (H, W, C), same H, W):
    - crop to crop_size x crop_size at a uniformly random position (dimensions smaller than crop_size
      are left as they are, not padded)
    - horizontal and vertical flip, each with probability 0.5
    - rotation by k * 90 degrees, k uniform in {0, 1, 2, 3}

    Pure indexing, so label maps stay exact. Replaces the imgaug pipeline used previously
    (CropToFixedSize, Fliplr(0.5), Flipud(0.5), Rot90(k=(0, 3))). Unlike imgaug's Rot90 (keep_size=True),
    non-square crops are not resized back after odd rotations (only relevant for images < crop_size).
    """
    h, w = arrays[0].shape[:2]
    y0 = rng.randint(0, max(h - crop_size, 0) + 1)
    x0 = rng.randint(0, max(w - crop_size, 0) + 1)
    flip_lr, flip_ud = rng.rand() < 0.5, rng.rand() < 0.5
    k = rng.randint(4)

    out = []
    for a in arrays:
        assert a.shape[:2] == (h, w), (a.shape, (h, w))
        a = a[y0:y0 + crop_size, x0:x0 + crop_size]
        if flip_lr:
            a = a[:, ::-1]
        if flip_ud:
            a = a[::-1]
        out.append(np.ascontiguousarray(np.rot90(a, k, axes=(0, 1))))
    return out


def compound_label_luts(mask, gt_dict):
    """
    Lookup tables for label map channels 1-6 (see top of file) of one image: array (6, mask.max() + 1),
    row c - 1 maps cell labels of the instance mask to the event number in channel c.

    Event numbers count up per channel pair (1, 2, ... for mating; separately for budding). A cell that is
    part of two events of the same type ends up with the later one.
    """
    present = np.zeros(int(mask.max()) + 1, dtype=bool)
    present[np.unique(mask)] = True
    luts = np.zeros((6, len(present)), dtype=np.uint16)

    for key, thing in gt_dict['detections'].items():
        try:
            subclass_idx = int(thing['class'][0].split('.')[1])

            if subclass_idx > 0: continue

            class_idx = int(thing['class'][0].split('.')[0])

        except IndexError:
            class_idx = int(thing['class'][0].split('.')[0])

        if class_idx not in SUBCELL_CHANNELS:
            continue
        subcell_channels, object_channel = SUBCELL_CHANNELS[class_idx], OBJECT_CHANNELS[class_idx]

        val = luts[subcell_channels[0] - 1].max() + 1

        for link in thing['links']:
            subobj = gt_dict['detections'][link]

            # role of the linked cell (1 or 2) in this event
            for m, uplink in enumerate(subobj['links']):
                if uplink == key:
                    subclass_idx = int(subobj['class'][m+1].split('.')[1])

            label = int(link)
            if label >= len(present) or not present[label]:
                raise KeyError(f'cell {label} of event {key} is not in the mask')

            if subclass_idx in (1, 2):
                luts[subcell_channels[subclass_idx - 1] - 1, label] = val
                luts[object_channel - 1, label] = val

    return luts


def label_maps(mask, luts):
    """(H, W) instance mask + compound_label_luts -> (H, W, 7) label maps (see top of file)."""
    return np.concatenate([mask[..., None], luts.T[mask]], axis=-1)


def get_multi_masks(root_dir):
    imglist = glob(os.path.join(root_dir, '*.tif'))

    imglist = [path for path in imglist if 'mask' not in path]
    imglist.sort()

    dataset_dicts = []
    for idx, filename in enumerate(imglist):
        record = {}
        objs = []

        shapecheck = imread(filename).shape

        if len(shapecheck) == 2:
            height, width = shapecheck
        elif len(shapecheck) == 3:
            height, width = shapecheck[0:2]
        elif len(shapecheck) == 4:
            height, width = shapecheck[1:3]

        record["file_name"] = filename
        record["image_id"] = idx
        record["height"] = height
        record["width"] = width

        mask_file = filename.replace('.tif', '_mask.tif')

        mask = imread(mask_file).astype(np.uint16)
        with open(mask_file.replace('_mask.tif', '_detections.json'), 'r') as file:
            gt_dict = json.load(file)

        luts = compound_label_luts(mask, gt_dict)

        # boxes of all objects (used by detectron2 for filtering empty images and statistics;
        # the mapper recomputes them after augmentation)
        for category_id, channel in OBJECT_CHANNELS.items():
            labels = mask if channel == 0 else luts[channel - 1][mask]
            for rp in regionprops(labels):
                box = rp.bbox
                objs.append({
                    "bbox": [box[1], box[0], box[3], box[2]],
                    "bbox_mode": BoxMode.XYXY_ABS,
                    "category_id": category_id,
                    "iscrowd": 0
                })

        record["annotations"] = objs
        record["mask_file"] = mask_file
        record["label_luts"] = luts
        dataset_dicts.append(record)

    return dataset_dicts


class MaskDetectionLoader:
    """detectron2 dataset mapper: reads an image and its masks, augments, and builds the training targets."""

    def __init__(self, cfg, is_train=True):
        self.cfg = cfg
        self.is_train = is_train

    def __call__(self, dataset_dict):
        """
        Args:
            dataset_dict (dict): Metadata of one image, from get_multi_masks.

        Returns:
            dict: a format that builtin models in detectron2 accept
        """
        dataset_dict = copy.deepcopy(dataset_dict)  # it will be modified by code below

        # Read image and reshape it to always be [h, w, 3].
        image = imread(dataset_dict["file_name"])

        image = np.squeeze(image)

        ### NOT GENERALIZED YET!
        if len(image.shape) > 3:
            image = image[image.shape[0]//2 + np.random.randint(-2,2)]

        if len(image.shape) > 2:
            if image.shape[0] < image.shape[-1]:
                image = np.transpose(image, (1, 2, 0))

            image = image[:,:,0]

        if len(image.shape) < 3:
            image = np.expand_dims(image, axis=-1)
            image = np.repeat(image, 3, axis=-1)

        utils.check_image_size(dataset_dict, image)

        image = image.astype(np.float32)
        if 0 in self.cfg.MODEL.PIXEL_MEAN and 1 in self.cfg.MODEL.PIXEL_STD:
            vallower = np.random.uniform(0.1, 3)
            valupper = np.random.uniform(97,99.9)
            lq, uq = np.percentile(image, [vallower, valupper])
            image = rescale_intensity(image, in_range=(lq,uq), out_range=(0,1))

        mask = imread(dataset_dict.pop("mask_file")).astype(np.uint16)

        # same random crop / flips / rotation for image and instance mask
        image, mask = random_crop_flip_rot90([image, mask], self.cfg.INPUT.CROP_SIZE)
        segmap = label_maps(mask, dataset_dict.pop("label_luts"))
        dataset_dict.pop("annotations", None)

        image_shape = image.shape[:2]  # h, w

        # Convert image to tensor for pytorch model.
        dataset_dict["image"] = torch.as_tensor(image.transpose(2, 0, 1).astype("float32"))

        # One target per object: box, class and label mask
        # (1 object, plus 2-5 for the two cells of mating / budding events, from channels 1-4)
        boxes, classes, masks = [], [], []
        for category_id, channel in OBJECT_CHANNELS.items():
            for rp in regionprops(segmap[:, :, channel]):
                y0, x0, y1, x1 = rp.bbox
                singlemask = np.zeros(image_shape, dtype=np.uint8)

                if category_id == 0:
                    singlemask[segmap[:, :, channel] == rp.label] = 1
                else:
                    singlemask[y0:y1, x0:x1][segmap[y0:y1, x0:x1, channel] > 0] = 1
                    for sub_channel in SUBCELL_CHANNELS[category_id]:
                        singlemask[segmap[:, :, sub_channel] == rp.label] = sub_channel + 1

                boxes.append([x0, y0, x1, y1])
                classes.append(category_id)
                masks.append(singlemask)

        instances = Instances(image_shape)
        instances.gt_boxes = Boxes(boxes)
        instances.gt_classes = torch.tensor(classes, dtype=torch.int64)
        if masks:
            instances.gt_masks = BitMasksMulticlass(torch.from_numpy(np.stack(masks)))

        dataset_dict["instances"] = utils.filter_empty_instances(instances, by_mask=False)

        return dataset_dict
