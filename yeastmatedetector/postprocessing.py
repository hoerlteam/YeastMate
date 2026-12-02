from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.transform import resize


class BoxLocalMasks:
    """
    Per-object soft masks stored only for an image region around each object's box,
    instead of one full image-sized (C, H, W) array per object.

    Args:
        masks: list of arrays of shape (C, h_i, w_i)
        origins: list of (y0, x0), position of each mask array in the image
        image_shape: (H, W) of the full image
    """

    def __init__(self, masks, origins, image_shape):
        assert len(masks) == len(origins)
        self.masks = masks
        self.origins = origins
        self.image_shape = tuple(image_shape)

    def __len__(self):
        return len(self.masks)

    def crop(self, i, x0, y0, x1, y1):
        """Mask i in the image region [y0:y1, x0:x1] as a (C, y1-y0, x1-x0) array, zero outside the stored region."""
        m = self.masks[i]
        oy, ox = self.origins[i]
        out = np.zeros((m.shape[0], y1 - y0, x1 - x0), dtype=m.dtype)
        sy0, sy1 = max(y0, oy), min(y1, oy + m.shape[1])
        sx0, sx1 = max(x0, ox), min(x1, ox + m.shape[2])
        if sy1 > sy0 and sx1 > sx0:
            out[:, sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = m[:, sy0 - oy:sy1 - oy, sx0 - ox:sx1 - ox]
        return out


def _interp_matrix(coords, size):
    """
    Bilinear sampling weights (len(coords), size) for normalized coordinates in [-1, 1],
    as torch grid_sample(align_corners=False, padding_mode='zeros').
    """
    pos = ((coords + 1) * size - 1) / 2
    i0 = np.floor(pos).astype(np.int64)
    w1 = (pos - i0).astype(np.float32)
    weights = np.zeros((len(coords), size), dtype=np.float32)
    rows = np.arange(len(coords))
    for idx, w in ((i0, 1 - w1), (i0 + 1, w1)):
        valid = (idx >= 0) & (idx < size)
        weights[rows[valid], idx[valid]] += w[valid]
    return weights


def paste_masks_box_local(masks, boxes, image_shape):
    """
    Paste (N, C, M, M) mask probabilities (relative to their boxes) into image coordinates, but only for
    the region around each box (box +/- 1 px, clipped to the image) instead of a full image per object.

    Resampling follows detectron2's paste_masks_in_image (CPU path): bilinear sampling of the box-relative
    mask at the image pixel centers, as torch.nn.functional.grid_sample(align_corners=False,
    padding_mode='zeros'), i.e. zeros outside the box. Since the sampling grid is separable, this is
    computed as Wy @ mask @ Wx.T with two small interpolation matrices.

    NOTE: this is not guaranteed to be bit-identical to the torch implementation (different order of
    floating point operations), so occasionally a pixel right at the 0.5 mask threshold could flip
    (on the YeastMate test images, results were identical). For guaranteed bit-exact results, paste
    each mask with torch instead:

        # x0, y0, x1, y1: region as below; bx0, by0, bx1, by1: box coordinates as 0-d float32 tensors
        img_y = (torch.arange(y0, y1, dtype=torch.float32) + 0.5 - by0) / (by1 - by0) * 2 - 1
        img_x = (torch.arange(x0, x1, dtype=torch.float32) + 0.5 - bx0) / (bx1 - bx0) * 2 - 1
        grid = torch.stack([img_x[None, :].expand(len(img_y), -1), img_y[:, None].expand(-1, len(img_x))], dim=-1)
        region = F.grid_sample(mask[None].float(), grid[None], align_corners=False)[0].to(torch.float16)

    Args:
        masks: (N, C, M, M) array of mask probabilities
        boxes: (N, 4) array of boxes (x0, y0, x1, y1) in image coordinates, non-empty
        image_shape: (H, W)
    Returns:
        BoxLocalMasks with float16 (C, h_i, w_i) arrays
    """
    img_h, img_w = image_shape
    pasted, origins = [], []
    for mask, (bx0, by0, bx1, by1) in zip(masks, boxes.astype(np.float32)):
        x0, y0 = max(int(np.floor(bx0)) - 1, 0), max(int(np.floor(by0)) - 1, 0)
        x1, y1 = min(int(np.ceil(bx1)) + 1, img_w), min(int(np.ceil(by1)) + 1, img_h)
        gy = (np.arange(y0, y1, dtype=np.float32) + np.float32(0.5) - by0) / (by1 - by0) * 2 - 1
        gx = (np.arange(x0, x1, dtype=np.float32) + np.float32(0.5) - bx0) / (bx1 - bx0) * 2 - 1
        wy, wx = _interp_matrix(gy, mask.shape[1]), _interp_matrix(gx, mask.shape[2])
        pasted.append((wy @ mask.astype(np.float32) @ wx.T).astype(np.float16))  # (C, h, w)
        origins.append((y0, x0))
    return BoxLocalMasks(pasted, origins, image_shape)


def _to_numpy(x):
    # accept torch tensors (on any device) as well as numpy arrays / scalars
    return x.cpu().numpy() if hasattr(x, 'cpu') else np.asarray(x)


def _match_scores(scores, composition, optional_object_score_threshold=0.25):
    
    # build score matrix:
    # rows -> objects, columns -> class (repeated if multiple instances can be present)
    match_mat = []
    for mask_class, (min_instances, max_instances) in composition.items():
        match_mat.append(scores.take([mask_class] * max_instances, axis=1))
    match_mat = np.concatenate(match_mat, axis=1)
    
    # find optimal match
    ri, ci = linear_sum_assignment(match_mat, True)
    
    possibilities_checked = 0    
    res_objs = []
    res_cls = []
    
    for mask_class, (min_instances, max_instances) in composition.items():
        
        # get all matchings to current class
        ri_slice = ri[(ci >= possibilities_checked) & (ci < possibilities_checked + max_instances)]
        ci_slice = ci[(ci >= possibilities_checked) & (ci < possibilities_checked + max_instances)]
        score_slice = match_mat[ri_slice, ci_slice]
        
        # not enough matches to satisfy minimal mumber of instances
        n_matches = len(score_slice)
        if n_matches < min_instances:
            return None
        
        # sort matches ascending by score
        # take at least min_instances + optional instances with score over threshold
        idxs = np.argsort(score_slice)[::-1]
        idxs = idxs[(np.arange(n_matches) < min_instances) |
                    (score_slice[idxs] >= optional_object_score_threshold)]
    
        res_objs.extend(ri_slice[idxs])
        res_cls.extend([mask_class] * len(idxs))
    
        possibilities_checked += n_matches
        
    return res_objs, res_cls


def _resolve_subobjects(parent_class, scores, possible_compositions,
                       optional_object_score_threshold=0.25, parent_override_thresh=2.0):
    
    # TODO: cleaner handling of edge cases
    
    if not int(parent_class) in possible_compositions:
        raise ValueError(f'must provide a possible subobject composition for parent class {parent_class}')
    
    # get matching for proposed parent class
    main_match = _match_scores(scores, possible_compositions[int(parent_class)], optional_object_score_threshold)
    if main_match is not None:
        res_objs, res_cls = main_match
        score_i = np.mean(scores[res_objs, res_cls])
        main_hypothesis = res_objs, res_cls, score_i
    else:
        main_hypothesis = None
        
    # check matchings for alternative parent classes
    alt_hypothesis = None    
    for cls, comp in possible_compositions.items():
        if cls == parent_class:
            continue
            
        match = _match_scores(scores, comp, optional_object_score_threshold)
        
        if match is None:
            continue
        
        res_objs, res_cls = match
        score_i = np.mean(scores[res_objs, res_cls])
        
        # accept an alternative parent class if it has a much higher score
        if main_hypothesis is None or score_i > main_hypothesis[2] * parent_override_thresh:
            # we have no alternative or this one is even better
            if alt_hypothesis is None or score_i > alt_hypothesis[2]:
                alt_hypothesis = res_objs, res_cls, score_i, cls
    
    if main_hypothesis is None and alt_hypothesis is None:
        return None
    
    final_parent_class = parent_class if alt_hypothesis is None else alt_hypothesis[3]
    subobject_assignment = ((main_hypothesis if alt_hypothesis is None else alt_hypothesis)[0],
                            (main_hypothesis if alt_hypothesis is None else alt_hypothesis)[1])
    
    return final_parent_class, subobject_assignment


def postproc_multimask(inst, possible_compositions,
                       optional_object_score_threshold=0.25, parent_override_thresh=2.0,
                       cls_offset = {1:1, 2:3}, score_thresholds = {0:0.9, 1:0.5, 2:0.5}, single_cell_mask_treshold=0.5,
                       image_shape=None):
    """
    Args:
        inst: raw network outputs for one image (detectron2 Instances or any object with these attributes,
            torch tensors or numpy arrays): pred_boxes (Boxes or (N, 4)), scores (N,), pred_classes (N,),
            pred_masks (N, 1, C, M, M) or (N, C, M, M) mask probabilities relative to each box
        image_shape: (H, W), defaults to inst.image_size
    Returns:
        detections dict, (H, W) uint16 label image of single cells
    """

    # make sure keys in score_thresholds are int
    # (might be str if we read directly from JSON)
    score_thresholds = {int(k): v for k, v in score_thresholds.items()}

    if image_shape is None:
        image_shape = tuple(int(s) for s in inst.image_size)

    boxes = _to_numpy(getattr(inst.pred_boxes, 'tensor', inst.pred_boxes)).reshape(-1, 4)
    scores = _to_numpy(inst.scores).reshape(-1)
    labels = _to_numpy(inst.pred_classes).reshape(-1)
    roi_masks = _to_numpy(inst.pred_masks)
    if roi_masks.ndim == 5:
        roi_masks = roi_masks[:, 0]  # (N, 1, C, M, M) as returned by the mask head

    # drop empty boxes (no masks can be pasted for them)
    keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes, scores, labels, roi_masks = boxes[keep], scores[keep], labels[keep], roi_masks[keep]

    detections = {}
    output_mask = np.zeros(image_shape, dtype=np.uint16)

    if len(boxes) == 0:
        return detections, output_mask

    # paste masks only around each box; we only ever read them inside a box via
    # crop_mask(object index, x0, y0, x1, y1) -> (C, h, w), zero outside the pasted region
    crop_mask = paste_masks_box_local(roi_masks, boxes, image_shape).crop

    tensorboxes = boxes
    boxes = [tuple(box) for box in boxes]
    scores = [float(score) for score in scores]

    x_centroids = tensorboxes[:,0] + (tensorboxes[:,2] - tensorboxes[:,0])//2
    y_centroids = tensorboxes[:,1] + (tensorboxes[:,3] - tensorboxes[:,1])//2

    pts = np.stack([x_centroids, y_centroids], axis=1)

    # keep track of already assigned subobjects
    # -> we do not want to assign them to another compond object
    assigned_subobject_idxs = set()

    # for continuous label img:
    # we count from one, but keep map to original idxs
    id_map = {}
    counter = 1

    for n in range(len(boxes)):
        if labels[n] == 0 and scores[n] > score_thresholds[0]:

            x0, y0, x1, y1 = map(int, boxes[n])
            single_cell_mask_bin = crop_mask(n, x0, y0, x1, y1)[1] > single_cell_mask_treshold

            # do not add cells with empty mask after thresholding
            if single_cell_mask_bin.sum() == 0:
                continue

            id_map[n] = counter

            output_mask[y0:y1, x0:x1][single_cell_mask_bin] = counter
            
            detection = {'box': boxes[n], 'class': [str(0)], 'score': [scores[n]], 'id':str(counter), 'links':[]}
            detections[str(counter)] = detection

            counter += 1

    for n in range(len(boxes)):
        if int(labels[n]) in possible_compositions:

            # score of compound object not high enough -> skip
            if scores[n] < score_thresholds[int(labels[n])]:
                continue

            detection = {'box': boxes[n], 'class': [str(int(labels[n]))], 'score': [scores[n]], 'links':[], 'id':str(counter)}

            box_min = [boxes[n][0],boxes[n][1]]
            box_max = [boxes[n][2],boxes[n][3]]
                        
            inidx = np.nonzero(np.all(np.logical_and(box_min <= pts, pts <= box_max), axis=1))

            # ignore already assigned subobjects
            # inidx = np.array([idx for idx in inidx[0] if idx not in assigned_subobject_idxs])

            # NB: nonzero return size-1 tuple
            inidx = inidx[0]

            # collect mean mask scores for each class
            mask_scores = []
            accepted_box_idxs = []
            
            for j, boxidx in enumerate(inidx):
                if scores[boxidx] > score_thresholds[0] and labels[boxidx] == 0:

                    x0, y0, x1, y1 = map(int, boxes[boxidx])

                    multicellular_mask_slice = crop_mask(n, x0, y0, x1, y1)
                    single_cell_mask_bin = crop_mask(boxidx, x0, y0, x1, y1)[1] > single_cell_mask_treshold

                    # ignore single cells with empty masks
                    # (would lead to NaNs, exceptions during LAP assignment)
                    if single_cell_mask_bin.sum() == 0:
                        continue

                    k = np.mean(multicellular_mask_slice[:, single_cell_mask_bin],axis=(1))
                    mask_scores.append(k)
                    accepted_box_idxs.append(j)
            
            if len(mask_scores) < 1:
                continue
                
            mask_scores = np.stack(mask_scores, axis=0)

            res = _resolve_subobjects(int(labels[n]), mask_scores, possible_compositions,
                                      optional_object_score_threshold=optional_object_score_threshold,
                                      parent_override_thresh=parent_override_thresh)

            if res is None:
                continue # TODO: handle
                
            final_parent_class, subobject_assignment = res

            # check compound object score again as class might have changed and we thus have different threshold
            if scores[n] < score_thresholds[int(final_parent_class)]:
                continue
            
            detection['class'] = [str(final_parent_class)]

            links = []
            for obj, cls in zip(*subobject_assignment):
                
                off = 0 if final_parent_class not in cls_offset else cls_offset[final_parent_class]

                sub_id = inidx[accepted_box_idxs[obj]]
                mapped_idx = id_map[sub_id]

                # mark to ignore this object for further assignments
                # as it is already in this compound object
                assigned_subobject_idxs.add(sub_id)

                class_idx = str(final_parent_class) + '.' + str(int(cls-off))

                # get existing single cell object
                sub_detection = detections[str(mapped_idx)]

                # add new class and score and link to compound object
                # NB: the score here is the score of parent compound object
                sub_detection['class'].append(class_idx)
                sub_detection['score'].append(scores[n])

                sub_detection['links'].append(str(counter))

                detections[str(mapped_idx)] = sub_detection
                links.append(str(mapped_idx))

            detection['links'] = links
            detections[str(counter)] = detection

            counter += 1

    _cleanup_multiple_assignments(detections, possible_compositions, cls_offset)
    
    for v in detections.values():
        v['box'] = tuple(map(int, v['box']))
    
    return detections, output_mask

def _cleanup_multiple_assignments(detections, possible_compositions, cls_offset = {1:1, 2:3}):
    compound_objects_to_delete = set()
    for k in list(detections.keys()):
        detection = detections[k]

        for cls in set(detection['class']):

            classes_remaining = detection['class'][1:]
            scores_remaining = detection['score'][1:]
            links_remaining = detection['links']

            # get all occurrences of the class, sorted descending by score
            sorted_links = sorted(
                [(idx, (cl, sc, li)) for idx, (cl, sc, li) in enumerate(zip(classes_remaining, scores_remaining, links_remaining)) if cl == cls],
                key = lambda x: x[1][1],
                reverse=True
            )

            # remove all occurrences of the class except the first
            detection['class'] = [c for i,c in enumerate(detection['class']) if not i-1 in [idx for idx, (cl, sc, li) in sorted_links[1:]]]
            detection['score'] = [s for i,s in enumerate(detection['score']) if not i-1 in [idx for idx, (cl, sc, li) in sorted_links[1:]]]
            detection['links'] = [l for i,l in enumerate(detection['links']) if not i in [idx for idx, (cl, sc, li) in sorted_links[1:]]]
            
            for (idx, (cl, sc, li)) in sorted_links[1:]:

                # 1) remove k from parent li
                parent = detections[li]
                parent['links'].remove(k)

                # 2) check if parent still conforms to possible_comp
                children_classes = [detections[child]['class'][detections[child]['links'].index(li) + 1] for child in parent['links']]
                children_class_comp = [int(c.split('.')[1]) + cls_offset[int(parent['class'][0])] for c in children_classes]

                valid = True
                for c, (mi, ma) in possible_compositions[int(parent['class'][0])].items():
                    valid &= (children_class_comp.count(c) >= mi) & (children_class_comp.count(c) <= ma)

                # 3) remove parent and links in other children of necessary.
                if not valid:
                    for child in parent['links']:
                        link_idx = detections[child]['links'].index(li)
                        detections[child]['links'].remove(li)
                        detections[child]['class'].pop(link_idx + 1)
                        detections[child]['score'].pop(link_idx + 1)

                    compound_objects_to_delete.add(li)

    # delete compound objects marked for deletion
    for k in compound_objects_to_delete:
        detections.pop(k)


def postprocess_detections(result, possible_comps, optional_object_score_threshold=0.15, parent_override_threshold=2,
                           score_thresholds={0:0.9, 1:0.5, 2:0.5}):
    """
    YeastMate postprocessing of the network output for one image. Returns the detections and the label mask.

    result: dict with boxes, scores, labels (0 = background), masks and image_size (torch tensors or numpy
        arrays: the torchvision model or the ONNX model), or detectron2 Instances from the training model.
    possible_comps: POSTPROCESSING.POSSIBLE_COMPS of the config.
    """
    if isinstance(result, dict):
        result = SimpleNamespace(
            pred_boxes=result['boxes'],
            scores=result['scores'],
            pred_classes=result['labels'] - 1,
            pred_masks=result['masks'],  # (N, mask classes, 28, 28) label probabilities
            image_size=result['image_size'],
        )

    possible_comps_dict = {}
    for n in range(len(possible_comps)):
        new_comps = {}
        for key in possible_comps[n]:
            new_comps[int(key)] = possible_comps[n][key]

        possible_comps_dict[n+1] = new_comps

    return postproc_multimask(result, possible_comps_dict,
                              optional_object_score_threshold=optional_object_score_threshold,
                              parent_override_thresh=parent_override_threshold,
                              score_thresholds=score_thresholds)


def unscale_results(things, mask, original_shape):
    """Scale detections and label mask back to the original image size (undo rescaling to the reference pixel size)."""
    scale_factor = original_shape[0]/mask.shape[0]

    if scale_factor != 1.0:
        for key, thing in things.items():
            things[key]['box'] = [int(x*scale_factor) for x in thing['box']]

        mask = resize(mask, original_shape, preserve_range=True, anti_aliasing=False, order=0)

    return things, mask
