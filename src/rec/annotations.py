# Copyright (c) OpenMMLab. All rights reserved.
"""Load MDETR-style evaluation annotations and convert target boxes."""

from collections import defaultdict
import json


def ann_to_xyxy(ann):
    if ann.get('category_id') == -1:
        return None
    x1, y1, w, h = ann['bbox']
    if w <= 0 or h <= 0:
        return None
    return [x1, y1, x1 + w, y1 + h]


def load_annotations(ann_file):
    with open(ann_file, encoding='utf-8') as f:
        data = json.load(f)
    boxes_by_id = defaultdict(list)
    instances_by_id = defaultdict(list)
    for ann in data['annotations']:
        box = ann_to_xyxy(ann)
        if box is not None:
            boxes_by_id[ann['image_id']].append(box)
            instances_by_id[ann['image_id']].append(
                dict(bbox=box, bbox_label=ann['category_id'], ignore_flag=0)
            )
    return data['images'], boxes_by_id, instances_by_id
