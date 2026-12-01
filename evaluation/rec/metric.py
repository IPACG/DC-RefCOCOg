# Copyright (c) OpenMMLab. All rights reserved.
"""MMDetection metric for the paired REC protocol."""

from mmengine.evaluator import BaseMetric
from mmdet.registry import METRICS

from src.rec.annotations import load_annotations

from .scoring import is_negative_correct, is_positive_correct


@METRICS.register_module()
class DCRefCOCOgMetric(BaseMetric):
    default_prefix = 'dc_refcocog'

    def __init__(self, ann_file, **kwargs):
        super().__init__(**kwargs)
        images, self.target_boxes, _ = load_annotations(ann_file)
        self.expected_ids = {img['id'] for img in images}

    def process(self, data_batch, data_samples):
        for sample in data_samples:
            pred = sample['pred_instances']
            self.results.append(dict(
                img_id=sample['img_id'],
                bboxes=pred['bboxes'].cpu().numpy(),
                scores=pred['scores'].cpu().numpy(),
            ))

    def compute_metrics(self, results):
        received_ids = {result['img_id'] for result in results}
        if len(results) != len(self.expected_ids) or received_ids != self.expected_ids:
            raise ValueError('Expected one prediction for every evaluation image/query ID.')
        pos_correct = neg_correct = pos_total = neg_total = 0
        for result in results:
            targets = self.target_boxes[result['img_id']]
            if targets:
                pos_total += 1
                pos_correct += is_positive_correct(result, targets, 0.5, 0.5)
            else:
                neg_total += 1
                neg_correct += is_negative_correct(result, 0.5)
        return dict(
            pos_acc=pos_correct / max(pos_total, 1),
            neg_acc=neg_correct / max(neg_total, 1),
            acc_cf=(pos_correct + neg_correct) / (pos_total + neg_total),
            pos_total=pos_total,
            neg_total=neg_total,
        )
