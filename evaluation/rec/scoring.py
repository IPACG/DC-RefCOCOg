"""Bounding-box and rejection rules shared by REC evaluation and analysis."""


def bbox_iou(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def to_plain_list(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().tolist()
    elif hasattr(value, 'cpu') and hasattr(value, 'tolist'):
        value = value.cpu().tolist()
    elif hasattr(value, 'tolist'):
        value = value.tolist()
    return value


def is_positive_correct(pred_entry, target_boxes, threshold, iou_thr):
    pred = pred_entry.get('pred_instances', pred_entry)
    bboxes = to_plain_list(pred.get('bboxes', []))
    scores = to_plain_list(pred.get('scores', []))
    filtered = [box for box, score in zip(bboxes, scores) if float(score) >= threshold]
    if not target_boxes or not filtered:
        return False
    for pred_box in filtered:
        for gt_box in target_boxes:
            if bbox_iou(pred_box, gt_box) >= iou_thr:
                return True
    return False


def is_negative_correct(pred_entry, threshold):
    pred = pred_entry.get('pred_instances', pred_entry)
    scores = to_plain_list(pred.get('scores', []))
    if len(scores) == 0:
        return True
    return max(float(score) for score in scores) < threshold
