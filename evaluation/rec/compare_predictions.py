import argparse
import json
import math
import os.path as osp
import pickle
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from src.rec.annotations import ann_to_xyxy

from .scoring import bbox_iou


def parse_args():
    parser = argparse.ArgumentParser(
        description='Compare saved REC predictions on selected samples')
    parser.add_argument('--image-dir', required=True)
    parser.add_argument(
        '--ann-file',
        required=True,
        help='COCO-style MDETR RefCOCO annotation json')
    parser.add_argument(
        '--pred-files',
        nargs='+',
        required=True,
        help='Prediction pickles from scripts.run_rec eval')
    parser.add_argument(
        '--labels',
        nargs='+',
        required=True,
        help='Method labels aligned with prediction files')
    parser.add_argument(
        '--sample-ids',
        nargs='+',
        type=int,
        required=True,
        help='Sample image ids from annotation json')
    parser.add_argument(
        '--out-dir',
        required=True,
        help='Directory to save visualizations and summary json')
    parser.add_argument(
        '--score-thr', type=float, default=0.5, help='Score threshold')
    parser.add_argument(
        '--iou-thr', type=float, default=0.5, help='IoU threshold for correctness')
    parser.add_argument(
        '--save-separate',
        action='store_true',
        help='Also save GT and each method panel as separate images')
    return parser.parse_args()


def wrap_text(text, width=52):
    words = text.split()
    lines = []
    current = []
    current_len = 0
    for word in words:
        extra = len(word) + (1 if current else 0)
        if current and current_len + extra > width:
            lines.append(' '.join(current))
            current = [word]
            current_len = len(word)
        else:
            current.append(word)
            current_len += extra
    if current:
        lines.append(' '.join(current))
    return lines


def draw_boxes(image, boxes, color, thickness=3, scores=None):
    canvas = image.copy()
    for index, box in enumerate(boxes):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        if scores is not None:
            text = f'{scores[index]:.3f}'
            cv2.putText(
                canvas,
                text,
                (x1, max(20, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA)
    return canvas


def make_header(width, lines, bg_color=(255, 255, 255), font_scale=0.72):
    line_height = 28
    header = np.full((18 + len(lines) * line_height, width, 3), bg_color, dtype=np.uint8)
    y = 28
    for line in lines:
        cv2.putText(
            header,
            line,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (20, 20, 20),
            2,
            cv2.LINE_AA)
        y += line_height
    return header


def compose_panel(image, title_lines, footer_lines):
    width = image.shape[1]
    header = make_header(width, title_lines, bg_color=(245, 245, 245), font_scale=0.72)
    footer = make_header(width, footer_lines, bg_color=(250, 250, 250), font_scale=0.65)
    return np.concatenate([header, image, footer], axis=0)


def sanitize_name(text):
    return ''.join(ch if ch.isalnum() or ch in '-_.' else '_' for ch in text)


def to_numpy(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    elif hasattr(value, 'cpu') and hasattr(value, 'numpy'):
        value = value.cpu().numpy()
    elif hasattr(value, 'numpy'):
        value = value.numpy()
    else:
        value = np.asarray(value)
    return value


def collect_pred(result, score_thr):
    pred_instances = result['pred_instances']
    bboxes = to_numpy(pred_instances['bboxes'])
    scores = to_numpy(pred_instances['scores'])
    keep = scores >= score_thr
    return bboxes[keep], scores[keep]


def evaluate_prediction(pred_boxes, pred_scores, gt_boxes, iou_thr):
    if len(gt_boxes) == 0:
        correct = len(pred_boxes) == 0
        best_iou = 0.0
    else:
        best_iou = 0.0
        for pred_box in pred_boxes:
            for gt_box in gt_boxes:
                best_iou = max(best_iou, bbox_iou(pred_box, gt_box))
        correct = best_iou >= iou_thr
    top_score = float(pred_scores.max()) if len(pred_scores) > 0 else 0.0
    return correct, best_iou, top_score


def build_gt_map(annotations):
    gt_boxes = defaultdict(list)
    for ann in annotations:
        box = ann_to_xyxy(ann)
        if box is not None:
            gt_boxes[ann['image_id']].append(box)
    return gt_boxes


def load_samples(ann_file):
    with open(ann_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    images = {item['id']: item for item in data['images']}
    gt_boxes = build_gt_map(data['annotations'])
    return images, gt_boxes


def build_sample_card(sample, image, gt_boxes, method_results):
    base = draw_boxes(image, gt_boxes, (0, 220, 0), thickness=4) if gt_boxes else image.copy()
    sample_lines = [
        f"Sample {sample['id']} | {osp.basename(sample['file_name'])}",
        f"Text: {sample['caption']}",
        f"Counterfactual: {sample.get('crec_neg_caption', '')}",
    ]
    sample_title = [sample_lines[0], *wrap_text(sample_lines[1]), *wrap_text(sample_lines[2])]
    sample_panel = compose_panel(
        base,
        ['Ground Truth' if gt_boxes else 'Ground Truth (negative sample)', *sample_title],
        [f"GT boxes: {len(gt_boxes)}"])

    panels = [sample_panel]
    for item in method_results:
        pred_image = draw_boxes(image, item['pred_boxes'], (20, 80, 255), thickness=4, scores=item['pred_scores'])
        status = 'Correct' if item['correct'] else 'Wrong'
        footer = [
            f"{status} | preds={len(item['pred_boxes'])} | top_score={item['top_score']:.3f}",
            f"best_iou={item['best_iou']:.3f}",
        ]
        title = [item['label']]
        panels.append(compose_panel(pred_image, title, footer))

    max_height = max(panel.shape[0] for panel in panels)
    padded = []
    for panel in panels:
        if panel.shape[0] < max_height:
            pad = np.full(
                (max_height - panel.shape[0], panel.shape[1], 3),
                255,
                dtype=np.uint8)
            panel = np.concatenate([panel, pad], axis=0)
        padded.append(panel)
    return np.concatenate(padded, axis=1), [sample_panel, *panels[1:]]


def main():
    args = parse_args()
    if len(args.pred_files) != len(args.labels):
        raise ValueError('--pred-files and --labels must have the same length')

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    images, gt_map = load_samples(args.ann_file)

    prediction_maps = []
    for path in args.pred_files:
        with open(path, 'rb') as f:
            prediction_maps.append({row['img_id']: row for row in pickle.load(f)})

    summary = []
    for sample_id in args.sample_ids:
        sample = dict(images[sample_id])
        sample['id'] = sample_id
        img_path = osp.join(args.image_dir, sample['file_name'])
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        gt_boxes = gt_map.get(sample_id, [])

        method_results = []
        for label, predictions in zip(args.labels, prediction_maps):
            result = predictions[sample_id]
            pred_boxes, pred_scores = collect_pred(result, args.score_thr)
            correct, best_iou, top_score = evaluate_prediction(
                pred_boxes, pred_scores, gt_boxes, args.iou_thr)
            method_results.append({
                'label': label,
                'pred_boxes': pred_boxes,
                'pred_scores': pred_scores,
                'correct': correct,
                'best_iou': best_iou,
                'top_score': top_score,
            })
            summary.append({
                'sample_id': sample_id,
                'file_name': sample['file_name'],
                'text': sample['caption'],
                'neg_text': sample.get('crec_neg_caption', ''),
                'is_positive': len(gt_boxes) > 0,
                'label': label,
                'correct': bool(correct),
                'best_iou': float(best_iou),
                'top_score': float(top_score),
                'num_pred': int(len(pred_boxes)),
            })

        card, panels = build_sample_card(sample, image, gt_boxes, method_results)
        out_path = osp.join(args.out_dir, f'{sample_id:05d}_{osp.basename(sample["file_name"])}')
        cv2.imwrite(out_path, cv2.cvtColor(card, cv2.COLOR_RGB2BGR))
        print(f'Saved {out_path}')

        if args.save_separate:
            sample_dir = osp.join(
                args.out_dir,
                f'{sample_id:05d}_{sanitize_name(osp.splitext(sample["file_name"])[0])}')
            Path(sample_dir).mkdir(parents=True, exist_ok=True)
            gt_path = osp.join(sample_dir, '00_GT.jpg')
            cv2.imwrite(gt_path, cv2.cvtColor(panels[0], cv2.COLOR_RGB2BGR))
            print(f'Saved {gt_path}')
            for panel, item in zip(panels[1:], method_results):
                panel_path = osp.join(sample_dir, f'{sanitize_name(item["label"])}.jpg')
                cv2.imwrite(panel_path, cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
                print(f'Saved {panel_path}')

    summary_path = osp.join(args.out_dir, 'summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f'Saved {summary_path}')


if __name__ == '__main__':
    main()
