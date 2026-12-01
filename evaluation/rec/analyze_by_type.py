import argparse
import csv
import json
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path

from src.rec.annotations import ann_to_xyxy

from .scoring import is_negative_correct, is_positive_correct


PAPER_TRAIN_COUNTS = {
    'color': 25985,
    'other_attribute': 11583,
    'action_state': 6036,
    'gender': 5361,
    'entity_identity': 4614,
    'size_shape': 2935,
    'material': 2095,
    'age': 1978,
    'existence_quantity': 1889,
    'pattern_texture': 632,
    'number': 271,
    'emotion': 121,
}


COLOR_WORDS = {
    'red', 'blue', 'green', 'yellow', 'black', 'white', 'brown', 'orange',
    'purple', 'pink', 'gray', 'grey', 'gold', 'silver', 'beige', 'tan',
    'blonde', 'blond', 'brunette', 'dark', 'light', 'color', 'colored'
}
GENDER_WORDS = {
    'man', 'woman', 'men', 'women', 'boy', 'girl', 'male', 'female', 'lady',
    'gentleman', 'bride', 'groom', 'husband', 'wife', 'mother', 'father',
    'mom', 'dad', 'son', 'daughter', 'sister', 'brother', 'guy', 'guys',
    'girlfriend', 'boyfriend', 'queen', 'king', 'princess', 'prince'
}
MATERIAL_WORDS = {
    'wood', 'wooden', 'metal', 'metallic', 'plastic', 'glass', 'ceramic',
    'concrete', 'brick', 'stone', 'paper', 'steel', 'silver', 'gold',
    'leather', 'cloth', 'fabric', 'rubber', 'marble', 'granite', 'porcelain'
}
NUMBER_WORDS = {
    'zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight',
    'nine', 'ten', 'single', 'double', 'triple', 'pair', 'couple', 'both',
    '1', '2', '3', '4', '5', '6', '7', '8', '9', '10'
}
ENTITY_HINT_WORDS = {
    'cat', 'dog', 'horse', 'zebra', 'giraffe', 'bear', 'cow', 'elephant',
    'truck', 'car', 'bus', 'train', 'plane', 'boat', 'bottle', 'cup',
    'glass', 'clock', 'chair', 'couch', 'sofa', 'table', 'pizza', 'cake',
    'sandwich', 'apple', 'orange', 'banana', 'broccoli', 'carrot', 'skis',
    'snowboard', 'surfboard', 'computer', 'keyboard', 'bench', 'teddy',
    'bears', 'vase', 'flower', 'fridge', 'refrigerator'
}


def parse_args():
    parser = argparse.ArgumentParser(
        description='Analyze counterfactual RefCOCOg predictions by intervention type')
    parser.add_argument('ann_file', help='COCO-style filtered test annotation json')
    parser.add_argument('pred_pkl', help='prediction pkl from scripts.run_rec eval --predictions')
    parser.add_argument(
        '--threshold', type=float, default=0.5, help='score threshold')
    parser.add_argument(
        '--iou-thr', type=float, default=0.5, help='IoU threshold for positive correctness')
    parser.add_argument(
        '--output-prefix',
        required=True,
        help='prefix for csv/json outputs')
    parser.add_argument(
        '--focus-types',
        nargs='*',
        default=['color', 'gender', 'material', 'number'],
        help='types to emphasize in summary output')
    return parser.parse_args()


def tokenize(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def diff_tokens(text_a, text_b):
    tokens_a = Counter(tokenize(text_a))
    tokens_b = Counter(tokenize(text_b))
    removed = []
    added = []
    for token, count in (tokens_a - tokens_b).items():
        removed.extend([token] * count)
    for token, count in (tokens_b - tokens_a).items():
        added.extend([token] * count)
    return removed, added


def classify_type(caption, neg_caption):
    removed, added = diff_tokens(caption, neg_caption)
    changed = set(removed + added)
    if changed & COLOR_WORDS:
        return 'color'
    if changed & GENDER_WORDS:
        return 'gender'
    if changed & MATERIAL_WORDS:
        return 'material'
    if changed & NUMBER_WORDS:
        return 'number'
    if changed & ENTITY_HINT_WORDS:
        return 'entity_identity'
    return 'other_attribute'


def main():
    args = parse_args()

    with open(args.ann_file, 'r', encoding='utf-8') as f:
        ann_data = json.load(f)
    with open(args.pred_pkl, 'rb') as f:
        predictions = pickle.load(f)

    image_meta = {img['id']: img for img in ann_data['images']}
    gt_boxes = defaultdict(list)
    for ann in ann_data['annotations']:
        box = ann_to_xyxy(ann)
        if box is not None:
            gt_boxes[ann['image_id']].append(box)

    pred_by_img_id = {}
    for pred in predictions:
        pred_by_img_id[pred['img_id']] = pred

    if len(predictions) != len(image_meta) or pred_by_img_id.keys() != image_meta.keys():
        raise ValueError('Expected one prediction for every evaluation query ID.')

    stats = defaultdict(lambda: {
        'pos_total': 0,
        'pos_correct': 0,
        'neg_total': 0,
        'neg_correct': 0,
        'total': 0,
    })

    for img_id, img in image_meta.items():
        pred = pred_by_img_id[img_id]
        target_boxes = gt_boxes.get(img_id, [])
        sample_type = classify_type(img['caption'], img.get('crec_neg_caption', ''))
        sample_stats = stats[sample_type]
        sample_stats['total'] += 1
        if target_boxes:
            sample_stats['pos_total'] += 1
            sample_stats['pos_correct'] += int(
                is_positive_correct(pred, target_boxes, args.threshold, args.iou_thr))
        else:
            sample_stats['neg_total'] += 1
            sample_stats['neg_correct'] += int(
                is_negative_correct(pred, args.threshold))

    rows = []
    for sample_type, item in stats.items():
        pos_total = item['pos_total']
        neg_total = item['neg_total']
        total = item['total']
        row = {
            'type': sample_type,
            'train_count_paper': PAPER_TRAIN_COUNTS.get(sample_type, ''),
            'test_total': total,
            'pos_total': pos_total,
            'pos_correct': item['pos_correct'],
            'pos_acc': item['pos_correct'] / pos_total if pos_total else '',
            'neg_total': neg_total,
            'neg_correct': item['neg_correct'],
            'neg_acc': item['neg_correct'] / neg_total if neg_total else '',
            'acc_cf': (
                (item['pos_correct'] + item['neg_correct']) / total if total else ''),
        }
        rows.append(row)

    rows.sort(
        key=lambda row: (
            0 if row['type'] in args.focus_types else 1,
            -int(row['train_count_paper']) if row['train_count_paper'] != '' else 0,
            -row['test_total']))

    csv_path = f'{args.output_prefix}_by_type_thr{args.threshold:.1f}.csv'
    json_path = f'{args.output_prefix}_by_type_thr{args.threshold:.1f}.json'

    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                'type', 'train_count_paper', 'test_total', 'pos_total',
                'pos_correct', 'pos_acc', 'neg_total', 'neg_correct',
                'neg_acc', 'acc_cf'
            ])
        writer.writeheader()
        writer.writerows(rows)

    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    print('Saved:', csv_path)
    print('Saved:', json_path)
    print('\nFocus types summary:')
    for row in rows:
        if row['type'] in args.focus_types:
            print(
                f"{row['type']:>16} | train={row['train_count_paper']} | "
                f"test={row['test_total']} | pos_acc={row['pos_acc']} | "
                f"neg_acc={row['neg_acc']} | acc_cf={row['acc_cf']}")


if __name__ == '__main__':
    main()
