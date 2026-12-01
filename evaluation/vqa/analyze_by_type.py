import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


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
    'blonde', 'blond', 'brunette', 'dark', 'light', 'colored', 'color'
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
AGE_WORDS = {
    'young', 'old', 'older', 'younger', 'aged', 'elderly', 'adult', 'kid',
    'child', 'children', 'baby', 'toddler', 'teen', 'teenage'
}
ACTION_STATE_WORDS = {
    'standing', 'sitting', 'walking', 'running', 'jumping', 'flying',
    'sleeping', 'looking', 'holding', 'wearing', 'eating', 'drinking',
    'cutting', 'riding', 'parked', 'lying', 'playing', 'talking', 'smiling',
    'waiting', 'staring', 'leaning', 'bending'
}
SIZE_SHAPE_WORDS = {
    'big', 'small', 'large', 'little', 'huge', 'tiny', 'tall', 'short',
    'long', 'round', 'square', 'rectangular', 'wide', 'narrow', 'thin',
    'thick'
}
EXISTENCE_QUANTITY_WORDS = {
    'there', 'is', 'are', 'some', 'many', 'few', 'several', 'another',
    'other', 'between', 'among', 'alone'
}
PATTERN_TEXTURE_WORDS = {
    'striped', 'striping', 'plaid', 'checked', 'spotted', 'patterned',
    'polka', 'dotted', 'shiny', 'rusty', 'smooth', 'rough', 'furry'
}
EMOTION_WORDS = {
    'happy', 'sad', 'angry', 'smiling', 'crying', 'laughing', 'upset',
    'excited', 'calm', 'serious'
}
ENTITY_HINT_WORDS = {
    'cat', 'dog', 'horse', 'zebra', 'giraffe', 'bear', 'cow', 'elephant',
    'truck', 'car', 'bus', 'train', 'plane', 'boat', 'bottle', 'cup',
    'glass', 'clock', 'chair', 'couch', 'sofa', 'table', 'pizza', 'cake',
    'sandwich', 'apple', 'orange', 'banana', 'broccoli', 'carrot', 'skis',
    'skiier', 'skier', 'snowboard', 'surfboard', 'computer', 'keyboard',
    'bench', 'teddy', 'bears', 'vase', 'flower', 'fridge', 'refrigerator',
    'desktop', 'laptop', 'pickup', 'officer', 'sergeant', 'lady', 'person',
    'animal', 'photographer', 'bicycle', 'motorcycle'
}


def parse_args():
    parser = argparse.ArgumentParser(
        description='Analyze Qwen yes/no counterfactual test predictions by intervention type')
    parser.add_argument(
        '--data-file',
        required=True,
        help='Path to converted_data/test_exist.jsonl')
    parser.add_argument(
        '--pred-file',
        required=True,
        help='Path to test_predictions_exist.jsonl')
    parser.add_argument(
        '--output-prefix',
        required=True,
        help='Prefix for csv/json outputs')
    parser.add_argument(
        '--focus-types',
        nargs='*',
        default=['color', 'gender', 'material', 'number'],
        help='Types to emphasize in the printed summary')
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


def classify_type(pos_text, neg_text):
    removed, added = diff_tokens(pos_text, neg_text)
    changed = set(removed + added)
    if changed & COLOR_WORDS:
        return 'color'
    if changed & GENDER_WORDS:
        return 'gender'
    if changed & MATERIAL_WORDS:
        return 'material'
    if changed & NUMBER_WORDS:
        return 'number'
    if changed & AGE_WORDS:
        return 'age'
    if changed & ACTION_STATE_WORDS:
        return 'action_state'
    if changed & SIZE_SHAPE_WORDS:
        return 'size_shape'
    if changed & PATTERN_TEXTURE_WORDS:
        return 'pattern_texture'
    if changed & EMOTION_WORDS:
        return 'emotion'
    if changed & EXISTENCE_QUANTITY_WORDS:
        return 'existence_quantity'
    if changed & ENTITY_HINT_WORDS:
        return 'entity_identity'
    return 'other_attribute'


def normalize_yes_no(text):
    value = str(text).strip().lower()
    if value.startswith('yes'):
        return 'yes'
    if value.startswith('no'):
        return 'no'
    return 'unknown'


def load_jsonl(path):
    rows = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def pair_samples(samples):
    if len(samples) % 2 != 0:
        raise ValueError(f'Expected even number of samples, got {len(samples)}')

    pairs = []
    for index in range(0, len(samples), 2):
        first = samples[index]
        second = samples[index + 1]
        if first['image'] != second['image']:
            raise ValueError(
                f'Pair mismatch at index {index}: {first["image"]} vs {second["image"]}')
        answers = {normalize_yes_no(first['answer']), normalize_yes_no(second['answer'])}
        if answers != {'yes', 'no'}:
            raise ValueError(
                f'Pair answers must be yes/no, got {first["answer"]} and {second["answer"]}')
        pos = first if normalize_yes_no(first['answer']) == 'yes' else second
        neg = second if pos is first else first
        pairs.append((pos, neg))
    return pairs


def build_rows(samples, predictions):
    pred_by_id = {str(item['id']): item for item in predictions}
    stats = defaultdict(lambda: {
        'pair_total': 0,
        'pos_total': 0,
        'pos_correct': 0,
        'neg_total': 0,
        'neg_correct': 0,
        'total': 0,
        'correct': 0,
        'tp': 0,
        'tn': 0,
        'fp': 0,
        'fn': 0,
    })

    for pos, neg in pair_samples(samples):
        sample_type = classify_type(pos['text'], neg['text'])
        type_stats = stats[sample_type]
        type_stats['pair_total'] += 1

        for item, polarity in ((pos, 'pos'), (neg, 'neg')):
            pred_item = pred_by_id.get(str(item['id']))
            if pred_item is None:
                raise KeyError(f'Missing prediction for sample id={item["id"]}')
            gold = normalize_yes_no(item['answer'])
            pred = normalize_yes_no(pred_item.get('pred', pred_item.get('raw_pred', 'unknown')))
            is_correct = int(pred == gold)
            type_stats['total'] += 1
            type_stats['correct'] += is_correct
            type_stats[f'{polarity}_total'] += 1
            type_stats[f'{polarity}_correct'] += is_correct
            if gold == 'yes' and pred == 'yes':
                type_stats['tp'] += 1
            elif gold == 'no' and pred == 'no':
                type_stats['tn'] += 1
            elif gold == 'no' and pred == 'yes':
                type_stats['fp'] += 1
            elif gold == 'yes' and pred == 'no':
                type_stats['fn'] += 1

    rows = []
    for sample_type, item in stats.items():
        tp = item['tp']
        tn = item['tn']
        fp = item['fp']
        fn = item['fn']
        precision_yes = tp / (tp + fp) if (tp + fp) else ''
        recall_yes = tp / (tp + fn) if (tp + fn) else ''
        recall_no = tn / (tn + fp) if (tn + fp) else ''
        f1_yes = (
            2 * precision_yes * recall_yes / (precision_yes + recall_yes)
            if precision_yes != '' and recall_yes != '' and (precision_yes + recall_yes) > 0
            else ''
        )
        row = {
            'type': sample_type,
            'train_count_paper': PAPER_TRAIN_COUNTS.get(sample_type, ''),
            'pair_total': item['pair_total'],
            'test_total': item['total'],
            'correct_total': item['correct'],
            'accuracy': item['correct'] / item['total'] if item['total'] else '',
            'precision_yes': precision_yes,
            'f1_yes': f1_yes,
            'recall_yes': recall_yes,
            'recall_no': recall_no,
            'pos_total': item['pos_total'],
            'pos_correct': item['pos_correct'],
            'pos_acc': item['pos_correct'] / item['pos_total'] if item['pos_total'] else '',
            'neg_total': item['neg_total'],
            'neg_correct': item['neg_correct'],
            'neg_acc': item['neg_correct'] / item['neg_total'] if item['neg_total'] else '',
            'tp': tp,
            'tn': tn,
            'fp': fp,
            'fn': fn,
        }
        rows.append(row)
    return rows


def main():
    args = parse_args()
    samples = load_jsonl(args.data_file)
    predictions = load_jsonl(args.pred_file)
    rows = build_rows(samples, predictions)
    total_row = {
        'type': 'overall',
        'train_count_paper': '',
        'pair_total': sum(row['pair_total'] for row in rows),
        'test_total': sum(row['test_total'] for row in rows),
        'correct_total': sum(row['correct_total'] for row in rows),
        'pos_total': sum(row['pos_total'] for row in rows),
        'pos_correct': sum(row['pos_correct'] for row in rows),
        'neg_total': sum(row['neg_total'] for row in rows),
        'neg_correct': sum(row['neg_correct'] for row in rows),
        'tp': sum(row['tp'] for row in rows),
        'tn': sum(row['tn'] for row in rows),
        'fp': sum(row['fp'] for row in rows),
        'fn': sum(row['fn'] for row in rows),
    }
    total_row['accuracy'] = (
        total_row['correct_total'] / total_row['test_total']
        if total_row['test_total'] else '')
    total_row['precision_yes'] = (
        total_row['tp'] / (total_row['tp'] + total_row['fp'])
        if (total_row['tp'] + total_row['fp']) else '')
    total_row['recall_yes'] = (
        total_row['tp'] / (total_row['tp'] + total_row['fn'])
        if (total_row['tp'] + total_row['fn']) else '')
    total_row['recall_no'] = (
        total_row['tn'] / (total_row['tn'] + total_row['fp'])
        if (total_row['tn'] + total_row['fp']) else '')
    total_row['f1_yes'] = (
        2 * total_row['precision_yes'] * total_row['recall_yes'] /
        (total_row['precision_yes'] + total_row['recall_yes'])
        if total_row['precision_yes'] != '' and total_row['recall_yes'] != '' and
        (total_row['precision_yes'] + total_row['recall_yes']) > 0 else '')
    total_row['pos_acc'] = (
        total_row['pos_correct'] / total_row['pos_total']
        if total_row['pos_total'] else '')
    total_row['neg_acc'] = (
        total_row['neg_correct'] / total_row['neg_total']
        if total_row['neg_total'] else '')

    rows.sort(
        key=lambda row: (
            0 if row['type'] in args.focus_types else 1,
            -int(row['train_count_paper']) if row['train_count_paper'] != '' else 0,
            -row['pair_total']))
    rows = [total_row] + rows

    csv_path = f'{args.output_prefix}_by_type.csv'
    json_path = f'{args.output_prefix}_by_type.json'

    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                'type', 'train_count_paper', 'pair_total', 'test_total',
                'correct_total', 'accuracy', 'precision_yes', 'f1_yes',
                'recall_yes', 'recall_no', 'pos_total', 'pos_correct',
                'pos_acc', 'neg_total', 'neg_correct', 'neg_acc',
                'tp', 'tn', 'fp', 'fn'
            ])
        writer.writeheader()
        writer.writerows(rows)

    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print(f'Saved: {csv_path}')
    print(f'Saved: {json_path}')
    print('\nFocus types summary:')
    for row in rows:
        if row['type'] in args.focus_types:
            print(
                f"{row['type']:>16} | train={row['train_count_paper']} | "
                f"pairs={row['pair_total']} | acc={row['accuracy']:.4f} | "
                f"f1_yes={row['f1_yes']:.4f} | "
                f"recall_yes={row['recall_yes']:.4f} | "
                f"recall_no={row['recall_no']:.4f}")


if __name__ == '__main__':
    main()
