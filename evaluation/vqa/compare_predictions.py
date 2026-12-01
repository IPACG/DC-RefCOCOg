import argparse
import json
import os.path as osp

import cv2
import numpy as np
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description='Visualize VQA yes/no predictions from multiple methods')
    parser.add_argument(
        '--data-file', required=True, help='Path to test_exist.jsonl')
    parser.add_argument(
        '--pred-files', nargs='+', required=True, help='Prediction jsonl files')
    parser.add_argument(
        '--labels', nargs='+', required=True, help='Method labels')
    parser.add_argument(
        '--sample-ids', nargs='+', required=True, help='Sample ids to visualize')
    parser.add_argument(
        '--out-dir', required=True, help='Output directory')
    parser.add_argument(
        '--save-separate',
        action='store_true',
        help='Also save GT + per-method panels separately')
    return parser.parse_args()


def load_jsonl(path):
    rows = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            rows[str(item['id'])] = item
    return rows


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


def header_block(width, lines, bg=(245, 245, 245), font_scale=0.72):
    line_height = 28
    canvas = np.full((18 + len(lines) * line_height, width, 3), bg, dtype=np.uint8)
    y = 28
    for line in lines:
        cv2.putText(
            canvas, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
            (20, 20, 20), 2, cv2.LINE_AA)
        y += line_height
    return canvas


def compose_panel(image, title_lines, footer_lines):
    title = header_block(image.shape[1], title_lines, bg=(245, 245, 245), font_scale=0.72)
    footer = header_block(image.shape[1], footer_lines, bg=(250, 250, 250), font_scale=0.65)
    return np.concatenate([title, image, footer], axis=0)


def sanitize_name(text):
    return ''.join(ch if ch.isalnum() or ch in '-_.' else '_' for ch in text)


def main():
    args = parse_args()
    if len(args.pred_files) != len(args.labels):
        raise ValueError('--pred-files and --labels must have same length')

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    data_rows = load_jsonl(args.data_file)
    pred_maps = [load_jsonl(path) for path in args.pred_files]
    common_ids = set(data_rows)
    for pred_map in pred_maps:
        common_ids &= set(pred_map)

    summary = []
    for sample_id in args.sample_ids:
        sample_id = str(sample_id)
        if sample_id not in common_ids:
            print(f'Skip missing shared sample id={sample_id}')
            continue

        sample = data_rows[sample_id]
        image = cv2.imread(sample['image'])
        if image is None:
            raise FileNotFoundError(sample['image'])

        gt_lines = [
            f'Sample {sample_id} | {osp.basename(sample["image"])}',
            f'Text: {sample["text"]}',
            f'Gold: {sample["answer"]}',
        ]
        gt_panel = compose_panel(
            image,
            ['Input', *wrap_text(gt_lines[0]), *wrap_text(gt_lines[1]), *wrap_text(gt_lines[2])],
            ['Ground-truth answer only'])

        panels = [gt_panel]
        method_records = []
        for label, pred_map in zip(args.labels, pred_maps):
            pred = pred_map[sample_id]
            raw_pred = str(pred.get('raw_pred', pred.get('pred', ''))).strip()
            method_records.append({
                'label': label,
                'pred': pred.get('pred', ''),
                'raw_pred': raw_pred,
                'correct': bool(pred.get('correct', False)),
            })
            footer = [
                f'Pred: {pred.get("pred", "")} | Gold: {sample["answer"]}',
                f'Correct: {pred.get("correct", False)} | Raw: {raw_pred}',
            ]
            panels.append(compose_panel(image, [label], footer))
            summary.append({
                'sample_id': sample_id,
                'image': sample['image'],
                'text': sample['text'],
                'gold': sample['answer'],
                'label': label,
                'pred': pred.get('pred', ''),
                'raw_pred': raw_pred,
                'correct': bool(pred.get('correct', False)),
            })

        max_height = max(panel.shape[0] for panel in panels)
        padded = []
        for panel in panels:
            if panel.shape[0] < max_height:
                pad = np.full((max_height - panel.shape[0], panel.shape[1], 3), 255, dtype=np.uint8)
                panel = np.concatenate([panel, pad], axis=0)
            padded.append(panel)
        merged = np.concatenate(padded, axis=1)

        merged_path = osp.join(args.out_dir, f'{int(sample_id):05d}_{osp.basename(sample["image"])}')
        cv2.imwrite(merged_path, merged)
        print(f'Saved {merged_path}')

        if args.save_separate:
            sample_dir = osp.join(
                args.out_dir,
                f'{int(sample_id):05d}_{sanitize_name(osp.splitext(osp.basename(sample["image"]))[0])}')
            Path(sample_dir).mkdir(parents=True, exist_ok=True)
            gt_path = osp.join(sample_dir, '00_Input.jpg')
            cv2.imwrite(gt_path, panels[0])
            print(f'Saved {gt_path}')
            for panel, record in zip(panels[1:], method_records):
                path = osp.join(sample_dir, f'{sanitize_name(record["label"])}.jpg')
                cv2.imwrite(path, panel)
                print(f'Saved {path}')

    summary_path = osp.join(args.out_dir, 'summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f'Saved {summary_path}')


if __name__ == '__main__':
    main()
