# Copyright (c) OpenMMLab. All rights reserved.
"""Convert factual MDETR RefCOCOg annotations into ODVG training rows."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


def extract_factual(data):
    annotations = defaultdict(list)
    for ann in data['annotations']:
        if ann.get('iscrowd', 0) == 0 and ann.get('category_id') != -1:
            annotations[ann['image_id']].append(ann)
    for image in sorted(data['images'], key=lambda item: item['id']):
        candidates = annotations[image['id']]
        if not any(min(ann['bbox'][2:]) > 1 for ann in candidates):
            continue
        caption = image['caption']
        width, height = int(image['width']), int(image['height'])
        regions = {}
        for ann in candidates:
            x, y, w, h = ann['bbox']
            right, bottom = min(x + w, width), min(y + h, height)
            if min(w, h) < 1 or min(right - max(x, 0), bottom - max(y, 0)) <= 0 or ann['area'] <= 0:
                continue
            spans = sorted(ann['tokens_positive'])
            pieces = []
            previous_end = -10
            for start, end in spans:
                if start == previous_end + 1 and caption[previous_end:start] == ' ':
                    pieces[-1] += ' ' + caption[start:end]
                else:
                    pieces.append(caption[start:end])
                previous_end = end

            key = ' '.join(pieces)
            box = [x, y, right, bottom]
            if key not in regions:
                regions[key] = dict(phrase=pieces[0] if len(pieces) == 1 else pieces,
                                    bbox=box, tokens_positive=spans)
            else:
                previous = regions[key]['bbox']
                regions[key]['bbox'] = previous + [box] if isinstance(previous[0], list) else [previous, box]
        yield dict(filename=image['file_name'], height=height, width=width,
                   grounding=dict(caption=caption, regions=list(regions.values())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error('Choose a separate output file.')
    data = json.loads(args.input.read_text(encoding='utf-8'))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output_count = 0
    with args.output.open('w', encoding='utf-8', newline='\n') as f:
        for row in extract_factual(data):
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            output_count += 1
    print(f'Wrote {output_count:,} factual pairs.')


if __name__ == '__main__':
    main()
