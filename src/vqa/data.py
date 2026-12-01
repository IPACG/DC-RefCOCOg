"""Convert archived ODVG or MDETR annotations to yes/no examples."""

import json
import os
import random
from pathlib import Path


def prompt_for(caption):
    return f'Does the image contain the object described as: "{caption}"?\nAnswer only yes or no.'


def load_examples(manifest, image_dir):
    with Path(manifest).open(encoding='utf-8') as f:
        first = next((line for line in f if line.strip()), '')
        try:
            item = json.loads(first)
        except json.JSONDecodeError:
            item = None
        f.seek(0)
        if isinstance(item, dict) and 'grounding' in item:
            rows = load_odvg(f, image_dir)
        else:
            rows = load_mdetr(json.load(f), image_dir)
    if not rows:
        raise ValueError(f'No examples in {manifest}')
    return rows


def load_odvg(stream, image_dir):
    rows = []
    for line in stream:
        if not line.strip():
            continue
        record = json.loads(line)
        grounding = record['grounding']
        rows.append(dict(
            id=str(len(rows)),
            image=str(Path(image_dir) / record['filename']),
            text=grounding['caption'].strip(),
            answer='yes' if grounding['regions'] else 'no',
        ))
    return rows


def load_mdetr(data, image_dir):
    images = {item['id']: item for item in data['images']}
    rows = []
    for ann in data['annotations']:
        image = images[ann['image_id']]
        _, _, width, height = ann['bbox']
        positive = ann['category_id'] != -1 and width > 0 and height > 0
        rows.append(dict(
            id=str(ann['id']),
            image=str(Path(image_dir) / image['file_name']),
            text=image['caption'].strip(),
            answer='yes' if positive else 'no',
        ))
    return rows


def add_random_negatives(rows, seed=42):
    """Keep each image and take one caption from a different source image."""
    if any(row['answer'] != 'yes' for row in rows):
        raise ValueError('Random negatives require a factual-positive training manifest.')
    filenames = [os.path.normcase(os.path.normpath(row['image'])) for row in rows]
    if len(set(filenames)) < 2:
        raise ValueError('Random negatives require at least two distinct images.')
    sources = list(range(len(rows)))
    random.Random(seed).shuffle(sources)
    negatives = []
    for index, anchor in enumerate(rows):
        source_index = index
        while filenames[sources[source_index]] == filenames[index]:
            source_index = (source_index + 1) % len(sources)
        negatives.append({
            **anchor,
            'id': f'{anchor["id"]}_randneg_{index}',
            'text': rows[sources[source_index]]['text'],
            'answer': 'no',
        })
    return rows + negatives


def write_jsonl(path, rows):
    with Path(path).open('w', encoding='utf-8', newline='\n') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
