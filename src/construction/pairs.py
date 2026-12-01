"""Cross-pair factual ODVG rows with reviewed rewrites and edited images."""

import argparse
from copy import deepcopy
from itertools import chain
import json
from pathlib import Path
import re


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def indexed_rewrites(path):
    rows = {}
    for row in read_jsonl(path):
        index = row['index']
        if not isinstance(index, int) or index < 0 or index in rows:
            raise ValueError(f'Invalid or duplicate rewrite index {index}')
        rows[index] = row
    return rows


def edited_basename(filename, index):
    return f'{Path(filename).stem}_{index}.png'


def span_for(caption, phrase):
    pattern = r'(?<!\w)' + r'\s+'.join(map(re.escape, phrase.split())) + r'(?!\w)'
    matches = list(re.finditer(pattern, caption, re.IGNORECASE))
    if not phrase.strip() or len(matches) != 1:
        raise ValueError(f'Pass explicit tokens_positive for an ambiguous phrase: {phrase!r}')
    return [list(matches[0].span())]


def build_pairs(factual, approved, image_dir, edited_dir):
    edited_positive = []
    mismatched = []
    for index, rewrite in sorted(approved.items()):
        if index >= len(factual):
            raise ValueError(f'Rewrite index {index} is outside the factual manifest.')
        original = factual[index]
        grounding = original['grounding']
        if len(grounding['regions']) != 1:
            raise ValueError(f'Expected one target region for annotation {index}.')
        caption = rewrite['caption']
        phrase = rewrite['phrase']
        if ' '.join(caption.lower().split()) == ' '.join(grounding['caption'].lower().split()):
            raise ValueError(f'Unchanged rewrite for annotation {index}.')
        name = rewrite.get('edited_filename', edited_basename(original['filename'], index))
        image = edited_dir / name
        if not image.is_file():
            raise FileNotFoundError(image)
        relative = image.resolve().relative_to(image_dir.resolve()).as_posix()

        edited = deepcopy(original)
        edited['filename'] = relative
        edited['grounding']['caption'] = caption
        region = edited['grounding']['regions'][0]
        region['phrase'] = phrase
        region['tokens_positive'] = (
            rewrite['tokens_positive'] if 'tokens_positive' in rewrite else span_for(caption, phrase)
        )
        edited_positive.append(edited)
        for filename, text in ((original['filename'], caption), (relative, grounding['caption'])):
            mismatched.append({
                **original, 'filename': filename,
                'grounding': dict(caption=text, regions=[]),
            })
    return chain(factual, edited_positive, mismatched)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--factual', type=Path, required=True)
    parser.add_argument('--approved', type=Path, required=True)
    parser.add_argument('--image-dir', type=Path, required=True)
    parser.add_argument('--edited-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in {args.factual.resolve(), args.approved.resolve()}:
        parser.error('Choose a separate output manifest.')
    factual = list(read_jsonl(args.factual))
    approved = indexed_rewrites(args.approved)
    rows = build_pairs(factual, approved, args.image_dir, args.edited_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8', newline='\n') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(f'Factual: {len(factual):,} | complete grids: {len(approved):,} | pairs: {len(factual) + 3 * len(approved):,}')


if __name__ == '__main__':
    main()
