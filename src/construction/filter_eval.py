"""Apply a reviewed exclusion list to a pre-filter MDETR evaluation manifest."""

import argparse
import json
from pathlib import Path


def filter_manifest(manifest, excluded):
    negative_ids = {ann['image_id'] for ann in manifest['annotations'] if ann['category_id'] == -1}
    positive_ids = {ann['image_id'] for ann in manifest['annotations'] if ann['category_id'] != -1}
    invalid = excluded - (negative_ids - positive_ids)
    if invalid:
        raise ValueError(f'Expected negative-only query IDs, got {sorted(invalid)[:10]}')
    return {
        **manifest,
        'images': [image for image in manifest['images'] if image['id'] not in excluded],
        'annotations': [ann for ann in manifest['annotations'] if ann['image_id'] not in excluded],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--exclude-ids', type=Path, required=True,
                        help='Text file with one negative image/query ID per line.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error('Choose a separate filtered output file.')
    manifest = json.loads(args.input.read_text(encoding='utf-8'))
    excluded = {int(line) for line in args.exclude_ids.read_text(encoding='utf-8').splitlines()
                if line.strip()}
    filtered = filter_manifest(manifest, excluded)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(filtered, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'Removed {len(excluded):,} negative queries.')


if __name__ == '__main__':
    main()
