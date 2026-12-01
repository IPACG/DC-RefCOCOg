"""Inpaint the target boxes of reviewed rewrites with FLUX.1 Fill in ComfyUI."""

import argparse
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import time

from .pairs import edited_basename, indexed_rewrites, read_jsonl

WORKFLOW = Path(__file__).resolve().parents[2] / 'configs' / 'construction' / 'flux_fill_workflow.json'


def make_mask(size, regions):
    from PIL import Image, ImageDraw

    width, height = size
    mask = Image.new('RGB', size)
    draw = ImageDraw.Draw(mask)
    for region in regions:
        left, top, right, bottom = (round(coord) for coord in region['bbox'])
        left, right = (max(0, min(width, x)) for x in (left, right))
        top, bottom = (max(0, min(height, y)) for y in (top, bottom))
        if right > left and bottom > top:
            draw.rectangle((left, top, right, bottom), fill=(0, 255, 0))
    if not mask.getbbox():
        raise ValueError('The target box does not cover any image pixels.')
    return mask


def upload(session, url, name, contents):
    response = session.post(
        f'{url}/upload/image',
        files={'image': (name, contents)},
        data={'type': 'input', 'overwrite': 'true'},
        timeout=60,
    )
    response.raise_for_status()
    result = response.json()
    return '/'.join(filter(None, [result.get('subfolder'), result['name']]))


def run_workflow(session, url, workflow, timeout):
    response = session.post(f'{url}/prompt', json={'prompt': workflow}, timeout=60)
    response.raise_for_status()
    prompt_id = response.json()['prompt_id']
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = session.get(f'{url}/history/{prompt_id}', timeout=30)
        response.raise_for_status()
        result = response.json().get(prompt_id)
        if result:
            images = result.get('outputs', {}).get('15', {}).get('images', [])
            if not images:
                raise RuntimeError(f'ComfyUI job {prompt_id} finished without an image.')
            image = images[0]
            response = session.get(f'{url}/view', params={
                'filename': image['filename'],
                'subfolder': image['subfolder'],
                'type': image['type'],
            }, timeout=60)
            response.raise_for_status()
            return response.content
        time.sleep(2)
    raise TimeoutError(f'ComfyUI job {prompt_id} exceeded {timeout} seconds.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--factual', type=Path, required=True)
    parser.add_argument('--approved', type=Path, required=True)
    parser.add_argument('--image-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--workflow', type=Path, default=WORKFLOW)
    parser.add_argument('--server', default='http://127.0.0.1:8188')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--timeout', type=int, default=300)
    args = parser.parse_args()

    import requests
    from PIL import Image

    url = args.server.rstrip('/')
    template = json.loads(args.workflow.read_text(encoding='utf-8'))
    factual = list(read_jsonl(args.factual))
    approved = indexed_rewrites(args.approved)
    if approved and max(approved) >= len(factual):
        parser.error('A rewrite index is outside the factual manifest.')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        for index, rewrite in sorted(approved.items()):
            item = factual[index]
            image_path = args.image_dir / item['filename']
            name = rewrite.get('edited_filename', edited_basename(item['filename'], index))
            destination = args.output_dir / name
            if destination.exists():
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(image_path) as image:
                size = image.size
            mask = make_mask(size, item['grounding']['regions'])
            with BytesIO() as contents, image_path.open('rb') as original:
                mask.save(contents, format='PNG')
                image_name = upload(session, url, f'dc_{index}_{image_path.name}', original)
                mask_name = upload(session, url, f'dc_{index}_mask.png', contents.getvalue())
            workflow = deepcopy(template)
            workflow['1']['inputs']['image'] = image_name
            workflow['2']['inputs']['image'] = mask_name
            workflow['9']['inputs']['text'] = rewrite['caption']
            workflow['13']['inputs']['seed'] = args.seed + index
            generated = run_workflow(session, url, workflow, args.timeout)
            with Image.open(BytesIO(generated)) as image:
                if image.size != size:
                    image = image.resize(size, Image.Resampling.BILINEAR)
                temporary = destination.with_suffix('.tmp')
                image.save(temporary, format='PNG')
                temporary.replace(destination)
            print(destination)


if __name__ == '__main__':
    main()
