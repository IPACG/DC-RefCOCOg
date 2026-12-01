"""Generate candidate counterfactual expressions from a factual ODVG manifest."""

import argparse
import json
import os
from pathlib import Path
import re

from .pairs import read_jsonl

PROMPT_FILE = Path(__file__).resolve().parents[2] / 'configs' / 'construction' / 'rewrite_prompt.txt'


def parse_rewrite(text):
    match = re.fullmatch(r'Sentence:\s*(.+?)\s+Phrase:\s*(.+)', text.strip(), re.DOTALL)
    if not match:
        raise ValueError('Expected "Sentence: ... Phrase: ..."')
    caption, phrase = (part.strip().removesuffix('.') for part in match.groups())
    if not caption or not phrase:
        raise ValueError('The rewritten caption and phrase must both be nonempty.')
    return caption, phrase


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--factual', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='Resumable candidate JSONL.')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--stop', type=int, help='Exclusive end index.')
    parser.add_argument('--model', default='deepseek-chat')
    args = parser.parse_args()
    key = os.environ.get('DEEPSEEK_API_KEY')
    if not key:
        parser.error('Set the DEEPSEEK_API_KEY environment variable.')
    if args.factual.resolve() == args.output.resolve():
        parser.error('Choose a separate output file for the rewrites.')

    import requests

    prompt = PROMPT_FILE.read_text(encoding='utf-8')
    completed = {row['index'] for row in read_jsonl(args.output)} if args.output.exists() else set()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session, args.output.open('a', encoding='utf-8', newline='\n') as output:
        session.headers['Authorization'] = f'Bearer {key}'
        for index, row in enumerate(read_jsonl(args.factual)):
            if args.stop is not None and index >= args.stop:
                break
            if index < args.start or index in completed:
                continue
            grounding = row['grounding']
            phrase = grounding['regions'][0]['phrase']
            if isinstance(phrase, list):
                phrase = ' '.join(phrase)
            response = session.post(
                'https://api.deepseek.com/chat/completions',
                json=dict(
                    model=args.model, temperature=0.7,
                    messages=[
                        dict(role='system', content=prompt),
                        dict(role='user', content=f"Sentence: {grounding['caption']}\nPhrase: {phrase}"),
                    ],
                ),
                timeout=120,
            )
            response.raise_for_status()
            try:
                caption, updated_phrase = parse_rewrite(
                    response.json()['choices'][0]['message']['content']
                )
            except (ValueError, TypeError) as exc:
                raise ValueError(f'Rewrite failed for annotation index {index}: {exc}') from exc
            output.write(json.dumps(dict(index=index, caption=caption, phrase=updated_phrase),
                                    ensure_ascii=False) + '\n')
            output.flush()


if __name__ == '__main__':
    main()
