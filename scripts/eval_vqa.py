"""Evaluate the base Qwen model or a fine-tuned LoRA adapter."""

import argparse
import json
from pathlib import Path

from configs.vqa import MAX_NEW_TOKENS, MODEL_ID
from evaluation.vqa.metrics import compute_yesno_metrics, normalize_yesno
from src.vqa.data import load_examples, prompt_for, write_jsonl
from src.vqa.model import encode, load_processor, messages_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=MODEL_ID)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--ann', type=Path, required=True)
    parser.add_argument('--image-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--local-files-only', action='store_true')
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import Qwen2_5_VLForConditionalGeneration

    samples = load_examples(args.ann, args.image_dir.resolve())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    processor = load_processor(args.model, args.adapter, local_files_only=args.local_files_only)
    cuda = torch.cuda.is_available()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model,
        dtype=torch.bfloat16 if cuda else torch.float32,
        device_map='auto' if cuda else None,
        local_files_only=args.local_files_only,
    )
    if args.adapter:
        model = PeftModel.from_pretrained(
            model, str(args.adapter), local_files_only=args.local_files_only
        )
    model.eval()
    write_jsonl(args.output_dir / 'examples.jsonl', samples)
    golds, preds = [], []
    with (args.output_dir / 'predictions.jsonl').open('w', encoding='utf-8', newline='\n') as f:
        for ex in samples:
            with torch.inference_mode():
                batch = encode(processor, [messages_for(ex)], generation=True)
                batch = batch.to(model.device)
                tokens = model.generate(**batch, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
            raw = processor.decode(
                tokens[0, batch['input_ids'].shape[1]:],
                skip_special_tokens=True, clean_up_tokenization_spaces=False,
            ).strip()
            pred = normalize_yesno(raw)
            gold = ex['answer']
            golds.append(gold)
            preds.append(pred)
            f.write(json.dumps(dict(
                id=ex['id'], image=ex['image'], text=ex['text'],
                prompt=prompt_for(ex['text']), gold=gold, pred=pred,
                raw_pred=raw, correct=pred == gold,
            ), ensure_ascii=False) + '\n')

    metrics = json.dumps(compute_yesno_metrics(golds, preds), indent=2)
    (args.output_dir / 'metrics.json').write_text(metrics + '\n', encoding='utf-8')
    print(metrics)


if __name__ == '__main__':
    main()
