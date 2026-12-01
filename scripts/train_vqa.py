"""Fine-tune Qwen2.5-VL-3B with the paper's LoRA recipe."""

import argparse
from pathlib import Path

from configs.vqa import LORA, MAX_LENGTH, MODEL_ID, QUANTIZATION, TRAINING
from src.vqa.data import add_random_negatives, load_examples, write_jsonl
from src.vqa.model import ResponseCollator, load_processor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=MODEL_ID)
    parser.add_argument('--train-ann', type=Path, required=True)
    parser.add_argument('--image-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--random-negatives', action='store_true')
    parser.add_argument('--max-length', type=int, default=MAX_LENGTH)
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--prepare-only', action='store_true',
                        help='Write converted JSONL without loading the model.')
    args = parser.parse_args()

    train = load_examples(args.train_ann, args.image_dir.resolve())
    if args.random_negatives:
        train = add_random_negatives(train)
    print(f'Training examples: {len(train):,}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.prepare_only:
        write_jsonl(args.output_dir / 'train.jsonl', train)
        return

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration, Trainer, TrainingArguments,
    )

    processor = load_processor(args.model, local_files_only=args.local_files_only)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map='auto',
        local_files_only=args.local_files_only,
        quantization_config=BitsAndBytesConfig(
            bnb_4bit_compute_dtype=torch.bfloat16,
            **QUANTIZATION,
        ),
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model = get_peft_model(model, LoraConfig(**LORA))
    model.print_trainable_parameters()
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.output_dir),
            **TRAINING,
        ),
        train_dataset=train,
        data_collator=ResponseCollator(processor, args.max_length),
    )
    result = trainer.train()
    trainer.save_model()
    trainer.save_metrics('train', result.metrics)
    processor.save_pretrained(args.output_dir)


if __name__ == '__main__':
    main()
