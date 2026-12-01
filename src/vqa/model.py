"""Shared Qwen chat formatting and response-only supervision."""

import json

from .data import prompt_for


def load_processor(model_path, adapter_path=None, *, local_files_only=False):
    from transformers import AutoProcessor

    processor_path = model_path
    options = {}
    if adapter_path and any(
        (adapter_path / name).is_file()
        for name in ('processor_config.json', 'preprocessor_config.json')
    ):
        processor_path = str(adapter_path)
        tokenizer_config = adapter_path / 'tokenizer_config.json'
        if tokenizer_config.is_file():
            saved = json.loads(tokenizer_config.read_text(encoding='utf-8'))
            if isinstance(saved.get('extra_special_tokens'), list):
                # Transformers 5 saves a list here. The 4.x loader expects a
                # name-to-token mapping, and tokenizer.json already has the tokens.
                options['extra_special_tokens'] = {}
    processor = AutoProcessor.from_pretrained(
        processor_path, local_files_only=local_files_only, **options
    )
    processor.tokenizer.padding_side = 'right'
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    return processor


def messages_for(example):
    return [{
        'role': 'user',
        'content': [
            {'type': 'image', 'image': example['image']},
            {'type': 'text', 'text': prompt_for(example['text'])},
        ],
    }]


def encode(processor, conversations, *, generation):
    from qwen_vl_utils import process_vision_info

    texts = []
    images = []
    for messages in conversations:
        texts.append(processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=generation
        ))
        image_inputs, _ = process_vision_info(messages)
        images.extend(image_inputs)
    return processor(text=texts, images=images, padding=True, return_tensors='pt')


class ResponseCollator:
    def __init__(self, processor, max_length):
        self.processor = processor
        self.max_length = max_length

    def __call__(self, examples):
        prompts = [messages_for(example) for example in examples]
        conversations = [
            prompt + [{'role': 'assistant', 'content': example['answer']}]
            for prompt, example in zip(prompts, examples)
        ]
        batch = encode(self.processor, conversations, generation=False)
        if batch['input_ids'].shape[1] > self.max_length:
            raise ValueError('Image-plus-text input exceeds --max-length. Increase the limit.')
        prompt_batch = encode(self.processor, prompts, generation=True)
        labels = batch['input_ids'].clone()
        labels[batch['attention_mask'] == 0] = -100
        for index, size in enumerate(prompt_batch['attention_mask'].sum(dim=1).tolist()):
            labels[index, :size] = -100
        batch['labels'] = labels
        return batch
