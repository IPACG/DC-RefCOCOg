"""Qwen2.5-VL-3B model, LoRA training recipe, and decoding defaults."""

MODEL_ID = 'Qwen/Qwen2.5-VL-3B-Instruct'
MAX_LENGTH = 1024
MAX_NEW_TOKENS = 4

QUANTIZATION = dict(
    load_in_4bit=True,
    bnb_4bit_quant_type='nf4',
    bnb_4bit_use_double_quant=True,
)

LORA = dict(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias='none',
    task_type='CAUSAL_LM',
    target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
)

TRAINING = dict(
    per_device_train_batch_size=1,
    num_train_epochs=1,
    learning_rate=2e-5,
    lr_scheduler_type='cosine',
    warmup_ratio=0.03,
    bf16=True,
    optim='paged_adamw_8bit',
    logging_steps=50,
    logging_first_step=True,
    save_steps=10000,
    save_total_limit=2,
    remove_unused_columns=False,
    report_to=[],
)
