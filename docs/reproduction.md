# Reproducing the paper

Run the commands from the repository root. Follow the [dataset layout](../data/README.md) before training or evaluating a model.

## REC

Run from the repository root in a Python 3.11 environment on Linux with an NVIDIA GPU. These installation commands use the CUDA 11.8 PyTorch and MMCV wheels. The [MMCV installation guide](https://mmcv.readthedocs.io/en/latest/get_started/installation.html) covers other CUDA and PyTorch combinations.

```bash
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r configs/requirements/rec.txt
python -m pip install "mmcv==2.1.0" -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.1/index.html
python -m pip install "git+https://github.com/open-mmlab/mmdetection.git@cfd5d3a985b0249de009b67d04f37263e11cdf3d"
```

Download the [MM-Grounding-DINO Swin-T Objects365 + GoldG checkpoint](https://download.openmmlab.com/mmdetection/v3.0/mm_grounding_dino/grounding_dino_swin-t_pretrain_obj365_goldg/grounding_dino_swin-t_pretrain_obj365_goldg_20231122_132602-4ea751ce.pth) into `checkpoints/`. By default the scripts load `bert-base-uncased` from Hugging Face. Pass `--bert-model` to use a local copy.

```bash
ANN=data/mdetr_annotations
IMG=data/train2014
INIT=checkpoints/grounding_dino_swin-t_pretrain_obj365_goldg_20231122_132602-4ea751ce.pth

# Standard fine-tuning
python -m scripts.run_rec train --checkpoint "$INIT" --image-dir "$IMG" \
  --train-ann "$ANN/finetune_refcocog_train_vg.json" \
  --eval-ann "$ANN/finetune_refcocog_val.json" --work-dir outputs/rec-standard

# DC-RefCOCOg fine-tuning
python -m scripts.run_rec train --checkpoint "$INIT" --image-dir "$IMG" \
  --train-ann "$ANN/train_with_negative_merged_strict_regenerated.json" \
  --eval-ann "$ANN/finetune_refcocog_val.json" --work-dir outputs/rec-dc

# Evaluate the pretrained model using CHECKPOINT="$INIT", or use a
# best_refexp_mean_precision_*.pth checkpoint from either fine-tuning run.
# Set RUN to rec-base, rec-standard, or rec-dc to keep results separate.
CHECKPOINT="$INIT"
RUN=rec-base
for SPLIT in val test; do
  python -m scripts.run_rec eval --checkpoint "$CHECKPOINT" --image-dir "$IMG" \
    --eval-ann "$ANN/finetune_c_refcocog_${SPLIT}_filtered.json" \
    --work-dir "outputs/$RUN/$SPLIT" --predictions "outputs/$RUN/$SPLIT/predictions.pkl"
done
```

Both fine-tuning recipes use seven epochs, batch size 8, AdamW with learning rate `5e-5` and weight decay `1e-4`, a frozen visual backbone, and a 0.1 learning-rate multiplier for the language encoder. The schedule warms up for 500 iterations and halves the learning rate at epochs 3, 4, and 5. Checkpoint selection uses factual validation.

REC accepts boxes with a score of at least 0.5. A positive is correct when **any** accepted box reaches IoU 0.5 with the target. A mismatch is correct when the accepted set is empty. `acc_cf` divides the total number of correct positives and negatives by the number of queries.

## VQA

Use a separate Python 3.11 environment. The archived recipe loads the base model in 4-bit NF4 for LoRA training. Use a CUDA GPU with BF16 support. Evaluation loads weights in BF16 on CUDA.

```bash
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r configs/requirements/vqa.txt

ANN=data/mdetr_annotations
IMG=data/train2014

# RefCOCOg-RNS baseline with one randomly paired negative per factual annotation
python -m scripts.train_vqa --train-ann "$ANN/finetune_refcocog_train_vg.json" \
  --image-dir "$IMG" --random-negatives --output-dir outputs/vqa-rns

# DC-RefCOCOg fine-tuning
python -m scripts.train_vqa --train-ann "$ANN/train_with_negative_merged_strict_regenerated.json" \
  --image-dir "$IMG" --output-dir outputs/vqa-dc

for SPLIT in val test; do
  # Pretrained baseline
  python -m scripts.eval_vqa --ann "$ANN/finetune_c_refcocog_${SPLIT}_filtered.json" \
    --image-dir "$IMG" --output-dir "outputs/vqa-base/$SPLIT"
  # Fine-tuned adapters
  for RUN in vqa-rns vqa-dc; do
    python -m scripts.eval_vqa --adapter "outputs/$RUN" \
      --ann "$ANN/finetune_c_refcocog_${SPLIT}_filtered.json" \
      --image-dir "$IMG" --output-dir "outputs/$RUN/$SPLIT"
  done
done
```

The default model is [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct). Pass `--model` to use local weights. Training uses LoRA rank 16, scaling 32, dropout 0.05, one epoch, batch size 1, and peak learning rate `2e-5` with 3% warm-up and cosine decay. The random-negative baseline uses seed 42 and selects captions from a different source image.

Evaluation decodes up to four new tokens with greedy generation. It writes `predictions.jsonl`, `examples.jsonl`, and `metrics.json` with accuracy, yes/no recall, and positive-class F1.

## Diagnostics

```bash
ANN=data/mdetr_annotations
IMG=data/train2014

# Table 7 protocol
python -m evaluation.rec.analyze_by_type "$ANN/finetune_c_refcocog_test_filtered.json" \
  outputs/rec-dc/test/predictions.pkl --output-prefix outputs/rec-dc/test/categories

# Table 8 protocol
python -m scripts.eval_vqa --adapter outputs/vqa-dc \
  --ann "$ANN/finetune_c_refcocog_test_new.json" --image-dir "$IMG" \
  --output-dir outputs/vqa-dc/test-paired
python -m evaluation.vqa.analyze_by_type --data-file outputs/vqa-dc/test-paired/examples.jsonl \
  --pred-file outputs/vqa-dc/test-paired/predictions.jsonl \
  --output-prefix outputs/vqa-dc/test-paired/categories
```

The category scripts assign interventions from caption differences after generation. For qualitative comparison, see `python -m evaluation.rec.compare_predictions --help` and `python -m evaluation.vqa.compare_predictions --help`. VQA visualization additionally uses `opencv-python`. Use only trusted REC prediction pickles.

## Experiment provenance

The VQA response collator was restored from a related experimental implementation because the archived training entry point referenced a missing helper. The archived predictions provide a reference for scoring and the reported tables.
