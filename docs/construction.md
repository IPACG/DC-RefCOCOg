# Benchmark construction

Run these commands from the repository root. To train and evaluate from prepared manifests, follow the [reproduction guide](reproduction.md).

```bash
python -m pip install -r requirements.txt
ANN=data/mdetr_annotations
IMG=data/train2014
WORK=outputs/construction
FACTUAL="$ANN/finetune_refcocog_train_vg.json"

python -m src.construction.extract --input "$ANN/finetune_refcocog_train.json" --output "$FACTUAL"
```

The output index is zero-based over the factual ODVG rows in file order. Keep this order when creating rewrites, masks, and edited images.

## Text rewriting and review

Set `DEEPSEEK_API_KEY` in the environment before running the rewrite stage.

```bash
python -m src.construction.rewrite --factual "$FACTUAL" --output "$WORK/rewrites.jsonl"
```

The script uses the `deepseek-chat` alias and temperature 0.7 with a prompt based on Appendix A. The original backend revision was unrecorded. Each JSONL row has `index`, `caption`, and `phrase`. Rerunning against the same factual manifest skips completed indices. Use `--start` and `--stop` to process a range.

Review the candidates before image editing. Retain changes that affect a single target attribute or the target entity, preserve spatial language and unrelated context, and maintain alignment between the caption and target phrase. Save the retained rows to `approved-text.jsonl`. When a target phrase is discontinuous or appears more than once, supply `tokens_positive` as explicit half-open character spans in the rewritten caption. Final training grids use the strict screened list and pass an image-side and cross-modal review.

## Localized image editing and pairing

Start a [ComfyUI](https://github.com/Comfy-Org/ComfyUI) server with FLUX.1 Fill. The [FLUX.1 Fill API workflow](../configs/construction/flux_fill_workflow.json) expects `flux1-fill-dev.safetensors`, `ae.safetensors`, `clip_l.safetensors`, and `t5xxl_fp16.safetensors` in the model directories used by their loader nodes. The workflow uses 20 Euler steps, the simple scheduler, FluxGuidance 3.5, sampler CFG 8, and denoising strength 1.0. The target box is filled with 255 in the green channel and the background is 0. The release script uses `seed + index` for repeatable reruns with the selected seed.

```bash
python -m src.construction.inpaint --factual "$FACTUAL" --approved "$WORK/approved-text.jsonl" \
  --image-dir "$IMG" --output-dir "$IMG/edited"
```

Inspect the edited images for a valid visual match to the rewritten caption and for unwanted background changes. Save the rows whose images pass this review to `approved-grids.jsonl`.

```bash
python -m src.construction.pairs --factual "$FACTUAL" --approved "$WORK/approved-grids.jsonl" \
  --image-dir "$IMG" --edited-dir "$IMG/edited" \
  --output "$ANN/train_with_negative_merged_strict_regenerated.json"
```

This writes all factual positives, one edited positive per approved grid, then the two mismatches for each grid. Mismatches have empty `regions` arrays. Factual positives without approved grids remain in training.

## Evaluation filtering

For the paper's validation and test scores, use the filtered manifests. They also contain caption and token-span revisions for some retained pairs. To apply exclusion decisions to your own paired MDETR-style manifest, provide one negative query ID per line for unchanged or positional rewrites. Apply any caption or span revisions to the input first. The filter keeps all factual positives.

```bash
python -m src.construction.filter_eval --input "$ANN/finetune_c_refcocog_test_new.json" \
  --exclude-ids "$WORK/excluded-test-ids.txt" \
  --output "$WORK/finetune_c_refcocog_test_filtered.json"
```
