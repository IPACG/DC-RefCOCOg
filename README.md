# DC-RefCOCOg

**Cross-modal counterfactual interventions for robust fine-grained vision-language perception**

Weihan Zheng, Yu Pei, Hongzhuang Wu, Cheng Cheng, and Tao Chen · ICCCV 2027

DC-RefCOCOg tests whether vision-language models can localize a valid referring expression and reject a plausible mismatch. This repository contains the benchmark construction workflow, MM-Grounding-DINO experiments for referring expression comprehension (REC), and Qwen2.5-VL-3B experiments for binary visual question answering (VQA).

![DC-RefCOCOg construction pipeline showing factual tuple extraction, text rewriting, localized FLUX inpainting, and 2-by-2 pairing](assets/pipeline.png)

*Figure 2 from the paper. The construction pairs factual and counterfactual images and expressions to create matched and mismatched examples.*

## 📦 Dataset

[DC-RefCOCOg on Hugging Face](https://huggingface.co/datasets/Johnyshd/DC-RefCOCOg)

| Split | Matched | Mismatched | Total |
| --- | ---: | ---: | ---: |
| Train | 144,012 | 127,000 | 271,012 |
| Filtered validation | 4,896 | 4,703 | 9,599 |
| Filtered test | 9,602 | 9,245 | 18,847 |

Training includes 80,512 factual pairs. Of these, 63,500 have all four image–text combinations. The factual–factual and edited–rewritten combinations are matched, while exchanging only the image or only the expression produces a mismatch. The validation and test splits use factual images paired with either factual or rewritten text.

See the [dataset guide](data/README.md) for the expected local layout, manifest formats, and split usage.

## 🗂️ Repository layout

```text
DC-RefCOCOg/
  README.md          Paper overview, figures, and reproduction links
  LICENSE            License notices
  .gitignore         Local data, weights, and generated outputs
  requirements.txt   Shared data preparation dependencies
  assets/            Figures from the paper
  data/              Dataset download and annotation formats
  configs/           Model settings, prompts, workflows, and environment profiles
  scripts/           Model training and evaluation entry points
  src/               Dataset construction and model utilities
  evaluation/        Metrics, category analysis, and qualitative comparisons
  docs/              Reproduction and construction guides
```

## 🎯 REC with MM-Grounding-DINO

Train the RefCOCOg and DC-RefCOCOg variants with `python -m scripts.run_rec train`. Score the base and fine-tuned checkpoints with `python -m scripts.run_rec eval`. See the [REC reproduction steps](docs/reproduction.md#rec).

## 💬 Binary VQA with Qwen2.5-VL-3B

Run LoRA fine-tuning with `python -m scripts.train_vqa` and yes/no evaluation with `python -m scripts.eval_vqa`. See the [VQA reproduction steps](docs/reproduction.md#vqa) for the random-negative baseline and the full DC-RefCOCOg setting.

## 📊 Reported results

All metric values are percentages. The overall results use the filtered validation and test splits.

### Overall REC (Table 5)

MM-Grounding-DINO uses a fixed score threshold of 0.5.

| Split | Fine-tuning data | Strategy | Pos. acc. | Neg. acc. | ACC-CF |
| --- | --- | --- | ---: | ---: | ---: |
| Validation | — | Pretrained | 53.19 | 32.32 | 42.96 |
| Validation | RefCOCOg | Standard FT | **73.30** | 21.03 | 47.69 |
| Validation | DC-RefCOCOg | Counterfactual FT | 55.39 | **80.42** | **67.65** |
| Test | — | Pretrained | 53.24 | 30.99 | 42.33 |
| Test | RefCOCOg | Standard FT | **74.08** | 21.27 | 48.17 |
| Test | DC-RefCOCOg | Counterfactual FT | 56.75 | **79.00** | **67.67** |

### Overall binary VQA (Table 6)

| Split | Fine-tuning data | Strategy | Accuracy | F1 (yes) | Recall (yes) | Recall (no) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Validation | — | Pretrained | 78.05 | 79.93 | 85.68 | 70.10 |
| Validation | RefCOCOg-RNS | Random-negative FT | 64.27 | 73.75 | **98.43** | 28.71 |
| Validation | DC-RefCOCOg | Counterfactual FT | **85.44** | **86.50** | 91.46 | **79.16** |
| Test | — | Pretrained | 77.97 | 79.78 | 85.32 | 70.34 |
| Test | RefCOCOg-RNS | Random-negative FT | 63.95 | 73.60 | **98.60** | 27.96 |
| Test | DC-RefCOCOg | Counterfactual FT | **84.88** | **86.03** | 91.41 | **78.10** |

### REC by intervention type (Table 7)

MM-Grounding-DINO fine-tuned on DC-RefCOCOg. Results use the filtered test split and the any-box localization rule at a score threshold of 0.5.

| Type | #Train | #Test | Pos. acc. | Neg. acc. | ACC-CF |
| --- | ---: | ---: | ---: | ---: | ---: |
| Color | 25,985 | 4,946 | 67.34 | 87.01 | 77.17 |
| Gender | 5,361 | 4,268 | 65.84 | 77.55 | 71.70 |
| Material | 2,095 | 432 | 51.85 | 81.94 | 66.90 |
| Number | 271 | 114 | 31.58 | 75.44 | 53.51 |

### Binary VQA by intervention type (Table 8)

Qwen2.5-VL-3B fine-tuned on DC-RefCOCOg. Results use the paired test set before filtering.

| Type | #Train | #Test | Accuracy | F1 (yes) | Recall (yes) | Recall (no) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Color | 25,985 | 4,828 | 89.13 | 89.42 | 91.92 | 86.33 |
| Gender | 5,361 | 4,242 | 88.38 | 88.94 | 93.49 | 83.26 |
| Material | 2,095 | 418 | 86.84 | 87.12 | 89.00 | 84.69 |
| Number | 271 | 110 | 74.55 | 78.13 | 90.91 | 58.18 |

## 🔎 Diagnostics

The [diagnostic commands](docs/reproduction.md#diagnostics) produce category-level metrics and qualitative comparisons using the protocols from Tables 7 and 8.

## 🛠️ Benchmark construction

The [construction guide](docs/construction.md) covers factual extraction, counterfactual rewriting, localized FLUX.1 Fill, review, and cross-pairing.

## 📚 Citation

```bibtex
@inproceedings{zheng2027dcrefcocog,
  title     = {Cross-modal counterfactual interventions for robust fine-grained vision-language perception},
  author    = {Zheng, Weihan and Pei, Yu and Wu, Hongzhuang and Cheng, Cheng and Chen, Tao},
  booktitle = {ICCCV},
  year      = {2027}
}
```

The REC model and factual conversion code build on [MMDetection](https://github.com/open-mmlab/mmdetection). Its Apache 2.0 terms are included in the [root license notices](LICENSE).
