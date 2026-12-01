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

Percentages are from Tables 5 and 6 of the paper.

| Task | Setting | Validation | Test |
| --- | --- | ---: | ---: |
| REC `acc_cf` | Pretrained | 42.96 | 42.33 |
| REC `acc_cf` | RefCOCOg fine-tuning | 47.69 | 48.17 |
| REC `acc_cf` | DC-RefCOCOg fine-tuning | 67.65 | 67.67 |
| VQA accuracy | Pretrained | 78.05 | 77.97 |
| VQA accuracy | RefCOCOg-RNS fine-tuning | 64.27 | 63.95 |
| VQA accuracy | DC-RefCOCOg fine-tuning | 85.44 | 84.88 |

### Qualitative comparison

**Referring expression comprehension (Figure 4a)**

![REC examples comparing ground truth and model predictions from pretrained, RefCOCOg fine-tuned, and DC-RefCOCOg fine-tuned MM-Grounding-DINO](assets/qualitative-rec.png)

Green boxes mark ground truth. Blue boxes mark predictions.

**Binary visual question answering (Figure 4b)**

![Binary VQA examples showing yes or no responses from pretrained, RefCOCOg-RNS fine-tuned, and DC-RefCOCOg fine-tuned Qwen2.5-VL-3B](assets/qualitative-vqa.png)

Check marks and crosses indicate correct and incorrect responses.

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
