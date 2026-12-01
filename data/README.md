# DC-RefCOCOg data

[DC-RefCOCOg on Hugging Face](https://huggingface.co/datasets/Johnyshd/DC-RefCOCOg)

Place the downloaded images and annotation files under this directory. See the [reproduction guide](../docs/reproduction.md) for commands and the [main README](../README.md) for split counts.

The reproduction commands use the following layout and the filenames from the experiment. Supply your own paths if the dataset is stored elsewhere. Ensure all relative image paths in the manifests resolve under `train2014/`, including the paths to edited training images.

```text
data/
  train2014/
  mdetr_annotations/
    finetune_refcocog_train_vg.json
    train_with_negative_merged_strict_regenerated.json
    finetune_refcocog_val.json
    finetune_c_refcocog_val_filtered.json
    finetune_c_refcocog_test_filtered.json
    finetune_c_refcocog_test_new.json
```

- The two training manifests use ODVG JSON Lines despite their archived `.json` extension. Each row contains `filename`, `width`, `height`, and `grounding`. The grounding record holds `caption` and `regions`, with `xyxy` boxes for matched pairs and empty regions for mismatches.
- Evaluation uses MDETR-style COCO JSON. Each `images` entry identifies an image–expression query by `id` and provides `file_name`, `caption`, image dimensions, and `dataset_name`. The linked `annotations` entry provides a box in `xywh` format or marks a mismatch with `category_id: -1`.
- Use the filtered splits for Tables 5 and 6 and for the REC analysis in Table 7. Table 8 uses the 19,204-example pre-filter test set, `finetune_c_refcocog_test_new.json`, with adjacent positive–negative pairs.
