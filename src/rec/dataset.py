# Copyright (c) OpenMMLab. All rights reserved.
"""MMDetection dataset adapter for paired REC."""

from pathlib import Path

from mmdet.datasets import BaseDetDataset
from mmdet.registry import DATASETS

from .annotations import load_annotations


@DATASETS.register_module()
class DCRefCOCOgDataset(BaseDetDataset):
    def load_data_list(self):
        images, _, instances = load_annotations(self.ann_file)
        return [
            dict(
                img_path=str(Path(self.data_prefix['img']) / img['file_name']),
                img_id=img['id'],
                height=img['height'],
                width=img['width'],
                dataset_mode=img['dataset_name'],
                text=img['caption'],
                custom_entities=False,
                tokens_positive=-1,
                instances=instances[img['id']],
            )
            for img in images
        ]
