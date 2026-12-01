"""Train or evaluate MM-Grounding-DINO using the paper settings."""

import argparse
from copy import deepcopy
from pathlib import Path

from configs import rec as paper


def build_config(args):
    model = deepcopy(paper.model)
    model['language_model']['name'] = args.bert_model
    train_pipeline = deepcopy(paper.train_pipeline)
    for transform in train_pipeline:
        if transform['type'] == 'RandomSamplingNegPos':
            transform['tokenizer_name'] = args.bert_model

    work_dir = str(args.work_dir.resolve())
    ann_file = str(args.eval_ann.resolve())
    img_dir = str(args.image_dir.resolve())
    training = args.command == 'train'
    eval_dataloader = dict(
        batch_size=1,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        sampler=dict(type='DefaultSampler', shuffle=False),
        dataset=dict(
            type='DCRefCOCOgDataset',
            ann_file=ann_file,
            data_prefix=dict(img=img_dir),
            pipeline=paper.test_pipeline,
            test_mode=True,
            return_classes=True,
        ),
    )
    config = dict(
        default_scope='mmdet',
        model=model,
        work_dir=work_dir,
        load_from=args.checkpoint,
        launcher='none',
        env_cfg=dict(
            cudnn_benchmark=False,
            mp_cfg=dict(mp_start_method='spawn', opencv_num_threads=0),
        ),
    )
    if not training:
        # One fixed operating point is used for all model variants in Table 5.
        config.update(
            test_cfg=dict(type='TestLoop'),
            test_dataloader=eval_dataloader,
            test_evaluator=[dict(type='DCRefCOCOgMetric', ann_file=ann_file)],
        )
        if args.predictions:
            args.predictions.parent.mkdir(parents=True, exist_ok=True)
            config['test_evaluator'].append(
                dict(type='DumpDetResults', out_file_path=str(args.predictions))
            )
        return config

    config.update(
        train_dataloader=dict(
            batch_size=8,
            num_workers=args.workers,
            persistent_workers=args.workers > 0,
            sampler=dict(type='DefaultSampler', shuffle=True),
            dataset=dict(
                type='ODVGDataset',
                ann_file=str(args.train_ann.resolve()),
                data_prefix=dict(img=img_dir),
                filter_cfg=dict(filter_empty_gt=False),
                pipeline=train_pipeline,
                return_classes=True,
            ),
        ),
        val_dataloader=eval_dataloader,
        val_evaluator=dict(type='RefExpMetric', ann_file=ann_file, iou_thrs=0.5),
        val_cfg=dict(type='ValLoop'),
        train_cfg=paper.train_cfg,
        optim_wrapper=paper.optim_wrapper,
        param_scheduler=paper.param_scheduler,
        auto_scale_lr=dict(enable=False),
        default_hooks=dict(
            checkpoint=dict(type='CheckpointHook', interval=1,
                            save_best='refexp/mean_precision'),
            logger=dict(type='LoggerHook', interval=50),
        ),
    )
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['train', 'eval'])
    parser.add_argument('--image-dir', type=Path, required=True)
    parser.add_argument('--eval-ann', type=Path, required=True,
                        help='Factual validation for training, filtered DC-RefCOCOg for eval.')
    parser.add_argument('--train-ann', type=Path, help='ODVG JSONL training manifest.')
    parser.add_argument('--checkpoint', required=True, help='Path or URL to a checkpoint.')
    parser.add_argument('--bert-model', default='bert-base-uncased')
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, help='Optional evaluation output ending in .pkl.')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()

    if args.command == 'train' and args.train_ann is None:
        parser.error('--train-ann is required for training')
    if not args.image_dir.is_dir():
        parser.error(f'Image directory does not exist: {args.image_dir}')
    for manifest in (args.eval_ann, args.train_ann):
        if manifest is not None and not manifest.is_file():
            parser.error(f'Annotation file does not exist: {manifest}')
    if args.workers < 0:
        parser.error('--workers must be nonnegative')
    if args.predictions and args.predictions.suffix not in {'.pkl', '.pickle'}:
        parser.error('--predictions must end in .pkl or .pickle')

    from mmengine.config import Config
    from mmengine.runner import Runner
    from mmdet.utils import register_all_modules

    register_all_modules()
    from evaluation.rec import metric  # noqa: F401
    from src.rec import dataset  # noqa: F401

    runner = Runner.from_cfg(Config(build_config(args)))
    if args.command == 'train':
        runner.train()
    else:
        runner.test()


if __name__ == '__main__':
    main()
