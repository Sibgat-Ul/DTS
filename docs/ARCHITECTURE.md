# Architecture of the core code

This page covers `mdistiller/`, `tools/` and `configs/`, which form the main
image-classification code. The bundled sub-projects are separate code bases;
see [SUBPROJECTS.md](SUBPROJECTS.md).

## Package map

```
mdistiller/
├── distillers/
│   ├── __init__.py     distiller_dict: name -> class
│   ├── base.py         Distiller (base class) and Vanilla (student only)
│   ├── KD.py           Hinton KD; returns the loss divergence for DTS
│   ├── DKD.py          Decoupled KD; DTS support
│   ├── MLKD.py         Multi-Level Logit Distillation; DTS support
│   ├── DTKD.py         DTKD baseline (per-sample dynamic temperature); DTS support
│   ├── LUMINET.py      Luminet; not runnable (missing config keys)
│   ├── Sonly.py        Computes KD but trains on cross-entropy only
│   └── AT, CRD, FitNet, KDSVD, NST, OFD, PKT, ReviewKD, RKD, SP, VID
│                       feature-based methods from mdistiller
├── engine/
│   ├── __init__.py     trainer_dict: name -> class
│   ├── cfg.py          default configuration (yacs CfgNode)
│   ├── trainer.py      BaseTrainer, CRDTrainer, AugTrainer,
│   │                   DynamicTemperatureScheduler, DynamicAugTrainer
│   └── utils.py        meters, validate, LR schedule, checkpoint I/O
├── models/
│   ├── cifar/          CIFAR models and the teacher checkpoint paths
│   ├── imagenet/       ResNet and MobileNetV2 for ImageNet
│   └── tiny_imagenet/  identical copy of imagenet/, not imported
└── dataset/            cifar100.py, imagenet.py, tiny_imagenet.py
```

## Registries

Two dictionaries connect config strings to classes.

`distiller_dict` in `mdistiller/distillers/__init__.py` (`DISTILLER.TYPE`):

`NONE`, `KD`, `MLKD`, `AT`, `OFD`, `RKD`, `FITNET`, `KDSVD`, `CRD`, `NST`,
`PKT`, `SP`, `Sonly`, `VID`, `REVIEWKD`, `DKD`, `LUMINET`, `DTKD`

`trainer_dict` in `mdistiller/engine/__init__.py` (`SOLVER.TRAINER`):

| Name | Class | Use |
|---|---|---|
| `base` | `BaseTrainer` | Standard loop |
| `crd` | `CRDTrainer` | CRD (needs contrastive sample indices) |
| `ls` | `AugTrainer` | Weak + strong augmentation, used by MLKD |
| `scheduler` | `DynamicTemperatureScheduler` | DTS |
| `ourls` | `DynamicAugTrainer` | DTS + weak / strong augmentation (MLKD) |

`cifar_model_dict` in `mdistiller/models/cifar/__init__.py` maps a model name
to `(constructor, teacher checkpoint path or None)`. Models with a checkpoint
path can be used as teachers: `resnet56`, `resnet110`, `resnet32x4`,
`ResNet50`, `wrn_40_2`, `vgg13`. Student-only models: `resnet8`, `resnet14`,
`resnet20`, `resnet32`, `resnet44`, `resnet8x4`, `ResNet18`, `wrn_16_1`,
`wrn_16_2`, `wrn_40_1`, `vgg8`, `vgg11`, `vgg16`, `vgg19`, `MobileNetV2`,
`ShuffleV1`, `ShuffleV2`.

`imagenet_model_dict` provides `ResNet18`, `ResNet34`, `ResNet50`, `ResNet101`
and `MobileNetV2`.

## Training flow (`tools/train.py`)

```
parse arguments
  └─ cfg.merge_from_file(--cfg), cfg.merge_from_list(trailing opts)
  └─ apply command-line overrides on top (see CONFIGS.md)
main(cfg, resume, opts)
  ├─ optional wandb.login / wandb.init            (--wandb)
  ├─ data loaders: get_dataset(cfg), or get_dataset_strong(cfg) for MLKD
  ├─ models
  │    cifar100       teacher from cifar_model_dict + checkpoint, fresh student
  │    imagenet       torchvision-style models, pretrained teacher
  │    tiny_imagenet  torchvision models with a 200-class head; teacher from
  │                   download_ckpts/<TEACHER>_weights.pth
  ├─ distiller = distiller_dict[TYPE](student, teacher, cfg)
  ├─ optional teacher validation                   (--validate_teacher)
  ├─ distiller = DataParallel(distiller.cuda())
  └─ trainer = trainer_dict[SOLVER.TRAINER](experiment_name, distiller, loaders, cfg)
     trainer.train(resume)
```

With `--reuse`, two distillers are built on two fresh students and trained one
after the other in the same process: first the baseline trainer, then the DTS
trainer.

| Distiller | First run | Second run |
|---|---|---|
| `MLKD` | `ls` | `ourls` |
| `DTKD` | `base` | `scheduler` |
| any other | `base` (warm-up set to 5 epochs) | `scheduler` |

In `--reuse` mode the DTS temperatures are replaced for some students
(for example init 2, max 3, min 1 for `resnet8x4` and `wrn_16_2`); the values
are in the `if cfg.REUSE:` block of `main()`.

## Trainer loop (`mdistiller/engine/trainer.py`)

`BaseTrainer.train()` runs `train_epoch()` for each epoch:

1. `adjust_learning_rate`: step decay at `SOLVER.LR_DECAY_STAGES`.
2. For each batch, `train_iter()`: forward through the distiller, sum the
   returned losses, backward, optimizer step, update meters.
3. `validate()` on the validation loader.
4. `log()`: TensorBoard, optional W&B, `worklog.txt`.
5. Save `latest`, periodic and best checkpoints.

`DynamicTemperatureScheduler` overrides `train_epoch` and `train_iter`. Its
`train_iter` expects three return values from the distiller and calls
`update_temperature()` after the optimizer step. See
[DTS_METHOD.md](DTS_METHOD.md).

## Distiller interface

`Distiller` (in `base.py`) is an `nn.Module` holding `student` and `teacher`.

| Method | Purpose |
|---|---|
| `forward_train(image, target, **kwargs)` | Returns `(student_logits, losses_dict)`; DTS-capable distillers add `loss_divergence` as a third value in scheduler mode |
| `forward_test(image)` | Student logits |
| `get_learnable_parameters()` | Parameters given to the optimizer (student by default) |
| `get_extra_parameters()` | Number of extra parameters introduced by the method |
| `train(mode)` | Keeps the teacher in eval mode |

CIFAR models return `(logits, features)`. The Tiny-ImageNet path uses
torchvision models that return logits only. Only `KD.py` branches on
`cfg.DATASET.TYPE` to handle this, so `KD` is the only distiller that can run
on Tiny-ImageNet as the code stands.

## Adding a distiller that works with DTS

1. Create `mdistiller/distillers/MyKD.py` with a `Distiller` subclass. Store
   the temperature in `self.temperature` and read it in the loss.
2. In `forward_train`, compute `teacher_loss` and `student_loss`
   (cross-entropy) and return
   `logits, losses_dict, teacher_loss.item() - student_loss.item()` when
   `self.cfg.SOLVER.TRAINER == "scheduler"`; otherwise return two values.
   `KD.py` is the shortest example.
3. Register the class in `distiller_dict`.
4. Add a default config block (`CFG.MYKD = CN()` ...) in `engine/cfg.py`.
5. Add a YAML file under `configs/`.
6. If the method needs its own command-line overrides, add them in the
   `if cfg.DISTILLER.TYPE in [...]` block of `tools/train.py`.

## Other entry points

| Script | Notes |
|---|---|
| `tools/eval.py` | `-m` model name, `-c` checkpoint path or `pretrain`, `-d cifar100` or `imagenet`, `-bs` batch size. Loads `checkpoint["model"]` into the model, so pass a `student_*` file for students. |
| `tools/AKD.py` | Annealing-KD baseline. Phase 1 regresses annealed teacher logits (MSE), phase 2 trains with cross-entropy. Main flags: `--teacher`, `--student`, `--student_epochs_p1`, `--student_epochs_p2`, `--max_temperature`. Saves `student_<name>_<dataset>_best_checkpoint.tar` in the working directory. |
| `tools/ours.py` | Earlier DTS loop with its own scheduler class and hard-coded settings. Kept for reference. |
| `tools/visualizations/*.ipynb` | Figure notebooks from logit-standardization-KD. `archive/` holds an old Jupyter autosave copy. |
