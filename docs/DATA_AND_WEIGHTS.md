# Data, weights and outputs

Nothing in this page is stored in git. All the folders below are listed in
`.gitignore`. The core code locates them relative to the installed package
(`mdistiller/../`), which is the repository root when the package is installed
with `pip install -e .`.

## Layout expected by the core code

```
DTS/
├── data/
│   ├── cifar-100-python/            created by torchvision (automatic download)
│   ├── imagenet/
│   │   ├── train/<class>/*.JPEG
│   │   └── val/<class>/*.JPEG
│   └── tiny-imagenet-200/
│       ├── train/<wnid>/images/*.JPEG
│       ├── val/images/*.JPEG
│       ├── val/val_annotations.txt
│       └── test/images/*.JPEG
├── download_ckpts/
│   ├── cifar_teachers/
│   │   ├── resnet56_vanilla/ckpt_epoch_240.pth
│   │   ├── resnet110_vanilla/ckpt_epoch_240.pth
│   │   ├── resnet32x4_vanilla/ckpt_epoch_240.pth
│   │   ├── ResNet50_vanilla/ckpt_epoch_240.pth
│   │   ├── wrn_40_2_vanilla/ckpt_epoch_240.pth
│   │   └── vgg13_vanilla/ckpt_epoch_240.pth
│   ├── ResNet34_weights.pth         Tiny-ImageNet teacher (state dict)
│   └── ResNet50_weights.pth         Tiny-ImageNet teacher (state dict)
└── output/
    └── <EXPERIMENT.PROJECT>/<EXPERIMENT.TAG>/   training outputs
```

## Datasets

| Dataset | `DATASET.TYPE` | Source | Notes |
|---|---|---|---|
| CIFAR-100 | `cifar100` | Downloaded by torchvision into `data/` | Needs network access on the first run |
| ImageNet | `imagenet` | Manual | Standard `ImageFolder` layout |
| Tiny-ImageNet | `tiny_imagenet` | Manual; the standard `tiny-imagenet-200` archive | Loader needs `pandas` and `scikit-learn`; only the `KD` distiller handles its models |

## Teacher checkpoints

**CIFAR-100.** The paths are fixed in `mdistiller/models/cifar/__init__.py`.
The files are the standard mdistiller teachers (`cifar_teachers.tar` from the
mdistiller release page), extracted into `download_ckpts/`. Each file is a
dictionary with a `"model"` key.

**ImageNet.** Teachers are built with `pretrained=True`, so the weights are
downloaded by the model code on first use.

**Tiny-ImageNet.** `tools/train.py` builds torchvision models with
`pretrained=True` (ImageNet weights are downloaded), replaces the classifier by
a 200-class layer and then loads the teacher's state dict from
`download_ckpts/<TEACHER>_weights.pth`. These fine-tuned teacher weights are
not provided anywhere in the repository and have to be produced separately.

## Outputs of `tools/train.py`

Folder: `<LOG.PREFIX>/<EXPERIMENT.PROJECT>/<name>/`, where `LOG.PREFIX` is
`./output` (relative to the working directory, so run from the repository
root) and `<name>` is `EXPERIMENT.NAME`, or `EXPERIMENT.TAG` when the name is
empty, followed by any trailing `KEY VALUE` options given on the command line.

| File | Content |
|---|---|
| `train.events/` | TensorBoard scalars: train and test accuracy, losses, `temp`, `lr` |
| `worklog.txt` | The same values per epoch, as text (appended) |
| `worklog_<trainer>.txt` | `best_acc` at the end of the run |
| `latest` | Full state: epoch, distiller, optimizer, best accuracy. Used by `--resume` |
| `student_latest` | `{"model": student_state_dict}` |
| `epoch_N`, `student_N` | The same, every `LOG.SAVE_CHECKPOINT_FREQ` epochs (default 40) |
| `best`, `student_best` | Written when a new best test accuracy is at least 60.0 |

Because the folder name does not include the trainer, a baseline run and a DTS
run of the same config write to the same folder. In `--reuse` mode the second
(DTS) run overwrites the checkpoints of the first.

## Outputs of the other scripts

| Script | Writes |
|---|---|
| `tools/AKD.py` | `student_<student>_<dataset>_best_checkpoint.tar` in the working directory; CIFAR in `./data` |
| `tools/ours.py` | `./output/DTS_best.pth`; CIFAR in `./data` |
| `prototypes/ours_dir/ours_train.py` | `DTAD_@<acc>.pth` and `trained_studentDTAD.pth` in the working directory; CIFAR in `./data` |

## Sub-projects

Each sub-project keeps its data and outputs inside its own folder.

| Sub-project | Data | Weights | Outputs |
|---|---|---|---|
| `tiny-transformers/` | `tiny-transformers/data/cifar-100-python/` | Teacher at `work_dirs/r-56_c100/model.pyth` (train it first) | `tiny-transformers/work_dirs/<config name>/` |
| `minillm/` | `minillm/data/`, `minillm/processed_data/` | `minillm/checkpoints/` | `minillm/results/` |
| `CTKD/` | Path set in `CTKD/dataset/cifar100.py` | `CTKD/save/models/` | `CTKD/save/` |
| `detection/` | `detection/datasets/` (COCO) | `detection/pretrained/` | `detection/output/` |

## Weights & Biases

`--wandb` logs to W&B. The project name is
`<EXPERIMENT.PROJECT>_<tag 2>-><tag 3>` and the run name is
`<tag 1>: <trainer> + ls:<logit_stand>`, where the tags are the comma-separated
parts of `EXPERIMENT.TAG`. The tag therefore needs at least three parts.
Credentials are read from the `WANDB_API_KEY` environment variable or from
`~/.netrc` (`wandb login`); see "Environment variables" in
[CONFIGS.md](CONFIGS.md).
