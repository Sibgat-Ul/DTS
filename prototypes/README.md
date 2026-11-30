# Prototypes

Early versions of DTS, written for Kaggle before the method was integrated
into `mdistiller/`. They are kept for reference and are not used by the rest of
the repository. The current implementation is `DynamicTemperatureScheduler` in
`mdistiller/engine/trainer.py` (see `docs/DTS_METHOD.md`).

Both items were at the repository root before the tidy-up (`dt-scheduler.ipynb`
and `ours_dir/`).

## `dt-scheduler.ipynb`

A self-contained notebook with 13 cells and no saved outputs. It defines its
own distiller base class, a trainer, a KD loss with logit standardization (in
a class named `DTKD`) and plotting code comparing it with the scheduler. It
installs `tensorboard` and `tensorboardX` in its first cell and writes to
`./output`.

## `ours_dir/`

A script version of the same idea, to be run from inside the folder.

```
ours_dir/
├── ours_train.py            training loop with W&B logging
├── ours_utils/
│   ├── Distiller.py         LossManager and the earliest DynamicTemperatureScheduler
│   ├── LossManager.py       empty file
│   └── __init__.py
├── models/                  copy of the CTKD model zoo
│   └── __init__.py          cifar_model_dict with Kaggle checkpoint paths
└── setup.py
```

```bash
cd prototypes/ours_dir
export WANDB_API_KEY=<your key>      # or run `wandb login` once
python ours_train.py --teacher resnet32x4 --student resnet8x4
```

Things to know before running it:

- Teacher checkpoints are read from
  `/kaggle/input/cifar_teachers/pytorch/default/1/cifar_teachers/`
  (`models/__init__.py`). Change the prefix to use it elsewhere.
- CIFAR-100 is downloaded to `./data`. Checkpoints `DTAD_@<acc>.pth` and
  `trained_studentDTAD.pth` are written to the working directory.
- The W&B project is `DTAD_Trials`. The key is read from the `WANDB_API_KEY`
  environment variable or `~/.netrc`. The former `--key` flag was removed, so
  an old command that still passes `--key` stops with an argparse error. On
  Kaggle, set the variable from a Kaggle secret before calling the script.
- The temperature rule differs from the current one: it uses the logarithm of
  the loss divergence and `target = T_init * cosine * (1 + scale)`.
- `ours_train.py` line 181 has `if scheduler is None: scheduler.step()`, which
  fails if that branch is reached.
