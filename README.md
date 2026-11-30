# DTS: Dynamic Temperature Scheduler for Knowledge Distillation

This repository holds the research code for **DTS** (Dynamic Temperature
Scheduler), a method that changes the distillation temperature during training
instead of keeping it fixed. In the code it is also called "ours" and "DTAD".

The temperature follows a cosine decay from an initial value towards a minimum,
with an optional boost while the student is still far behind the teacher. The
rule is small (about 20 lines) and is plugged into existing logit-distillation
losses (KD, DKD, MLKD, DTKD) without changing them. See
[docs/DTS_METHOD.md](docs/DTS_METHOD.md).

The code base is a fork of
[logit-standardization-KD](https://github.com/sunshangquan/logit-standardization-KD),
which is itself built on [mdistiller](https://github.com/megvii-research/mdistiller).
DTS was then ported, to different degrees, into several bundled sub-projects.

## Status at a glance

"Read as working" means the code path is complete on reading. Nothing was
trained or run while writing these docs.

| Part | Task | DTS integration | State |
|---|---|---|---|
| `mdistiller/` + `tools/` + `configs/` | Image classification KD (CIFAR-100, ImageNet, Tiny-ImageNet) | Yes, trainers `scheduler` and `ourls` | Main code. KD, DKD, MLKD, DTKD read as working. |
| `tiny-transformers/` | ViT distillation on CIFAR-100 | Yes, `--use_scheduler` | Read as working. |
| `minillm/` | LLM distillation (MiniLLM, GPT-2 / OPT / LLaMA) | Yes, `--use_scheduler` | Read as working; one launch script provided. |
| `detection/` | COCO detection KD (Detectron2) | Started | Unfinished; the KD branch has errors. |
| `NLP_glue_tasks/` | GLUE with Annealing-KD | Started | Unfinished; the script fails at argument parsing. |
| `CTKD/` | CTKD baseline | No | Vendored baseline, unchanged. |
| `prototypes/` | Early Kaggle prototypes of DTS | n/a | Kept for reference. |

No experiment results, logs or weights are stored in the repository.

## Repository layout

```
DTS/
├── README.md               this file
├── ORGANIZE_REPORT.md      what the last tidy-up changed, and open questions
├── setup.py                installs the `mdistiller` package
├── docs/                   detailed documentation (start with docs/README.md)
│
├── mdistiller/             core package
│   ├── distillers/         KD methods (KD, DKD, MLKD, DTKD, feature methods)
│   ├── engine/             config (cfg.py), trainers incl. DTS (trainer.py), utils
│   ├── models/             CIFAR and ImageNet model definitions
│   └── dataset/            CIFAR-100, ImageNet, Tiny-ImageNet loaders
├── tools/                  entry points
│   ├── train.py            main training script (baselines and DTS)
│   ├── eval.py             evaluate a checkpoint
│   ├── AKD.py              Annealing-KD baseline on CIFAR
│   ├── ours.py             earlier standalone DTS training loop
│   └── visualizations/     notebooks inherited from logit-standardization-KD
├── configs/                YAML experiment configs for tools/train.py
│   ├── cifar100/           per-method files + kd/, dkd/, mlkd/, dtkd/ per pair
│   ├── imagenet/           r34_r18/, r50_mv2/
│   └── tiny_imagenet/      r34_r18/, r50_mv2/
│
├── tiny-transformers/      sub-project: ViT distillation (pycls based)
├── minillm/                sub-project: LLM distillation (Microsoft MiniLLM)
├── detection/              sub-project: COCO detection KD (Detectron2)
├── CTKD/                   sub-project: CTKD baseline
├── NLP_glue_tasks/         work in progress: GLUE distillation scripts
└── prototypes/             early Kaggle prototypes (notebook + ours_dir/)
```

Folders created at run time and ignored by git: `data/`, `download_ckpts/`,
`output/`, `logs/`, `wandb/` (see
[docs/DATA_AND_WEIGHTS.md](docs/DATA_AND_WEIGHTS.md)).

## Setup

There is no pinned environment in the repository. The list below comes from the
imports of the core code.

```bash
# from the repository root, inside your own Python environment
pip install torch torchvision                      # choose the build for your CUDA
pip install yacs tensorboardX wandb tqdm numpy pandas scikit-learn matplotlib scipy pillow
pip install -e .                                   # makes `import mdistiller` work
```

Notes:

- A CUDA GPU is required; the code calls `.cuda()` unconditionally.
- `torch.load(..., weights_only=True)` is used, so PyTorch 1.13 or newer is needed.
- `wandb` must be installed even when it is not used (it is imported at module level).
- Each sub-project has its own, different requirements. See
  [docs/SUBPROJECTS.md](docs/SUBPROJECTS.md).

### Weights & Biases credentials

Logging to Weights & Biases is optional (`--wandb`). The code calls
`wandb.login()` without arguments, so the API key must come from the
environment. Use one of:

```bash
export WANDB_API_KEY=<your key>     # per shell; or put it in a local .env that you source
wandb login                         # once per machine; stores the key in ~/.netrc
```

Never write a key into a source file, a config, a notebook or a command line.
`.env` files are ignored by git. If no key is found, W&B asks for it when the
script runs in an interactive terminal; in a non-interactive job the login
fails, the script prints "Failed to use WANDB" and training continues without
W&B.

## Data and teacher weights

Paths are resolved relative to the repository root.

| What | Where | How it gets there |
|---|---|---|
| CIFAR-100 | `data/` | Downloaded automatically by torchvision on first run |
| ImageNet | `data/imagenet/{train,val}/` | Manual |
| Tiny-ImageNet | `data/tiny-imagenet-200/` | Manual |
| CIFAR teachers | `download_ckpts/cifar_teachers/<teacher>_vanilla/ckpt_epoch_240.pth` | Manual (mdistiller release) |
| Tiny-ImageNet teachers | `download_ckpts/<TEACHER>_weights.pth` | Manual (your own fine-tuned weights) |

Details and the exact folder trees are in
[docs/DATA_AND_WEIGHTS.md](docs/DATA_AND_WEIGHTS.md).

## Usage

Run everything from the repository root.

**Important:** `tools/train.py` applies its command-line defaults on top of the
YAML file. Without extra flags you get 100 epochs, batch size 128, `kd_weight`
0.9 and base temperature 2.0, whatever the YAML says. The full table is in
[docs/CONFIGS.md](docs/CONFIGS.md).

```bash
# 1. KD baseline, fixed temperature (here T = 4)
python tools/train.py --cfg configs/cifar100/kd/resnet32x4_resnet8x4.yaml --base_temp 4

# 2. KD with DTS: temperature scheduled between 2 and 4, starting at 4
python tools/train.py --cfg configs/cifar100/kd/resnet32x4_resnet8x4.yaml \
    --use_scheduler --adjust_temperature \
    --init_temperature 4 --min_temperature 2 --max_temperature 4

# 3. Baseline and DTS back to back on two fresh students
python tools/train.py --cfg configs/cifar100/kd/resnet32x4_resnet8x4.yaml --reuse --adjust_temperature

# 4. Other losses: pick another config folder
python tools/train.py --cfg configs/cifar100/dkd/resnet32x4_resnet8x4.yaml --use_scheduler
python tools/train.py --cfg configs/cifar100/mlkd/resnet32x4_resnet8x4.yaml --use_scheduler

# 5. Options: logit standardization, Weights & Biases logging, schedule shape
python tools/train.py --cfg configs/cifar100/kd/vgg13_vgg8.yaml --use_scheduler --logit_stand --wandb --curve_shape 1

# 6. Evaluate a student checkpoint
python tools/eval.py -m resnet8x4 -c output/<project>/<experiment>/student_best
```

Useful flags of `tools/train.py`:

| Flag | Default | Meaning |
|---|---|---|
| `--cfg` | (required) | YAML config file |
| `--use_scheduler` | off | Turn DTS on |
| `--init_temperature`, `--min_temperature`, `--max_temperature` | 4.0, 2.0, 4.0 | DTS start value and clamp range |
| `--adjust_temperature` | off | Enable the boost based on the teacher / student loss gap |
| `--curve_shape` | 1 | Multiplier inside the cosine; 1 means half a cosine period over training |
| `--epochs`, `--batch_size` | 100, 128 | Always override the YAML |
| `--base_temp`, `--kd_weight` | 2.0, 0.9 | Fixed temperature and KD weight for KD / DKD / MLKD; always override the YAML |
| `--logit_stand` | off | Z-score logit standardization (from the base repository) |
| `--reuse` | off | Train the baseline, then DTS, in one process |
| `--no_decay` | off | No step decay of the learning rate |
| `--validate_teacher` | off | Evaluate the teacher on the validation set before training |
| `--wandb` | off | Log to Weights & Biases (needs `WANDB_API_KEY` or `wandb login`, see Setup) |

Other entry points:

| Script | Purpose |
|---|---|
| `tools/AKD.py` | Annealing-KD baseline on CIFAR with mdistiller models |
| `tools/ours.py` | Earlier standalone DTS loop; superseded by `tools/train.py --use_scheduler` |
| `tiny-transformers/run_net.py` | ViT distillation, `--use_scheduler` for DTS |
| `minillm/scripts/opt/seqkd/ours_seqkd_1.3B_13B.sh` | MiniLLM SeqKD with DTS |

How to run the sub-projects is described in
[docs/SUBPROJECTS.md](docs/SUBPROJECTS.md).

## Configuration

Configs are [yacs](https://github.com/rbgirshick/yacs) YAML files under
`configs/`. Defaults live in `mdistiller/engine/cfg.py`. A config selects the
method (`DISTILLER.TYPE`), the teacher and student, the trainer and the solver
settings. [docs/CONFIGS.md](docs/CONFIGS.md) lists every key, every config
folder and the configs that are known not to load.

## Outputs

`tools/train.py` writes to `output/<EXPERIMENT.PROJECT>/<EXPERIMENT.TAG>/`, for
example `output/cifar100_baselines/kd,res32x4,res8x4,2,9/`. A baseline run and
a DTS run of the same config share this folder, so their checkpoints overwrite
each other; copy the folder between runs if you need both.

| File | Content |
|---|---|
| `worklog.txt` | Per-epoch metrics (appended across runs) |
| `worklog_<trainer>.txt` | Best accuracy of the run, one file per trainer name |
| `train.events/` | TensorBoard event files |
| `latest`, `student_latest` | Last checkpoint (full state / student only) |
| `epoch_N`, `student_N` | Periodic checkpoints (`LOG.SAVE_CHECKPOINT_FREQ`, default 40) |
| `best`, `student_best` | Best checkpoint, saved only once test accuracy reaches 60% |

## Results

No result tables, logs or trained weights are stored in this repository, so
none are reported here. Runs were logged to Weights & Biases under project
names such as `DTS_Finale`, `DTAD_Trials` and
`<EXPERIMENT.PROJECT>_<teacher>-><student>`. The result tables in the
sub-project READMEs (`tiny-transformers/`, `CTKD/`, `minillm/`) are the
upstream authors' numbers, not DTS results.

## Known issues

The main ones are listed here. The full list with file and line references is
in [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md).

1. **Weights & Biases API key: scrubbed from code and history; still revoke
   it, since it was public.** The code reads `WANDB_API_KEY`, and the key is in
   no commit any more (the initial commit is now `1a61f0d`), but it was
   publicly readable before the history was rewritten.
2. Command-line defaults silently override YAML values (epochs, batch size, KD
   weight, base temperature, LR milestones).
3. Vanilla and feature-distillation runs (`NONE`, `AT`, `FITNET`, `CRD`, ...)
   are expected to fail in `BaseTrainer`, which logs a `temperature` attribute
   those distillers do not have.
4. Some configs name distillers or trainers that are not registered
   (`KD_ours`, `DKD_aug`, `ours`, `aug`), and most files in
   `configs/tiny_imagenet/` still point at ImageNet.
5. The DTS code in `detection/` and `NLP_glue_tasks/` is unfinished.
6. No pinned requirements file and no top-level licence file.

## Documentation

| Document | Content |
|---|---|
| [docs/README.md](docs/README.md) | Index of the documentation |
| [docs/DTS_METHOD.md](docs/DTS_METHOD.md) | The method, its parameters, and where each copy of it lives |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Code structure, training flow, how to add a distiller |
| [docs/CONFIGS.md](docs/CONFIGS.md) | Config keys, command-line overrides, config inventory |
| [docs/DATA_AND_WEIGHTS.md](docs/DATA_AND_WEIGHTS.md) | Datasets, teacher checkpoints, output folders |
| [docs/SUBPROJECTS.md](docs/SUBPROJECTS.md) | The bundled sub-projects and how to run them |
| [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md) | Bugs and unfinished parts found while reading the code |

## Credits and licences

This repository bundles code from several projects. Each keeps its own licence
and copyright notices.

| Folder | Origin |
|---|---|
| `mdistiller/`, `tools/`, `configs/`, `detection/` | [mdistiller](https://github.com/megvii-research/mdistiller) and [logit-standardization-KD](https://github.com/sunshangquan/logit-standardization-KD); detection is based on [ReviewKD](https://github.com/dvlab-research/ReviewKD) |
| `CTKD/` | [CTKD](https://github.com/zhengli97/CTKD) with logit standardization |
| `tiny-transformers/` | [tiny-transformers](https://github.com/lkhl/tiny-transformers) (Apache-2.0, see `tiny-transformers/LICENSE`) |
| `minillm/` | [MiniLLM, Microsoft LMOps](https://github.com/microsoft/LMOps/tree/main/minillm) |
| `tools/AKD.py`, `NLP_glue_tasks/annealing_kd_glue.py` | Annealing-KD (Huawei, Apache-2.0 headers in the files) |

The repository has no top-level `LICENSE` file; see the open questions in
`ORGANIZE_REPORT.md`.
