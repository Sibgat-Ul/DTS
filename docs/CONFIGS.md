# Configuration

The core code is configured in three layers, applied in this order:

1. Defaults in `mdistiller/engine/cfg.py`.
2. The YAML file given with `--cfg`, then any trailing `KEY VALUE` pairs.
3. Command-line flags of `tools/train.py`, which are written into the config
   **after** the YAML and therefore win.

Layer 3 is the part that surprises people, so it comes first.

## What the command line overrides

These assignments happen on every run of `tools/train.py`, whether or not the
flag was typed. When the flag is absent, its default is used.

| Config key | Set from | Default | Condition |
|---|---|---|---|
| `SOLVER.EPOCHS` | `--epochs` | 100 | always |
| `SOLVER.BATCH_SIZE` | `--batch_size` | 128 | always |
| `SOLVER.LR_DECAY_STAGES` | computed: 62.5%, 75%, 87.5% of `--epochs` | `[62, 75, 87]` | when `--dataset` is `cifar100` (its default); `[]` with `--no_decay` |
| `KD.LOSS.KD_WEIGHT` | `--kd_weight` | 0.9 | `DISTILLER.TYPE` is `KD` or `MLKD` |
| `KD.TEMPERATURE` | `--base_temp` | 2.0 | `DISTILLER.TYPE` is `KD` or `MLKD` |
| `DKD.ALPHA` | `1.0 * --kd_weight` | 0.9 | `DISTILLER.TYPE` is `DKD` |
| `DKD.BETA` | `8.0 * --kd_weight` | 7.2 | `DISTILLER.TYPE` is `DKD` |
| `DKD.T` | `--base_temp` | 2.0 | `DISTILLER.TYPE` is `DKD` |
| `EXPERIMENT.LOGIT_STAND` | `--logit_stand` | False | always |
| `LOG.WANDB` | `--wandb` | False | always |
| `SOLVER.TRAINER` | `scheduler` with `--use_scheduler`; for `MLKD` always `ls`, or `ourls` with `--use_scheduler` | from YAML | see left |
| `SOLVER.INIT_TEMPERATURE`, `MIN_TEMPERATURE`, `MAX_TEMPERATURE` | `--init_temperature`, `--min_temperature`, `--max_temperature` | 4.0, 2.0, 4.0 | always |
| `SOLVER.ADJUST_TEMPERATURE` | `--adjust_temperature` | False | always |
| `SOLVER.CURVE_SHAPE` | `--curve_shape` | 1 | always |
| `REUSE` | `--reuse` | False | always |

Consequences:

- To reproduce a YAML as written (for example 240 epochs, batch 64, `T = 4`),
  pass `--epochs 240 --batch_size 64 --base_temp 4` explicitly.
- The per-pair `BETA` values in `configs/cifar100/dkd/` are replaced by
  `8 * kd_weight`.
- The learning rate is **not** overridden: `--lr` is parsed but never used, so
  `SOLVER.LR` comes from the YAML.
- `--dataset` only controls the LR-milestone rewrite. The dataset that is
  actually loaded is `DATASET.TYPE` from the YAML. For ImageNet or
  Tiny-ImageNet configs pass `--dataset imagenet` (any value other than
  `cifar100`) to keep the YAML milestones.
- `--exp_name`, `--project_name`, `--distiller_type` and `--dummy` are parsed
  but not used.
- `--resume` is declared with `type=bool`, so any non-empty value, including
  `False`, turns it on. Leave it out to start fresh.

Trailing options use yacs syntax and must refer to existing keys, for example:

```bash
python tools/train.py --cfg configs/cifar100/kd/vgg13_vgg8.yaml SOLVER.LR 0.025 LOG.SAVE_CHECKPOINT_FREQ 20
```

They are also appended to the output folder name.

## Environment variables

Secrets are not part of the config files. They are read from the environment.

| Variable | Used by | Meaning |
|---|---|---|
| `WANDB_API_KEY` | `tools/train.py --wandb`, `prototypes/ours_dir/ours_train.py`, `tools/ours.py` | Weights & Biases API key. `wandb.login()` is called without arguments and reads this variable, or `~/.netrc` as written by `wandb login`. |
| `WANDB_DISABLED` | `minillm/scripts/` | Set to `True` by the MiniLLM training scripts to turn W&B off; the MiniLLM Python code does not call W&B itself. |

```bash
export WANDB_API_KEY=<your key>
python tools/train.py --cfg configs/cifar100/kd/vgg13_vgg8.yaml --use_scheduler --wandb
```

Without `--wandb`, `tools/train.py` does not contact W&B and needs no key.
With `--wandb` but no key, W&B asks for the key when the script runs in an
interactive terminal; in a non-interactive job the login fails,
"Failed to use WANDB" is printed and the run continues without W&B. Do not
put a key in a YAML file, a script or a notebook; `.env` files are ignored by
git.

## Default keys (`mdistiller/engine/cfg.py`)

| Section | Keys and defaults |
|---|---|
| `EXPERIMENT` | `PROJECT` "distill", `NAME` "", `TAG` "default", `LOGIT_STAND` False |
| `DATASET` | `TYPE` "cifar100", `NUM_WORKERS` 2, `TEST.BATCH_SIZE` 128 |
| `DISTILLER` | `TYPE` "NONE", `TEACHER` "ResNet50", `STUDENT` "resnet32" |
| `SOLVER` | `TRAINER` "base", `BATCH_SIZE` 64, `EPOCHS` 240, `LR` 0.05, `LR_DECAY_STAGES` [150, 180, 210], `LR_DECAY_RATE` 0.1, `WEIGHT_DECAY` 1e-4, `MOMENTUM` 0.9, `TYPE` "SGD", `CURVE_SHAPE` 1 |
| `LOG` | `TENSORBOARD_FREQ` 500, `SAVE_CHECKPOINT_FREQ` 40, `PREFIX` "./output", `WANDB` False |
| `KD` | `TEMPERATURE` 2, `LOSS.CE_WEIGHT` 0.1, `LOSS.KD_WEIGHT` 0.9, `WARMUP` 20 |
| `DKD` | `CE_WEIGHT` 1, `ALPHA` 1, `BETA` 8, `T` 4, `WARMUP` 20 |
| `DTKD` | `ALPHA` 3, `BETA` 1, `CE_WEIGHT` 1, `T` 4, `WARMUP` 20 |
| `AT`, `RKD`, `FITNET`, `KDSVD`, `OFD`, `NST`, `PKT`, `SP`, `VID`, `CRD`, `REVIEWKD` | Method-specific blocks from mdistiller |
| `SCHEDULER` | `INITIAL_TEMPERATURE` 4.0, `MIN_TEMPERATURE` 2.0, `MAX_TEMPERATURE` 4.0. **Not read by any code**; DTS uses the `SOLVER.*_TEMPERATURE` keys set by `tools/train.py` |

Keys used by the code but not declared in `cfg.py`:

| Key | Status |
|---|---|
| `SOLVER.INIT_TEMPERATURE`, `SOLVER.MIN_TEMPERATURE`, `SOLVER.MAX_TEMPERATURE`, `SOLVER.ADJUST_TEMPERATURE`, `REUSE` | Added at runtime by `tools/train.py`; cannot be set in a YAML file |
| `SOLVER.ADAM.*` | Needed for `SOLVER.TYPE: "ADAM"`; missing, so only SGD works |
| `LUMINET.*`, `SOLVER.CE_WEIGHT`, `SOLVER.ALPHA`, `SOLVER.T` | Needed by the `LUMINET` distiller; missing |

## Config inventory

All 98 YAML files parse and use only declared keys. The table lists what each
folder holds and what does not match the registries (checked statically, not by
running).

| Folder | Files | Method | Notes |
|---|---|---|---|
| `configs/cifar100/` | 13 | `at`, `crd`, `fitnet`, `kd`, `kdsvd`, `nst`, `ofd`, `pkt`, `reviewkd`, `rkd`, `sp`, `vanilla`, `vid` | resnet32x4 → resnet8x4, except `kd.yaml` (wrn_40_2 → ShuffleV1). See the note on `BaseTrainer` below. |
| `configs/cifar100/kd/` | 17 | `KD` | One file per teacher → student pair. Main configs for DTS. |
| `configs/cifar100/dkd/` | 14 | `DKD` | `resnet32x4_resnet8x4_aug.yaml` uses the unregistered distiller `DKD_aug` and trainer `aug`. |
| `configs/cifar100/mlkd/` | 17 | `MLKD` | YAML trainer is `ours` (unregistered), but `tools/train.py` replaces it with `ls` / `ourls`, so these work. 480 or 960 epochs in the YAML. |
| `configs/cifar100/dtkd/` | 11 | `DTKD` | Project name `DTKD_Final`. |
| `configs/imagenet/r34_r18/` | 6 | `at`, `crd`, `dkd`, `kd`, `mlkd`, `reviewkd` | `mlkd.yaml` uses the unregistered distiller `KD_ours` and trainer `ours`. |
| `configs/imagenet/r50_mv2/` | 7 | the same plus `ofd` | `mlkd.yaml`: same problem. |
| `configs/tiny_imagenet/r34_r18/` | 6 | the same as ImageNet | Only `kd.yaml` and `dkd.yaml` set `DATASET.TYPE: tiny_imagenet`. The others are unmodified ImageNet copies. |
| `configs/tiny_imagenet/r50_mv2/` | 7 | the same as ImageNet | Same as above. |

Notes:

- The feature-method and vanilla configs use trainer `base` (or `crd`), which
  logs a `temperature` attribute that these distillers do not have. They are
  expected to fail at the first iteration. See [KNOWN_ISSUES.md](KNOWN_ISSUES.md).
- On Tiny-ImageNet only `kd.yaml` matches the code: `KD` is the only distiller
  with a branch for torchvision-style models.

## Pair naming

Config file names are `<teacher>_<student>.yaml`. `EXPERIMENT.TAG` is a
comma-separated string such as `kd,res32x4,res8x4,2,9`: method, teacher,
student, then free fields. The first three parts are used for the W&B project
and run names, and the whole tag is the output folder name.

## Sub-project configs

The sub-projects have their own config systems, described in
[SUBPROJECTS.md](SUBPROJECTS.md):

- `tiny-transformers/configs/` (pycls YAML, plus flags of `run_net.py`)
- `detection/configs/` (Detectron2 YAML)
- `minillm/scripts/` (shell scripts that pass command-line options)
- `CTKD/scripts/` (shell scripts)
