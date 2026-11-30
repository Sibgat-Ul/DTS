# Known issues

These were found by reading the code and by static checks (Python syntax
check, YAML parsing, comparison of config names with the registries). Nothing
was executed, so "expected to fail" means the code path looks broken on
reading, not that a failure was observed. Line numbers refer to the state of
the repository when this page was written.

Only S1 was fixed in the code; the other entries are documented, not fixed.

## Security

| # | Issue | Where |
|---|---|---|
| S1 | **Weights & Biases API key: scrubbed from code and history; still revoke it, since it was public.** The key used to be hard-coded in `tools/train.py`. The code now calls `wandb.login()` without a key and reads `WANDB_API_KEY` (or `~/.netrc`), as does `prototypes/ours_dir/ours_train.py`; no notebook or cell output contains a key. The git history was rewritten and force-pushed, so the key is no longer in any commit (the initial commit is now `1a61f0d`). It was publicly readable before that, and clones, forks or caches made in the meantime may still hold it, so revoke it in the W&B account settings and create a new one. | `tools/train.py` (the `wandb.login` call in `main()`); initial commit `1a61f0d` |

## Core code (`mdistiller/`, `tools/`, `configs/`)

| # | Issue | Where | Effect |
|---|---|---|---|
| C1 | `BaseTrainer` reads `self.distiller.module.temperature` in the progress message and the epoch log. `Vanilla` and the feature distillers (`AT`, `CRD`, `FITNET`, `KDSVD`, `NST`, `OFD`, `PKT`, `REVIEWKD`, `RKD`, `SP`, `VID`) have no such attribute. | `mdistiller/engine/trainer.py` (`BaseTrainer.train_iter`, `train_epoch`) | Vanilla and feature-method runs are expected to fail with `AttributeError` at the first iteration. Only `KD`, `DKD`, `MLKD`, `DTKD`, `Sonly` define it. |
| C2 | `CRDTrainer.train_iter` formats `train_meters["data_time"]`, which is not in the meters dictionary. | `mdistiller/engine/trainer.py:653` | CRD runs are expected to fail with `KeyError`. |
| C3 | Command-line defaults overwrite YAML values on every run (epochs, batch size, KD weight, base temperature, DKD alpha / beta / T, LR milestones). | `tools/train.py`, `__main__` block | A config is not reproduced as written unless the flags are passed. See [CONFIGS.md](CONFIGS.md). |
| C4 | `--lr`, `--exp_name`, `--project_name`, `--distiller_type`, `--dummy` are parsed but unused. `--dataset` only affects the LR-milestone rewrite. | `tools/train.py` | Misleading flags. |
| C5 | `--resume` uses `type=bool`; any non-empty string (including `False`) is true. | `tools/train.py` | `--resume False` resumes. |
| C6 | `main()` reads the module-level `args` (for example `args.validate_teacher`). | `tools/train.py` | The function cannot be imported and called from other code. |
| C7 | The special-case temperatures for `resnet8x4` / `wrn_16_2` set under `--use_scheduler` are overwritten a few lines later by the command-line values. | `tools/train.py`, `__main__` block | The special case has no effect outside `--reuse`. |
| C8 | Baseline and DTS runs of one config share an output folder; `--reuse` runs both into it. | `tools/train.py`, `BaseTrainer.__init__` | Checkpoints of the first run are overwritten; `worklog.txt` mixes both. |
| C9 | `best` / `student_best` are saved only when test accuracy is at least 60.0. | `BaseTrainer.train_epoch` | No best checkpoint for a run that stays below 60%. |
| C10 | With `--wandb`, `EXPERIMENT.TAG` must have at least three comma-separated parts. Failures in the W&B block are swallowed by a bare `except` and logging is silently turned off. | `tools/train.py`, `main()` | W&B may be off without a clear error. |
| C11 | `wandb` is imported at module level in `tools/train.py` and `engine/trainer.py`. | both files | `wandb` must be installed even when unused. |
| C12 | `LUMINET` reads `cfg.SOLVER.CE_WEIGHT`, `cfg.SOLVER.ALPHA`, `cfg.SOLVER.T` and `cfg.LUMINET.WARMUP`, none of which exist. | `mdistiller/distillers/LUMINET.py:48-51` | The `LUMINET` distiller cannot be constructed. |
| C13 | `SOLVER.TYPE: "ADAM"` needs `cfg.SOLVER.ADAM.*`, which is not declared. | `BaseTrainer.init_optimizer`, `engine/cfg.py` | Only SGD works. |
| C14 | The `SCHEDULER` config block is never read. DTS settings live in `SOLVER.*` keys added at runtime, so they cannot be set from YAML. | `mdistiller/engine/cfg.py` | Dead config block; DTS is configurable only from the command line. |
| C15 | `Sonly` computes the KD loss but returns cross-entropy only. | `mdistiller/distillers/Sonly.py` | Probably intended (student-only baseline); noted because the name does not say so. |
| C16 | On Tiny-ImageNet the teacher forward in `KD` is not wrapped in `torch.no_grad()`. | `mdistiller/distillers/KD.py`, `forward_train` | Extra memory and time; teacher weights are not in the optimizer, so they are not updated. |
| C17 | Only `KD` handles the torchvision-style models used for Tiny-ImageNet. | `mdistiller/distillers/` | `configs/tiny_imagenet/*/dkd.yaml` is expected to fail when unpacking the model output. |
| C18 | The Tiny-ImageNet branch builds four torchvision models with `pretrained=True` at start, which downloads ImageNet weights for all of them. | `tools/train.py`, `main()` | Slow start and network access needed. |
| C19 | `mdistiller/models/tiny_imagenet/` is an identical copy of `mdistiller/models/imagenet/` and is not imported. | `mdistiller/models/` | Dead duplicate. |
| C20 | `DynamicAugTrainer` duplicates the whole temperature logic of `DynamicTemperatureScheduler`. | `mdistiller/engine/trainer.py` | Two copies to keep in sync. |

## Configs

| # | Issue | Files |
|---|---|---|
| F1 | Unregistered distiller `KD_ours` and trainer `ours`. | `configs/imagenet/*/mlkd.yaml`, `configs/tiny_imagenet/*/mlkd.yaml` (4 files) |
| F2 | Unregistered distiller `DKD_aug` and trainer `aug`. | `configs/cifar100/dkd/resnet32x4_resnet8x4_aug.yaml` |
| F3 | Trainer `ours` is not registered. Harmless here, because `tools/train.py` forces `ls` / `ourls` for `MLKD`. | `configs/cifar100/mlkd/*.yaml` (17 files) |
| F4 | Unmodified copies of the ImageNet configs: `DATASET.TYPE` is still `imagenet`. | `configs/tiny_imagenet/*/{at,crd,mlkd,ofd,reviewkd}.yaml` |
| F5 | Long runs of trailing blank lines. | Some files in `configs/cifar100/mlkd/` |

## Sub-projects

| # | Issue | Where |
|---|---|---|
| P1 | `detection`: the forward pass tests `self.kd_args.type` (lower case), which does not exist on the config node; the branch then calls `update_temperature()` without arguments and uses an undefined `self.temperature`. The scheduler horizon is hard-coded to 30000. | `detection/model/rcnn.py:257-277`, `:53` |
| P2 | `NLP_glue_tasks/annealing_kd_glue.py`: `--max_temperature` is declared twice, so argument parsing fails at start. | lines 773 and 878 |
| P3 | Same file: `DynamicTemperatureScheduler` has no base class but calls `super().__init__(...)` with arguments; `train_with_scheduler()` builds it without arguments and is never called from `main()`. | lines 78-134, 377 |
| P4 | `NLP_glue_tasks/vanilla_kd_nlp.py` passes `log_softmax` of the teacher as the target of `kl_div`, which expects probabilities. | `vanilla_kd_nlp.py` |
| P5 | `minillm/minillm/dts_trainer.py` reads `args.initial_temperature` (the flag is `--init_temperature`) and is not imported anywhere. | `minillm/minillm/dts_trainer.py:52` |
| P6 | `tiny-transformers`: `DISTILLATION.CURVE_SHAPE` is read but not used in the cosine; the boost is always on; the cap is 1.5 instead of 1.35. `DISTILLATION.SCHEDULE` is set by `run_net.py` but has no default in `pycls/core/config.py`. | `tiny-transformers/pycls/models/distill.py:97-115` |
| P7 | `tiny-transformers/README.md` links to log files under `../logs/tiny-transformer/`, which are not in the repository (`/logs` is ignored). | `tiny-transformers/README.md` |
| P8 | `prototypes/ours_dir/ours_train.py` contains `if scheduler is None: scheduler.step()`. | line 181 |
| P9 | `prototypes/ours_dir/ours_utils/LossManager.py` is empty. `prototypes/ours_dir/models/__init__.py` points at Kaggle paths (`/kaggle/input/...`). | |
| P10 | `tools/visualizations/README.md` and `tsne.ipynb` contain absolute paths of the upstream author's machine (`/home/ssq/...`). | `tools/visualizations/` |

## Project hygiene

| # | Issue |
|---|---|
| H1 | No pinned requirements file for the core code and no record of the Python / PyTorch versions used. |
| H2 | No top-level `LICENSE`. The bundled projects carry their own licences and notices. |
| H3 | No experiment results, logs or trained weights are stored or linked. |
| H4 | The DTS rule exists in several copies that differ slightly (see the table in [DTS_METHOD.md](DTS_METHOD.md)). |
| H5 | No tests. |
