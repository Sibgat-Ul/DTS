# DTS notes for tiny-transformers

`README.md` in this folder is the upstream one (logit-standardization-KD's
version of lkhl/tiny-transformers). This file lists what was added for DTS.
The project overview is in `../docs/SUBPROJECTS.md`.

## What changed

The list was made by reading the code in this folder. It was not compared
line by line with the upstream repository, so some of these items may come
from the base fork.

| File | Change |
|---|---|
| `run_net.py` | New flags: `--epochs`, `--use_scheduler`, `--use_inter`, `--inter_weight`, `--kd_weight`, `--extra_kd_weight`, `--min_temp`, `--max_temp`, `--init_temp`, `--logit_stand`, `--curve_shape`, `--n_gpu`. They are written into the config after the YAML is loaded. |
| `pycls/core/config.py` | New keys `TEMPERATURE.INIT` (4), `TEMPERATURE.MAX` (8), `TEMPERATURE.MIN` (1), `DISTILLATION.CURVE_SHAPE` (1). |
| `pycls/models/distill.py` | `DistillationWrapper.update_temperature()` and `get_temperature()`; `guidance_loss()` now takes `epoch` and `target`, computes the loss divergence and updates the temperature when the scheduler is on. |
| `pycls/core/trainer.py` | Passes `cur_epoch + 1` and the labels to `guidance_loss()`. |

## Running

Run from inside this folder.

```bash
# teacher (once)
python run_net.py --mode train --cfg configs/resnet/r-56_c100.yaml

# student with DTS
python run_net.py --mode train --cfg configs/deit/deit-ti_c100_KD_ours.yaml \
    --use_scheduler --init_temp 6 --min_temp 2 --max_temp 6
```

| Flag | Default | Config key it overwrites |
|---|---|---|
| `--epochs` | 100 | `OPTIM.MAX_EPOCH` |
| `--use_scheduler` | off | `DISTILLATION.SCHEDULE` |
| `--logit_stand` | off | `DISTILLATION.LOGIT_STANDARD` |
| `--kd_weight` | 0.5 | `DISTILLATION.LOGIT_WEIGHT` |
| `--extra_kd_weight` | 2.5 | `DISTILLATION.EXTRA_WEIGHT_IN` |
| `--use_inter` | off | `DISTILLATION.ENABLE_INTER` |
| `--inter_weight` | 2.5 | `DISTILLATION.INTER_WEIGHT` |
| `--init_temp`, `--min_temp`, `--max_temp` | 6, 2, 6 | `TEMPERATURE.INIT`, `MIN`, `MAX` |
| `--curve_shape` | 1.0 | `DISTILLATION.CURVE_SHAPE` |
| `--n_gpu` | 1 | `NUM_GPUS` |

These values replace the YAML ones on every run, including the defaults when a
flag is not given. For example `LOGIT_STANDARD: True` in a `*_KD_ours.yaml`
file becomes false unless `--logit_stand` is passed.

## Differences from the reference rule

Compared with `mdistiller/engine/trainer.py`:

- The boost based on the loss divergence is always on.
- The replacement value when the factor exceeds 2 is 1.5 (1.35 in the reference).
- `CURVE_SHAPE` is stored but the cosine does not use it.
- The logit loss is computed when `--logit_stand` or `--use_scheduler` is
  given. With neither flag it is zero.

## Paths

| What | Path (relative to this folder) |
|---|---|
| CIFAR-100 | `data/cifar-100-python/` |
| Teacher weights | `work_dirs/r-56_c100/model.pyth` (`DISTILLATION.TEACHER_WEIGHTS` in the configs) |
| Outputs | `work_dirs/<config file name>/` |

The log files linked from `README.md` (`../logs/tiny-transformer/...`) are not
in the repository.
