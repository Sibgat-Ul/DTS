# The DTS method

DTS (Dynamic Temperature Scheduler) replaces the fixed temperature `T` of a
logit-distillation loss by a value that changes during training. The loss
itself is not modified: the scheduler only writes a new number into the
distiller's `temperature` attribute after every iteration.

The reference implementation is `DynamicTemperatureScheduler` in
`mdistiller/engine/trainer.py`. Everything in this page describes that class
unless stated otherwise.

## The update rule

Inputs at each training iteration:

- `epoch`: current epoch, counted from 1
- `E`: total number of epochs (`SOLVER.EPOCHS`)
- `d`: loss divergence of the batch, `d = CE(teacher) - CE(student)`
- `T_prev`: current temperature

Steps:

```
1. cosine  = 0.5 * (1 + cos(curve_shape * pi * epoch / E))

2. target  = T_init * cosine
   if ADJUST_TEMPERATURE:
       s = d / (d + 1)
       if s > 2:  s = 1.35
       if s > 1:  target = T_init * cosine * s

3. target  = clamp(target, T_min, T_max)

4. T_new   = 0.9 * T_prev + 0.1 * target        (momentum 0.9)
```

`T_new` is stored in `distiller.module.temperature` and used by the loss in the
next iteration. The temperature starts at `T_init`.

## What the rule does in practice

**Cosine part.** With `curve_shape = 1` the cosine factor goes from 1 at the
start to 0 at the end of training. The target is then clamped, so the lower
bound is reached early. With the defaults `T_init = 4`, `T_min = 2`,
`T_max = 4`:

| Progress (`epoch / E`) | Cosine factor | Target before clamp | Target after clamp |
|---|---|---|---|
| 0.00 | 1.00 | 4.00 | 4.00 |
| 0.25 | 0.85 | 3.41 | 3.41 |
| 0.50 | 0.50 | 2.00 | 2.00 |
| 0.75 | 0.15 | 0.59 | 2.00 |
| 1.00 | 0.00 | 0.00 | 2.00 |

So with these defaults the temperature falls from 4 to 2 during the first half
of training and stays at 2 afterwards. The cosine uses the epoch number, so the
cosine factor is constant within an epoch.

**Boost part** (`--adjust_temperature`). `d` is negative when the student's
cross-entropy is higher than the teacher's, which is the normal case. The
factor `s = d / (d + 1)` is larger than 1 only when `d < -1`:

| Loss divergence `d` | `s = d / (d + 1)` | Factor applied |
|---|---|---|
| `d > -1` (student within 1 of the teacher, or better) | below 1, or negative | none |
| `-2 < d < -1` | above 2 | 1.35 (constant) |
| `d = -2` | 2.0 | 2.0 |
| `d = -3` | 1.5 | 1.5 |
| `d = -5` | 1.25 | 1.25 |
| `d = -10` | 1.11 | 1.11 |

The boosted target is still clamped to `T_max`. With `T_init = T_max` (the
default) the boost therefore has no effect at the very start and matters only
once the cosine has lowered the target.

**Smoothing.** Step 4 is applied at every iteration, so the temperature follows
the target with a time constant of about 10 iterations.

**`curve_shape`.** It multiplies the angle of the cosine. `1` gives half a
period (decay only). `2` gives a full period (decay, then back up to `T_init`).
`0.5` gives a quarter period (the factor ends at 0.5).

## Parameters

| Setting | `tools/train.py` flag | Default | Meaning |
|---|---|---|---|
| `SOLVER.INIT_TEMPERATURE` | `--init_temperature` | 4.0 | Start value and scale of the cosine |
| `SOLVER.MIN_TEMPERATURE` | `--min_temperature` | 2.0 | Lower clamp |
| `SOLVER.MAX_TEMPERATURE` | `--max_temperature` | 4.0 | Upper clamp |
| `SOLVER.ADJUST_TEMPERATURE` | `--adjust_temperature` | off | Enable the boost |
| `SOLVER.CURVE_SHAPE` | `--curve_shape` | 1 | Cosine angle multiplier |
| (fixed in code) | none | 0.9 | Smoothing momentum |
| (fixed in code) | none | 1.35 | Replacement value when `s > 2` |

When DTS is on, the scheduler sets the distiller's temperature to
`INIT_TEMPERATURE` at start, so `--base_temp` and the YAML temperature
(`KD.TEMPERATURE`, `DKD.T`, `DTKD.T`) are not used.

## How it is wired into training

```
tools/train.py --use_scheduler
        │  sets SOLVER.TRAINER = "scheduler"  ("ourls" for MLKD)
        ▼
DynamicTemperatureScheduler.train_iter
        │  logits, losses, d = distiller(image, target, epoch)
        │  backward, optimizer step
        ▼
update_temperature(epoch, d)  ──►  distiller.module.temperature = T_new
```

A distiller works with DTS if it meets two conditions:

1. Its loss reads `self.temperature`.
2. Its `forward_train` returns a third value, the loss divergence, when
   `cfg.SOLVER.TRAINER == "scheduler"`.

| Distiller | DTS support | Trainer name |
|---|---|---|
| `KD` | Yes | `scheduler` |
| `DKD` | Yes | `scheduler` |
| `DTKD` | Yes | `scheduler` |
| `MLKD` | Yes | `ourls` (weak + strong augmentation) |
| `Sonly`, `LUMINET` | Have a `temperature` attribute but return no divergence | none |
| Feature methods (`AT`, `FITNET`, `CRD`, ...) | No | none |

The progress bar shows the divergence as `TSL` and the temperature as `Temp`.
The per-epoch log (`worklog.txt`, TensorBoard, W&B) records `temp`.

## Copies of the rule in this repository

The rule was copied into each sub-project instead of being shared, and the
copies differ slightly.

| Location | Progress unit | Boost | Value when `s > 2` | `curve_shape` | Notes |
|---|---|---|---|---|---|
| `mdistiller/engine/trainer.py` (`DynamicTemperatureScheduler`, `DynamicAugTrainer`) | epoch / epochs | optional flag | 1.35 | configurable | Reference version |
| `tiny-transformers/pycls/models/distill.py` (`DistillationWrapper.update_temperature`) | epoch / max epoch | always on | 1.5 | read from config but not used in the cosine | |
| `minillm/finetune.py` | (epoch + 1) / `--epochs` | always on | 1.35 | fixed to 1 | Adds a small constant to the denominator; distillation loss is multiplied by `T²` |
| `minillm/minillm/trainer.py` + `losses.py` | epoch / `--training_epochs` | always on | 1.35 | fixed to 1 | Used by the MiniLLM (PPO) trainer |
| `minillm/minillm/dts_trainer.py` | | | | | Unused alternative, not imported anywhere |
| `detection/model/rcnn.py` | iteration / 30000 (hard-coded) | always on | 1.35 | fixed to 1 | Not wired up correctly, see KNOWN_ISSUES |
| `NLP_glue_tasks/annealing_kd_glue.py` | | | | | Class present but not usable, see KNOWN_ISSUES |
| `tools/ours.py` | epoch / epochs | always on | no cap | none | Earlier standalone version |
| `prototypes/ours_dir/ours_utils/Distiller.py` | epoch / epochs | always on | none | none | Earliest version: uses `log(d)` and `target = T_init * cosine * (1 + scale)` |
| `prototypes/dt-scheduler.ipynb` | | | | | Kaggle notebook prototype |

If the rule changes, the first four rows are the ones that matter for
experiments.
