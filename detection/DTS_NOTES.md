# DTS notes for detection

`README.md` in this folder is the upstream one (mdistiller detection, based on
ReviewKD). This file describes the DTS port, which is **not finished**. The
project overview is in `../docs/SUBPROJECTS.md`.

## DTS-related code

| File | Content |
|---|---|
| `model/config.py` | `cfg.KD.INIT_TEMPERATURE` (3.0), `cfg.KD.MIN_TEMPERATURE` (1.0), `cfg.KD.MAX_TEMPERATURE` (4.0); `cfg.KD.TYPE` defaults to `"KD"`. |
| `model/rcnn.py` | A `DynamicTemperatureScheduler` class (horizon hard-coded to 30000), an `rcnn_kd_loss` function, and a KD branch in the training forward pass. |

## Why it does not run yet

In the training forward pass of `model/rcnn.py` (around lines 257-277):

1. The branch condition is `self.kd_args.type == "kd"`. The config node has
   `TYPE` (upper case), so the lower-case attribute lookup is expected to
   raise. This line is reached for every KD type, so the DKD and ReviewKD
   configs are expected to be affected as well.
2. `self.temperature_scheduler.update_temperature()` is called without its two
   arguments (current step and loss divergence). The divergence `ld` is
   computed just above but not passed.
3. `rcnn_kd_loss(...)` is given `self.temperature`, which is never defined; the
   scheduler's value is `self.temperature_scheduler.current_temperature`.

## What finishing it would take

- Compare with `self.kd_args.TYPE == "KD"`.
- Keep an iteration counter and call
  `update_temperature(current_iter, ld)`; take the horizon from
  `cfg.SOLVER.MAX_ITER` instead of 30000.
- Pass `self.temperature_scheduler.current_temperature` to `rcnn_kd_loss`.
- Add a config under `configs/` with `KD.TYPE: "KD"`; all existing configs are
  for DKD and ReviewKD.

## Running the upstream methods

```bash
cd detection
python3 train_net.py --config-file configs/DKD/DKD-R18-R101.yaml --num-gpus 4
```

Requirements: Detectron2, the `mdistiller` package from this repository
(`pip install -e ..`), COCO in `datasets/` and the pretrained weights in
`pretrained/`. See `README.md`.
