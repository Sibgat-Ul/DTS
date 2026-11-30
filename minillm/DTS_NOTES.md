# DTS notes for MiniLLM

`README.md` in this folder is the upstream one (Microsoft LMOps MiniLLM). It
covers installation, data processing, checkpoints and all the training and
evaluation scripts. This file lists what was added for DTS. The project
overview is in `../docs/SUBPROJECTS.md`.

## What changed

The list was made by reading the code in this folder; it was not compared
line by line with the upstream repository.

| File | Change |
|---|---|
| `arguments.py` | New flags: `--use_scheduler`, `--init_temperature` (3.0), `--max_temperature` (3.0), `--min_temperature` (1.0). |
| `finetune.py` | `DynamicTemperatureScheduler` class. In KD mode, the loss divergence is `teacher_lm_loss - lm_loss`; the temperature is updated once per step with `epoch + 1`; logits are divided by the temperature and the distillation loss is multiplied by `T²`. The temperature is added to the log line. |
| `minillm/trainer.py` | The same scheduler class; `PPOTrainer` creates it when `--use_scheduler` is set and passes it to `Loss`. |
| `minillm/losses.py` | `Loss.pt_loss(..., training_epoch, dts)` updates the temperature and divides student and teacher logits by it. |
| `minillm/dts_trainer.py` | An alternative trainer subclass. Not imported anywhere and reads `args.initial_temperature`, which does not exist. Unused. |
| `scripts/opt/seqkd/ours_seqkd_1.3B_13B.sh` | Copy of `seqkd_1.3B_13B.sh` with `--use_scheduler` added. |

## Running

```bash
cd minillm
# argument 1: absolute path of this folder; argument 2: master port (default 2012)
bash scripts/opt/seqkd/ours_seqkd_1.3B_13B.sh /absolute/path/to/DTS/minillm
```

The script uses two GPUs through `torchrun` and expects:

| What | Path under this folder |
|---|---|
| Student (OPT-1.3B) | `checkpoints/opt-1.3B/` |
| Teacher (fine-tuned OPT-13B) | `results/opt/train/sft/opt-13B/` |
| Pseudo-labelled data | `processed_data/dolly/pseudo/opt-13B-sft/` |
| Output | `results/opt/train/kd/` |

To use DTS with any other KD or MiniLLM script in `scripts/`, add
`OPTS+=" --use_scheduler"` and, if wanted, the three temperature flags.

## Differences from the reference rule

Compared with `mdistiller/engine/trainer.py`:

- The boost is always on and `curve_shape` is fixed to 1.
- A small constant is added to the denominator of the boost factor.
- The horizon is `--epochs` in `finetune.py` and `--training_epochs` in the
  MiniLLM trainer.
