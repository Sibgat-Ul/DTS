# NLP GLUE tasks (work in progress)

Scripts for trying DTS on text classification (GLUE) with HuggingFace
transformers. Neither script is in a runnable state yet.

| File | Origin | Content |
|---|---|---|
| `annealing_kd_glue.py` | Annealing-KD GLUE script (Huawei, Apache-2.0, based on the HuggingFace `run_glue` example) | Two-phase Annealing-KD training, plus an unfinished DTS port |
| `vanilla_kd_nlp.py` | Own code | A small `DistillationPipeline` class (teacher and student sequence classifiers, KL + cross-entropy loss, one `distill` step). No entry point. |

Dependencies (from the imports): `torch`, `transformers`, `tensorboardX`,
`tqdm`, `numpy`; optionally `apex` and `ptvsd`.

## State of `annealing_kd_glue.py`

What is there:

- `train()`: the original Annealing-KD loop. Phase 1 fits the student logits to
  the teacher logits scaled by `temp / max_temperature` (MSE); phase 2 trains
  with the task loss.
- `DynamicTemperatureScheduler`: a copy of the DTS class from `mdistiller`.
- `train_with_scheduler()`: a copy of `train()` meant to use the scheduler.

What stops it from running:

1. `--max_temperature` is added to the argument parser twice (lines 773 and
   878), so `argparse` raises an error at start.
2. `DynamicTemperatureScheduler` has no base class but calls
   `super().__init__(...)` with trainer arguments, and reads `cfg.*` fields
   that this script does not have.
3. `train_with_scheduler()` creates the scheduler without arguments and is
   never called from `main()`.

To finish the port, the scheduler should be reduced to the plain rule (as done
in `minillm/finetune.py`), built from command-line arguments, and called once
per step with the teacher and student cross-entropy.

## Note on `vanilla_kd_nlp.py`

`compute_loss` passes `log_softmax` of the teacher logits as the target of
`F.kl_div`, which expects probabilities for the target (or `log_target=True`).
